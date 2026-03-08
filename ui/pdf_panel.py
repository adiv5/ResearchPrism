"""
PDF Panel — Left panel of the PaperLens.
Renders PDF pages using PyMuPDF, supports text selection,
right-click context menu to ask about selected text or find web references.
"""

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QScrollArea,
    QLabel, QPushButton, QFrame, QSizePolicy, QMenu,
    QAction, QSlider, QSpinBox
)
from PyQt5.QtCore import Qt, pyqtSignal, QPoint, QRect, QRectF
from PyQt5.QtGui import (
    QPixmap, QImage, QPainter, QPen, QColor,
    QCursor, QFont
)


class PageWidget(QLabel):
    """Single PDF page rendered as a QLabel with proper word-level text selection."""

    text_selected = pyqtSignal(str)
    ask_about     = pyqtSignal(str)   # quote text into chat input (Issue 2)
    find_refs     = pyqtSignal(str)
    explain_eq    = pyqtSignal(str)

    def __init__(self, page_num: int, parent=None):
        super().__init__(parent)
        self.page_num        = page_num
        self.fitz_page       = None
        self.zoom            = 1.5
        self._words          = []        # list of (x0,y0,x1,y1,word,…) in PDF coords
        self._sel_start      = None      # QPoint in widget coords
        self._sel_end        = None
        self._selected_text  = ""
        self._sel_word_rects = []        # list of QRect for highlighted words (widget coords)

        self.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.setMouseTracking(True)
        self.setCursor(Qt.IBeamCursor)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)

    # ── Page loading ──────────────────────────────────────────────────────────

    def set_page(self, fitz_page, zoom: float = 1.5):
        self.fitz_page = fitz_page
        self.zoom = zoom
        self._render()
        self._extract_words()

    def _render(self):
        if not self.fitz_page:
            return
        import fitz
        pix = self.fitz_page.get_pixmap(
            matrix=fitz.Matrix(self.zoom, self.zoom),
            clip=self.fitz_page.rect,
        )
        img = QImage(pix.samples, pix.width, pix.height,
                     pix.stride, QImage.Format_RGB888)
        self._base_pixmap = QPixmap.fromImage(img)
        self.setPixmap(self._base_pixmap)
        self.setFixedSize(pix.width, pix.height)

    def _extract_words(self):
        if not self.fitz_page:
            return
        # words: (x0, y0, x1, y1, "word", block, line, word_idx)
        self._words = self.fitz_page.get_text("words")

    # ── Coord helpers ─────────────────────────────────────────────────────────

    def _widget_to_pdf(self, qpoint: QPoint):
        return qpoint.x() / self.zoom, qpoint.y() / self.zoom

    def _pdf_rect_to_widget(self, x0, y0, x1, y1) -> QRect:
        return QRect(
            int(x0 * self.zoom), int(y0 * self.zoom),
            int((x1 - x0) * self.zoom), int((y1 - y0) * self.zoom),
        )

    # ── Selection logic ───────────────────────────────────────────────────────

    def _word_sort_key(self, w):
        """Sort key for reading order: top-to-bottom, then left-to-right.
        Groups words on the same line together using vertical centre."""
        cy = (w[1] + w[3]) / 2
        cx = (w[0] + w[2]) / 2
        # Round cy to nearest ~line-height bucket so words on the same line sort together
        line_bucket = round(cy / 6) * 6
        return (line_bucket, cx)

    def _words_in_reading_order(self, start_pdf, end_pdf):
        """
        Return (word_list, rect_list) for all words that fall in the reading-order
        range between start_pdf and end_pdf points.

        Reading order: top-to-bottom, left-to-right per line.
        - Anchor word: the word closest to start_pdf
        - End word: the word closest to end_pdf
        - All words between anchor and end (inclusive) in reading order are selected.
        """
        if not self._words:
            return [], []

        sorted_words = sorted(self._words, key=self._word_sort_key)

        sx, sy = start_pdf
        ex, ey = end_pdf

        def dist_sq(w, px, py):
            cx = (w[0] + w[2]) / 2
            cy = (w[1] + w[3]) / 2
            return (cx - px) ** 2 + (cy - py) ** 2

        # Find nearest word to each endpoint
        start_idx = min(range(len(sorted_words)), key=lambda i: dist_sq(sorted_words[i], sx, sy))
        end_idx   = min(range(len(sorted_words)), key=lambda i: dist_sq(sorted_words[i], ex, ey))

        lo, hi = min(start_idx, end_idx), max(start_idx, end_idx)
        selected = sorted_words[lo:hi + 1]

        words = [w[4] for w in selected]
        rects = [self._pdf_rect_to_widget(w[0], w[1], w[2], w[3]) for w in selected]
        return words, rects

    def _update_selection(self):
        if not (self._sel_start and self._sel_end):
            return

        ax, ay = self._widget_to_pdf(self._sel_start)
        bx, by = self._widget_to_pdf(self._sel_end)

        # If drag is very small (a click), use a small bbox to find nearest word
        if abs(bx - ax) < 4 and abs(by - ay) < 4:
            words, rects = self._words_in_reading_order((ax, ay), (bx, by))
            # For a click, just select the single nearest word
            if words:
                words, rects = [words[0]], [rects[0]]
        else:
            words, rects = self._words_in_reading_order((ax, ay), (bx, by))

        self._selected_text  = " ".join(words)
        self._sel_word_rects = rects

    # ── Mouse events ──────────────────────────────────────────────────────────

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._sel_start      = event.pos()
            self._sel_end        = event.pos()
            self._selected_text  = ""
            self._sel_word_rects = []
            self.update()

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton and self._sel_start:
            self._sel_end = event.pos()
            self._update_selection()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._sel_start:
            self._sel_end = event.pos()
            self._update_selection()
            self.update()
            if self._selected_text.strip():
                self.text_selected.emit(self._selected_text.strip())

    # ── Painting ──────────────────────────────────────────────────────────────

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self._sel_word_rects:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)
        highlight = QColor(122, 162, 247, 80)   # blue, semi-transparent
        for rect in self._sel_word_rects:
            painter.fillRect(rect, highlight)
        painter.end()

    # ── Context menu ──────────────────────────────────────────────────────────

    def _show_context_menu(self, pos: QPoint):
        if not self._selected_text.strip():
            return
        menu = QMenu(self)
        menu.setStyleSheet("""
            QMenu { background:#1e2030; border:1px solid #2a2b3d; color:#c0caf5; }
            QMenu::item { padding:6px 20px; font-size:12px; }
            QMenu::item:selected { background:#3d59a1; }
            QMenu::separator { background:#2a2b3d; height:1px; }
        """)
        preview = self._selected_text[:40] + ("..." if len(self._selected_text) > 40 else "")
        label = menu.addAction(f'"{preview}"')
        label.setEnabled(False)
        menu.addSeparator()
        ask  = menu.addAction("Ask AI")           # quotes into chat input box
        refs = menu.addAction("Find related papers")
        eq   = menu.addAction("Explain equation/concept")  # auto-sends
        menu.addSeparator()
        copy = menu.addAction("Copy text")

        action = menu.exec_(self.mapToGlobal(pos))
        t = self._selected_text.strip()
        if action == ask:   self.ask_about.emit(t)
        elif action == refs: self.find_refs.emit(t)
        elif action == eq:   self.explain_eq.emit(t)
        elif action == copy:
            from PyQt5.QtWidgets import QApplication
            QApplication.clipboard().setText(t)


class PDFPanel(QFrame):
    """
    Left panel: PDF viewer with tabbed support.
    Main paper loads in Tab 1; arXiv papers open as additional tabs.
    Emits signals when user selects text or uses context menu actions.
    """

    ask_about  = pyqtSignal(str)
    find_refs  = pyqtSignal(str)
    explain_eq = pyqtSignal(str)
    text_selected = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("pdfPanel")
        self.setMinimumWidth(380)
        self._zoom = 1.5
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # ── Tab widget ────────────────────────────────────────────────────
        from PyQt5.QtWidgets import QTabWidget
        self._tab_widget = QTabWidget()
        self._tab_widget.setObjectName("pdfTabWidget")
        self._tab_widget.setTabsClosable(True)
        self._tab_widget.setDocumentMode(True)
        self._tab_widget.tabCloseRequested.connect(self._close_tab)
        layout.addWidget(self._tab_widget)

        # Add the initial empty tab (main paper)
        self._add_pdf_tab("No PDF", is_main=True)

        # ── Selection status bar ──────────────────────────────────────────
        self._sel_bar = QFrame()
        self._sel_bar.setObjectName("selBar")
        self._sel_bar.setFixedHeight(32)
        sl = QHBoxLayout(self._sel_bar)
        sl.setContentsMargins(10, 0, 10, 0)
        self._sel_label = QLabel("Select text to interact with it")
        self._sel_label.setObjectName("selLabel")
        sl.addWidget(self._sel_label)
        sl.addStretch()

        self._ask_btn  = QPushButton("Ask AI")
        self._refs_btn = QPushButton("Find References")
        self._eq_btn   = QPushButton("Explain")
        for btn in (self._ask_btn, self._refs_btn, self._eq_btn):
            btn.setFixedHeight(22)
            btn.setObjectName("selActionBtn")
            btn.hide()
            sl.addWidget(btn)

        self._ask_btn.clicked.connect(lambda: self.ask_about.emit(self._current_selection))
        self._refs_btn.clicked.connect(lambda: self.find_refs.emit(self._current_selection))
        self._eq_btn.clicked.connect(lambda: self.explain_eq.emit(self._current_selection))
        layout.addWidget(self._sel_bar)

        self._current_selection = ""

    def _make_pdf_viewer(self) -> QWidget:
        """Create a self-contained PDF viewer widget (toolbar + scroll area)."""
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Toolbar
        toolbar = QFrame()
        toolbar.setObjectName("pdfToolbar")
        toolbar.setFixedHeight(40)
        tl = QHBoxLayout(toolbar)
        tl.setContentsMargins(8, 0, 8, 0)
        tl.setSpacing(6)

        page_label = QLabel("No PDF loaded")
        page_label.setObjectName("pdfPageLabel")
        tl.addWidget(page_label)
        tl.addStretch()

        zm_out = QPushButton("−")
        zm_out.setFixedSize(24, 24)
        zm_out.setObjectName("zoomBtn")
        tl.addWidget(zm_out)

        zoom_label = QLabel("150%")
        zoom_label.setObjectName("pdfPageLabel")
        zoom_label.setFixedWidth(40)
        zoom_label.setAlignment(Qt.AlignCenter)
        tl.addWidget(zoom_label)

        zm_in = QPushButton("+")
        zm_in.setFixedSize(24, 24)
        zm_in.setObjectName("zoomBtn")
        tl.addWidget(zm_in)

        layout.addWidget(toolbar)

        # Scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setObjectName("pdfScroll")
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        content = QWidget()
        content.setObjectName("pdfContent")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(12, 12, 12, 12)
        content_layout.setSpacing(12)
        content_layout.setAlignment(Qt.AlignHCenter | Qt.AlignTop)

        placeholder = QLabel(
            "No PDF loaded\n\nLoad a research paper to begin.\n\nSelect any text to:\n"
            "- Ask AI about it\n- Find related papers\n- Explain equations"
        )
        placeholder.setAlignment(Qt.AlignCenter)
        placeholder.setObjectName("pdfPlaceholder")
        content_layout.addWidget(placeholder)

        scroll.setWidget(content)
        layout.addWidget(scroll)

        # Store refs on the container for later access
        container._page_label    = page_label
        container._zoom_label    = zoom_label
        container._scroll        = scroll
        container._content       = content
        container._content_layout = content_layout
        container._placeholder   = placeholder
        container._pages         = []
        container._doc           = None
        container._zoom          = self._zoom

        zm_out.clicked.connect(lambda: self._set_zoom_on(container, container._zoom - 0.2))
        zm_in.clicked.connect(lambda:  self._set_zoom_on(container, container._zoom + 0.2))

        return container

    def _add_pdf_tab(self, label: str, is_main: bool = False) -> QWidget:
        viewer = self._make_pdf_viewer()
        idx = self._tab_widget.addTab(viewer, label)
        self._tab_widget.setCurrentIndex(idx)
        # Don't allow closing the main tab
        if is_main:
            self._tab_widget.tabBar().setTabButton(idx, self._tab_widget.tabBar().RightSide, None)
        return viewer

    def _close_tab(self, index: int):
        # Never close tab 0 (main paper)
        if index == 0:
            return
        widget = self._tab_widget.widget(index)
        if widget and widget._doc:
            widget._doc.close()
        self._tab_widget.removeTab(index)

    def _current_viewer(self) -> QWidget:
        return self._tab_widget.currentWidget()

    def load_pdf(self, pdf_path: str):
        """Load main paper PDF into the first tab."""
        viewer = self._tab_widget.widget(0)
        if viewer:
            self._load_pdf_into(viewer, pdf_path)
            import os
            name = os.path.basename(pdf_path)
            short = name[:22] + "…" if len(name) > 22 else name
            self._tab_widget.setTabText(0, short)
        return True

    def load_arxiv_pdf_as_tab(self, pdf_path: str, arxiv_id: str):
        """Open an arXiv PDF in a new tab without disturbing the main paper."""
        label = f"arXiv:{arxiv_id}"
        viewer = self._add_pdf_tab(label)
        self._load_pdf_into(viewer, pdf_path)

    def _load_pdf_into(self, viewer: QWidget, pdf_path: str):
        """Render a PDF into an existing viewer widget."""
        try:
            import fitz
        except ImportError:
            viewer._placeholder.setText(
                "PyMuPDF not installed.\n\nRun:\n  pip install pymupdf\n\nThen restart the app."
            )
            viewer._placeholder.show()
            return False

        try:
            doc = fitz.open(pdf_path)
        except Exception as e:
            viewer._placeholder.setText(f"Failed to open PDF:\n{e}")
            viewer._placeholder.show()
            return False

        # ── Clear ALL existing widgets from the content layout ──────────────
        # This removes page widgets AND separator frames cleanly
        layout = viewer._content_layout
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()

        viewer._pages.clear()
        if viewer._doc:
            try:
                viewer._doc.close()
            except Exception:
                pass
        viewer._doc = doc
        viewer._placeholder.hide()

        for i in range(len(doc)):
            page = doc[i]
            pw = PageWidget(i)
            pw.set_page(page, viewer._zoom)
            pw.text_selected.connect(self._on_text_selected)
            pw.ask_about.connect(self.ask_about)
            pw.find_refs.connect(self.find_refs)
            pw.explain_eq.connect(self.explain_eq)
            layout.addWidget(pw)
            if i < len(doc) - 1:
                sep = QFrame()
                sep.setFrameShape(QFrame.HLine)
                sep.setObjectName("pageSep")
                layout.addWidget(sep)
            viewer._pages.append(pw)

        viewer._page_label.setText(f"{len(doc)} pages")
        return True

    def _set_zoom_on(self, viewer: QWidget, zoom: float):
        zoom = max(0.5, min(3.0, zoom))
        viewer._zoom = zoom
        viewer._zoom_label.setText(f"{int(zoom * 100)}%")
        if viewer._doc:
            for i, pw in enumerate(viewer._pages):
                pw.set_page(viewer._doc[i], zoom)

    def _on_text_selected(self, text: str):
        self._current_selection = text
        preview = text[:60] + ("..." if len(text) > 60 else "")
        self._sel_label.setText(f'"{preview}"')
        for btn in (self._ask_btn, self._refs_btn, self._eq_btn):
            btn.show()
        self.text_selected.emit(text)
