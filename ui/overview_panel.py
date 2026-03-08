"""
Overview Panel — Center panel of the PaperLens.
Tabs:
  1. Overview    — structured paper summary
  2. Figures     — extracted figures/tables with descriptions
  3. Equations   — extracted math explained term-by-term
  4. Citation Graph — interactive graph of paper's references + related works
  5. Code        — full working codebase, file by file, generated on demand
"""

import json
import math
from PyQt5.QtWidgets import (
    QFrame, QVBoxLayout, QHBoxLayout, QLabel, QTabWidget,
    QWidget, QScrollArea, QTextBrowser, QPushButton,
    QTreeWidget, QTreeWidgetItem, QSplitter, QProgressBar,
    QSizePolicy, QToolButton, QStackedWidget,
    QLineEdit, QTextEdit
)
from PyQt5.QtCore import Qt, pyqtSignal, QPoint, QRect, QRectF, QSize, QTimer
from PyQt5.QtGui import (
    QFont, QColor, QPainter, QPen, QBrush,
    QFontMetrics, QPainterPath
)


# ─── Animated Spinner Label ─────────────────────────────────────────────────────

class SpinnerLabel(QLabel):
    """Inline animated spinner that cycles through unicode braille frames."""
    _FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

    def __init__(self, text: str = "", parent=None):
        super().__init__(parent)
        self._base_text = text
        self._frame = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._running = False
        self.setStyleSheet("color: #7aa2f7; font-size: 11px;")

    def start(self, text: str = ""):
        if text:
            self._base_text = text
        self._running = True
        self._timer.start(80)
        self._tick()
        self.show()

    def stop(self, final_text: str = ""):
        self._running = False
        self._timer.stop()
        if final_text:
            self.setText(final_text)
            self.setStyleSheet("color: #9ece6a; font-size: 11px;")
        else:
            self.hide()

    def _tick(self):
        frame = self._FRAMES[self._frame % len(self._FRAMES)]
        self.setText(f"{frame}  {self._base_text}")
        self._frame += 1


# ─── Citation Graph Widget ──────────────────────────────────────────────────────

class CitationNode:
    def __init__(self, cid: str, title: str, authors: str, year: str,
                 node_type: str = "reference", arxiv: str = "", **kwargs):
        self.id       = cid
        self.title    = title
        self.authors  = authors
        self.year     = year
        self.type     = node_type   # "main", "reference", "related"
        self.arxiv    = arxiv
        self.x        = 0.0
        self.y        = 0.0
        self.selected = False


class CitationGraphWidget(QWidget):
    """
    Interactive force-directed citation graph.
    - Center node = the loaded paper
    - Inner ring  = papers directly cited by it
    - Outer ring  = related papers found via Semantic Scholar
    """
    node_clicked = pyqtSignal(dict)   # emits node info dict

    COLORS = {
        "main":      QColor("#7aa2f7"),
        "reference": QColor("#9ece6a"),
        "related":   QColor("#e0af68"),
        "l2":        QColor("#bb9af7"),   # L2: papers cited by cited papers
    }
    RADIUS = {"main": 28, "reference": 18, "related": 14, "l2": 11}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(380)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self._nodes: list[CitationNode] = []
        self._edges: list[tuple] = []
        self._hovered = None
        self._offset  = QPoint(0, 0)
        self._zoom    = 1.0
        self._drag_node = None
        self._drag_offset = QPoint(0, 0)
        self._pan_start   = None
        self._pan_offset  = QPoint(0, 0)

    def set_graph(self, nodes: list[CitationNode], edges: list[tuple]):
        self._nodes = nodes
        self._edges = edges
        self._layout()
        self.update()

    def add_nodes(self, new_nodes: list[CitationNode], new_edges: list[tuple]):
        """Add L2 nodes without resetting existing layout."""
        for n in new_nodes:
            # Check for existing node by ID, title (normalized), or ArXiv ID
            existing = None
            for x in self._nodes:
                if x.id == n.id:
                    existing = x; break
                if n.arxiv and x.arxiv == n.arxiv:
                    existing = x; break
                if n.title.lower().strip() == x.title.lower().strip():
                    existing = x; break
            
            if not existing:
                # Position near parent node
                parent_id = next((e[0] for e in new_edges if e[1] == n.id), None)
                parent = next((x for x in self._nodes if x.id == parent_id), None)
                if parent:
                    import random, math
                    angle = random.uniform(0, 2*math.pi)
                    dist  = 90 + random.uniform(-20, 20)
                    n.x = parent.x + dist * math.cos(angle)
                    n.y = parent.y + dist * math.sin(angle)
                self._nodes.append(n)
            else:
                # Node already exists, update its edges to point to the existing one
                # However, edges are passed as IDs, so we need to map n.id -> existing.id in edges
                for i, (src, dst, etype) in enumerate(new_edges):
                    if dst == n.id:
                        new_edges[i] = (src, existing.id, etype)

        self._edges.extend(new_edges)
        # Deduplicate edges
        self._edges = list(set(self._edges))
        self.update()

    def _layout(self):
        """Place nodes in concentric rings."""
        cx = self.width()  / 2 or 300
        cy = self.height() / 2 or 200

        mains = [n for n in self._nodes if n.type == "main"]
        refs  = [n for n in self._nodes if n.type == "reference"]
        rels  = [n for n in self._nodes if n.type == "related"]

        # Center
        for n in mains:
            n.x, n.y = cx, cy

        # Inner ring — references
        r1 = min(cx, cy) * 0.42
        for i, n in enumerate(refs):
            angle = 2 * math.pi * i / max(len(refs), 1)
            n.x = cx + r1 * math.cos(angle)
            n.y = cy + r1 * math.sin(angle)

        # Outer ring — related
        r2 = min(cx, cy) * 0.78
        for i, n in enumerate(rels):
            angle = 2 * math.pi * i / max(len(rels), 1) + math.pi / len(rels) if rels else 0
            n.x = cx + r2 * math.cos(angle)
            n.y = cy + r2 * math.sin(angle)

    def resizeEvent(self, e):
        self._layout()
        self.update()

    def paintEvent(self, event):
        if not self._nodes:
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(QColor("#565f89"))
            p.setFont(QFont("Segoe UI", 11))
            p.drawText(self.rect(), Qt.AlignCenter,
                       "Load a paper to build the citation graph.\n\n"
                       "Shows: cited papers (green) + related papers (orange)")
            return

        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#0a0b14"))

        ox, oy = self._pan_offset.x(), self._pan_offset.y()

        # Draw edges
        for src_id, dst_id, etype in self._edges:
            src = next((n for n in self._nodes if n.id == src_id), None)
            dst = next((n for n in self._nodes if n.id == dst_id), None)
            if not (src and dst):
                continue
            color = QColor("#2a3a5a") if etype == "cites" else QColor("#2a3a2a")
            pen = QPen(color, 1.2, Qt.SolidLine)
            p.setPen(pen)
            p.drawLine(int(src.x + ox), int(src.y + oy),
                       int(dst.x + ox), int(dst.y + oy))

        # Draw nodes
        for node in self._nodes:
            nx = int(node.x + ox)
            ny = int(node.y + oy)
            r  = self.RADIUS[node.type]
            has_arxiv = bool(node.arxiv) or node.type == "main"
            color = self.COLORS[node.type]
            # Dim nodes without verified arxiv
            if not has_arxiv:
                dim_color = QColor(color)
                dim_color.setAlpha(120)
                draw_color = dim_color
            else:
                draw_color = color

            # Glow for selected/hovered
            if node == self._hovered or node.selected:
                glow = QColor(draw_color)
                glow.setAlpha(40)
                p.setBrush(QBrush(glow))
                p.setPen(Qt.NoPen)
                p.drawEllipse(nx - r - 6, ny - r - 6, (r + 6) * 2, (r + 6) * 2)

            # Node circle — dashed border for unverified (no arxiv)
            p.setBrush(QBrush(QColor("#13141f")))
            pen = QPen(draw_color, 2 if node.type == "main" else 1.5)
            if not has_arxiv:
                pen.setStyle(Qt.DashLine)
            p.setPen(pen)
            p.drawEllipse(nx - r, ny - r, r * 2, r * 2)

            # Year label inside node
            p.setPen(QPen(draw_color))
            p.setFont(QFont("Segoe UI", 8 if node.type == "main" else 7))
            p.drawText(QRect(nx - r, ny - r, r * 2, r * 2),
                       Qt.AlignCenter, node.year or "?")

            # Title label outside node — dimmer for unverified
            title_color = "#a9b1d6" if node != self._hovered else "#c0caf5"
            if not has_arxiv:
                title_color = "#565f89"
            p.setFont(QFont("Segoe UI", 8))
            p.setPen(QPen(QColor(title_color)))
            title_short = node.title[:28] + "…" if len(node.title) > 28 else node.title
            label_x = nx - 50
            label_y = ny + r + 13
            p.drawText(QRect(label_x, label_y, 100, 28),
                       Qt.AlignCenter | Qt.TextWordWrap, title_short)

        # Legend
        legend_items = [
            ("This paper",       self.COLORS["main"]),
            ("Cited (L1)",       self.COLORS["reference"]),
            ("Related",          self.COLORS["related"]),
            ("Cited by cited (L2)", self.COLORS["l2"]),
        ]
        lx, ly = 10, self.height() - 100
        p.setFont(QFont("Segoe UI", 9))
        for label, color in legend_items:
            p.setBrush(QBrush(color))
            p.setPen(Qt.NoPen)
            p.drawEllipse(lx, ly, 10, 10)
            p.setPen(QPen(QColor("#a9b1d6")))
            p.drawText(lx + 14, ly + 10, label)
            ly += 18
        # Arxiv status note
        p.setFont(QFont("Segoe UI", 8))
        p.setPen(QPen(QColor("#565f89")))
        pen_dashed = QPen(QColor("#565f89"), 1, Qt.DashLine)
        p.setPen(pen_dashed)
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(lx, ly + 1, 10, 10)
        p.setPen(QPen(QColor("#565f89")))
        p.drawText(lx + 14, ly + 11, "Dashed = no verified arXiv")

    def mouseMoveEvent(self, e):
        if self._drag_node:
            ox, oy = self._pan_offset.x(), self._pan_offset.y()
            self._drag_node.x = e.x() - ox - self._drag_offset.x()
            self._drag_node.y = e.y() - oy - self._drag_offset.y()
            self.update()
            return
        if self._pan_start:
            delta = e.pos() - self._pan_start
            self._pan_offset = self._pan_offset + delta
            self._pan_start  = e.pos()
            self.update()
            return
        # Hover detection
        ox, oy = self._pan_offset.x(), self._pan_offset.y()
        prev = self._hovered
        self._hovered = None
        for node in self._nodes:
            r = self.RADIUS[node.type]
            if (e.x() - node.x - ox) ** 2 + (e.y() - node.y - oy) ** 2 <= r ** 2:
                self._hovered = node
                self.setCursor(Qt.PointingHandCursor)
                break
        else:
            self.setCursor(Qt.ArrowCursor)
        if self._hovered != prev:
            self.update()

    def mousePressEvent(self, e):
        ox, oy = self._pan_offset.x(), self._pan_offset.y()
        for node in self._nodes:
            r = self.RADIUS[node.type]
            if (e.x() - node.x - ox) ** 2 + (e.y() - node.y - oy) ** 2 <= r ** 2:
                if e.button() == Qt.LeftButton:
                    self._drag_node   = node
                    self._drag_offset = QPoint(int(e.x() - node.x - ox),
                                               int(e.y() - node.y - oy))
                    # Select and emit
                    for n in self._nodes:
                        n.selected = False
                    node.selected = True
                    self.node_clicked.emit({
                        "title": node.title, "authors": node.authors,
                        "year": node.year, "arxiv": node.arxiv, "type": node.type
                    })
                    self.update()
                return
        # Pan
        if e.button() == Qt.LeftButton:
            self._pan_start = e.pos()

    def mouseReleaseEvent(self, e):
        self._drag_node  = None
        self._pan_start  = None


# ─── Code File Tab ──────────────────────────────────────────────────────────────

class CodeFileWidget(QWidget):
    """Shows a single generated file with syntax-highlighted code."""

    generate_requested = pyqtSignal(str, str)  # filename, prompt

    def __init__(self, filename: str, description: str, prompt: str, github_url: str = None, parent=None):
        super().__init__(parent)
        self.filename    = filename
        self.description = description
        self.prompt      = prompt
        self.github_url  = github_url
        self._generated  = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Header bar
        header = QFrame()
        header.setObjectName("codeFileHeader")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(12, 6, 12, 6)

        icon = "🐍" if filename.endswith(".py") else "📄"
        fname_lbl = QLabel(f"{icon}  {filename}")
        fname_lbl.setObjectName("codeFilename")
        hl.addWidget(fname_lbl)

        desc_lbl = QLabel(description)
        desc_lbl.setObjectName("codeFileDesc")
        hl.addWidget(desc_lbl)
        hl.addStretch()

        self.gen_btn = QPushButton("Fetch from GitHub" if github_url else "Generate")
        self.gen_btn.setObjectName("genCodeBtn")
        self.gen_btn.setFixedHeight(24)
        if github_url:
            self.gen_btn.setStyleSheet("background: #238636; color: white;") # Green for official code
        self.gen_btn.clicked.connect(self._on_generate)
        hl.addWidget(self.gen_btn)

        self.copy_btn = QPushButton("Copy")
        self.copy_btn.setObjectName("copyCodeBtn")
        self.copy_btn.setFixedHeight(24)
        self.copy_btn.hide()
        self.copy_btn.clicked.connect(self._copy_code)
        hl.addWidget(self.copy_btn)

        layout.addWidget(header)

        # Code display
        self.code_browser = QTextBrowser()
        self.code_browser.setObjectName("codeBrowser")
        self.code_browser.setPlaceholderText(
            f"Click Generate to create {filename} based on the paper's methodology."
        )
        layout.addWidget(self.code_browser)

    def _on_generate(self):
        btn_text = "Fetching..." if self.github_url else "Generating..."
        self.gen_btn.setText(btn_text)
        self.gen_btn.setEnabled(False)
        # If GitHub URL, pass it instead of prompt
        source = self.github_url if self.github_url else self.prompt
        self.generate_requested.emit(self.filename, source)

    def set_code(self, code: str):
        self._generated = True
        self.gen_btn.setText("Regenerate")
        self.gen_btn.setEnabled(True)
        self.copy_btn.show()
        # Syntax highlight via HTML
        escaped = code.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.code_browser.setHtml(
            f'<div style="background:#0d0e17;padding:12px;">'
            f'<pre style="color:#a9b1d6;font-family:\'Fira Code\',\'Courier New\',monospace;'
            f'font-size:12px;line-height:1.5;white-space:pre-wrap;">{escaped}</pre></div>'
        )

    def _copy_code(self):
        from PyQt5.QtWidgets import QApplication
        QApplication.clipboard().setText(self.code_browser.toPlainText())
        self.copy_btn.setText("Copied!")
        from PyQt5.QtCore import QTimer
        QTimer.singleShot(1500, lambda: self.copy_btn.setText("Copy"))


# ─── Overview Panel ─────────────────────────────────────────────────────────────

class OverviewPanel(QFrame):
    section_clicked  = pyqtSignal(str)
    ask_about        = pyqtSignal(str)
    find_refs        = pyqtSignal(str)
    generate_file    = pyqtSignal(str, str)      # single file: filename, prompt
    generate_all_sig = pyqtSignal(list)          # all files: list of (filename, prompt)
    load_arxiv_pdf   = pyqtSignal(str)           # arxiv ID → load as PDF
    github_repo_requested = pyqtSignal(str)      # user-supplied GitHub URL → trigger repo mapping

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("overviewPanel")
        self.setMinimumWidth(340)
        self._code_file_widgets: dict[str, CodeFileWidget] = {}
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Header
        header = QFrame()
        header.setObjectName("panelHeader")
        header.setFixedHeight(40)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(14, 0, 14, 0)
        title = QLabel("PAPER OVERVIEW")
        title.setObjectName("panelHeaderLabel")
        hl.addWidget(title)
        hl.addStretch()
        self._model_badge = QLabel("")
        self._model_badge.setObjectName("modelBadge")
        hl.addWidget(self._model_badge)
        layout.addWidget(header)

        # Global generation status bar (shown during any background AI work)
        self._gen_status_bar = QFrame()
        self._gen_status_bar.setObjectName("genStatusBar")
        self._gen_status_bar.setFixedHeight(26)
        gsl = QHBoxLayout(self._gen_status_bar)
        gsl.setContentsMargins(12, 0, 12, 0)
        gsl.setSpacing(8)
        self._gen_spinner = SpinnerLabel("")
        gsl.addWidget(self._gen_spinner)
        self._gen_status_label = QLabel("")
        self._gen_status_label.setObjectName("genStatusText")
        self._gen_status_label.setStyleSheet("color:#a9b1d6; font-size:11px;")
        gsl.addWidget(self._gen_status_label)
        gsl.addStretch()
        self._gen_status_bar.hide()
        layout.addWidget(self._gen_status_bar)

        self.tabs = QTabWidget()
        self.tabs.setObjectName("overviewTabs")
        self.tabs.setDocumentMode(True)

        # Store tab indices for spinner updates
        self._tab_indices = {}

        self.tabs.addTab(self._build_summary_tab(),   "Overview")
        self._tab_indices["overview"] = 0
        self.tabs.addTab(self._build_figures_tab(),   "Figures")
        self._tab_indices["figures"] = 1
        self.tabs.addTab(self._build_equations_tab(), "Equations")
        self._tab_indices["equations"] = 2
        self.tabs.addTab(self._build_citgraph_tab(),  "Citation Graph")
        self._tab_indices["citations"] = 3
        self.tabs.addTab(self._build_code_tab(),      "Code")
        self._tab_indices["code"] = 4
        layout.addWidget(self.tabs)

        # Per-tab spinner timers (tab index -> timer + frame)
        self._tab_spinners: dict[int, dict] = {}
        self._TAB_BASE_LABELS = {0: "Overview", 1: "Figures", 2: "Equations",
                                  3: "Citation Graph", 4: "Code"}

    def _scroll_wrap(self, inner_widget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setObjectName("tabScroll")
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(inner_widget)
        return scroll

    # ── Tab builders ──────────────────────────────────────────────────────────

    def _build_summary_tab(self):
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # ── Structured summary (populated after generation) ──────────────────
        self._summary_browser = QTextBrowser()
        self._summary_browser.setObjectName("overviewBrowser")
        self._summary_browser.setOpenExternalLinks(True)
        self._summary_browser.setPlaceholderText("Load a paper to see its structured overview.")
        layout.addWidget(self._summary_browser, stretch=1)

        # ── Collapsible analysis log (streams AI tokens during load) ─────────
        self._log_frame = QFrame()
        self._log_frame.setObjectName("analysisLogFrame")
        ll = QVBoxLayout(self._log_frame)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(0)

        log_header = QFrame()
        log_header.setObjectName("logHeader")
        log_header.setFixedHeight(28)
        lh = QHBoxLayout(log_header)
        lh.setContentsMargins(12, 0, 12, 0)
        lh.setSpacing(6)

        self._log_spinner = SpinnerLabel("Generating analysis…")
        lh.addWidget(self._log_spinner)
        lh.addStretch()

        self._log_toggle_btn = QPushButton("▼ hide log")
        self._log_toggle_btn.setObjectName("logToggleBtn")
        self._log_toggle_btn.setFixedHeight(20)
        self._log_toggle_btn.setCheckable(True)
        self._log_toggle_btn.setChecked(True)
        self._log_toggle_btn.clicked.connect(self._toggle_log)
        lh.addWidget(self._log_toggle_btn)

        ll.addWidget(log_header)

        self._log_browser = QTextEdit()
        self._log_browser.setObjectName("logBrowser")
        self._log_browser.setReadOnly(True)
        self._log_browser.setFixedHeight(120)
        self._log_browser.setStyleSheet(
            "QTextEdit#logBrowser {"
            "  background: #0a0b14; color: #565f89;"
            "  font-family: 'Fira Code', 'Courier New', monospace;"
            "  font-size: 11px; border: none;"
            "  border-top: 1px solid #1e2030;"
            "}"
        )
        ll.addWidget(self._log_browser)

        layout.addWidget(self._log_frame)
        self._log_frame.hide()

        return container

    def _toggle_log(self):
        visible = self._log_toggle_btn.isChecked()
        self._log_browser.setVisible(visible)
        self._log_toggle_btn.setText("▼ hide log" if visible else "▶ show log")

    def _build_figures_tab(self):
        """Scroll area containing image cards (extracted image + AI description)."""
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setObjectName("tabScroll")

        self._figures_inner = QWidget()
        self._figures_layout = QVBoxLayout(self._figures_inner)
        self._figures_layout.setContentsMargins(12, 12, 12, 12)
        self._figures_layout.setSpacing(16)
        self._figures_layout.setAlignment(Qt.AlignTop)

        self._figures_placeholder = QLabel(
            "Figures extracted from the PDF will appear here.\nLoad a paper to begin."
        )
        self._figures_placeholder.setAlignment(Qt.AlignCenter)
        self._figures_placeholder.setObjectName("tabPlaceholder")
        self._figures_layout.addWidget(self._figures_placeholder)

        scroll.setWidget(self._figures_inner)
        layout.addWidget(scroll)

        # Store: xref -> FigureCard widget so AI descriptions can be patched in later
        self._figure_cards = {}   # key: int(index) or str(id) -> FigureCard
        self._ai_fig_descs = {}   # id -> description from AI, buffered until cards exist

        return container

    def _build_equations_tab(self):
        """Scroll area with structured equation cards."""
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setObjectName("tabScroll")

        self._eq_inner = QWidget()
        self._eq_layout = QVBoxLayout(self._eq_inner)
        self._eq_layout.setContentsMargins(12, 12, 12, 12)
        self._eq_layout.setSpacing(12)
        self._eq_layout.setAlignment(Qt.AlignTop)

        self._eq_placeholder = QLabel(
            "Key equations extracted from the paper will appear here."
        )
        self._eq_placeholder.setAlignment(Qt.AlignCenter)
        self._eq_placeholder.setObjectName("tabPlaceholder")
        self._eq_layout.addWidget(self._eq_placeholder)

        scroll.setWidget(self._eq_inner)
        layout.addWidget(scroll)
        return container

    def _build_citgraph_tab(self):
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Controls
        ctrl = QFrame()
        ctrl.setObjectName("citCtrl")
        cl = QHBoxLayout(ctrl)
        cl.setContentsMargins(10, 6, 10, 6)
        cl.setSpacing(8)

        legend = QLabel(
            '<span style="color:#7aa2f7;">■</span> This paper  '
            '<span style="color:#9ece6a;">■</span> Cited  '
            '<span style="color:#e0af68;">■</span> Related'
        )
        legend.setObjectName("graphLegend")
        cl.addWidget(legend)
        cl.addStretch()

        self._node_info = QLabel("Click a node to see details")
        self._node_info.setObjectName("nodeInfo")
        self._node_info.setWordWrap(True)
        cl.addWidget(self._node_info)

        find_btn = QPushButton("Find Related Papers")
        find_btn.setObjectName("genCodeBtn")
        find_btn.setFixedHeight(24)
        find_btn.clicked.connect(
            lambda: self.find_refs.emit("Find papers related to this work. Search Semantic Scholar.")
        )
        cl.addWidget(find_btn)
        layout.addWidget(ctrl)

        # Graph
        self._cit_graph = CitationGraphWidget()
        self._cit_graph.node_clicked.connect(self._on_node_clicked)
        layout.addWidget(self._cit_graph, stretch=1)

        # Node detail strip
        self._node_detail = QFrame()
        self._node_detail.setObjectName("nodeDetail")
        self._node_detail.setFixedHeight(70)
        ndl = QHBoxLayout(self._node_detail)
        ndl.setContentsMargins(12, 8, 12, 8)
        self._nd_title   = QLabel("")
        self._nd_title.setObjectName("ndTitle")
        self._nd_title.setWordWrap(True)
        self._nd_authors = QLabel("")
        self._nd_authors.setObjectName("ndAuthors")
        self._nd_arxiv   = QLabel("")
        self._nd_arxiv.setObjectName("ndArxiv")
        self._nd_arxiv.setOpenExternalLinks(True)

        info_col = QVBoxLayout()
        info_col.addWidget(self._nd_title)
        info_col.addWidget(self._nd_authors)
        ndl.addLayout(info_col, stretch=1)
        btn_col = QVBoxLayout()
        btn_col.addWidget(self._nd_arxiv)
        search_node_btn = QPushButton("Ask AI about this")
        search_node_btn.setObjectName("genCodeBtn")
        search_node_btn.setFixedHeight(22)
        search_node_btn.clicked.connect(self._ask_about_node)
        btn_col.addWidget(search_node_btn)

        self._expand_btn = QPushButton("Expand L2 citations")
        self._expand_btn.setObjectName("genCodeBtn")
        self._expand_btn.setFixedHeight(22)
        self._expand_btn.clicked.connect(self._expand_node_citations)
        btn_col.addWidget(self._expand_btn)

        self._load_pdf_btn = QPushButton("📄 Load PDF from arXiv")
        self._load_pdf_btn.setObjectName("arxivLoadBtn")
        self._load_pdf_btn.setFixedHeight(22)
        self._load_pdf_btn.clicked.connect(self._load_node_as_pdf)
        btn_col.addWidget(self._load_pdf_btn)

        ndl.addLayout(btn_col)
        self._node_detail.hide()
        layout.addWidget(self._node_detail)

        self._current_node = None
        return container

    def _build_code_tab(self):
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # ── GitHub repo bar ───────────────────────────────────────────────────
        repo_bar = QFrame()
        repo_bar.setObjectName("repoBar")
        repo_bar.setFixedHeight(40)
        rl = QHBoxLayout(repo_bar)
        rl.setContentsMargins(12, 6, 12, 6)
        rl.setSpacing(8)

        repo_icon = QLabel("⎇")
        repo_icon.setFixedWidth(16)
        repo_icon.setStyleSheet("color:#7aa2f7; font-size:14px;")
        rl.addWidget(repo_icon)

        self._repo_url_input = QLineEdit()
        self._repo_url_input.setObjectName("repoUrlInput")
        self._repo_url_input.setPlaceholderText(
            "GitHub repo URL (auto-detected or paste manually)  "
            "e.g. https://github.com/author/repo"
        )
        self._repo_url_input.setFixedHeight(26)
        self._repo_url_input.returnPressed.connect(self._on_repo_url_submitted)
        rl.addWidget(self._repo_url_input, stretch=1)

        self._repo_fetch_btn = QPushButton("Fetch & Map Repo")
        self._repo_fetch_btn.setObjectName("repoFetchBtn")
        self._repo_fetch_btn.setFixedHeight(26)
        self._repo_fetch_btn.setToolTip(
            "Download the official repository and map its code to this paper's structure"
        )
        self._repo_fetch_btn.clicked.connect(self._on_repo_url_submitted)
        rl.addWidget(self._repo_fetch_btn)

        layout.addWidget(repo_bar)

        # ── Action bar (info + Generate All) ─────────────────────────────────
        top = QFrame()
        top.setObjectName("codeTopBar")
        tl = QHBoxLayout(top)
        tl.setContentsMargins(12, 6, 12, 6)
        tl.setSpacing(8)

        self._repo_status_label = QLabel("No repo linked — files will be generated by AI from the paper")
        self._repo_status_label.setObjectName("repoStatusLabel")
        self._repo_status_label.setStyleSheet("color:#565f89; font-size:11px;")
        tl.addWidget(self._repo_status_label)
        tl.addStretch()

        gen_all_btn = QPushButton("Generate All (AI)")
        gen_all_btn.setObjectName("genCodeBtn")
        gen_all_btn.setFixedHeight(26)
        gen_all_btn.setToolTip("Generate all files using AI from paper description (no GitHub required)")
        gen_all_btn.clicked.connect(self._generate_all_files)
        tl.addWidget(gen_all_btn)
        layout.addWidget(top)

        # ── File tree + code viewer ───────────────────────────────────────────
        splitter = QSplitter(Qt.Horizontal)
        splitter.setObjectName("codeSplitter")
        splitter.setHandleWidth(1)

        self._file_tree = QTreeWidget()
        self._file_tree.setObjectName("fileTree")
        self._file_tree.setHeaderHidden(True)
        self._file_tree.setFixedWidth(180)
        self._file_tree.itemClicked.connect(self._on_file_selected)
        splitter.addWidget(self._file_tree)

        self._code_stack = QStackedWidget()
        self._code_stack.setObjectName("codeStack")
        splitter.addWidget(self._code_stack)

        splitter.setSizes([180, 400])
        layout.addWidget(splitter, stretch=1)

        self._placeholder_code = QLabel(
            "Load a paper to auto-populate the file structure.\n\n"
            "Paste a GitHub URL above to replicate the official code,\n"
            "or click 'Generate All (AI)' to generate from the paper."
        )
        self._placeholder_code.setAlignment(Qt.AlignCenter)
        self._placeholder_code.setObjectName("tabPlaceholder")
        self._code_stack.addWidget(self._placeholder_code)

        return container

    def set_repo_url(self, url: str):
        """Called by main_window when a GitHub URL is auto-detected from the paper."""
        if url:
            self._repo_url_input.setText(url)
            self._repo_status_label.setText(f"⎇  Repo detected: {url.split('github.com/')[-1]}")
            self._repo_status_label.setStyleSheet("color:#9ece6a; font-size:11px;")

    def set_repo_mapping_status(self, msg: str, ok: bool = True):
        """Update the repo status label (called during/after mapping)."""
        color = "#9ece6a" if ok else "#f7768e"
        self._repo_status_label.setText(msg)
        self._repo_status_label.setStyleSheet(f"color:{color}; font-size:11px;")

    def _on_repo_url_submitted(self):
        url = self._repo_url_input.text().strip()
        if not url:
            return
        if not url.startswith("http"):
            url = "https://github.com/" + url
            self._repo_url_input.setText(url)
        self._repo_fetch_btn.setEnabled(False)
        self._repo_fetch_btn.setText("Fetching...")
        self.github_repo_requested.emit(url)

    def reset_repo_fetch_btn(self):
        self._repo_fetch_btn.setEnabled(True)
        self._repo_fetch_btn.setText("Fetch & Map Repo")


    # ── Public update methods ─────────────────────────────────────────────────

    def set_model_badge(self, text: str):
        self._model_badge.setText(text)

    # ── Generation status bar ─────────────────────────────────────────────────

    def set_generation_status(self, active: bool, message: str = ""):
        """Show/hide the global generation status bar with spinner."""
        if active:
            self._gen_status_bar.show()
            self._gen_spinner.start(message or "Working…")
            self._gen_status_label.setText("")
        else:
            self._gen_spinner.stop()
            self._gen_status_bar.hide()

    def set_generation_phase(self, message: str):
        """Update the message shown in the status bar without toggling it."""
        self._gen_status_label.setText(message)
        self._gen_spinner._base_text = message

    # ── Per-tab spinners ──────────────────────────────────────────────────────

    def set_tab_loading(self, tab: str, loading: bool, done_label: str = ""):
        """
        Animate the named tab label with a spinner while loading=True.
        tab: 'overview' | 'figures' | 'equations' | 'citations' | 'code'
        """
        idx = self._tab_indices.get(tab)
        if idx is None:
            return
        base = self._TAB_BASE_LABELS.get(idx, tab.capitalize())
        if loading:
            if idx not in self._tab_spinners:
                timer = QTimer(self)
                self._tab_spinners[idx] = {"timer": timer, "frame": 0}
                frames = SpinnerLabel._FRAMES

                def _tick(i=idx, b=base):
                    info = self._tab_spinners.get(i)
                    if not info:
                        return
                    f = frames[info["frame"] % len(frames)]
                    self.tabs.setTabText(i, f"{f} {b}")
                    info["frame"] += 1

                timer.timeout.connect(_tick)
                timer.start(80)
        else:
            info = self._tab_spinners.pop(idx, None)
            if info:
                info["timer"].stop()
            label = done_label if done_label else base
            self.tabs.setTabText(idx, label)

    # ── Analysis log streaming ────────────────────────────────────────────────

    def start_analysis_log(self):
        """Show the streaming log panel and start spinner."""
        self._log_browser.clear()
        self._log_frame.show()
        self._log_spinner.start("Generating analysis…")
        self._log_toggle_btn.setChecked(True)
        self._log_browser.setVisible(True)
        self._log_toggle_btn.setText("▼ hide log")

    def append_analysis_token(self, token: str):
        """Append a streamed token to the log browser."""
        cursor = self._log_browser.textCursor()
        from PyQt5.QtGui import QTextCursor
        cursor.movePosition(QTextCursor.End)
        cursor.insertText(token)
        self._log_browser.setTextCursor(cursor)
        self._log_browser.ensureCursorVisible()

    def finish_analysis_log(self):
        """Stop spinner; keep log visible but mark as done."""
        self._log_spinner.stop("✓ Analysis complete")
        self._log_toggle_btn.setText("▶ show log")
        self._log_toggle_btn.setChecked(False)
        self._log_browser.setVisible(False)

    def update_overview(self, analysis: str):
        from utils.markdown_renderer import markdown_to_html
        self._summary_browser.setHtml(
            f'<div style="color:#a9b1d6;font-family:Segoe UI,sans-serif;'
            f'font-size:13px;line-height:1.6;padding:8px;">'
            f'{markdown_to_html(analysis)}</div>'
        )
        self.finish_analysis_log()
        self.set_tab_loading("overview", False)

    # ── Figure image cards ────────────────────────────────────────────────────

    def set_extracted_figures(self, figures: list):
        """Receive raw image bytes from PyMuPDF and build image cards."""
        # Clear placeholder
        while self._figures_layout.count():
            item = self._figures_layout.takeAt(0)
            w = item.widget()
            if w:
                w.setParent(None)
                w.deleteLater()

        if not figures:
            self._figures_placeholder.setParent(self._figures_inner)
            self._figures_layout.addWidget(self._figures_placeholder)
            return

        self._figure_cards = {}
        for i, fig in enumerate(figures):
            card = self._make_figure_card(i, fig)
            self._figures_layout.addWidget(card)
            self._figure_cards[i] = card

        self._figures_layout.addStretch()

        # Patch in any AI descriptions that arrived before the cards were ready
        for fig_id, desc in self._ai_fig_descs.items():
            self._patch_figure_description(fig_id, desc)
        self._ai_fig_descs.clear()

    def _make_figure_card(self, index: int, fig: dict) -> QFrame:
        """Build one card: thumbnail on left, page/caption/description on right."""
        card = QFrame()
        card.setObjectName("figureCard")
        card.setStyleSheet("""
            QFrame#figureCard {
                background: #1a1b2e;
                border: 1px solid #2a2b3d;
                border-radius: 8px;
            }
        """)
        row = QHBoxLayout(card)
        row.setContentsMargins(12, 12, 12, 12)
        row.setSpacing(14)

        # Thumbnail
        from PyQt5.QtGui import QPixmap
        from PyQt5.QtCore import QByteArray
        thumb = QLabel()
        thumb.setObjectName("figThumb")
        thumb.setFixedSize(200, 150)
        thumb.setAlignment(Qt.AlignCenter)
        thumb.setStyleSheet("background:#0d0e17; border-radius:4px;")

        try:
            qba = QByteArray(fig["data"])
            pix = QPixmap()
            pix.loadFromData(qba)
            if not pix.isNull():
                thumb.setPixmap(
                    pix.scaled(200, 150, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                )
            else:
                thumb.setText("(image)")
        except Exception:
            thumb.setText("(image)")
        row.addWidget(thumb)

        # Right side: metadata + caption + description
        info = QVBoxLayout()
        info.setSpacing(5)

        # Header line: page + figure number
        header = QLabel(
            f"<b style='color:#7aa2f7;'>{fig.get('label', f'Fig {index + 1}')}</b>"
            f"  <span style='color:#565f89; font-size:10px;'>"
            f"{fig['width']}×{fig['height']} px</span>"
        )
        header.setTextFormat(Qt.RichText)
        info.addWidget(header)

        # Caption extracted directly from PDF (shown immediately, no AI needed)
        caption_text = fig.get("caption", "").strip()
        if caption_text:
            cap_label = QLabel(f"<i style='color:#9ece6a;'>{caption_text}</i>")
            cap_label.setTextFormat(Qt.RichText)
            cap_label.setWordWrap(True)
            info.addWidget(cap_label)

        # AI description (filled in later)
        desc_label = QLabel("AI description loading…")
        desc_label.setObjectName(f"figDesc_{index}")
        desc_label.setStyleSheet("color:#a9b1d6; font-size:12px;")
        desc_label.setWordWrap(True)
        desc_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        info.addWidget(desc_label, stretch=1)

        card._desc_label = desc_label
        card._page = fig.get("page", 0)
        card._caption = caption_text

        row.addLayout(info, stretch=1)
        return card

    def update_figures(self, text: str):
        """Legacy text fallback — used when no image cards exist yet."""
        # If we already have image cards, ignore (update_figure_descriptions is called instead)
        if self._figure_cards:
            return
        # Otherwise put text in a browser in the figures layout
        browser = QTextBrowser()
        browser.setObjectName("overviewBrowser")
        while self._figures_layout.count():
            item = self._figures_layout.takeAt(0)
            w = item.widget()
            if w: w.setParent(None); w.deleteLater()
        from utils.markdown_renderer import markdown_to_html
        browser.setHtml(
            f'<div style="color:#a9b1d6;font-family:Segoe UI,sans-serif;'
            f'font-size:13px;line-height:1.6;padding:8px;">'
            f'{markdown_to_html(text)}</div>'
        )
        self._figures_layout.addWidget(browser)

    def update_figure_descriptions(self, figs: list):
        """Receive AI figure list and patch descriptions into existing image cards.

        figs: [{"id": "Figure 1", "caption": "...", "description": "..."}, ...]
        We match by trying to align list order with card order, or by parsing the
        figure number from the id string.
        """
        import re
        for item in figs:
            if not isinstance(item, dict):
                continue
            fig_id  = str(item.get("id", ""))
            caption = item.get("caption", "")
            desc    = item.get("description", "")
            combined = ""
            if caption:
                combined += f"<b>{caption}</b><br>"
            if desc:
                combined += desc

            # Try to extract number from id like "Figure 2" or "Table 3"
            m = re.search(r'\d+', fig_id)
            if m:
                n = int(m.group()) - 1   # 0-based index
                if n in self._figure_cards:
                    self._figure_cards[n]._desc_label.setText(combined)
                    self._figure_cards[n]._desc_label.setTextFormat(Qt.RichText)
                    continue

            # Fallback: buffer for when cards are created
            self._ai_fig_descs[fig_id] = combined

        # If we have more descriptions than numbered cards, fill remaining in order
        if self._figure_cards:
            filled = {i for i in self._figure_cards
                      if self._figure_cards[i]._desc_label.text() != "AI description loading…"}
            remaining = [i for i in sorted(self._figure_cards.keys()) if i not in filled]
            extra_descs = [
                (item.get("id", ""), (item.get("caption", "") + "\n" + item.get("description", "")).strip())
                for item in figs if isinstance(item, dict)
            ]
            for idx, (fig_id, text_val) in zip(remaining, extra_descs):
                card = self._figure_cards[idx]
                if card._desc_label.text() == "AI description loading…":
                    card._desc_label.setText(text_val)

        self.set_tab_loading("figures", False, "Figures")

    def update_figure_descriptions_text(self, text: str):
        """Plain text fallback for figure descriptions."""
        self.update_figures(text)
        self.set_tab_loading("figures", False, "Figures")

    def _patch_figure_description(self, fig_id: str, desc: str):
        import re
        m = re.search(r'\d+', str(fig_id))
        if m:
            n = int(m.group()) - 1
            if n in self._figure_cards:
                self._figure_cards[n]._desc_label.setText(desc)
                self._figure_cards[n]._desc_label.setTextFormat(Qt.RichText)

    # ── Equation cards ────────────────────────────────────────────────────────

    def update_equations(self, text: str):
        """Plain text / markdown fallback."""
        while self._eq_layout.count():
            item = self._eq_layout.takeAt(0)
            w = item.widget()
            if w: w.setParent(None); w.deleteLater()
        from utils.markdown_renderer import markdown_to_html
        browser = QTextBrowser()
        browser.setObjectName("overviewBrowser")
        browser.setHtml(
            f'<div style="color:#a9b1d6;font-family:Segoe UI,sans-serif;'
            f'font-size:13px;line-height:1.6;padding:8px;">'
            f'{markdown_to_html(text)}</div>'
        )
        self._eq_layout.addWidget(browser)

    def update_equations_list(self, eqs: list):
        """Render structured equation cards from AI JSON list."""
        while self._eq_layout.count():
            item = self._eq_layout.takeAt(0)
            w = item.widget()
            if w: w.setParent(None); w.deleteLater()

        if not eqs:
            self._eq_placeholder.setParent(self._eq_inner)
            self._eq_layout.addWidget(self._eq_placeholder)
            return

        for eq in eqs:
            if not isinstance(eq, dict):
                continue
            card = self._make_equation_card(eq)
            self._eq_layout.addWidget(card)
        self._eq_layout.addStretch()
        self.set_tab_loading("equations", False, "Equations")

    def _make_equation_card(self, eq: dict) -> QFrame:
        card = QFrame()
        card.setObjectName("equationCard")
        card.setStyleSheet("""
            QFrame#equationCard {
                background: #1a1b2e;
                border: 1px solid #2a2b3d;
                border-radius: 8px;
            }
        """)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(6)

        eq_id   = eq.get("id", "")
        name    = eq.get("name", "")
        latex   = eq.get("latex", "")
        purpose = eq.get("purpose", "")
        variables = eq.get("variables", [])

        # Header
        header_text = f"<b style='color:#e0af68;'>{eq_id}</b>"
        if name:
            header_text += f" <span style='color:#7aa2f7;'>— {name}</span>"
        header = QLabel(header_text)
        header.setTextFormat(Qt.RichText)
        layout.addWidget(header)

        # LaTeX formula displayed as monospace
        if latex:
            formula = QLabel(f"<code style='color:#9ece6a; font-size:13px; "
                             f"font-family: Fira Code, Courier New, monospace;'>{latex}</code>")
            formula.setTextFormat(Qt.RichText)
            formula.setWordWrap(True)
            formula.setStyleSheet("background:#0d1117; border-radius:4px; padding:6px 10px;")
            layout.addWidget(formula)

        # Variables
        if variables and isinstance(variables, list):
            var_lines = []
            for v in variables:
                if isinstance(v, dict):
                    sym  = v.get("symbol", "")
                    mean = v.get("meaning", "")
                    if sym or mean:
                        var_lines.append(f"<b style='color:#bb9af7;'>{sym}</b> — {mean}")
            if var_lines:
                var_label = QLabel("Variables: " + " · ".join(var_lines))
                var_label.setTextFormat(Qt.RichText)
                var_label.setWordWrap(True)
                var_label.setStyleSheet("color:#a9b1d6; font-size:11px;")
                layout.addWidget(var_label)

        # Purpose
        if purpose:
            purpose_label = QLabel(purpose)
            purpose_label.setStyleSheet("color:#a9b1d6; font-size:12px;")
            purpose_label.setWordWrap(True)
            layout.addWidget(purpose_label)

        return card



    def update_citation_graph(self, nodes: list, edges: list):
        """Build graph from parsed citation data."""
        node_objs = [CitationNode(**n) for n in nodes]
        self._cit_graph.set_graph(node_objs, edges)
        self.set_tab_loading("citations", False, "Citation Graph")

    def build_code_structure(self, file_specs: list[dict]):
        """
        file_specs: list of {
            "filename": "model.py",
            "description": "Model architecture",
            "prompt": "Write model.py for ...",
            "category": "Core"  # for tree grouping
        }
        """
        self._file_tree.clear()
        self._code_file_widgets.clear()

        # Group by category
        categories = {}
        for spec in file_specs:
            cat = spec.get("category", "Other")
            categories.setdefault(cat, []).append(spec)

        for cat, specs in categories.items():
            parent_item = QTreeWidgetItem([cat])
            parent_item.setForeground(0, QColor("#7aa2f7"))
            parent_item.setFont(0, QFont("Segoe UI", 10, QFont.Bold))
            self._file_tree.addTopLevelItem(parent_item)
            parent_item.setExpanded(True)

            for spec in specs:
                child = QTreeWidgetItem([spec["filename"]])
                child.setForeground(0, QColor("#9ece6a"))
                child.setFont(0, QFont("Courier New", 10))
                child.setData(0, Qt.UserRole, spec["filename"])
                parent_item.addChild(child)

                # Create code widget
                cfw = CodeFileWidget(
                    spec["filename"],
                    spec.get("description", ""),
                    spec.get("prompt", ""),
                    github_url=spec.get("github_url")
                )
                cfw.generate_requested.connect(
                    lambda fn, pr: self.generate_file.emit(fn, pr)
                )
                self._code_file_widgets[spec["filename"]] = cfw
                self._code_stack.addWidget(cfw)

        # Show first file
        if self._code_file_widgets:
            first = list(self._code_file_widgets.values())[0]
            self._code_stack.setCurrentWidget(first)
            self._placeholder_code.hide()

    def set_file_code(self, filename: str, code: str):
        """Called when AI finishes generating a file."""
        if filename in self._code_file_widgets:
            self._code_file_widgets[filename].set_code(code)

    def _on_file_selected(self, item: QTreeWidgetItem, col: int):
        fname = item.data(0, Qt.UserRole)
        if fname and fname in self._code_file_widgets:
            self._code_stack.setCurrentWidget(self._code_file_widgets[fname])

    def _generate_all_files(self):
        """Emit all ungenerated files as a single batch signal."""
        specs = [
            (fname, widget.prompt)
            for fname, widget in self._code_file_widgets.items()
        ]
        if specs:
            self.generate_all_sig.emit(specs)

    def mark_file_generating(self, filename: str):
        """Show spinner/pending state on a file while it generates."""
        if filename in self._code_file_widgets:
            w = self._code_file_widgets[filename]
            w.gen_btn.setText("Generating...")
            w.gen_btn.setEnabled(False)
            # Switch to this file so user can see progress
            self._code_stack.setCurrentWidget(w)
            # Also select it in tree
            for i in range(self._file_tree.topLevelItemCount()):
                parent = self._file_tree.topLevelItem(i)
                for j in range(parent.childCount()):
                    child = parent.child(j)
                    if child.data(0, Qt.UserRole) == filename:
                        self._file_tree.setCurrentItem(child)
                        return

    def add_graph_nodes(self, nodes: list, edges: list):
        """Add L2 nodes to existing citation graph."""
        node_objs = [CitationNode(**n) for n in nodes]
        self._cit_graph.add_nodes(node_objs, edges)

    def update_node_arxiv(self, nodes: list):
        """
        Update arXiv IDs on already-rendered citation nodes.
        Called after background enrichment finds IDs the AI missed.
        nodes: list of dicts with 'title' and 'arxiv' keys.
        """
        title_to_arxiv = {n["title"]: n["arxiv"] for n in nodes if n.get("arxiv")}
        for node_obj in self._cit_graph._nodes:
            if node_obj.title in title_to_arxiv and not node_obj.arxiv:
                node_obj.arxiv = title_to_arxiv[node_obj.title]
        # If the currently selected node got updated, refresh the detail panel
        if self._current_node and self._current_node.get("title") in title_to_arxiv:
            updated_arxiv = title_to_arxiv[self._current_node["title"]]
            self._current_node["arxiv"] = updated_arxiv
            url = f'https://arxiv.org/abs/{updated_arxiv}'
            self._nd_arxiv.setText(
                f'<a href="{url}" style="color:#7aa2f7;">ArXiv: {updated_arxiv}</a>'
            )
            self._load_pdf_btn.show()
        self._cit_graph.update()

    def set_loading(self, loading: bool, message: str = ""):
        if loading:
            self._summary_browser.setPlaceholderText(f"Analyzing {message}…")
            self._summary_browser.clear()
            # Reset figures tab
            while self._figures_layout.count():
                item = self._figures_layout.takeAt(0)
                w = item.widget()
                if w: w.setParent(None); w.deleteLater()
            self._figures_layout.addWidget(self._figures_placeholder)
            self._figure_cards = {}
            self._ai_fig_descs = {}
            # Reset equations tab
            while self._eq_layout.count():
                item = self._eq_layout.takeAt(0)
                w = item.widget()
                if w: w.setParent(None); w.deleteLater()
            self._eq_layout.addWidget(self._eq_placeholder)
            # Start spinners on all tabs
            self.start_analysis_log()
            self.set_tab_loading("overview",   True)
            self.set_tab_loading("figures",    True)
            self.set_tab_loading("equations",  True)
            self.set_tab_loading("citations",  True)
        self.tabs.setCurrentIndex(0)

    # ── Citation graph helpers ────────────────────────────────────────────────

    def _on_node_clicked(self, info: dict):
        self._current_node = info
        self._nd_title.setText(f'<b style="color:#c0caf5;">{info["title"][:80]}</b>')
        self._nd_authors.setText(f'<span style="color:#565f89;">{info["authors"]} ({info["year"]})</span>')
        if info.get("arxiv"):
            url = f'https://arxiv.org/abs/{info["arxiv"]}'
            self._nd_arxiv.setText(f'<a href="{url}" style="color:#7aa2f7;">ArXiv: {info["arxiv"]}</a>')
            self._load_pdf_btn.show()
        else:
            self._nd_arxiv.setText("<span style=\'color:#565f89;\'>No arXiv ID</span>")
            self._load_pdf_btn.hide()
        # Hide expand for main node
        self._expand_btn.setVisible(info.get("type") != "main")
        self._node_detail.show()

    def _ask_about_node(self):
        if self._current_node:
            self.ask_about.emit(
                f'Tell me about the paper "{self._current_node["title"]}" '
                f'by {self._current_node["authors"]} ({self._current_node["year"]}). '
                f'How does it relate to the main paper we are analyzing?'
            )

    def _expand_node_citations(self):
        """Request L2 expansion for selected node."""
        if self._current_node and self._current_node.get("type") != "main":
            # Find the CitationNode object to get its id
            node_id = None
            for n in self._cit_graph._nodes:
                if n.title == self._current_node["title"]:
                    node_id = n.id
                    break
            if node_id:
                self.ask_about.emit(
                    f'__EXPAND_L2__{node_id}||{self._current_node["title"]}'
                )

    def _load_node_as_pdf(self):
        """Emit signal to download and load this node from arXiv."""
        if self._current_node and self._current_node.get("arxiv"):
            self.load_arxiv_pdf.emit(self._current_node["arxiv"])
