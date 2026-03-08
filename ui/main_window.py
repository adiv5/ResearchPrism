"""
Main Window — Research Paper Workbench
Three-panel layout:
  Left:   PDF viewer with selectable text
  Center: Structured overview (Overview / Figures / Equations / Citation Graph / Code)
  Right:  Context-aware chat
"""

import os
import re
import json
import threading
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QTextBrowser, QTextEdit,
    QFileDialog, QFrame, QApplication, QProgressBar,
    QAction, QSplitter
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, pyqtSlot, QPoint, QTimer
from PyQt5.QtGui import QTextCursor, QKeyEvent

from agent.core import ResearchPaperAgent, Backend, _s2_lookup_paper_by_arxiv, _title_word_overlap
from utils.markdown_renderer import format_chat_bubble
from ui.workers import LoadPaperWorker, ChatWorker, BackendWorker, GitHubWorker, RepoMapWorker
from ui.settings_dialog import SettingsDialog
from ui.pdf_panel import PDFPanel
from ui.overview_panel import OverviewPanel


class AskAiPopup(QFrame):
    """
    Tooltip-style 'Ask AI' popup — appears just below the end of text selection.
    Styled like ChatGPT's selection popup: compact pill, appears near cursor.
    """
    clicked = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("askAiPopup")
        self.setCursor(Qt.PointingHandCursor)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, False)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 5, 12, 5)
        layout.setSpacing(6)

        icon = QLabel("❝")
        icon.setObjectName("askAiIcon")
        layout.addWidget(icon)

        label = QLabel("Ask AI")
        label.setObjectName("askAiLabel")
        layout.addWidget(label)

        self.hide()
        self.setStyleSheet("""
            QFrame#askAiPopup {
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                    stop:0 #3d59a1, stop:1 #6d3fa1);
                border: none;
                border-radius: 13px;
            }
            QFrame#askAiPopup:hover {
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                    stop:0 #4a6fcc, stop:1 #8a52cc);
            }
            QLabel#askAiIcon {
                color: #c0caf5;
                font-size: 12px;
                font-weight: bold;
                background: transparent;
            }
            QLabel#askAiLabel {
                color: #c0caf5;
                font-size: 11px;
                font-weight: bold;
                background: transparent;
            }
        """)
        self.adjustSize()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class ChatTextBrowser(QTextBrowser):
    """QTextBrowser that shows a tooltip-style 'Ask AI' popup on text selection."""
    ask_ai_requested = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._popup = AskAiPopup(self)
        self._popup.clicked.connect(self._on_ask_clicked)
        self._pending_selection = ""
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._popup.hide)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if event.button() == Qt.LeftButton:
            QTimer.singleShot(30, self._check_selection)

    def _check_selection(self):
        cursor = self.textCursor()
        sel = cursor.selectedText().strip()
        sel = sel.replace('\u2029', '\n').replace('\u2028', '\n').strip()
        if len(sel) < 3:
            self._popup.hide()
            return
        self._pending_selection = sel
        self._show_popup_at_cursor(cursor)

    def _show_popup_at_cursor(self, cursor):
        """Position popup just below the end of the selection using cursorRect."""
        self._popup.adjustSize()
        pw = self._popup.width()
        ph = self._popup.height()

        # Move cursor to the selection END to get its rect
        end_cursor = QTextCursor(cursor)
        end_cursor.setPosition(cursor.selectionEnd())
        rect = self.cursorRect(end_cursor)

        # Place popup below the end of selection, centred on x
        x = rect.x() - pw // 2
        y = rect.bottom() + 6

        # If it would go below the widget, flip above
        if y + ph > self.height() - 4:
            y = rect.top() - ph - 6

        # Clamp horizontally
        x = max(4, min(x, self.width() - pw - 4))
        y = max(4, y)

        self._popup.move(x, y)
        self._popup.raise_()
        self._popup.show()
        self._hide_timer.start(5000)

    def _on_ask_clicked(self):
        self._hide_timer.stop()
        self._popup.hide()
        if self._pending_selection:
            self.ask_ai_requested.emit(self._pending_selection)

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self._hide_timer.start(400)


class MultiLineInput(QTextEdit):
    submit_signal = pyqtSignal()

    def keyPressEvent(self, event: QKeyEvent):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            if event.modifiers() & Qt.ShiftModifier:
                super().keyPressEvent(event)
            else:
                self.submit_signal.emit()
        else:
            super().keyPressEvent(event)


def _fmt_tokens(tok_in: int, tok_out: int) -> str:
    """Format token counts as a compact string, e.g. '  ↑4.2k ↓1.1k'."""
    if not tok_in and not tok_out:
        return ""
    def _f(n):
        if n >= 1_000_000: return f"{n/1_000_000:.1f}M"
        if n >= 1_000:     return f"{n/1_000:.1f}k"
        return str(n)
    return f"  ↑{_f(tok_in)} ↓{_f(tok_out)}"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.agent = ResearchPaperAgent(
            gemini_api_key=os.environ.get("GEMINI_API_KEY", ""),
            backend=Backend.GEMINI,
        )
        self.worker = None
        self.is_processing = False
        self._is_generating = False
        self._is_chat_busy = False
        self._pending_extractions = []
        self._pending_repo = None   # stashed GitHubWorker results awaiting code structure
        self._paper_title = ""
        self._selected_text = ""
        self._code_gen_queue = []
        self._code_gen_active = False
        self._stream_target_role = None   # "assistant" or "system" — which bubble is streaming
        self._stream_cursor_pos  = -1     # char position where streaming started
        self._stream_accumulated = ""     # accumulated tokens for current streaming bubble

        self.setWindowTitle("PaperLens")

        # App icon — icon.png lives next to main.py at the project root
        _icon_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "icon.png")
        if os.path.exists(_icon_path):
            from PyQt5.QtGui import QIcon
            self.setWindowIcon(QIcon(_icon_path))

        self.setMinimumSize(1400, 800)
        self.resize(1680, 940)
        self.setAcceptDrops(True)

        self._setup_ui()
        self._apply_styles()
        self._connect_signals()
        self._show_welcome()
        self._update_backend_badge()
        # Wire live model-change callback into Gemini backend
        self._register_model_callbacks()

    # ── UI ─────────────────────────────────────────────────────────────────────

    def _setup_ui(self):
        mb = self.menuBar()
        fm = mb.addMenu("File")
        for name, sc, slot in [("Load Paper...", "Ctrl+O", self._open_file_dialog),
                                ("Settings...",   "Ctrl+,", self._open_settings)]:
            a = QAction(name, self); a.setShortcut(sc); a.triggered.connect(slot)
            fm.addAction(a)
        fm.addSeparator()
        qa = QAction("Quit", self); qa.setShortcut("Ctrl+Q")
        qa.triggered.connect(QApplication.quit); fm.addAction(qa)

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top bar
        topbar = QFrame(); topbar.setObjectName("topBar"); topbar.setFixedHeight(46)
        tl = QHBoxLayout(topbar); tl.setContentsMargins(16, 0, 16, 0); tl.setSpacing(12)
        self.load_btn = QPushButton("Open PDF")
        self.load_btn.setObjectName("topBarBtn"); self.load_btn.setFixedHeight(30)
        tl.addWidget(self.load_btn)
        self.paper_label = QLabel("No paper loaded")
        self.paper_label.setObjectName("paperLabel")
        tl.addWidget(self.paper_label)
        tl.addStretch()
        self.backend_badge = QLabel("")
        self.backend_badge.setObjectName("backendBadge")
        tl.addWidget(self.backend_badge)
        self.settings_btn = QPushButton("Settings")
        self.settings_btn.setObjectName("topBarBtn"); self.settings_btn.setFixedHeight(30)
        tl.addWidget(self.settings_btn)
        root.addWidget(topbar)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("progressBar")
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFixedHeight(3)
        self.progress_bar.hide()
        root.addWidget(self.progress_bar)

        # Three panels
        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setObjectName("mainSplitter")
        self.splitter.setHandleWidth(2)

        self.pdf_panel = PDFPanel()
        self.splitter.addWidget(self.pdf_panel)

        self.overview_panel = OverviewPanel()
        self.splitter.addWidget(self.overview_panel)

        self.splitter.addWidget(self._build_chat_panel())
        self.splitter.setSizes([840, 420, 420])
        for i in range(3):
            self.splitter.setCollapsible(i, False)

        root.addWidget(self.splitter, stretch=1)

        self.progress_label = QLabel("")
        self.progress_label.setObjectName("progressLabel")
        self.statusBar().addPermanentWidget(self.progress_label)

    def _build_chat_panel(self) -> QWidget:
        w = QWidget(); w.setObjectName("chatPanel")
        layout = QVBoxLayout(w); layout.setContentsMargins(0, 0, 0, 0); layout.setSpacing(0)

        # Header
        hdr = QFrame(); hdr.setObjectName("chatHeader"); hdr.setFixedHeight(40)
        hl = QHBoxLayout(hdr); hl.setContentsMargins(14, 0, 14, 0)
        hl.addWidget(QLabel("CHAT", objectName="panelHeaderLabel"))
        hl.addStretch()
        clr = QPushButton("Clear", objectName="clearChatBtn")
        clr.setFixedHeight(24); clr.clicked.connect(self._clear_chat)
        hl.addWidget(clr)
        layout.addWidget(hdr)

        # Context banner
        self._ctx_banner = QFrame(); self._ctx_banner.setObjectName("ctxBanner")
        self._ctx_banner.setFixedHeight(32)
        cbl = QHBoxLayout(self._ctx_banner); cbl.setContentsMargins(10, 0, 10, 0)
        self._ctx_label = QLabel("No selection — ask anything about the paper")
        self._ctx_label.setObjectName("ctxLabel")
        cbl.addWidget(self._ctx_label); cbl.addStretch()
        xbtn = QPushButton("✕", objectName="clearCtxBtn")
        xbtn.setFixedSize(18, 18); xbtn.clicked.connect(self._clear_context)
        cbl.addWidget(xbtn)
        layout.addWidget(self._ctx_banner)

        # Chat
        self.chat_display = ChatTextBrowser()
        self.chat_display.setObjectName("chatDisplay")
        self.chat_display.setOpenExternalLinks(True)
        self.chat_display.ask_ai_requested.connect(self._on_chat_ask_ai)
        layout.addWidget(self.chat_display, stretch=1)

        # Quick chips
        chips = QFrame(); chips.setObjectName("chipsFrame")
        cl = QHBoxLayout(chips); cl.setContentsMargins(10, 5, 10, 5); cl.setSpacing(6)
        for label, prompt in [
            ("Contribution", "What is the main contribution and novelty of this paper?"),
            ("Methodology",  "Explain the full methodology and technical approach in detail"),
            ("Implement",    "Walk me through implementing this paper step by step"),
            ("Related Work", "Find papers related to this work using Semantic Scholar"),
        ]:
            btn = QPushButton(label, objectName="chipBtn")
            btn.setFixedHeight(24); btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _, p=prompt: self._send_with_text(p))
            cl.addWidget(btn)
        cl.addStretch()
        layout.addWidget(chips)

        # Input
        inp_frame = QFrame(); inp_frame.setObjectName("inputFrame")
        il = QVBoxLayout(inp_frame); il.setContentsMargins(10, 8, 10, 10); il.setSpacing(4)
        row = QHBoxLayout(); row.setSpacing(8)
        self.input_box = MultiLineInput()
        self.input_box.setObjectName("inputBox")
        self.input_box.setPlaceholderText("Ask anything about the paper...  (Enter to send, Shift+Enter for newline)")
        self.input_box.setFixedHeight(64)
        self.input_box.submit_signal.connect(self._send_message)
        row.addWidget(self.input_box)
        self.send_btn = QPushButton("Send", objectName="sendBtn")
        self.send_btn.setFixedSize(58, 64); self.send_btn.setCursor(Qt.PointingHandCursor)
        self.send_btn.clicked.connect(self._send_message)
        row.addWidget(self.send_btn)
        il.addLayout(row)
        layout.addWidget(inp_frame)
        return w

    # ── Signals ────────────────────────────────────────────────────────────────

    def _connect_signals(self):
        self.load_btn.clicked.connect(self._open_file_dialog)
        self.settings_btn.clicked.connect(self._open_settings)
        self.pdf_panel.ask_about.connect(self._ask_about_selection)
        self.pdf_panel.find_refs.connect(self._find_refs_for_selection)
        self.pdf_panel.explain_eq.connect(self._explain_selection)
        self.pdf_panel.text_selected.connect(self._on_pdf_text_selected)
        self.overview_panel.ask_about.connect(self._send_with_text)
        self.overview_panel.find_refs.connect(self._find_refs_for_selection)
        self.overview_panel.generate_file.connect(self._generate_code_file)
        self.overview_panel.generate_all_sig.connect(self._generate_all_files_queued)
        self.overview_panel.load_arxiv_pdf.connect(self._load_arxiv_as_pdf)
        self.overview_panel.github_repo_requested.connect(self._fetch_github_repo)

    # ── Welcome ────────────────────────────────────────────────────────────────

    def _show_welcome(self):
        self._show_system(
            "**Research Paper Workbench**\n\n"
            "Load a PDF (Ctrl+O) to begin.\n\n"
            "- Left panel: rendered PDF — select any text and right-click to ask AI\n"
            "- Center panel: Overview / Figures / Equations / Citation Graph / Code\n"
            "- Right panel: context-aware chat\n\n"
        )
        self._update_backend_badge()

    # ── PDF selection ──────────────────────────────────────────────────────────

    def _on_pdf_text_selected(self, text: str):
        self._selected_text = text
        preview = text[:65] + "..." if len(text) > 65 else text
        self._ctx_label.setText(f'Selected: "{preview}"')
        self._ctx_banner.setStyleSheet(
            "QFrame { background:#1a2744; border-bottom:1px solid #3d59a1; }"
        )

    def _ask_about_selection(self, text: str):
        """Quote selected PDF text into the chat input box so user can ask a question."""
        quoted = "\n".join(f"> {line}" for line in text.splitlines())
        current = self.input_box.toPlainText().strip()
        if current:
            self.input_box.setPlainText(f"{quoted}\n\n{current}")
        else:
            self.input_box.setPlainText(f"{quoted}\n\n")
        cursor = self.input_box.textCursor()
        cursor.movePosition(QTextCursor.End)
        self.input_box.setTextCursor(cursor)
        self.input_box.setFocus()

    def _find_refs_for_selection(self, text: str):
        self._send_with_text(
            f'Find papers related to: "{text}"\n\n'
            "Search Semantic Scholar or arXiv. List relevant papers with title, authors, year, "
            "and key contribution."
        )

    def _explain_selection(self, text: str):
        self._send_with_text(
            f'Explain this equation or concept:\n\n"{text}"\n\n'
            "Break it down term by term. Explain the intuition, what each symbol represents, "
            "and its role in the paper's methodology."
        )

    def _clear_context(self):
        self._selected_text = ""
        self._ctx_label.setText("No selection — ask anything about the paper")
        self._ctx_banner.setStyleSheet("")

    # ── Paper loading ──────────────────────────────────────────────────────────

    def _open_file_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Research Paper", "", "PDF Files (*.pdf)")
        if path:
            self._load_paper(path)

    def _load_paper(self, pdf_path: str):
        if self.is_processing:
            return
        filename = os.path.basename(pdf_path)
        self.paper_label.setText(f"Loading: {filename}")
        self._set_processing(True, "Analyzing paper…")

        self.pdf_panel.load_pdf(pdf_path)
        self.overview_panel.set_loading(True, filename)

        self.worker = LoadPaperWorker(self.agent, pdf_path)
        self.worker.progress.connect(self._on_progress)
        self.worker.stream.connect(self.overview_panel.append_analysis_token)
        self.worker.finished.connect(self._on_paper_loaded)
        self.worker.cascaded.connect(self._on_backend_cascaded)
        self.worker.start()

    def _on_paper_loaded(self, result: dict):
        self._set_processing(False)   # unlocks BOTH generating + chat busy
        if not result["success"]:
            err = result["error"]
            if err.startswith("__QUOTA__:"):
                err = err[len("__QUOTA__:"):]
            self._show_system(f"❌ **Load failed**\n\n{err}")
            self.paper_label.setText("Load failed")
            return

        info = self.agent.get_paper_info()
        self._paper_title = info["filename"].replace(".pdf", "")
        self.paper_label.setText(info["filename"])
        self.setWindowTitle(f"PaperLens — {info['filename']}")
        self.overview_panel.update_overview(self._strip_think_tags(result["summary"]))
        self._update_backend_badge()

        # Show a brief welcome in chat (not the full analysis)
        self._show_system(
            f"✅ **{info['filename']}** loaded — analysis ready in the Overview panel.\n\n"
            "You can now ask questions about the paper. Background extraction of figures, "
            "equations and citations is running — tabs will update as each completes."
        )

        github_link = result.get("github_link")
        if github_link:
            # Auto-populate the Code tab's repo URL field and start fetching
            self.overview_panel.set_repo_url(github_link)
            self._fetch_github_repo(github_link)

        # Queue extractions — uses _set_generating so chat stays unlocked
        self._pending_extractions = [
            ("figures",    self._q_figures()),
            ("equations",  self._q_equations()),
            ("relational", self._q_relational()),
        ]
        self._extract_pdf_figures(self.agent.pdf_path)
        self._run_next_extraction()

    def _on_backend_cascaded(self, report: str, next_model: str):
        """Called when Gemini quota is exhausted and we're cascading to the local HF model."""
        self._update_backend_badge()
        short_model = next_model.split("/")[-1] if "/" in next_model else next_model
        self._show_system(f"⚠️ **All Gemini models exhausted — switching to local model: `{short_model}`**")

    def _extract_pdf_figures(self, pdf_path: str):
        """
        Extract all figures from the PDF using the adaptive pdfplumber+pdf2image
        engine (extract_diagrams logic).  Fully data-driven — no hardcoded pixel
        values; every threshold is derived from the document's own typography.

        Returns figures named "Fig 1", "Fig 2", … in document order.
        Falls back silently to an empty list on import errors.
        """
        import threading

        def _do_extract():
            try:
                from utils.figure_extractor import extract_figures_from_pdf
            except Exception as e:
                print(f"[figures] import error: {e}")
                return

            try:
                figures = extract_figures_from_pdf(pdf_path)
            except Exception as e:
                print(f"[figures] extraction error: {e}")
                return

            if figures:
                from PyQt5.QtCore import QMetaObject, Qt, Q_ARG
                QMetaObject.invokeMethod(
                    self, "_on_pdf_figures_extracted",
                    Qt.QueuedConnection,
                    Q_ARG(object, figures),
                )

        threading.Thread(target=_do_extract, daemon=True).start()

    @pyqtSlot(object)
    def _on_pdf_figures_extracted(self, figures: list):
        """Receive extracted image bytes and hand to overview panel."""
        self.overview_panel.set_extracted_figures(figures)
        self.statusBar().showMessage(f"Extracted {len(figures)} figures from PDF", 3000)


    def _q_figures(self):
        """Ask AI to describe every figure/table found in the paper text."""
        return (
            "Return ONLY a raw JSON object — no markdown fences, no preamble, no explanation.\n"
            "List every figure and table mentioned in this paper.\n\n"
            "Use EXACTLY this structure:\n"
            '{"figures": [{"id": "Figure 1", "caption": "exact caption text", '
            '"description": "2-4 sentences: what it shows, axes/columns, key insight"}, ...]}\n\n'
            "Include ALL figures AND tables. Use exact figure/table number as id.\n"
            "Return ONLY the JSON object."
        )

    def _q_equations(self):
        """Ask AI to extract and explain every equation."""
        return (
            "Return ONLY a raw JSON object — no markdown fences, no preamble, no explanation.\n"
            "Extract every numbered or named equation from this paper.\n\n"
            "Use EXACTLY this structure:\n"
            '{"equations": [{"id": "Eq 1", "name": "name or empty string", '
            '"latex": "LaTeX formula without $$ delimiters", '
            '"variables": [{"symbol": "x", "meaning": "input feature vector"}], '
            '"purpose": "what this computes and why it matters"}, ...]}\n\n'
            "Include EVERY equation. Return ONLY the JSON object."
        )

    def _q_visuals(self):
        # Kept as HF fallback (single call, smaller context)
        return (
            "Return ONLY a raw JSON object — no markdown fences, no preamble, no explanation.\n"
            "Use EXACTLY these keys at the top level: figures, equations\n\n"
            '{"figures": [{"id": "Figure 1", "caption": "...", "description": "..."}], '
            '"equations": [{"id": "Eq 1", "name": "...", "latex": "...", '
            '"variables": [{"symbol": "x", "meaning": "..."}], "purpose": "..."}]}\n\n'
            "Extract ALL figures, tables and equations from the paper. Return ONLY the JSON."
        )

    def _q_relational(self):
        return (
            "Return ONLY a raw JSON object (no markdown fences, no preamble, no explanation).\n"
            "Extract all references and plan the implementation files for this paper.\n\n"
            "JSON structure:\n"
            '{"citations": [...], "codemap": [...]}\n\n'
            "For \"citations\": extract EVERY entry from the References section. Each item:\n"
            '  {"id": "ref1", "title": "...", "authors": "First Author et al.", '
            '"year": "2023", "venue": "NeurIPS", "arxiv": "2301.12345 or empty string"}\n'
            "  Include arXiv ID only if you can confidently infer it from the reference text.\n\n"
            "For \"codemap\": list Python files needed to implement this paper. Each item:\n"
            '  {"filename": "model.py", "category": "Core", "description": "...", '
            '"prompt": "Write complete model.py implementing [specific arch] from the paper..."}\n'
            "  Files should cover: model, dataset, trainer, loss, eval, config, main.py, requirements.txt.\n"
            "  Make prompts highly specific to THIS paper's architecture.\n\n"
            "Return ONLY the JSON object. Use empty arrays if a section has no content."
        )

    def _run_next_extraction(self):
        if not self._pending_extractions:
            self._update_backend_badge()
            self._set_generating(False)
            self.statusBar().showMessage("Paper fully analyzed", 4000)
            return
        key, query = self._pending_extractions.pop(0)
        label = {"figures": "Extracting figures…", "equations": "Extracting equations…",
                 "relational": "Mapping citations & code…"}.get(key, f"Extracting {key}…")
        self._set_generating(True, label)
        self.overview_panel.set_generation_phase(label)
        w = ChatWorker(self.agent, query, json_mode=True)
        w.progress.connect(self._on_progress)
        w.cascaded.connect(self._on_backend_cascaded)
        w.finished.connect(lambda resp, k=key: self._on_extraction_done(k, resp))
        w.start()
        self.worker = w

    @staticmethod
    def _strip_think_tags(text: str) -> str:
        t = text
        t = re.sub(r"<think>.*?</think>", "", t, flags=re.DOTALL)
        t = re.sub(r"<[|]thinking[|]>.*?<[|]end_of_thinking[|]>", "", t, flags=re.DOTALL)
        t = re.sub(r"<thought>.*?</thought>", "", t, flags=re.DOTALL)
        return t.strip()

    @staticmethod
    def _fix_json_control_chars(text: str) -> str:
        """Sanitise a JSON string that contains literal control chars and lone backslashes.
        LLMs commonly output real newlines inside JSON string values and raw LaTeX \\cmd
        — both cause json.loads to fail. This makes them JSON-safe."""
        VALID_ESC = {'"', '\\', '/', 'b', 'f', 'n', 'r', 't', 'u'}
        result = []
        in_string = False
        i = 0
        while i < len(text):
            ch = text[i]
            if ch == '"' and (i == 0 or text[i-1] != '\\'):
                in_string = not in_string
                result.append(ch)
            elif ch == '\\' and in_string:
                next_ch = text[i+1] if i+1 < len(text) else ''
                if next_ch in VALID_ESC:
                    result.append(ch)
                    result.append(next_ch)
                    i += 2
                    continue
                else:
                    result.append('\\\\')  # escape lone backslash
            elif ch == '\n' and in_string:
                result.append('\\n')
            elif ch == '\r' and in_string:
                result.append('\\r')
            elif ch == '\t' and in_string:
                result.append('\\t')
            else:
                result.append(ch)
            i += 1
        return ''.join(result)

    def _extract_json(self, text: str) -> dict:
        """Robust JSON extraction — handles think blocks and literal newlines in strings."""
        if not text: return {}
        stripped = self._strip_think_tags(text)
        for candidate in [stripped, text]:
            c = re.sub(r"```[a-z]*\n?", "", candidate).rstrip("`").strip()
            # Two passes: raw, then with control chars fixed
            for attempt in [c, self._fix_json_control_chars(c)]:
                try: return json.loads(attempt)
                except Exception: pass
                # Search from last { backwards
                for pos in reversed([m.start() for m in re.finditer(r"\{", attempt)]):
                    chunk = attempt[pos:]
                    try: return json.loads(chunk)
                    except Exception: pass
                    try: return json.loads(self._fix_json_control_chars(chunk))
                    except Exception: pass
        return {}

    def _on_extraction_done(self, key: str, response: str):
        self._set_generating(False)
        data = self._extract_json(response)

        if key == "figures":
            figs = (data.get("figures") or data.get("Figures") or [])
            # Fallback: if AI returned a visuals-style combined object, pull figures out
            if not figs and data:
                for k, v in data.items():
                    if "fig" in k.lower() and isinstance(v, list):
                        figs = v; break
            if isinstance(figs, list) and figs:
                self.overview_panel.update_figure_descriptions(figs)
            elif not figs:
                # Last resort: dump raw response as text description
                plain = re.sub(r"```[a-z]*\n?", "", self._strip_think_tags(response)).strip()
                if plain:
                    self.overview_panel.update_figure_descriptions_text(plain)

        elif key == "equations":
            eqs = (data.get("equations") or data.get("Equations") or [])
            if not eqs and data:
                for k, v in data.items():
                    if "eq" in k.lower() and isinstance(v, list):
                        eqs = v; break
            if isinstance(eqs, list) and eqs:
                self.overview_panel.update_equations_list(eqs)
            elif not eqs:
                plain = re.sub(r"```[a-z]*\n?", "", self._strip_think_tags(response)).strip()
                if plain:
                    from utils.markdown_renderer import markdown_to_html
                    self.overview_panel.update_equations(plain)

        elif key == "visuals":
            # HF fallback path — combined response
            figs = data.get("figures") or data.get("Figures") or []
            eqs  = data.get("equations") or data.get("Equations") or []
            if isinstance(figs, list) and figs:
                self.overview_panel.update_figure_descriptions(figs)
            elif isinstance(figs, str) and figs:
                self.overview_panel.update_figure_descriptions_text(figs)
            if isinstance(eqs, list) and eqs:
                self.overview_panel.update_equations_list(eqs)
            elif isinstance(eqs, str) and eqs:
                self.overview_panel.update_equations(eqs)

        elif key == "relational":
            cits = data.get("citations") or data.get("Citations") or []
            code = data.get("codemap") or data.get("Codemap") or data.get("code") or []

            # Robust key discovery for relational extraction
            if not cits and data:
                for k, v in data.items():
                    if any(x in k.lower() for x in ["cit", "ref"]):
                        if isinstance(v, list): cits = v; break
            if not code and data:
                for k, v in data.items():
                    if any(x in k.lower() for x in ["code", "map", "struc", "logic"]):
                        if isinstance(v, list): code = v; break

            if not cits and isinstance(data, list):
                cits = data

            if not cits and not data:
                m = re.search(r'(\[\s*\{.*\}\s*\])', response, re.DOTALL)
                if m:
                    try: cits = json.loads(m.group(1))
                    except: pass

            if cits and isinstance(cits, list):
                self._build_citation_graph_from_list(cits)
            else:
                self._build_citation_graph_from_list([])

            if code and isinstance(code, list):
                self._build_code_structure_from_list(code)
            else:
                self._build_code_structure_from_list([])

        self._run_next_extraction()
        self._update_backend_badge()


    # ── Citation graph builder ─────────────────────────────────────────────────

    def _build_citation_graph_from_list(self, refs: list):
        nodes = []
        edges = []

        nodes.append({
            "cid": "main", "title": self._paper_title or "Current Paper",
            "authors": "", "year": "", "node_type": "main", "arxiv": ""
        })

        if not refs:
            self.overview_panel.update_citation_graph(nodes, edges)
            return

        from agent.core import _normalize_title
        seen_cids = {"main"}
        for i, ref in enumerate(refs):   # no cap — every reference
            if not isinstance(ref, dict): continue
            title = (ref.get("title") or ref.get("Title") or "").strip()
            if not title: continue

            cid = _normalize_title(title) or f"ref{i}"
            if cid in seen_cids:
                edges.append(("main", cid, "cites"))
                continue
            seen_cids.add(cid)

            raw_hint = str(ref.get("arxiv") or ref.get("Arxiv") or "").strip()
            ai_hint = ""
            if raw_hint:
                m_arr = re.findall(r'\d{4}\.\d{4,5}', raw_hint)
                if m_arr: ai_hint = m_arr[0]

            nodes.append({
                "cid":         cid,
                "title":       title,
                "authors":     str(ref.get("authors") or ref.get("Authors") or ""),
                "year":        str(ref.get("year") or ref.get("Year") or ""),
                "venue":       str(ref.get("venue") or ref.get("Venue") or ""),
                "node_type":   "reference",
                "arxiv":       "",
                "_arxiv_hint": ai_hint,
            })
            edges.append(("main", cid, "cites"))

        edges = list(set(edges))
        self.overview_panel.update_citation_graph(nodes, edges)
        self.statusBar().showMessage(f"Citation graph: {len(nodes)-1} references", 3000)

        refs_to_verify = [n for n in nodes if n.get("node_type") == "reference"]

        def enrich():
            # Uses disk-backed cache — results are deterministic across runs
            from agent.core import arxiv_lookup_cached
            for node in refs_to_verify:
                hint = node.pop("_arxiv_hint", "")
                if node.get("arxiv"):
                    continue
                result = arxiv_lookup_cached(node["title"], hint)
                if result:
                    node["arxiv"] = result

            from PyQt5.QtCore import QMetaObject, Qt, Q_ARG
            QMetaObject.invokeMethod(
                self, "_on_arxiv_enrichment_done",
                Qt.QueuedConnection,
                Q_ARG(object, refs_to_verify)
            )

        threading.Thread(target=enrich, daemon=True).start()

    @pyqtSlot(object)
    def _on_arxiv_enrichment_done(self, enriched_nodes: list):
        """Receive arxiv-enriched citation nodes and update graph."""
        found = sum(1 for n in enriched_nodes if n.get("arxiv"))
        if found:
            self.statusBar().showMessage(f"Found arXiv IDs for {found} citations", 3000)
            self.overview_panel.update_node_arxiv(enriched_nodes)
        else:
            self.statusBar().showMessage("Citation enrichment complete", 2000)

    def _load_arxiv_as_pdf(self, arxiv_id: str):
        """Verify arxiv ID via Semantic Scholar, then download into a new PDF tab."""
        import urllib.request, tempfile, os, re
        if not arxiv_id:
            return

        # --- Step 1: Clean whatever came from the AI -------------------------
        arxiv_id = arxiv_id.strip()
        for prefix in ("https://arxiv.org/pdf/", "https://arxiv.org/abs/",
                       "http://arxiv.org/pdf/",  "http://arxiv.org/abs/"):
            if arxiv_id.startswith(prefix):
                arxiv_id = arxiv_id[len(prefix):]
                break
        arxiv_id = re.sub(r'\.pdf$', '', arxiv_id)
        arxiv_id = re.sub(r'v\d+$',  '', arxiv_id).strip()

        if not re.match(r'^(\d{4}\.\d{4,5}|[a-z\-]+/\d{7})$', arxiv_id):
            self._show_system(
                f"⚠️ Could not parse arXiv ID from: '{arxiv_id}'\n"
                "The AI may have hallucinated this ID. Check the citation manually."
            )
            return

        # Store the node title so we can verify
        node_title = ""
        cn = getattr(self.overview_panel, '_current_node', None)
        if cn and isinstance(cn, dict):
            node_title = cn.get("title", "")

        self._show_system(f"🔍 Verifying arXiv:{arxiv_id}...")
        self._set_generating(True, f"Verifying {arxiv_id}...")
        self._pending_arxiv_id = arxiv_id

        import threading
        def verify_and_download():
            verified_id = arxiv_id
            warning = ""

            # --- Step 2: Verify via Semantic Scholar -------------------------
            if node_title:
                try:
                    confirmed = self.agent.verify_arxiv_id(node_title, arxiv_id)
                    if confirmed and confirmed != arxiv_id:
                        warning = (
                            f"⚠️ AI gave arXiv:{arxiv_id} but Semantic Scholar "
                            f"matched '{node_title}' to arXiv:{confirmed} — using the verified ID."
                        )
                        verified_id = confirmed
                    elif not confirmed:
                        warning = (
                            f"⚠️ Could not verify arXiv:{arxiv_id} for '{node_title[:60]}'. "
                            "Attempting download anyway — check it's the right paper."
                        )
                except Exception:
                    pass  # proceed with original ID

            # --- Step 3: Download PDF ----------------------------------------
            pdf_url = f"https://arxiv.org/pdf/{verified_id}"
            try:
                req = urllib.request.Request(pdf_url, headers={"User-Agent": "ResearchWorkbench/1.0"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    ct = r.headers.get("Content-Type", "")
                    data = r.read()
                if "html" in ct.lower():
                    _cb("ERROR:Server returned HTML — ID may be wrong: " + verified_id)
                    return
                safe = verified_id.replace("/", "_")
                tmp = tempfile.NamedTemporaryFile(suffix=f"_{safe}.pdf", delete=False)
                tmp.write(data); tmp.close()
                _cb(tmp.name, warning)
            except Exception as e:
                _cb(f"ERROR:{e}")

        def _cb(path, warning=""):
            from PyQt5.QtCore import QMetaObject, Qt
            from PyQt5.QtCore import Q_ARG
            # pack warning into path string using a separator
            packed = f"WARN:{warning}||{path}" if warning else path
            QMetaObject.invokeMethod(self, "_on_arxiv_downloaded",
                Qt.QueuedConnection, Q_ARG(str, packed))

        threading.Thread(target=verify_and_download, daemon=True).start()

    @pyqtSlot(str)
    def _on_arxiv_downloaded(self, packed: str):
        self._set_generating(False)
        warning = ""
        path = packed
        if packed.startswith("WARN:"):
            rest = packed[5:]
            sep = rest.find("||")
            if sep != -1:
                warning = rest[:sep]
                path = rest[sep+2:]
        if warning:
            self._show_system(warning)
        if path.startswith("ERROR:"):
            self._show_system(f"❌ {path[6:]}")
        else:
            arxiv_id = getattr(self, '_pending_arxiv_id', 'unknown')
            self._show_system(f"✅ Opened arXiv:{arxiv_id} in new tab")
            self.pdf_panel.load_arxiv_pdf_as_tab(path, arxiv_id)

    def _expand_citation_l2(self, ref_id: str, ref_title: str):
        """Fetch L2 citations via Semantic Scholar — no AI quota used."""
        import threading
        self._set_generating(True, f"Fetching references for: {ref_title[:50]}…")
        self._show_system(f"📚 Fetching real references for '{ref_title[:60]}' from Semantic Scholar...")

        def fetch():
            refs = self.agent.get_l2_citations(ref_title, limit=10)
            from PyQt5.QtCore import QMetaObject, Qt, Q_ARG
            QMetaObject.invokeMethod(
                self, "_on_l2_citations_s2",
                Qt.QueuedConnection,
                Q_ARG(str, ref_id),
                Q_ARG(object, refs)
            )

        threading.Thread(target=fetch, daemon=True).start()

    @pyqtSlot(str, object)
    def _on_l2_citations_s2(self, parent_ref_id: str, refs: list):
        self._set_generating(False)
        if not refs:
            self._show_system(
                f"⚠️ No references found on Semantic Scholar for this paper. "
                "It may be a workshop paper, preprint, or not yet indexed."
            )
            return
        new_nodes = []
        new_edges = []
        for i, ref in enumerate(refs):
            title = ref.get("title", "")
            from agent.core import _normalize_title
            cid = _normalize_title(title) or f"{parent_ref_id}_l2_{i}"
            new_nodes.append({
                "cid":       cid,
                "title":     title,
                "authors":   ref.get("authors", ""),
                "year":      str(ref.get("year", "")),
                "node_type": "l2",
                "arxiv":     ref.get("arxiv", ""),
            })
            new_edges.append((parent_ref_id, cid, "cites"))

        # Deduplicate edges
        new_edges = list(set(new_edges))
        self.overview_panel.add_graph_nodes(new_nodes, new_edges)
        self._show_system(f"✅ Added {len(new_nodes)} L2 references from Semantic Scholar")

    # ── Code structure builder ─────────────────────────────────────────────────

    def _build_code_structure_from_list(self, specs: list):

        if not specs:
            # Fallback generic structure
            specs = [
                {"filename": "model.py",       "category": "Core",   "description": "Model architecture",
                 "prompt": "Implement the complete model architecture from this paper in model.py"},
                {"filename": "dataset.py",     "category": "Core",   "description": "Data loading & preprocessing",
                 "prompt": "Implement the dataset and dataloader from this paper in dataset.py"},
                {"filename": "train.py",        "category": "Core",   "description": "Training loop",
                 "prompt": "Implement the complete training loop from this paper in train.py"},
                {"filename": "loss.py",         "category": "Core",   "description": "Loss functions",
                 "prompt": "Implement all loss functions described in this paper in loss.py"},
                {"filename": "evaluate.py",     "category": "Core",   "description": "Evaluation & metrics",
                 "prompt": "Implement the evaluation pipeline and metrics from this paper in evaluate.py"},
                {"filename": "config.py",       "category": "Config", "description": "Hyperparameters",
                 "prompt": "Create config.py with all hyperparameters from the paper (exact values)"},
                {"filename": "utils.py",        "category": "Utils",  "description": "Helper functions",
                 "prompt": "Implement utility functions needed by the other modules in utils.py"},
                {"filename": "main.py",         "category": "Entry",  "description": "Entry point",
                 "prompt": "Write main.py that ties together all modules for training and evaluation"},
                {"filename": "requirements.txt","category": "Entry",  "description": "Dependencies",
                 "prompt": "Write requirements.txt with all Python dependencies for this paper's implementation"},
            ]

        # Enrich prompts with cross-file context
        filenames = [s["filename"] for s in specs]
        for spec in specs:
            spec["prompt"] = (
                f"Write the COMPLETE, WORKING {spec['filename']} for implementing "
                f'the paper "{self._paper_title}".\n\n'
                f"This file is part of a codebase that includes: {', '.join(filenames)}.\n"
                f"It must be fully compatible with the other files.\n\n"
                f"Specific role: {spec.get('description', '')}\n\n"
                f"Requirements:\n"
                f"- Implement EXACTLY as described in the paper (use actual hyperparameters, architecture details)\n"
                f"- Include proper imports from other files in this codebase\n"
                f"- Add docstrings referencing the relevant paper sections/equations\n"
                f"- Production-quality code, not pseudocode\n"
                f"- Return ONLY the complete Python code, no explanation outside comments"
            )

        self.overview_panel.build_code_structure(specs)

        # If GitHub repo data arrived before the code structure was ready, map now
        if hasattr(self, "_pending_repo") and self._pending_repo:
            self._start_repo_mapping()

    # ── Code file generation (queue-based, runs independently of chat) ──────────

    def _generate_code_file(self, filename: str, prompt: str):
        """Single file generate — inserts at front of queue."""
        self._code_gen_queue.insert(0, (filename, prompt))
        if not self._code_gen_active:
            self._run_next_code_gen()

    def _generate_all_files_queued(self, file_specs: list):
        """Queue all files for sequential generation."""
        self._code_gen_queue.clear()
        for filename, prompt in file_specs:
            self._code_gen_queue.append((filename, prompt))
        if not self._code_gen_active:
            self._run_next_code_gen()

    def _run_next_code_gen(self):
        """Pop the next file from the queue and generate/fetch it."""
        if not self._code_gen_queue:
            self._code_gen_active = False
            self.statusBar().showMessage("All files processed!", 5000)
            return
        self._code_gen_active = True
        filename, source = self._code_gen_queue.pop(0)
        remaining = len(self._code_gen_queue)

        msg = f"Generating {filename}..." + (f" ({remaining} more)" if remaining else "")
        self._on_progress(msg)
        self.overview_panel.mark_file_generating(filename)

        # Generate via AI
        w = ChatWorker(self.agent, source)
        w.progress.connect(self._on_progress)
        w.finished.connect(lambda code, fn=filename: self._on_code_generated(fn, code))
        w.start()
        self._code_worker = w

    def _on_code_generated(self, filename: str, code: str):
        import re
        code = code.strip()
        code = re.sub(r"^```[a-zA-Z]*\n?", "", code, flags=re.MULTILINE)
        code = re.sub(r"\n?```\s*$", "", code, flags=re.MULTILINE)
        self.overview_panel.set_file_code(filename, code.strip())
        self._run_next_code_gen()  # immediately start next

    # ── Chat ───────────────────────────────────────────────────────────────────

    def _send_message(self):
        text = self.input_box.toPlainText().strip()
        if not text or getattr(self, "_is_chat_busy", False):
            return
        if not self.agent.paper_loaded:
            self._show_system("Please load a paper first (Ctrl+O).")
            return
        self.input_box.clear()
        # Detect blockquote pattern from "Ask AI" selection
        lines = text.splitlines()
        quote_lines = [l[2:] for l in lines if l.startswith("> ")]
        other_lines  = [l for l in lines if not l.startswith("> ")]
        question = "\n".join(other_lines).strip()
        if quote_lines:
            quoted_text = "\n".join(quote_lines).strip()
            if question:
                ai_prompt = (
                    f'Regarding this excerpt from the conversation:\n\n'
                    f'"{quoted_text}"\n\n'
                    f'{question}'
                )
                display_text = f"> {quoted_text}\n\n{question}"
            else:
                ai_prompt = (
                    f'Regarding this excerpt from the conversation:\n\n'
                    f'"{quoted_text}"\n\n'
                    f'Please explain or elaborate on this in more detail.'
                )
                display_text = f"> {quoted_text}\n\n*(Please elaborate on this)*"
            self._append_message(display_text, "user")
            self._set_chat_busy(True, "Thinking…")
            w = ChatWorker(self.agent, ai_prompt)
            w.progress.connect(self._on_progress)
            w.stream.connect(self._on_stream_token)
            w.cascaded.connect(self._on_backend_cascaded)
            w.finished.connect(self._on_chat_response)
            self._start_stream_bubble("assistant")
            w.start()
            self.worker = w
        else:
            self._send_with_text(text)

    def _send_with_text(self, text: str):
        # Internal signal from citation graph expand button
        if text.startswith("__EXPAND_L2__"):
            parts = text.replace("__EXPAND_L2__", "").split("||", 1)
            if len(parts) == 2:
                self._expand_citation_l2(parts[0], parts[1])
            return
        if getattr(self, "_is_chat_busy", False):
            self.input_box.setPlainText(text)
            return
        if not self.agent.paper_loaded:
            self._show_system("Please load a paper first.")
            return
        self._append_message(text, "user")
        self._set_chat_busy(True, "Thinking…")
        w = ChatWorker(self.agent, text)
        w.progress.connect(self._on_progress)
        w.stream.connect(self._on_stream_token)
        w.cascaded.connect(self._on_backend_cascaded)
        w.finished.connect(self._on_chat_response)
        self._start_stream_bubble("assistant")
        w.start()
        self.worker = w

    def _on_chat_response(self, response: str):
        self._set_chat_busy(False)
        if self._stream_cursor_pos >= 0:
            self._finalize_stream_bubble(response)
        else:
            self._append_message(response, "assistant")
        self._update_backend_badge()

    def _clear_chat(self):
        self.chat_display.clear()

    def _on_chat_ask_ai(self, selected_text: str):
        """Called when user selects text in chat and clicks 'Ask AI'."""
        # Insert the selected text as a blockquote into the input box
        quoted = "\n".join(f"> {line}" for line in selected_text.splitlines())
        current = self.input_box.toPlainText().strip()
        if current:
            self.input_box.setPlainText(f"{quoted}\n\n{current}")
        else:
            self.input_box.setPlainText(f"{quoted}\n\n")
        # Move cursor to end so user can type their question after the quote
        cursor = self.input_box.textCursor()
        cursor.movePosition(QTextCursor.End)
        self.input_box.setTextCursor(cursor)
        self.input_box.setFocus()

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _start_stream_bubble(self, role: str):
        """Open a new empty bubble that tokens will be streamed into."""
        self._stream_target_role = role
        self._stream_accumulated = ""
        # Record position BEFORE inserting the bubble so we can replace it
        self._stream_cursor_pos = self.chat_display.document().characterCount()
        # Insert a placeholder bubble with a cursor indicator
        placeholder = format_chat_bubble("▍", role)
        self.chat_display.append(placeholder)
        self.chat_display.ensureCursorVisible()

    def _on_stream_token(self, token: str):
        """Accumulate tokens and re-render the streaming bubble in-place."""
        if self._stream_cursor_pos < 0:
            return
        self._stream_accumulated += token
        # Select everything from where the bubble starts to end of document
        doc = self.chat_display.document()
        cursor = QTextCursor(doc)
        cursor.setPosition(self._stream_cursor_pos)
        cursor.movePosition(QTextCursor.End, QTextCursor.KeepAnchor)
        # Replace with updated bubble (cursor indicator while streaming)
        display_text = self._stream_accumulated + "▍"
        cursor.removeSelectedText()
        self.chat_display.setTextCursor(cursor)
        self.chat_display.append(format_chat_bubble(display_text, self._stream_target_role))
        # Scroll to bottom
        c = self.chat_display.textCursor()
        c.movePosition(QTextCursor.End)
        self.chat_display.setTextCursor(c)
        self.chat_display.ensureCursorVisible()

    def _finalize_stream_bubble(self, final_text: str):
        """Replace the streaming bubble with fully markdown-rendered final content."""
        if self._stream_cursor_pos >= 0:
            doc = self.chat_display.document()
            cursor = QTextCursor(doc)
            cursor.setPosition(self._stream_cursor_pos)
            cursor.movePosition(QTextCursor.End, QTextCursor.KeepAnchor)
            cursor.removeSelectedText()
            self.chat_display.setTextCursor(cursor)
        self._stream_cursor_pos = -1
        self._stream_accumulated = ""
        self._append_message(self._strip_think_tags(final_text), self._stream_target_role or "assistant")

    def _append_message(self, text, role):
        self.chat_display.append(format_chat_bubble(self._strip_think_tags(text), role))
        c = self.chat_display.textCursor()
        c.movePosition(QTextCursor.End)
        self.chat_display.setTextCursor(c)
        self.chat_display.ensureCursorVisible()

    def _show_system(self, text):
        self._append_message(text, "system")

    def _on_progress(self, msg):
        self.progress_label.setText(f"  {msg}")
        self.statusBar().showMessage(msg)
        # Update badge if backend potentially changed during analysis cascade
        if "Attempting" in msg or "backend" in msg.lower() or "failed" in msg.lower():
            self._update_backend_badge()

    def _set_generating(self, on: bool, status: str = ""):
        """Show/hide background generation progress without blocking chat input."""
        self._is_generating = on
        self.load_btn.setEnabled(not on)
        self.progress_bar.setVisible(on)
        if on and status:
            self._on_progress(status)
            self.overview_panel.set_generation_status(True, status)
        elif not on:
            self.progress_label.setText("")
            self.statusBar().showMessage("Ready")
            self.overview_panel.set_generation_status(False)

    def _set_chat_busy(self, on: bool, status: str = ""):
        """Lock chat input while a chat response is streaming."""
        self._is_chat_busy = on
        self.send_btn.setEnabled(not on)
        self.input_box.setReadOnly(on)
        if on and status:
            self._on_progress(status)

    def _set_processing(self, on: bool, status: str = ""):
        """Legacy combined method — used during initial paper load (blocks everything)."""
        self.is_processing = on
        self._set_generating(on, status)
        self._set_chat_busy(on, status)

    def _register_model_callbacks(self):
        """Wire live model-change + token-update callbacks into backends."""
        from agent.core import Backend
        gemini = self.agent.backends.get(Backend.GEMINI)
        if gemini and hasattr(gemini, 'set_model_changed_callback'):
            gemini.set_model_changed_callback(self._on_model_changed)

    def _on_model_changed(self, model_name: str):
        """Called from background thread just before generation starts.
        Marshals to the main thread and updates both badges with the exact model."""
        from PyQt5.QtCore import QMetaObject, Qt
        # Store so main-thread slot can read it
        self._pending_model_name = model_name
        QMetaObject.invokeMethod(self, "_apply_pending_model", Qt.QueuedConnection)

    # Must be a real Qt slot so invokeMethod can find it
    @pyqtSlot()
    def _apply_pending_model(self):
        model_name = getattr(self, "_pending_model_name", None)
        if not model_name:
            return
        short = model_name.split("/")[-1]
        from agent.core import Backend
        b_enum = self.agent.active_backend_enum or self.agent.current_backend
        backend_name = b_enum.value if hasattr(b_enum, "value") else str(b_enum)
        colors = {"gemini": "#7aa2f7", "huggingface": "#bb9af7"}
        color  = colors.get(backend_name.lower(), "#a9b1d6")
        # Token counts from backend usage
        backend = self.agent.backends.get(b_enum)
        usage   = getattr(backend, "usage", {"input": 0, "output": 0})
        tok_in  = usage.get("input", 0)
        tok_out = usage.get("output", 0)
        tok_str = _fmt_tokens(tok_in, tok_out)
        text = f"{backend_name.capitalize()} · {short}{tok_str}"
        self.backend_badge.setText(text)
        self.backend_badge.setStyleSheet(f"color: {color}; font-size: 11px; padding: 2px 6px;")
        if hasattr(self.overview_panel, "set_model_badge"):
            self.overview_panel.set_model_badge(text)

    def _update_backend_badge(self):
        info = self.agent.get_paper_info()
        b_enum = info.get("backend", "none")
        model   = info.get("model", "not loaded")
        cascaded = info.get("cascaded", False)
        usage   = info.get("usage", {"input": 0, "output": 0})

        short_model = model.split("/")[-1]
        prefix = "⚡ " if cascaded else ""

        tok_in  = usage.get("input", 0)
        tok_out = usage.get("output", 0)
        tok_str = _fmt_tokens(tok_in, tok_out)

        text = f"{prefix}{b_enum.capitalize()} · {short_model}{tok_str}"

        colors = {
            "gemini":      "#7aa2f7",
            "huggingface": "#bb9af7",
        }
        color = colors.get(b_enum.lower(), "#a9b1d6")
        bold  = "font-weight: bold;" if cascaded else ""

        self.backend_badge.setText(text)
        self.backend_badge.setStyleSheet(
            f"color: {color}; font-size: 11px; {bold} padding: 2px 6px;"
        )

        if hasattr(self.overview_panel, "set_model_badge"):
            self.overview_panel.set_model_badge(text)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            if any(u.toLocalFile().lower().endswith(".pdf") for u in e.mimeData().urls()):
                e.acceptProposedAction()

    def dropEvent(self, e):
        for url in e.mimeData().urls():
            path = url.toLocalFile()
            if path.lower().endswith(".pdf"):
                self._load_paper(path); break

    def _apply_styles(self):
        self.setStyleSheet("""
            QMainWindow,QWidget{background:#13141f;color:#a9b1d6;
                font-family:'Segoe UI',sans-serif;}
            QMenuBar{background:#0a0b14;color:#a9b1d6;
                border-bottom:1px solid #1e2030;font-size:12px;padding:2px;}
            QMenuBar::item:selected{background:#1e2030;}
            QMenu{background:#1e2030;color:#a9b1d6;border:1px solid #2a2b3d;}
            QMenu::item:selected{background:#3d59a1;}
            QFrame#topBar{background:#0a0b14;border-bottom:1px solid #1e2030;}
            QPushButton#topBarBtn{background:#1e2030;border:1px solid #2a2b3d;
                border-radius:5px;color:#a9b1d6;font-size:12px;padding:0 12px;}
            QPushButton#topBarBtn:hover{background:#2a2b3d;}
            QLabel#paperLabel{color:#7aa2f7;font-size:12px;font-weight:bold;}
            QSplitter#mainSplitter::handle{background:#1e2030;}
            /* PDF panel */
            QFrame#pdfPanel{background:#0d0e17;border-right:1px solid #1e2030;}
            QFrame#pdfToolbar{background:#0a0b14;border-bottom:1px solid #1e2030;}
            QLabel#pdfPageLabel{color:#565f89;font-size:11px;}
            QPushButton#zoomBtn{background:#1e2030;border:1px solid #2a2b3d;
                border-radius:4px;color:#a9b1d6;font-size:14px;font-weight:bold;}
            QPushButton#zoomBtn:hover{background:#2a2b3d;}
            QScrollArea#pdfScroll{background:#0d0e17;border:none;}
            QWidget#pdfContent{background:#0d0e17;}
            QLabel#pdfPlaceholder{color:#565f89;font-size:13px;padding:40px;}
            QFrame#pageSep{border:none;border-top:1px solid #1a1b26;}
            QFrame#selBar{background:#0a0b14;border-top:1px solid #1e2030;}
            QFrame#genStatusBar{background:#0d0e17;border-bottom:1px solid #1e2030;}
            QLabel#genStatusText{color:#7aa2f7;font-size:11px;}
            QFrame#analysisLogFrame{background:#0a0b14;border-top:1px solid #1e2030;}
            QFrame#logHeader{background:#0d0e17;border-bottom:1px solid #1e2030;}
            QPushButton#logToggleBtn{background:transparent;border:1px solid #2a2b3d;
                border-radius:3px;color:#565f89;font-size:10px;padding:0 6px;}
            QPushButton#logToggleBtn:hover{color:#7aa2f7;border-color:#3d59a1;}
            QLabel#selLabel{color:#565f89;font-size:11px;}
            QPushButton#selActionBtn{background:#3d59a1;border:none;border-radius:4px;
                color:#c0caf5;font-size:10px;padding:0 8px;}
            QPushButton#selActionBtn:hover{background:#4a6fcc;}
            /* Overview panel */
            QFrame#overviewPanel{background:#0f1018;border-right:1px solid #1e2030;}
            QFrame#panelHeader,QFrame#chatHeader{background:#0a0b14;border-bottom:1px solid #1e2030;}
            QLabel#panelHeaderLabel{color:#565f89;font-size:10px;font-weight:bold;letter-spacing:2px;}
            QTabWidget#overviewTabs{background:#0f1018;}
            QTabWidget#overviewTabs::pane{border:none;background:#0f1018;}
            QTabBar::tab{background:#0a0b14;color:#565f89;padding:6px 12px;
                font-size:11px;border:none;border-bottom:2px solid transparent;}
            QTabBar::tab:selected{color:#7aa2f7;border-bottom:2px solid #7aa2f7;}
            QTabBar::tab:hover{color:#a9b1d6;}
            QScrollArea#tabScroll{background:#0f1018;border:none;}
            QTextBrowser#overviewBrowser{background:#0f1018;border:none;
                color:#a9b1d6;font-size:13px;padding:8px;}
            QLabel#modelBadge{color:#9ece6a;font-size:10px;background:#1a2a1a;
                border:1px solid #2a3a2a;border-radius:4px;padding:2px 6px;}
            /* Citation graph */
            QFrame#citCtrl{background:#0a0b14;border-bottom:1px solid #1e2030;}
            QLabel#graphLegend{font-size:11px;}
            QLabel#nodeInfo{color:#565f89;font-size:10px;}
            QFrame#nodeDetail{background:#0a0b14;border-top:1px solid #1e2030;}
            QLabel#ndTitle{font-size:11px;}
            QLabel#ndAuthors{color:#565f89;font-size:10px;}
            QLabel#ndArxiv{font-size:10px;}
            /* Code tab */
            QFrame#codeTopBar{background:#0a0b14;border-bottom:1px solid #1e2030;}
            QLabel#codeTopInfo{color:#565f89;font-size:11px;}
            QTreeWidget#fileTree{background:#0a0b14;border:none;color:#a9b1d6;font-size:12px;}
            QTreeWidget#fileTree::item:hover{background:#1e2030;}
            QTreeWidget#fileTree::item:selected{background:#3d59a1;}
            QStackedWidget#codeStack{background:#0d0e17;}
            QFrame#codeFileHeader{background:#0d0e17;border-bottom:1px solid #1e2030;}
            QLabel#codeFilename{color:#9ece6a;font-family:'Courier New',monospace;font-size:12px;}
            QLabel#codeFileDesc{color:#565f89;font-size:11px;}
            QTextBrowser#codeBrowser{background:#0d0e17;border:none;
                color:#a9b1d6;font-size:12px;font-family:'Fira Code','Courier New',monospace;}
            QPushButton#genCodeBtn{background:#3d59a1;border:none;border-radius:4px;
                color:#c0caf5;font-size:11px;padding:0 10px;}
            QPushButton#genCodeBtn:hover{background:#4a6fcc;}
            QPushButton#genCodeBtn:disabled{background:#1e2030;color:#565f89;}
            QPushButton#copyCodeBtn{background:#1e2030;border:1px solid #2a2b3d;
                border-radius:4px;color:#a9b1d6;font-size:11px;padding:0 10px;}
            QPushButton#copyCodeBtn:hover{background:#2a2b3d;}
            QPushButton#arxivLoadBtn{background:#1a3a2a;border:1px solid #2a5a3a;
                border-radius:4px;color:#9ece6a;font-size:11px;padding:0 10px;}
            QPushButton#arxivLoadBtn:hover{background:#1e4a32;border-color:#4a9a5a;}
            /* PDF Tabs */
            QTabWidget#pdfTabWidget::pane{border:none;background:#0d0e17;}
            QTabWidget#pdfTabWidget QTabBar::tab{background:#0a0b14;color:#565f89;
                padding:5px 10px;font-size:11px;border:none;
                border-bottom:2px solid transparent;max-width:160px;}
            QTabWidget#pdfTabWidget QTabBar::tab:selected{color:#7aa2f7;
                border-bottom:2px solid #7aa2f7;}
            QTabWidget#pdfTabWidget QTabBar::tab:hover{color:#a9b1d6;}
            QTabWidget#pdfTabWidget QTabBar::close-button{
                image:none;subcontrol-position:right;}
            QLabel#tabPlaceholder{color:#565f89;font-size:12px;padding:30px;}
            /* Chat panel */
            QWidget#chatPanel{background:#13141f;}
            QFrame#ctxBanner{background:#13141f;border-bottom:1px solid #1e2030;}
            QLabel#ctxLabel{color:#565f89;font-size:11px;font-style:italic;}
            QPushButton#clearCtxBtn{background:transparent;border:none;color:#565f89;font-size:11px;}
            QPushButton#clearCtxBtn:hover{color:#f7768e;}
            QPushButton#clearChatBtn{background:transparent;border:1px solid #2a2b3d;
                border-radius:4px;color:#565f89;font-size:10px;padding:0 8px;}
            QPushButton#clearChatBtn:hover{border-color:#f7768e;color:#f7768e;}
            QTextBrowser#chatDisplay{background:#13141f;border:none;
                color:#a9b1d6;font-size:13px;padding:12px 14px;}
            QFrame#chipsFrame{background:#0d0e17;border-top:1px solid #1e2030;
                border-bottom:1px solid #1e2030;}
            QPushButton#chipBtn{background:#1e2030;border:1px solid #2a2b3d;
                border-radius:12px;color:#7aa2f7;font-size:11px;padding:0 12px;}
            QPushButton#chipBtn:hover{background:#2a2b3d;border-color:#7aa2f7;}
            QFrame#inputFrame{background:#0d0e17;}
            QTextEdit#inputBox{background:#1a1b26;border:1px solid #2a2b3d;
                border-radius:7px;color:#c0caf5;font-size:13px;padding:6px 10px;}
            QTextEdit#inputBox:focus{border-color:#3d59a1;}
            QPushButton#sendBtn{background:#3d59a1;border:none;border-radius:7px;
                color:#c0caf5;font-size:12px;font-weight:bold;}
            QPushButton#sendBtn:hover{background:#4a6fcc;}
            QPushButton#sendBtn:disabled{background:#1e2030;color:#565f89;}
            /* Progress */
            QProgressBar#progressBar{background:#1e2030;border:none;}
            QProgressBar#progressBar::chunk{
                background:qlineargradient(x1:0,y1:0,x2:1,y2:0,
                    stop:0 #7aa2f7,stop:0.5 #9d7cd8,stop:1 #7aa2f7);}
            QLabel#progressLabel{color:#7aa2f7;font-size:11px;}
            /* Scrollbars */
            QScrollBar:vertical{background:#0d0e17;width:5px;border:none;}
            QScrollBar::handle:vertical{background:#2a2b3d;border-radius:2px;}
            QScrollBar::handle:vertical:hover{background:#3d59a1;}
            QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical{height:0;}
            QScrollBar:horizontal{background:#0d0e17;height:5px;border:none;}
            QScrollBar::handle:horizontal{background:#2a2b3d;border-radius:2px;}
            QScrollBar::add-line:horizontal,QScrollBar::sub-line:horizontal{width:0;}
            QStatusBar{background:#0a0b14;color:#565f89;font-size:10px;
                border-top:1px solid #1e2030;}
        """)
    def _load_backend(self):
        """Eagerly load the current AI backend in the background."""
        self._set_generating(True, "Initializing AI backend...")
        self.backend_worker = BackendWorker(self.agent)
        self.backend_worker.progress.connect(self._on_progress)
        self.backend_worker.finished.connect(self._on_backend_loaded)
        self.backend_worker.start()

    def _on_backend_loaded(self, success: bool):
        self._set_generating(False)
        self._update_backend_badge()
        if success:
            self.statusBar().showMessage("AI Backend Ready", 3000)
        else:
            self.statusBar().showMessage("Backend Load Failed", 5000)

    def _fetch_github_repo(self, url: str):
        """Fetch repository file contents from GitHub, then map them to the paper structure.
        Called both automatically (GitHub link in paper) and manually (user submits URL)."""
        if not url or not url.startswith("http"):
            return
        self.overview_panel.set_repo_url(url)
        self.overview_panel.set_repo_mapping_status(
            f"⏳  Fetching {url.split('github.com/')[-1]}..."
        )
        self._set_generating(True, "Fetching GitHub repo...")
        self.github_worker = GitHubWorker(url)
        self.github_worker.progress.connect(self._on_progress)
        self.github_worker.finished.connect(self._on_github_fetched)
        self.github_worker.start()

    def _on_github_fetched(self, result: dict):
        """Called when GitHubWorker has downloaded all repo file contents."""
        self._set_generating(False)
        self.overview_panel.reset_repo_fetch_btn()

        if not result.get("success"):
            err = result.get("error", "unknown error")
            self.overview_panel.set_repo_mapping_status(
                f"⚠️  Repo fetch failed: {err} — AI will generate from paper", ok=False
            )
            self._show_system(
                f"ℹ️ GitHub fetch failed: {err}\n"
                "Files will be generated by AI from the paper description."
            )
            return

        owner = result["owner"]
        repo  = result["repo"]
        files = result["files"]
        self._show_system(
            f"✅ Fetched {len(files)} files from github.com/{owner}/{repo} — "
            "mapping to paper structure with AI..."
        )
        self.overview_panel.set_repo_mapping_status(
            f"⎇  {owner}/{repo} — {len(files)} files fetched, mapping..."
        )

        # Stash repo data; kick off mapping immediately if code structure is ready,
        # otherwise it will be triggered at end of _build_code_structure_from_list.
        self._pending_repo = {"owner": owner, "repo": repo, "files": files}
        if self.overview_panel._code_file_widgets:
            self._start_repo_mapping()

    def _start_repo_mapping(self):
        """Launch RepoMapWorker to map/fill code files from the fetched repo."""
        if not hasattr(self, "_pending_repo") or not self._pending_repo:
            return
        repo_data  = self._pending_repo
        code_specs = [
            {"filename": fname,
             "description": w.description,
             "prompt":      w.prompt,
             "category":    ""}
            for fname, w in self.overview_panel._code_file_widgets.items()
        ]
        if not code_specs:
            return

        self._pending_repo = None  # consumed
        owner, repo = repo_data["owner"], repo_data["repo"]
        self._show_system(
            f"🔍 AI selecting code from {owner}/{repo} for each paper file..."
        )
        self.overview_panel.set_repo_mapping_status(
            f"⎇  Mapping {owner}/{repo} → {len(code_specs)} files..."
        )
        self._set_generating(True, "Mapping repo to paper structure...")

        self.repo_map_worker = RepoMapWorker(
            self.agent,
            self._paper_title or "this paper",
            code_specs,
            repo_data["files"],
            owner,
            repo,
        )
        self.repo_map_worker.progress.connect(self._on_progress)
        self.repo_map_worker.file_ready.connect(self._on_repo_file_ready)
        self.repo_map_worker.finished.connect(self._on_repo_mapping_done)
        self.repo_map_worker.start()

    def _on_repo_file_ready(self, filename: str, code: str):
        """Called as each file is mapped/generated from the repo."""
        self.overview_panel.set_file_code(filename, code)
        # Re-enable the file's button
        if filename in self.overview_panel._code_file_widgets:
            w = self.overview_panel._code_file_widgets[filename]
            w.gen_btn.setText("Regenerate")
            w.gen_btn.setEnabled(True)

    def _on_repo_mapping_done(self):
        self._set_generating(False)
        owner_repo = ""
        if hasattr(self, "repo_map_worker") and self.repo_map_worker:
            owner_repo = f"{self.repo_map_worker.owner}/{self.repo_map_worker.repo}"
        self.overview_panel.set_repo_mapping_status(
            f"✅  Code replicated from {owner_repo}" if owner_repo
            else "✅  Repository code replication complete"
        )
        self._show_system("✅ All files populated from official GitHub repository")

    def _on_github_done(self, result: dict):
        """Legacy handler kept for compatibility."""
        pass

    def _open_settings(self):
        dlg = SettingsDialog(self.agent, self)
        if dlg.exec_():
            vals = dlg.get_values()
            old_backend = self.agent.current_backend
            self.agent.update_settings(**vals)
            self._update_backend_badge()

            # HF loads lazily on first paper open
            from agent.core import Backend
            new_b = vals.get("backend")
            if new_b != old_backend or any(k in vals for k in ["local_model_path", "hf_model_id"]):
                if new_b != Backend.HUGGINGFACE:
                    self._load_backend()
                else:
                    self._show_system("\U0001f916 HuggingFace model will load when you open a paper.")
                    self._update_backend_badge()
