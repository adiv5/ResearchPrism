"""Settings Dialog — Gemini, OpenAI, Grok, HuggingFace backends."""

import os
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QFrame, QRadioButton, QButtonGroup,
    QComboBox, QGroupBox, QFormLayout,
    QStackedWidget, QWidget
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont


class SettingsDialog(QDialog):
    def __init__(self, agent, parent=None):
        super().__init__(parent)
        self.agent = agent
        self.setWindowTitle("Settings")
        self.setMinimumWidth(560)
        self.setModal(True)
        self._setup_ui()
        self._apply_styles()
        self._load_current_values()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(14)
        layout.setContentsMargins(24, 20, 24, 20)

        title = QLabel("Settings")
        title.setFont(QFont("Segoe UI", 15, QFont.Bold))
        title.setObjectName("dialogTitle")
        layout.addWidget(title)
        layout.addWidget(self._divider())

        # Backend selection
        bg = QGroupBox("AI Backend")
        bg.setObjectName("settingsGroup")
        bl = QVBoxLayout(bg)
        bl.setSpacing(6)

        self.gemini_radio = QRadioButton("Google Gemini  (cloud · free tier · native PDF · best quality)")
        self.hf_radio     = QRadioButton("HuggingFace  (local transformers · auto-downloads models · runs fully offline)")

        self._bg = QButtonGroup()
        self._bg.addButton(self.gemini_radio, 0)
        self._bg.addButton(self.hf_radio,     1)

        for r in (self.gemini_radio, self.hf_radio):
            bl.addWidget(r)

        note = QLabel("Select your primary backend. You can run HuggingFace directly without Gemini. If Gemini is selected and its quota is exhausted, it will automatically cascade to your HuggingFace model.")
        note.setObjectName("hint")
        note.setWordWrap(True)
        bl.addWidget(note)
        layout.addWidget(bg)

        # Config stack
        self._stack = QStackedWidget()
        self._stack.addWidget(self._build_gemini_panel())  # 0
        self._stack.addWidget(self._build_hf_panel())      # 1
        layout.addWidget(self._stack)

        layout.addWidget(self._divider())

        # Buttons
        br = QHBoxLayout()
        br.addStretch()
        cancel = QPushButton("Cancel"); cancel.setFixedSize(88, 34)
        cancel.clicked.connect(self.reject)
        save = QPushButton("Save"); save.setObjectName("primaryBtn"); save.setFixedSize(88, 34)
        save.clicked.connect(self.accept)
        br.addWidget(cancel); br.addWidget(save)
        layout.addLayout(br)

        self.gemini_radio.toggled.connect(lambda c: c and self._stack.setCurrentIndex(0))
        self.hf_radio.toggled.connect(lambda c: c and self._stack.setCurrentIndex(1))

    def _build_gemini_panel(self):
        w = QWidget()
        f = QFormLayout(w); f.setSpacing(10); f.setContentsMargins(0, 8, 0, 0)

        hint = QLabel('Free key: <a href="https://aistudio.google.com/apikey">aistudio.google.com/apikey</a> · Auto-cascades through flash models on quota exhaustion.')
        hint.setOpenExternalLinks(True); hint.setObjectName("hint"); hint.setWordWrap(True)
        f.addRow(hint)

        row = QHBoxLayout()
        self.key_input = QLineEdit()
        self.key_input.setPlaceholderText("AIza..."); self.key_input.setEchoMode(QLineEdit.Password)
        self.key_input.setFixedHeight(34); row.addWidget(self.key_input)

        show = QPushButton("Show"); show.setFixedSize(58, 34); show.setCheckable(True)
        show.toggled.connect(lambda c: (
            self.key_input.setEchoMode(QLineEdit.Normal if c else QLineEdit.Password),
            show.setText("Hide" if c else "Show")
        ))
        row.addWidget(show)
        f.addRow("API Key:", row)
        return w

    def _build_hf_panel(self):
        w = QWidget()
        f = QFormLayout(w); f.setSpacing(10); f.setContentsMargins(0, 8, 0, 0)

        hint = QLabel(
            "Run a local model directly — no API key needed.\n"
            "Downloads automatically to ~/.cache/huggingface/\n"
            "Install:  pip install transformers accelerate torch\n"
            "No-auth models: google/gemma-2-2b-it · Qwen/Qwen2.5-7B-Instruct\n"
            "Or pre-download to project folder:  python download_model.py <model_id>"
        )
        hint.setObjectName("hint"); hint.setWordWrap(True)
        f.addRow(hint)

        self.hf_combo = QComboBox(); self.hf_combo.setEditable(True); self.hf_combo.setFixedHeight(34)
        self.hf_combo.addItems([
            "google/gemma-2-2b-it",
            "Qwen/Qwen2.5-7B-Instruct",
            "microsoft/Phi-3-mini-4k-instruct",
            "mistralai/Mistral-7B-Instruct-v0.3",
            "meta-llama/Llama-3.1-8B-Instruct",
        ])
        f.addRow("Model ID:", self.hf_combo)

        # HF Token field
        token_row = QHBoxLayout()
        self.hf_token_input = QLineEdit()
        self.hf_token_input.setPlaceholderText("hf_...  (required for gated models like Llama, Gemma)")
        self.hf_token_input.setEchoMode(QLineEdit.Password)
        self.hf_token_input.setFixedHeight(34)
        token_row.addWidget(self.hf_token_input)
        show_tok = QPushButton("Show"); show_tok.setFixedSize(58, 34); show_tok.setCheckable(True)
        show_tok.toggled.connect(lambda c: (
            self.hf_token_input.setEchoMode(QLineEdit.Normal if c else QLineEdit.Password),
            show_tok.setText("Hide" if c else "Show")
        ))
        token_row.addWidget(show_tok)
        f.addRow("HF Token:", token_row)

        f.addRow(QLabel(
            'Get token: <a href="https://huggingface.co/settings/tokens">huggingface.co/settings/tokens</a> · '
            'Accept model license on the model page first.',
            objectName="hint"
        ))

        # Local path hint
        local_hint = QLabel(
            "To use a pre-downloaded model, paste the local folder path as Model ID.\n"
            "Example: /home/user/ra/models/Llama-3.1-8B-Instruct"
        )
        local_hint.setObjectName("hint"); local_hint.setWordWrap(True)
        f.addRow(local_hint)
        return w

    def _divider(self):
        d = QFrame(); d.setFrameShape(QFrame.HLine); d.setObjectName("divider"); return d

    def _load_current_values(self):
        from agent.core import Backend
        self.key_input.setText(getattr(self.agent, 'gemini_api_key', ''))

        hf_id = getattr(self.agent, 'hf_model_id', 'google/gemma-2-2b-it')
        idx = self.hf_combo.findText(hf_id)
        if idx >= 0: self.hf_combo.setCurrentIndex(idx)
        else: self.hf_combo.setCurrentText(hf_id)

        self.hf_token_input.setText(getattr(self.agent, 'hf_token', ''))

        b = getattr(self.agent, 'current_backend', Backend.GEMINI)
        if b == Backend.HUGGINGFACE:
            self.hf_radio.setChecked(True); self._stack.setCurrentIndex(1)
        else:
            self.gemini_radio.setChecked(True); self._stack.setCurrentIndex(0)

    def get_values(self):
        from agent.core import Backend
        backend = Backend.HUGGINGFACE if self.hf_radio.isChecked() else Backend.GEMINI
        return {
            "gemini_api_key": self.key_input.text().strip(),
            "backend":        backend,
            "hf_model_id":    self.hf_combo.currentText().strip(),
            "hf_token":       self.hf_token_input.text().strip(),
        }

    def _apply_styles(self):
        self.setStyleSheet("""
            QDialog,QWidget{background:#13141f;color:#a9b1d6;font-family:'Segoe UI',sans-serif;}
            QLabel{color:#a9b1d6;font-size:12px;}
            QLabel#dialogTitle{color:#c0caf5;}
            QLabel#hint{color:#565f89;font-size:11px;}
            QGroupBox#settingsGroup{border:1px solid #2a2b3d;border-radius:8px;
                margin-top:8px;padding:12px 10px 10px 10px;
                color:#7aa2f7;font-weight:bold;font-size:12px;}
            QGroupBox#settingsGroup::title{subcontrol-origin:margin;left:10px;padding:0 4px;}
            QRadioButton{color:#a9b1d6;font-size:12px;spacing:8px;}
            QRadioButton::indicator{width:14px;height:14px;border-radius:7px;
                border:2px solid #3d59a1;background:#1e2030;}
            QRadioButton::indicator:checked{background:#7aa2f7;border-color:#7aa2f7;}
            QLineEdit,QSpinBox{background:#1e2030;border:1px solid #2a2b3d;
                border-radius:6px;color:#c0caf5;padding:4px 10px;font-size:12px;}
            QLineEdit:focus,QSpinBox:focus{border-color:#7aa2f7;}
            QSpinBox::up-button,QSpinBox::down-button{background:#2a2b3d;border:none;width:18px;}
            QComboBox{background:#1e2030;border:1px solid #2a2b3d;
                border-radius:6px;color:#c0caf5;padding:4px 10px;font-size:12px;}
            QComboBox::drop-down{border:none;width:20px;}
            QComboBox QAbstractItemView{background:#1e2030;color:#c0caf5;
                selection-background-color:#3d59a1;border:1px solid #2a2b3d;}
            QPushButton{background:#1e2030;border:1px solid #2a2b3d;
                border-radius:6px;color:#a9b1d6;font-size:12px;padding:0 10px;}
            QPushButton:hover{background:#2a2b3d;color:#c0caf5;}
            QPushButton#primaryBtn{background:#3d59a1;border:none;color:#c0caf5;font-weight:bold;}
            QPushButton#primaryBtn:hover{background:#4a6fcc;}
            QFrame#divider{border:none;border-top:1px solid #2a2b3d;}
            QStackedWidget{background:transparent;}
        """)
