"""
Markdown + LaTeX to HTML converter for PyQt5 QTextBrowser.

Handles:
  - Headers  #  ##  ###  ####
  - Bullets  -  *  and numbered lists
  - Bold **  italic *  inline code `
  - Fenced code blocks ```
  - Display math  $$...$$  and inline math  $...$
  - URLs, citations

Qt's QTextBrowser does NOT support JavaScript, so LaTeX is converted
to readable Unicode + HTML super/subscripts rather than MathJax images.
"""

import re
import html as _html


# ─── LaTeX → readable Unicode/HTML ────────────────────────────────────────────

_SYMBOL_MAP = [
    # Greek lowercase
    ('\\alpha','α'),('\\beta','β'),('\\gamma','γ'),('\\delta','δ'),
    ('\\epsilon','ε'),('\\varepsilon','ε'),('\\zeta','ζ'),('\\eta','η'),
    ('\\theta','θ'),('\\vartheta','θ'),('\\iota','ι'),('\\kappa','κ'),
    ('\\lambda','λ'),('\\mu','μ'),('\\nu','ν'),('\\xi','ξ'),
    ('\\pi','π'),('\\varpi','π'),('\\rho','ρ'),('\\varrho','ρ'),
    ('\\sigma','σ'),('\\varsigma','ς'),('\\tau','τ'),('\\upsilon','υ'),
    ('\\phi','φ'),('\\varphi','φ'),('\\chi','χ'),('\\psi','ψ'),('\\omega','ω'),
    # Greek uppercase
    ('\\Gamma','Γ'),('\\Delta','Δ'),('\\Theta','Θ'),('\\Lambda','Λ'),
    ('\\Xi','Ξ'),('\\Pi','Π'),('\\Sigma','Σ'),('\\Upsilon','Υ'),
    ('\\Phi','Φ'),('\\Psi','Ψ'),('\\Omega','Ω'),
    # Operators and symbols
    ('\\sum','∑'),('\\prod','∏'),('\\int','∫'),('\\oint','∮'),
    ('\\partial','∂'),('\\nabla','∇'),('\\infty','∞'),
    ('\\leq','≤'),('\\le','≤'),('\\geq','≥'),('\\ge','≥'),('\\neq','≠'),('\\ne','≠'),
    ('\\approx','≈'),('\\sim','∼'),('\\simeq','≃'),('\\cong','≅'),
    ('\\equiv','≡'),('\\propto','∝'),
    ('\\times','×'),('\\cdot','·'),('\\circ','∘'),('\\bullet','•'),
    ('\\pm','±'),('\\mp','∓'),
    ('\\ldots','…'),('\\cdots','⋯'),('\\vdots','⋮'),('\\ddots','⋱'),
    ('\\forall','∀'),('\\exists','∃'),('\\neg','¬'),('\\lnot','¬'),
    ('\\wedge','∧'),('\\vee','∨'),
    ('\\in','∈'),('\\notin','∉'),('\\ni','∋'),
    ('\\subset','⊂'),('\\subseteq','⊆'),('\\supset','⊃'),('\\supseteq','⊇'),
    ('\\cup','∪'),('\\cap','∩'),('\\emptyset','∅'),('\\varnothing','∅'),
    ('\\to','→'),('\\rightarrow','→'),('\\leftarrow','←'),
    ('\\Rightarrow','⇒'),('\\Leftarrow','⇐'),('\\Leftrightarrow','⟺'),
    ('\\leftrightarrow','↔'),('\\mapsto','↦'),
    ('\\mid','|'),('\\vert','|'),('\\Vert','‖'),
    ('\\langle','⟨'),('\\rangle','⟩'),
    # Functions (keep as text)
    ('\\log','log'),('\\ln','ln'),('\\exp','exp'),('\\sin','sin'),
    ('\\cos','cos'),('\\tan','tan'),('\\min','min'),('\\max','max'),
    ('\\sup','sup'),('\\inf','inf'),('\\lim','lim'),('\\arg','arg'),
    ('\\det','det'),('\\dim','dim'),('\\ker','ker'),('\\deg','deg'),
    # Spacing (drop)
    ('\\,',''),('\\;',''),('\\:',''),('\\!',''),('\\quad',' '),('\\qquad','  '),
    # Delimiters (drop — they're sizing hints)
    ('\\left',''),('\\right',''),('\\big',''),('\\Big',''),('\\bigg',''),('\\Bigg',''),
]


def _latex_to_readable(expr: str) -> str:
    """Convert a LaTeX math expression to readable Unicode + HTML sub/superscripts."""
    e = expr.strip()

    # Decorated letters: \hat{x} \bar{x} \tilde{x} \vec{x} \dot{x}
    e = re.sub(r'\\hat\{([^}]*)\}',   r'\1̂', e)
    e = re.sub(r'\\hat([A-Za-z])',     r'\1̂', e)
    e = re.sub(r'\\bar\{([^}]*)\}',   r'\1̄', e)
    e = re.sub(r'\\tilde\{([^}]*)\}', r'\1̃', e)
    e = re.sub(r'\\vec\{([^}]*)\}',   r'\1⃗', e)
    e = re.sub(r'\\dot\{([^}]*)\}',   r'\1̇', e)

    # \text{...} \mathrm{...} etc → plain
    e = re.sub(r'\\(?:text|mathrm|mathbf|mathit|mathcal|mathbb|operatorname)\{([^}]*)\}', r'\1', e)

    # \frac{a}{b} → (a / b)
    # Apply multiple times for nested fracs
    for _ in range(4):
        e = re.sub(r'\\frac\{([^{}]*)\}\{([^{}]*)\}', r'(\1 / \2)', e)

    # \sqrt[n]{x} → ⁿ√(x),  \sqrt{x} → √(x)
    e = re.sub(r'\\sqrt\[([^\]]*)\]\{([^}]*)\}', r'\1√(\2)', e)
    e = re.sub(r'\\sqrt\{([^}]*)\}',              r'√(\1)', e)

    # \begin{cases}...\end{cases}
    def _cases(m):
        rows = re.split(r'\\\\', m.group(1))
        return '{ ' + '  |  '.join(r.strip() for r in rows if r.strip()) + ' }'
    e = re.sub(r'\\begin\{cases\}(.*?)\\end\{cases\}', _cases, e, flags=re.DOTALL)

    # Other environments: just strip the tags
    e = re.sub(r'\\begin\{[^}]*\}', '', e)
    e = re.sub(r'\\end\{[^}]*\}',   '', e)

    # Double backslash (line break in align etc.) → space
    e = e.replace('\\\\', '  ')

    # Symbol substitution (longest match first via sorted order)
    for latex, uni in sorted(_SYMBOL_MAP, key=lambda x: -len(x[0])):
        e = e.replace(latex, uni)

    # Remaining \commands → strip backslash
    e = re.sub(r'\\([A-Za-z]+)', r'\1', e)

    # Super/subscripts with braces: ^{...} _{...}
    e = re.sub(r'\^\{([^}]*)\}', r'<sup>\1</sup>', e)
    e = re.sub(r'_\{([^}]*)\}',  r'<sub>\1</sub>', e)
    # Super/subscripts single char: ^x  _x
    e = re.sub(r'\^([A-Za-z0-9+\-])', r'<sup>\1</sup>', e)
    e = re.sub(r'_([A-Za-z0-9+\-])',  r'<sub>\1</sub>', e)

    # Remove remaining grouping braces
    e = e.replace('{', '').replace('}', '')

    return e.strip()


def _block_math_html(expr: str) -> str:
    inner = _latex_to_readable(expr)
    return (
        '<div style="background:#0d1117;border:1px solid #2a2b3d;'
        'border-left:3px solid #7aa2f7;border-radius:6px;'
        'padding:10px 16px;margin:8px 0;'
        "font-family:'Fira Code','Courier New',monospace;"
        'font-size:13px;color:#e2e8f0;text-align:center;'
        'line-height:1.8;">'
        + inner +
        '</div>'
    )


def _inline_math_html(expr: str) -> str:
    inner = _latex_to_readable(expr)
    return (
        '<span style="'
        "font-family:'Fira Code','Courier New',monospace;"
        'color:#e0af68;font-size:12px;background:#1a1b26;'
        'padding:0 3px;border-radius:3px;">'
        + inner +
        '</span>'
    )


# ─── Inline markdown + math ───────────────────────────────────────────────────

def _inline(line: str) -> str:
    """Apply inline formatting to an already html-escaped line."""

    # Inline math first (before * processing)
    line = re.sub(r'\$\$(.+?)\$\$', lambda m: _block_math_html(m.group(1)), line)
    line = re.sub(r'\$([^$\n]+?)\$',  lambda m: _inline_math_html(m.group(1)), line)

    # Bold + italic
    line = re.sub(r'\*\*\*(.+?)\*\*\*', r'<b><i style="color:#e0af68;">\1</i></b>', line)
    line = re.sub(r'\*\*(.+?)\*\*',     r'<b style="color:#e2e8f0;">\1</b>', line)
    line = re.sub(r'__(.+?)__',         r'<b style="color:#e2e8f0;">\1</b>', line)
    # Single * italic — avoid matching bullet markers
    line = re.sub(r'(?<![*\s])\*(?!\s)(.+?)(?<!\s)\*(?![*])',
                  r'<i style="color:#9ece6a;">\1</i>', line)

    # Inline code
    line = re.sub(
        r'`([^`]+)`',
        r'<code style="background:#1a1b26;color:#7aa2f7;padding:1px 4px;'
        r'border-radius:3px;font-family:monospace;font-size:12px;">\1</code>',
        line
    )

    # Paper citations
    line = re.sub(
        r'\[Paper[^\]]*\]',
        lambda m: (
            '<span style="background:#1a2744;color:#7aa2f7;padding:1px 5px;'
            'border-radius:3px;font-size:11px;font-weight:bold;">'
            + m.group(0) + '</span>'
        ), line
    )

    # URLs
    line = re.sub(
        r'(https?://[^\s\)\]\>\"\' ]+)',
        r'<a href="\1" style="color:#7aa2f7;text-decoration:underline;">\1</a>',
        line
    )

    return line


# ─── Block renderer ───────────────────────────────────────────────────────────

def markdown_to_html(text: str, role: str = "assistant") -> str:
    """Convert markdown + LaTeX to styled HTML for QTextBrowser."""
    lines = text.split("\n")
    parts = []
    in_code = False
    code_lang = ""
    code_lines: list = []
    i = 0

    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()

        # ── Fenced code block ────────────────────────────────────────────────
        if stripped.startswith("```"):
            if not in_code:
                in_code = True
                code_lang = stripped[3:].strip() or "text"
                code_lines = []
            else:
                in_code = False
                code_body = _html.escape("\n".join(code_lines))
                label = code_lang.upper() if code_lang != "text" else ""
                badge = (
                    f'<span style="color:#7aa2f7;font-size:10px;font-weight:bold;">{label}</span>'
                    if label else ""
                )
                parts.append(
                    f'<div style="background:#1a1b26;border:1px solid #2a2b3d;'
                    f'border-radius:6px;padding:12px;margin:8px 0;'
                    f"font-family:'Fira Code','Courier New',monospace;font-size:12px;\">"
                    f'{badge}'
                    f'<pre style="color:#a9b1d6;margin:4px 0 0 0;'
                    f'white-space:pre-wrap;word-break:break-all;">{code_body}</pre></div>'
                )
                code_lines = []
                code_lang = ""
            i += 1
            continue

        if in_code:
            code_lines.append(raw)
            i += 1
            continue

        # ── Standalone display math  $$...$$  ────────────────────────────────
        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            parts.append(_block_math_html(stripped[2:-2]))
            i += 1
            continue

        # Escape HTML for all other lines
        line = _html.escape(raw)

        # ── Headers ──────────────────────────────────────────────────────────
        if line.startswith("#### "):
            parts.append(
                f'<h4 style="color:#bb9af7;margin:14px 0 2px 0;font-size:13px;'
                f'border-bottom:1px solid #2a2b3d;padding-bottom:3px;">'
                f'{_inline(line[5:])}</h4>'
            )
            i += 1; continue
        if line.startswith("### "):
            parts.append(
                f'<h3 style="color:#7dcfff;margin:12px 0 4px 0;font-size:14px;">'
                f'{_inline(line[4:])}</h3>'
            )
            i += 1; continue
        if line.startswith("## "):
            parts.append(
                f'<h2 style="color:#7dcfff;margin:14px 0 6px 0;font-size:16px;'
                f'border-bottom:1px solid #2a2b3d;padding-bottom:4px;">'
                f'{_inline(line[3:])}</h2>'
            )
            i += 1; continue
        if line.startswith("# "):
            parts.append(
                f'<h1 style="color:#7dcfff;margin:16px 0 8px 0;font-size:18px;">'
                f'{_inline(line[2:])}</h1>'
            )
            i += 1; continue

        # ── Horizontal rule ───────────────────────────────────────────────────
        if stripped in ("---", "***", "___", "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"):
            parts.append('<hr style="border:none;border-top:1px solid #2a2b3d;margin:12px 0;">')
            i += 1; continue

        # ── Bullet list  -  or  *  ────────────────────────────────────────────
        # Match "- " or "* " at start of stripped line (not "**bold**")
        bullet_m = re.match(r'^([-*])\s(.+)', stripped)
        if bullet_m and not stripped.startswith("**"):
            indent = len(raw) - len(raw.lstrip())
            pad = indent * 4
            content = _inline(_html.escape(bullet_m.group(2)))
            parts.append(
                f'<div style="display:flex;margin:2px 0;padding-left:{8+pad}px;">'
                f'<span style="color:#7aa2f7;margin-right:8px;min-width:8px;">•</span>'
                f'<span style="color:#a9b1d6;">{content}</span></div>'
            )
            i += 1; continue

        # ── Numbered list ─────────────────────────────────────────────────────
        num_m = re.match(r'^(\d+)\.\s(.+)', stripped)
        if num_m:
            content = _inline(_html.escape(num_m.group(2)))
            parts.append(
                f'<div style="display:flex;margin:2px 0;padding-left:8px;">'
                f'<span style="color:#7aa2f7;margin-right:8px;min-width:20px;">'
                f'{num_m.group(1)}.</span>'
                f'<span style="color:#a9b1d6;">{content}</span></div>'
            )
            i += 1; continue

        # ── Empty line ────────────────────────────────────────────────────────
        if not stripped:
            parts.append('<div style="height:6px;"></div>')
            i += 1; continue

        # ── Normal paragraph ──────────────────────────────────────────────────
        parts.append(
            f'<p style="color:#a9b1d6;margin:2px 0;line-height:1.6;">{_inline(line)}</p>'
        )
        i += 1

    return "\n".join(parts)


# ─── Chat bubble wrapper ──────────────────────────────────────────────────────

def format_chat_bubble(text: str, role: str, timestamp: str = "") -> str:
    """Wrap a message in a styled chat bubble."""
    content = markdown_to_html(text, role)
    if role == "user":
        return (
            '<div style="margin:12px 0;padding:10px 14px;background:#1e2030;'
            'border-left:3px solid #7aa2f7;border-radius:0 8px 8px 0;">'
            '<div style="color:#7aa2f7;font-size:10px;font-weight:bold;'
            'margin-bottom:4px;letter-spacing:1px;">YOU</div>'
            + content + '</div>'
        )
    elif role == "system":
        return (
            '<div style="margin:8px 0;padding:8px 12px;background:#1a2b1a;'
            'border-left:3px solid #9ece6a;border-radius:0 8px 8px 0;">'
            + content + '</div>'
        )
    else:
        return (
            '<div style="margin:12px 0;padding:10px 14px;background:#16181f;'
            'border-left:3px solid #9d7cd8;border-radius:0 8px 8px 0;">'
            '<div style="color:#9d7cd8;font-size:10px;font-weight:bold;'
            'margin-bottom:4px;letter-spacing:1px;">RESEARCH AGENT</div>'
            + content + '</div>'
        )
