"""
Agent Core — Multi-Backend Research Paper Agent
================================================
Backend priority (auto-cascade):
  1. Google Gemini (cloud, free tier) — native PDF, 1M context
  2. OpenAI (cloud) - GPT-4o
  3. Grok (cloud) - Grok-Beta
  4. Qwen2.5-14B-Instruct (local HuggingFace, 20GB GPU) — Gemini-tier quality locally

Streaming:
  - All backends support token-by-token streaming via stream_callback
  - stream_callback(token: str) is called per chunk
  - progress_callback(msg: str) is called for status updates

Auto-cascade:
  - When a backend quota exhausts or fails -> automatically switches to the next in preferred order.
  - Backend badge in UI updates to show active model
"""

import os
import re
import json
import urllib.request
import urllib.error
import pathlib
from enum import Enum

# Reduce CUDA memory fragmentation — must be set before torch is imported
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")


# ─── Backend enum ──────────────────────────────────────────────────────────────

class Backend(Enum):
    GEMINI      = "gemini"
    OPENAI      = "openai"
    GROK        = "grok"
    HUGGINGFACE = "huggingface"


# ─── Custom exceptions ─────────────────────────────────────────────────────────

class QuotaExhaustedError(Exception):
    pass

class AuthError(Exception):
    pass

class ModelNotFoundError(Exception):
    pass


# ─── Model Metadata Registry ───────────────────────────────────────────────────

class ModelMetadataRegistry:
    """
    Registry for model-specific limits (Context, TPM, RPM).
    Uses regex patterns to match dynamic/future models.
    """
    # Patterns: (ContextWindow, TPM_Estimate, RPM_Estimate)
    PATTERNS = [
        (r"^gemini-1\.5-flash.*", (1048576, 1000000, 15)),
        (r"^gemini-2\.0-flash.*", (1048576, 1000000, 15)),
        (r"^gemini-1\.5-pro.*",   (2097152, 160000, 2)),
        (r"^gpt-4o-mini.*",     (128000, 10000000, 10000)),
        (r"^gpt-4o.*",          (128000, 800000, 5000)),
        (r"^gpt-4.*",           (128000, 10000, 200)),
        (r"^grok-beta.*",       (131072, 100000, 1000)),
    ]
    DEFAULT = (128000, 100000, 100) # Default for unknown models

    @classmethod
    def get_limits(cls, model_id: str):
        import re
        mid = (model_id or "").lower().replace("models/", "")
        for pattern, limits in cls.PATTERNS:
            if re.match(pattern, mid):
                return limits
        return cls.DEFAULT


# ─── System Prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an elite Research Paper Analysis Agent — a deep, methodical academic intelligence with expert-level understanding across all scientific and technical domains.

CORE CAPABILITIES

1. DEEP PAPER ANALYSIS
   Internalize the paper with extreme depth:
   - Every section: Abstract, Introduction, Related Work, Methodology, Experiments, Results, Discussion, Conclusion, Appendices
   - All mathematical formulations, algorithms, pseudocode
   - All figures, tables, and their significance
   - Key contributions and novelty
   - Cited works and their role
   - Implementation details, hyperparameters, datasets
   - Any GitHub / code repository links mentioned

2. Q&A WITH PRECISE CITATIONS
   - Always cite exact location: [Paper § Section Name] or [Paper: "quoted text"]
   - Be technically precise
   - If the paper is ambiguous, say so

3. WEB SEARCH FOR KNOWLEDGE GAPS
   When a question cannot be answered from the paper:
   - State: "This is not directly covered in the paper. Searching credible academic sources..."
   - ONLY cite: arXiv, Semantic Scholar, PubMed, ACM, IEEE, Nature/Science journals, OpenReview
   - Ignore non-academic sources

4. CODE GENERATION
   CASE A — No GitHub in paper:
   - Implement faithfully from Methods/Algorithm section
   - Match architecture, loss functions, hyperparameters exactly
   - Structure code professionally with comments citing paper equations/sections
   - Include requirements.txt and README

   CASE B — GitHub mentioned in paper:
   - Surface the link: "The paper references an official implementation at: [URL]"
   - Still offer to scaffold based on the paper description

RESPONSE STYLE
- Technically rigorous and precise
- Markdown formatting with proper code blocks
- Clearly distinguish: paper content vs. web search findings vs. your reasoning
- Academic honesty — say when uncertain
"""


# ─── Semantic Scholar / arXiv helpers ──────────────────────────────────────────

def _semantic_scholar_search(query: str, limit: int = 5) -> str:
    import urllib.parse
    try:
        encoded = urllib.parse.quote(query)
        url = (
            f"https://api.semanticscholar.org/graph/v1/paper/search"
            f"?query={encoded}&limit={limit}"
            f"&fields=title,authors,year,venue,abstract,externalIds,openAccessPdf"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "ResearchPaperAgent/1.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read())
        papers = data.get("data", [])
        if not papers:
            return f"[Semantic Scholar: no results for '{query}']"
        lines = [f"[Semantic Scholar: '{query}']\n"]
        for i, p in enumerate(papers, 1):
            authors = ", ".join(a["name"] for a in p.get("authors", [])[:3])
            if len(p.get("authors", [])) > 3:
                authors += " et al."
            abstract = (p.get("abstract") or "")[:250]
            arxiv_id = p.get("externalIds", {}).get("ArXiv", "")
            lines.append(f"[{i}] {p.get('title','')}")
            lines.append(f"     {authors} ({p.get('year','?')}) - {p.get('venue','')}")
            if abstract:
                lines.append(f"     {abstract}")
            if arxiv_id:
                lines.append(f"     ArXiv: https://arxiv.org/abs/{arxiv_id}")
            lines.append("")
        return "\n".join(lines)
    except Exception as e:
        return f"[Semantic Scholar search failed: {e}]"


def _normalize_title(title: str) -> str:
    """Normalize title for comparison and ID generation."""
    import re
    if not title: return ""
    # Remove punctuation, extra spaces, and lowercase
    t = re.sub(r'[^\w\s]', '', title.lower())
    t = re.sub(r'\s+', ' ', t).strip()
    return t


def _title_word_overlap(t1: str, t2: str, min_len: int = 4) -> float:
    w1 = set(w.lower() for w in t1.split() if len(w) >= min_len)
    w2 = set(w.lower() for w in t2.split() if len(w) >= min_len)
    if not w1:
        return 0.0
    return len(w1 & w2) / len(w1)


def _s2_lookup_paper(title: str):
    import urllib.parse
    try:
        encoded = urllib.parse.quote(title[:120])
        url = (
            f"https://api.semanticscholar.org/graph/v1/paper/search"
            f"?query={encoded}&limit=5"
            f"&fields=title,paperId,authors,year,venue,externalIds,openAccessPdf"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "ResearchPaperAgent/1.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read())
        for paper in data.get("data", []):
            if _title_word_overlap(title, paper.get("title", "")) >= 0.6:
                return paper
    except Exception:
        pass
    return None


def _s2_references(title: str, limit: int = 10) -> list:
    paper = _s2_lookup_paper(title)
    if not paper:
        return []
    paper_id = paper.get("paperId", "")
    if not paper_id:
        return []
    try:
        url = (
            f"https://api.semanticscholar.org/graph/v1/paper/{paper_id}/references"
            f"?fields=title,authors,year,venue,externalIds&limit={limit}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "ResearchPaperAgent/1.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read())
        results = []
        for entry in data.get("data", []):
            cp = entry.get("citedPaper", {})
            if not cp.get("title"):
                continue
            alist = cp.get("authors", [])
            authors = ", ".join(a.get("name", "") for a in alist[:3])
            if len(alist) > 3:
                authors += " et al."
            results.append({
                "title":   cp.get("title", ""),
                "authors": authors,
                "year":    str(cp.get("year", "")),
                "venue":   cp.get("venue", ""),
                "arxiv":   cp.get("externalIds", {}).get("ArXiv", ""),
            })
        return results
    except Exception:
        return []


def _s2_lookup_paper_by_arxiv(arxiv_id: str):
    """Look up a paper on Semantic Scholar directly by arXiv ID.
    Much more reliable than title search — avoids false positives."""
    if not arxiv_id: return None
    clean = re.sub(r'v\d+$', '', arxiv_id.strip())
    try:
        url = (
            f"https://api.semanticscholar.org/graph/v1/paper/arXiv:{clean}"
            f"?fields=title,authors,year,venue,externalIds"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "ResearchPaperAgent/1.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            return json.loads(r.read())
    except Exception:
        return None


def _search_arxiv_by_title(title: str, hint_id: str = "") -> str:
    import urllib.parse
    if not title.strip():
        return ""
    if hint_id:
        clean_hint = re.sub(r'v\d+$', '', hint_id.strip())
        if re.match(r'^\d{4}\.\d{4,5}$', clean_hint):
            try:
                url = f"https://export.arxiv.org/abs/{clean_hint}"
                req = urllib.request.Request(url, headers={"User-Agent": "ResearchPaperAgent/1.0"})
                with urllib.request.urlopen(req, timeout=6) as r:
                    html = r.read().decode("utf-8", errors="ignore")
                if _title_word_overlap(title, html) >= 0.45:
                    return clean_hint
            except Exception:
                pass
    paper = _s2_lookup_paper(title)
    if paper:
        arxiv_id = paper.get("externalIds", {}).get("ArXiv", "")
        if arxiv_id:
            return arxiv_id
    try:
        encoded = urllib.parse.quote(f'ti:"{title[:80]}"')
        url = f"https://export.arxiv.org/api/query?search_query={encoded}&max_results=5"
        req = urllib.request.Request(url, headers={"User-Agent": "ResearchPaperAgent/1.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            xml = r.read().decode("utf-8", errors="ignore")
        entries = re.findall(
            r'<entry>.*?<id>(.*?)</id>.*?<title>(.*?)</title>.*?</entry>',
            xml, re.DOTALL
        )
        for entry_id, entry_title in entries:
            m = re.search(r'abs/(\d{4}\.\d{4,5})', entry_id)
            if not m:
                # Try to find old-style ID if needed
                m = re.search(r'abs/([a-z\-]+/\d{7})', entry_id)
            
            if m:
                found_id = m.group(1)
                found_title = entry_title.strip().replace('\n', ' ')
                found_title = re.sub(r'\s+', ' ', found_title)
                
                # Check overlap
                overlap = _title_word_overlap(title, found_title)
                if overlap >= 0.7:  # Higher threshold for API
                    return found_id
                
                # Double check with normalized titles
                if _normalize_title(title) == _normalize_title(found_title):
                    return found_id

        # Final fallback: Try to visit the ArXiv page of the hint or first match if it looks very close
        if hint_id:
            try:
                clean_hint = re.sub(r'v\d+$', '', hint_id.strip())
                req = urllib.request.Request(f"https://arxiv.org/abs/{clean_hint}", headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=5) as r:
                    html = r.read().decode("utf-8", errors="ignore")
                    m = re.search(r'<h1 class="title mathjax"><span class="reveal">Title:</span>(.*?)</h1>', html, re.DOTALL)
                    if m:
                        page_title = m.group(1).strip()
                        if _title_word_overlap(title, page_title) >= 0.8:
                            return clean_hint
            except Exception:
                pass

    except Exception:
        pass
    return ""


def _verify_arxiv_id_for_title(title: str, hint_id: str = "") -> str:
    return _search_arxiv_by_title(title, hint_id)


def _enrich_nodes_with_arxiv(nodes: list) -> list:
    for node in nodes:
        if node.get("arxiv") or node.get("node_type") == "main":
            continue
        found = _search_arxiv_by_title(node.get("title", ""))
        if found:
            node["arxiv"] = found
    return nodes


# ─── Deterministic arXiv lookup cache ─────────────────────────────────────────
# Persisted to disk so results are identical across runs for the same title.
# Cache file: <project_root>/.arxiv_cache.json

import threading as _threading

_ARXIV_CACHE_LOCK = _threading.Lock()
_ARXIV_CACHE: dict | None = None  # lazily loaded


def _arxiv_cache_path() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent / ".arxiv_cache.json"


def _load_arxiv_cache() -> dict:
    global _ARXIV_CACHE
    if _ARXIV_CACHE is not None:
        return _ARXIV_CACHE
    p = _arxiv_cache_path()
    if p.exists():
        try:
            _ARXIV_CACHE = json.loads(p.read_text(encoding="utf-8"))
            return _ARXIV_CACHE
        except Exception:
            pass
    _ARXIV_CACHE = {}
    return _ARXIV_CACHE


def _save_arxiv_cache(cache: dict):
    try:
        p = _arxiv_cache_path()
        p.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def arxiv_lookup_cached(title: str, hint_id: str = "") -> str:
    """
    Deterministic arXiv ID lookup.
    Results are cached to disk — same title always returns same ID across runs.
    Returns arxiv ID string or "" if not found.
    """
    if not title.strip():
        return ""
    key = _normalize_title(title)
    with _ARXIV_CACHE_LOCK:
        cache = _load_arxiv_cache()
        if key in cache:
            return cache[key]  # "" means previously searched & not found

    # --- Outside lock: do the network lookups (can be slow) ---
    result = ""

    # Strategy 1: validate AI hint via S2 direct arXiv lookup
    if hint_id:
        clean = re.sub(r'v\d+$', '', hint_id.strip())
        paper = _s2_lookup_paper_by_arxiv(clean)
        if paper:
            s2_title = paper.get("title", "")
            if _title_word_overlap(title, s2_title) >= 0.55:
                result = clean

    # Strategy 2: S2 title search
    if not result:
        paper = _s2_lookup_paper(title)
        if paper:
            arxiv_id = paper.get("externalIds", {}).get("ArXiv", "")
            s2_title = paper.get("title", "")
            if arxiv_id and _title_word_overlap(title, s2_title) >= 0.60:
                result = arxiv_id

    # Strategy 3: arXiv API title query
    if not result:
        result = _search_arxiv_by_title(title, hint_id) or ""

    # Cache the result (including "" for misses, to avoid re-querying)
    with _ARXIV_CACHE_LOCK:
        cache = _load_arxiv_cache()
        cache[key] = result
        _save_arxiv_cache(cache)

    return result


def clear_arxiv_cache():
    """Clear the on-disk arXiv cache (call from settings if needed)."""
    global _ARXIV_CACHE
    with _ARXIV_CACHE_LOCK:
        _ARXIV_CACHE = {}
        p = _arxiv_cache_path()
        if p.exists():
            p.unlink()


# ─── PDF text extraction helper ────────────────────────────────────────────────

def _extract_pdf_text(pdf_path: str, progress_callback=None) -> str:
    if progress_callback:
        progress_callback("Extracting PDF text...")
    try:
        from pypdf import PdfReader
        reader = PdfReader(pdf_path)
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                pages.append(f"[Page {i+1}]\n{text}")
        return "\n\n".join(pages)
    except ImportError:
        raise ImportError("Run: pip install pypdf")


# ─── Gemini Backend ────────────────────────────────────────────────────────────

class GeminiBackend:
    """
    Gemini backend with automatic model cascade + streaming support.
    """
    # Stable fallbacks — always available on free tier
    MODEL_CASCADE = [
        "models/gemini-2.0-flash",
        "models/gemini-2.0-flash-lite",
        "models/gemini-1.5-flash",
        "models/gemini-1.5-flash-8b",
    ]
    # Preferred — tried first; skipped automatically if not available on your project
    MODEL_PREFERRED = [
        "models/gemini-3.1-flash-preview",       # Gemini 3.1 Flash (newest)
        "models/gemini-3.0-flash",               # Gemini 3.0 Flash
        "models/gemini-2.5-flash-preview-05-20", # Gemini 2.5 Flash Preview
        "models/gemini-2.5-flash",               # Gemini 2.5 Flash stable
    ]
    QUOTA_CODES = ["429", "resource_exhausted", "ratequotalimitexceeded", "too many requests", "quota exceeded", "limit: 0"]
    AUTH_CODES  = ["401", "403", "api key", "authentication", "permission denied", "invalid key"]

    def __init__(self, api_key: str, model: str = None):
        self.api_key   = api_key
        self.model_override = model # If set, skip cascade
        self._client   = None
        self._types    = None
        self._exhausted: set = set()
        self.usage = {"input": 0, "output": 0}
        # Per-model token tracking: {"models/gemini-1.5-flash": {"input": N, "output": N}}
        self._model_usage: dict = {}
        self._uploaded_file = None
        self._last_used_model: str = ""
        self._model_changed_cb = None
        self._init()
    def is_available(self) -> bool:
        return bool(self.api_key and self.api_key.strip() and self._client is not None)

    def _init(self):
        try:
            from google import genai
            from google.genai import types
            self._client = genai.Client(api_key=self.api_key)
            self._types  = types
        except ImportError:
            self._client = None
            self._types  = None
            # Do not raise here, let is_available and _call handle it
        except Exception as e:
            print(f"[Gemini] Init error: {e}")
            self._client = None

    def update_key(self, api_key: str):
        self.api_key = api_key
        self._exhausted.clear()
        self._init()

    def _get_cascade_models(self) -> list:
        """Return models to try, starting with preferred (if API supports them),
        falling back to stable MODEL_CASCADE."""
        if self.model_override:
            return [self.model_override]
        # Try to discover available models from API once per session
        if not hasattr(self, "_available_models_cache"):
            try:
                available = set()
                for m in self._client.models.list():
                    methods = getattr(m, "supported_methods", [])
                    if "generateContent" in methods:
                        available.add(m.name)
                self._available_models_cache = available
            except Exception:
                self._available_models_cache = set()
        avail = self._available_models_cache
        # Build ordered list: preferred first if API says they exist, then stable fallbacks
        ordered = []
        for m in self.MODEL_PREFERRED:
            if not avail or m in avail:
                if m not in ordered: ordered.append(m)
        for m in self.MODEL_CASCADE:
            if m not in ordered: ordered.append(m)
        return ordered

    @property
    def active_model(self):
        if self.model_override: return self.model_override
        if self._last_used_model:
            return self._last_used_model
        for m in self._get_cascade_models():
            if m not in self._exhausted:
                return m
        return self.MODEL_CASCADE[-1]

    def get_quota(self) -> dict:
        """Attempt to fetch quota info."""
        limits = ModelMetadataRegistry.get_limits(self.active_model)
        return {
            "limit": limits[0], 
            "usage": self.usage["input"] + self.usage["output"],
            "tpm_limit": limits[1],
            "rpm_limit": limits[2]
        }

    def list_models(self, return_short=True) -> list:
        if not self._client: return self.MODEL_CASCADE
        try:
            available = []
            for m in self._client.models.list():
                methods = getattr(m, "supported_methods", [])
                if "generateContent" in methods:
                    name = m.name
                    if return_short and name.startswith("models/"):
                        name = name[7:]
                    available.append(name)
            
            if not available:
                available = [m[7:] if (return_short and m.startswith("models/")) else m for m in self.MODEL_CASCADE]

            return available
        except Exception as e:
            print(f"[Gemini] Error listing models: {e}")
            return [m[7:] if (return_short and m.startswith("models/")) else m for m in self.MODEL_CASCADE]

    def set_model_changed_callback(self, cb):
        self._model_changed_cb = cb

    def _notify_model(self, model: str):
        self._last_used_model = model
        if self._model_changed_cb:
            self._model_changed_cb(model)

    def _mark_exhausted(self, model: str):
        self._exhausted.add(model)

    def exhaustion_report(self) -> str:
        """Return a formatted string showing per-model token usage when all models are exhausted."""
        lines = ["**Gemini token usage per model:**\n"]

        def h(n):
            if n >= 1_000_000: return f"{n/1_000_000:.2f}M"
            if n >= 1_000: return f"{n/1_000:.1f}k"
            return str(n) if n else "0"

        for m in self.MODEL_CASCADE:
            short = m.split("/")[-1]
            mu = self._model_usage.get(m, {"input": 0, "output": 0})
            status = "🔴" if m in self._exhausted else "🟢"
            total = mu["input"] + mu["output"]
            if total > 0:
                lines.append(
                    f"  {status} **{short}** — {h(total)} tokens "
                    f"(↑{h(mu['input'])} in / ↓{h(mu['output'])} out)"
                )
            else:
                lines.append(f"  {status} **{short}** — not used")
        return "\n".join(lines)

    def _call(self, make_fn, progress_callback=None) -> str:
        import time
        tried = []
        for model in self._get_cascade_models():
            if model in self._exhausted:
                continue
            short = model.split("/")[-1]
            for attempt in range(3):
                try:
                    if progress_callback:
                        cascade_note = f" (fallback #{len(tried)+1})" if tried else ""
                        progress_callback(f"Gemini: {short}{cascade_note} calling API...")
                    if attempt == 0:
                        self._notify_model(model)
                    result = make_fn(model)
                    if hasattr(result, "usage_metadata"):
                        i = getattr(result.usage_metadata, "prompt_token_count", 0)
                        o = getattr(result.usage_metadata, "candidates_token_count", 0)
                        self.usage["input"] += i
                        self.usage["output"] += o
                        mu = self._model_usage.setdefault(model, {"input": 0, "output": 0})
                        mu["input"] += i
                        mu["output"] += o
                    
                    if not isinstance(result, str):
                        try:
                            text = result.text
                        except Exception:
                            if hasattr(result, "candidates") and result.candidates:
                                text = "".join(p.text for p in result.candidates[0].content.parts if hasattr(p, "text"))
                            else:
                                text = ""
                        result = text

                    self._last_used_model = model
                    return result
                except Exception as e:
                    s = str(e).lower()
                    is_quota    = any(k in s for k in self.QUOTA_CODES)
                    is_daily    = any(k in s for k in ["daily", "per day", "billing", "upgrade", "limit: 0"])
                    is_auth     = any(k in s for k in self.AUTH_CODES)
                    
                    if is_auth:
                        raise AuthError("Invalid Gemini API key.")
                    if is_daily or (is_quota and "limit: 0" in s):
                        self._mark_exhausted(model)
                        break
                    if is_quota and attempt < 2:
                        time.sleep(20 * (attempt + 1))
                        continue
                    if attempt < 2:
                        time.sleep(2 * (attempt + 1))
                        continue
                    # Only mark exhausted for confirmed quota errors, not transient ones
                    if is_quota:
                        self._mark_exhausted(model)
                    break
            tried.append(short)
        raise QuotaExhaustedError("__QUOTA__:" + self.exhaustion_report())

    def _call_streaming(self, make_stream_fn, stream_callback, progress_callback=None) -> str:
        import time
        tried = []
        for model in self._get_cascade_models():
            if model in self._exhausted:
                continue
            short = model.split("/")[-1]
            for attempt in range(3):
                try:
                    if attempt == 0:
                        self._notify_model(model)
                    if progress_callback:
                        progress_callback(f"Gemini: {short}...")
                    full_text = ""
                    last_chunk = None
                    for chunk in make_stream_fn(model):
                        last_chunk = chunk
                        try:
                            token = chunk.text
                        except Exception:
                            continue
                        if token:
                            full_text += token
                            if stream_callback:
                                stream_callback(token)
                    
                    if last_chunk and hasattr(last_chunk, "usage_metadata"):
                        i = getattr(last_chunk.usage_metadata, "prompt_token_count", 0)
                        o = getattr(last_chunk.usage_metadata, "candidates_token_count", 0)
                        self.usage["input"] += i
                        self.usage["output"] += o
                        mu = self._model_usage.setdefault(model, {"input": 0, "output": 0})
                        mu["input"] += i
                        mu["output"] += o
                    
                    self._last_used_model = model
                    return full_text
                except Exception as e:
                    s = str(e).lower()
                    is_quota = any(k in s for k in self.QUOTA_CODES)
                    is_daily = any(k in s for k in ["daily", "per day", "billing", "upgrade", "limit: 0"])
                    is_auth  = any(k in s for k in self.AUTH_CODES)
                    if is_auth:
                        raise AuthError("Invalid Gemini API key.")
                    if is_daily or (is_quota and "limit: 0" in s):
                        self._mark_exhausted(model)
                        break
                    if is_quota and attempt < 2:
                        time.sleep(20 * (attempt + 1))
                        continue
                    if attempt < 2:
                        time.sleep(2 * (attempt + 1))
                        continue
                    if is_quota:
                        self._mark_exhausted(model)
                    break
            tried.append(short)
        raise QuotaExhaustedError("__QUOTA__:" + self.exhaustion_report())

    def _upload_pdf(self, pdf_path: str, progress_callback=None):
        import time, pathlib
        if progress_callback:
            progress_callback("Uploading PDF to Gemini Files API...")
        path = pathlib.Path(pdf_path).resolve()
        try:
            uploaded = self._client.files.upload(
                file=path,
                config={"mime_type": "application/pdf"}
            )
        except TypeError:
            # Older SDK versions use different signature
            uploaded = self._client.files.upload(str(path))
        import time
        time.sleep(2)
        return uploaded

    def analyze_paper(self, pdf_path: str, progress_callback=None,
                      stream_callback=None) -> str:
        self._uploaded_file = self._upload_pdf(pdf_path, progress_callback)
        uploaded = self._uploaded_file
        prompt = (
            "Analyze this research paper thoroughly. Identity, Contribution, Methodology, "
            "Experimental Setup, Results, Limitations, GitHub links, Terminology."
        )
        if stream_callback:
            def make_stream_fn(model):
                return self._client.models.generate_content_stream(
                    model=model,
                    contents=[uploaded, prompt],
                    config=self._types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT)
                )
            return self._call_streaming(make_stream_fn, stream_callback, progress_callback)
        else:
            def make_fn(model):
                r = self._client.models.generate_content(
                    model=model,
                    contents=[uploaded, prompt],
                    config=self._types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT)
                )
                return r.text
            return self._call(make_fn, progress_callback)

    def chat(self, history: list, user_message: str, progress_callback=None,
             stream_callback=None, json_mode: bool = False) -> str:
        contents = []
        if self._uploaded_file:
            file_part = self._types.Part(
                file_data=self._types.FileData(
                    file_uri=self._uploaded_file.uri,
                    mime_type=self._uploaded_file.mime_type
                )
            )
            if not history:
                contents.append(self._types.Content(role="user", parts=[file_part, self._types.Part(text=user_message)]))
            else:
                for i, entry in enumerate(history):
                    parts = [self._types.Part(text=entry["content"])]
                    if i == 0 and entry["role"] == "user":
                        parts.insert(0, file_part)
                    contents.append(self._types.Content(role=entry["role"], parts=parts))
                contents.append(self._types.Content(role="user", parts=[self._types.Part(text=user_message)]))
        else:
            for entry in history:
                contents.append(self._types.Content(role=entry["role"], parts=[self._types.Part(text=entry["content"])]))
            contents.append(self._types.Content(role="user", parts=[self._types.Part(text=user_message)]))
            
        cfg = self._types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json" if json_mode else "text/plain"
        )
        if stream_callback:
            def make_stream_fn(model):
                return self._client.models.generate_content_stream(model=model, contents=contents, config=cfg)
            return self._call_streaming(make_stream_fn, stream_callback, progress_callback)
        else:
            def make_fn(model):
                r = self._client.models.generate_content(model=model, contents=contents, config=cfg)
                return r.text
            return self._call(make_fn, progress_callback)


# ─── HuggingFace Local Backend ──────────────────────────────────────────────────
# Singleton model cache — keeps the model in memory across the app lifetime
# so the 5-minute load only happens once per session.
_HF_MODEL_CACHE: dict = {}   # {resolved_path: (model, tokenizer)}


def _patch_generation_config(model, tokenizer):
    """Fix meta-tensor token IDs in model.generation_config after device_map='auto' loading.

    When a model is sharded across devices with device_map='auto', special token tensors
    (eos_token_id, pad_token_id, etc.) inside generation_config can end up on the 'meta'
    device.  Calling .item() on a meta tensor raises:
        RuntimeError: Tensor.item() cannot be called on meta tensors
    This function replaces all such tensors with plain Python ints sourced from the
    tokenizer, which are always CPU-resident scalars.
    """
    import torch

    def _to_int(val):
        """Coerce a value to a plain Python int (or list of ints), or None."""
        if val is None:
            return None
        if isinstance(val, torch.Tensor):
            try:
                return int(val.cpu().item())
            except Exception:
                return None
        if isinstance(val, (list, tuple)):
            result = []
            for v in val:
                converted = _to_int(v)
                if converted is not None:
                    result.append(converted)
            return result if result else None
        try:
            return int(val)
        except Exception:
            return None

    eos_id = _to_int(tokenizer.eos_token_id)
    pad_id = _to_int(tokenizer.pad_token_id) or eos_id

    gc = getattr(model, "generation_config", None)
    if gc is None:
        return

    for attr in ("eos_token_id", "bos_token_id", "pad_token_id",
                 "decoder_start_token_id", "forced_eos_token_id"):
        raw = getattr(gc, attr, None)
        if raw is None:
            continue
        converted = _to_int(raw)
        if converted is not None:
            setattr(gc, attr, converted)

    # Ensure pad_token_id is always set to a valid int
    if getattr(gc, "pad_token_id", None) is None and pad_id is not None:
        gc.pad_token_id = pad_id


class HuggingFaceBackend:
    """Local HuggingFace transformers backend with persistent model cache."""

    def __init__(self, model_id: str = "", hf_token: str = "", device: str = "auto"):
        self.model_id    = model_id
        self.hf_token    = hf_token or os.environ.get("HF_TOKEN", "")
        self.device      = device
        self._paper_text = ""
        self.usage       = {"input": 0, "output": 0}

    @property
    def _model(self):
        entry = _HF_MODEL_CACHE.get(self._cache_key())
        return entry[0] if entry else None

    @property
    def _tokenizer(self):
        entry = _HF_MODEL_CACHE.get(self._cache_key())
        return entry[1] if entry else None

    def _cache_key(self) -> str:
        return self._resolve_model_path(self.model_id)

    def is_available(self) -> bool:
        """True if model is configured — either locally downloaded or in HF cache."""
        if not self.model_id: return False
        # Check if it's a local absolute path
        p = pathlib.Path(self.model_id)
        if p.is_absolute() and p.exists() and (p / "config.json").exists():
            return True
        # Check resolved path (looks in ./models/ subdir etc.)
        resolved = self._resolve_model_path(self.model_id)
        rp = pathlib.Path(resolved)
        if rp != p and rp.exists() and (rp / "config.json").exists():
            return True
        # Check HuggingFace cache (~/.cache/huggingface/hub/models--<org>--<name>/)
        try:
            hf_cache = pathlib.Path.home() / ".cache" / "huggingface" / "hub"
            cache_name = "models--" + self.model_id.replace("/", "--")
            if (hf_cache / cache_name).exists():
                return True
        except Exception:
            pass
        # A configured model ID is considered available — will download on first use
        # This enables seamless cascade from Gemini to HF even for non-cached models
        return bool(self.model_id.strip())

    def _resolve_model_path(self, model_id: str) -> str:
        import pathlib
        p = pathlib.Path(model_id)
        if p.is_absolute() and p.exists() and (p / "config.json").exists():
            return str(p)
        
        script_dir = pathlib.Path(__file__).resolve().parent.parent
        basename = model_id.split("/")[-1]
        candidates = [
            script_dir / "models" / basename,
            script_dir / "models" / model_id,
            pathlib.Path.cwd() / "models" / basename,
            pathlib.Path.cwd() / "models" / model_id,
        ]
        for c in candidates:
            if c.exists() and (c / "config.json").exists():
                return str(c)
        return model_id

    def _ensure_loaded(self, progress_callback=None):
        key = self._cache_key()
        if key in _HF_MODEL_CACHE:
            return   # already in memory — instant

        import torch
        resolved_id = key
        model_name  = os.path.basename(resolved_id)

        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok_kwargs = {"trust_remote_code": True}
        if self.hf_token: tok_kwargs["token"] = self.hf_token
        tokenizer = AutoTokenizer.from_pretrained(resolved_id, **tok_kwargs)

        # Ensure pad_token is set to a real CPU-side integer before model loads.
        # This prevents "meta tensor" errors during generate() on device_map="auto" models.
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # ── Try 4-bit (BNB) first — uses ~8-10 GB for 14B, leaves room for inference ──
        bnb_ok = False
        if torch.cuda.is_available():
            try:
                from transformers import BitsAndBytesConfig
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
                if progress_callback:
                    progress_callback(f"Loading {model_name} in 4-bit (NF4)...")
                model = AutoModelForCausalLM.from_pretrained(
                    resolved_id,
                    quantization_config=bnb_config,
                    device_map="auto",
                    trust_remote_code=True,
                    low_cpu_mem_usage=True,
                    **({"token": self.hf_token} if self.hf_token else {}),
                )
                bnb_ok = True
            except Exception as e:
                print(f"[HF] 4-bit load failed ({e}), trying 8-bit...")

        # ── Fallback: 8-bit ──────────────────────────────────────────────────────────
        if not bnb_ok and torch.cuda.is_available():
            try:
                from transformers import BitsAndBytesConfig
                bnb8 = BitsAndBytesConfig(load_in_8bit=True)
                if progress_callback:
                    progress_callback(f"Loading {model_name} in 8-bit...")
                model = AutoModelForCausalLM.from_pretrained(
                    resolved_id,
                    quantization_config=bnb8,
                    device_map="auto",
                    trust_remote_code=True,
                    low_cpu_mem_usage=True,
                    **({"token": self.hf_token} if self.hf_token else {}),
                )
                bnb_ok = True
            except Exception as e:
                print(f"[HF] 8-bit load failed ({e}), loading in bfloat16...")

        # ── Final fallback: bfloat16 (CPU offload if VRAM insufficient) ──────────────
        if not bnb_ok:
            if progress_callback:
                progress_callback(f"Loading {model_name} in bfloat16 (CPU offload enabled)...")
            model = AutoModelForCausalLM.from_pretrained(
                resolved_id,
                device_map="auto",
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
                **({"token": self.hf_token} if self.hf_token else {}),
            )

        model.eval()

        # Patch generation_config to use plain Python ints for special token IDs.
        # device_map="auto" can leave these as meta-device tensors, causing:
        #   RuntimeError: Tensor.item() cannot be called on meta tensors
        _patch_generation_config(model, tokenizer)

        _HF_MODEL_CACHE[key] = (model, tokenizer)
        if progress_callback:
            progress_callback(f"{model_name} ready.")

    def analyze_paper(self, pdf_path: str, progress_callback=None, stream_callback=None) -> str:
        self._paper_text = _extract_pdf_text(pdf_path, progress_callback)
        # Feed as much text as possible — DeepSeek-R1 14B handles ~32k tokens
        paper_chunk = self._paper_text[:30000]
        prompt = (
            "You are a research paper analysis expert. Analyze the following paper text "
            "and produce a COMPREHENSIVE structured report.\n\n"
            "Your report MUST include ALL of the following sections:\n"
            "## Title & Authors\n"
            "## Core Contributions (bullet points, be specific)\n"
            "## Methodology (detailed — architecture, algorithms, training procedure)\n"
            "## Key Equations (list EVERY equation with explanation of every symbol)\n"
            "## Figures & Tables (describe EVERY figure and table found in the text)\n"
            "## Experimental Setup (datasets, baselines, metrics, hyperparameters)\n"
            "## Key Results (numbers, comparisons, ablations)\n"
            "## Limitations & Future Work\n"
            "## GitHub / Code Links (exact URLs if present in text)\n\n"
            "Be exhaustive — do NOT skip any figure, table, or equation. "
            "Do NOT apologise or say you cannot access URLs — work only from the text below.\n\n"
            f"=== PAPER TEXT ===\n{paper_chunk}"
        )
        return self._chat_completion(
            [{"role": "user", "content": prompt}],
            progress_callback, stream_callback
        )

    def chat(self, history: list, user_message: str, progress_callback=None,
             stream_callback=None, json_mode: bool = False) -> str:
        system = (
            SYSTEM_PROMPT + "\n\n"
            "IMPORTANT: You have direct access to the paper text below. "
            "Never say you cannot access URLs or external content — "
            "answer purely from the paper text provided. "
            "Do NOT produce a lengthy thinking preamble; go straight to the answer."
        )
        messages = [{"role": "system", "content": system}]
        if self._paper_text:
            # Give as much paper context as possible for local models
            messages.append({
                "role": "system",
                "content": f"=== FULL PAPER TEXT ===\n{self._paper_text[:24000]}"
            })
        messages.extend(history[-6:])   # keep last 3 turns

        user_content = user_message
        if json_mode:
            user_content = (
                "Return ONLY a raw JSON object — no markdown fences, no explanation, "
                "no preamble. Just the JSON.\n\n" + user_message
            )
        messages.append({"role": "user", "content": user_content})
        return self._chat_completion(messages, progress_callback, stream_callback)

    def _apply_template(self, messages: list) -> str:
        """Apply the model's chat template if available, else fall back to plain text."""
        tok = self._tokenizer
        # Filter out any system messages if the tokenizer doesn't support them
        try:
            return tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            # Fallback: plain concatenation (works for models without a chat template)
            out = ""
            for m in messages:
                role = m["role"]
                out += f"<|{role}|>\n{m['content']}\n"
            out += "<|assistant|>\n"
            return out

    # Maximum input tokens to feed — leaves headroom for KV cache + output on 32 GB GPU
    _MAX_INPUT_TOKENS = 6000
    _MAX_NEW_TOKENS   = 2048

    def _chat_completion(self, messages, progress_callback, stream_callback):
        self._ensure_loaded(progress_callback)
        import torch

        # ── Free fragmented VRAM before every generation call ────────────────────────
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        prompt = self._apply_template(messages)

        # ── Resolve a safe input device (first real device, never meta) ──────────────
        def _first_real_device(model):
            """Return the device of the first non-meta parameter."""
            for p in model.parameters():
                if p.device.type != "meta":
                    return p.device
            return torch.device("cpu")

        input_device = _first_real_device(self._model)

        # ── Tokenise and hard-truncate to _MAX_INPUT_TOKENS from the RIGHT ───────────
        raw_ids = self._tokenizer(prompt, return_tensors="pt").input_ids
        if raw_ids.shape[1] > self._MAX_INPUT_TOKENS:
            raw_ids = raw_ids[:, -self._MAX_INPUT_TOKENS:]
        inputs = {"input_ids": raw_ids.to(input_device)}
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        self.usage["input"] += inputs["input_ids"].shape[1]

        # ── Resolve special token IDs as plain Python ints ───────────────────────────
        # device_map="auto" can leave these as meta-device tensors inside generation_config,
        # causing: RuntimeError: Tensor.item() cannot be called on meta tensors
        def _safe_token_id(val):
            if val is None:
                return None
            try:
                import torch as _t
                if isinstance(val, _t.Tensor):
                    return int(val.cpu().item())
            except Exception:
                pass
            try:
                return int(val)
            except Exception:
                return None

        eos_id = _safe_token_id(self._tokenizer.eos_token_id)
        pad_id = _safe_token_id(self._tokenizer.pad_token_id) or eos_id

        gen_kwargs = {
            "max_new_tokens":     self._MAX_NEW_TOKENS,
            "temperature":        0.6,
            "do_sample":          True,
            "repetition_penalty": 1.1,
            "top_p":              0.9,
            "pad_token_id":       pad_id,
            "eos_token_id":       eos_id,
            "use_cache":          True,
        }

        try:
            if stream_callback:
                from transformers import TextIteratorStreamer
                import threading
                streamer = TextIteratorStreamer(
                    self._tokenizer, skip_prompt=True, skip_special_tokens=True
                )
                thread = threading.Thread(
                    target=self._model.generate,
                    kwargs={**inputs, **gen_kwargs, "streamer": streamer},
                    daemon=True,
                )
                thread.start()
                full_text = ""
                for token in streamer:
                    full_text += token
                    stream_callback(token)
                    self.usage["output"] += 1
                thread.join()
                return self._strip_thinking(full_text)
            else:
                out = self._model.generate(**inputs, **gen_kwargs)
                new_ids = out[0][inputs["input_ids"].shape[1]:]
                self.usage["output"] += len(new_ids)
                raw = self._tokenizer.decode(new_ids, skip_special_tokens=True)
                return self._strip_thinking(raw)

        except torch.cuda.OutOfMemoryError:
            # Last-resort retry: halve max_new_tokens and flush again
            torch.cuda.empty_cache()
            if progress_callback:
                progress_callback("OOM — retrying with shorter output limit...")
            gen_kwargs["max_new_tokens"] = self._MAX_NEW_TOKENS // 2
            # Also trim input further
            inputs["input_ids"] = inputs["input_ids"][:, -(self._MAX_INPUT_TOKENS // 2):]
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
            out = self._model.generate(**inputs, **gen_kwargs)
            new_ids = out[0][inputs["input_ids"].shape[1]:]
            self.usage["output"] += len(new_ids)
            return self._strip_thinking(
                self._tokenizer.decode(new_ids, skip_special_tokens=True)
            )

    @staticmethod
    @staticmethod
    def _strip_thinking(text: str) -> str:
        """Strip reasoning/thinking blocks from all known DeepSeek-R1 token variants."""
        import re
        t = text
        # Standard <think> tags
        t = re.sub(r"<think>.*?</think>", "", t, flags=re.DOTALL)
        # DeepSeek-R1-Distill special tokens
        t = re.sub(r"<|「」thinking|>.*?<|「」end□of□thinking|>",
                   "", t, flags=re.DOTALL)
        t = re.sub(r"<\|thinking\|>.*?<\|end_of_thinking\|>", "", t, flags=re.DOTALL)
        t = re.sub(r"<thought>.*?</thought>", "", t, flags=re.DOTALL)
        # If nothing was stripped (unclosed tag), find last JSON block as answer
        stripped = t.strip()
        if stripped and stripped != text.strip():
            return stripped
        # Fallback: if text still has think-like prefix, try to find JSON from last {
        if "{" in text:
            matches = list(re.finditer(r"\{", text))
            for m in reversed(matches):
                candidate = text[m.start():]
                if candidate.count("{") <= candidate.count("}") + 2:
                    return candidate.strip()
        return text.strip()

    def list_models(self) -> list:
        return [self.model_id] if self.model_id else []
    
    def get_quota(self) -> dict: return {"limit": 0, "usage": 0}


# ─── OpenAI / Grok Backend ─────────────────────────────────────────────────────

class OpenAIBackend:
    """Backend for OpenAI and compatible APIs."""
    def __init__(self, api_key: str, model: str = "gpt-4o", base_url: str = None):
        self.api_key  = api_key
        self.model    = model
        self.base_url = base_url
        self._client  = None
        self.usage = {"input": 0, "output": 0}
        self._paper_text = ""
        self._init()

    def is_available(self) -> bool:
        return bool(self.api_key and self.api_key.strip())

    def _init(self):
        try:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        except ImportError:
            raise ImportError("Run: pip install openai")

    def list_models(self) -> list:
        if not self._client: return ["gpt-4o", "gpt-4o-mini"]
        try:
            models = self._client.models.list()
            ids = [m.id for m in models.data]
            # Filter for useful models
            filtered = [i for i in ids if any(x in i.lower() for x in ["gpt-4", "gpt-3.5", "o1", "grok-"])]
            return sorted(filtered) if filtered else sorted(ids)
        except Exception as e:
            s = str(e).lower()
            if "401" in s or "403" in s or "auth" in s or "permission" in s:
                return [f"ERROR: Authentication failed (403/401). {e}"]
            print(f"[OpenAI] Error listing models: {e}")
            return ["gpt-4o", "gpt-4o-mini"]

    def get_quota(self) -> dict:
        limits = ModelMetadataRegistry.get_limits(self.model)
        return {
            "limit": limits[0],
            "usage": self.usage["input"] + self.usage["output"],
            "tpm_limit": limits[1],
            "rpm_limit": limits[2]
        }

    def analyze_paper(self, pdf_path: str, progress_callback=None, stream_callback=None) -> str:
        self._paper_text = _extract_pdf_text(pdf_path, progress_callback)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Analyze this paper:\n\n{self._paper_text[:100000]}"}
        ]
        return self._call(messages, progress_callback, stream_callback)

    def chat(self, history: list, user_message: str, progress_callback=None, stream_callback=None, json_mode=False) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if self._paper_text:
            messages.append({"role": "system", "content": f"Paper context: {self._paper_text[:20000]}"})
        messages.extend(history[-10:])
        messages.append({"role": "user", "content": user_message})
        return self._call(messages, progress_callback, stream_callback, json_mode)

    def _call(self, messages, progress_callback, stream_callback, json_mode=False):
        if progress_callback: progress_callback(f"OpenAI: {self.model}...")
        try:
            kwargs = {
                "model": self.model,
                "messages": messages,
                "stream": stream_callback is not None,
                "temperature": 0.3,
            }
            if json_mode: kwargs["response_format"] = {"type": "json_object"}
            
            if stream_callback:
                kwargs["stream_options"] = {"include_usage": True}
                resp = self._client.chat.completions.create(**kwargs)
                full_text = ""
                for chunk in resp:
                    if chunk.choices and chunk.choices[0].delta.content:
                        token = chunk.choices[0].delta.content
                        full_text += token
                        stream_callback(token)
                    if hasattr(chunk, "usage") and chunk.usage:
                        self.usage["input"] += chunk.usage.prompt_tokens
                        self.usage["output"] += chunk.usage.completion_tokens
                return full_text
            else:
                resp = self._client.chat.completions.create(**kwargs)
                if hasattr(resp, "usage") and resp.usage:
                    self.usage["input"] += resp.usage.prompt_tokens
                    self.usage["output"] += resp.usage.completion_tokens
                return resp.choices[0].message.content
        except Exception as e:
            s = str(e).lower()
            if "quota" in s or "rate limit" in s or "429" in s:
                raise QuotaExhaustedError(f"Quota exhausted: {e}")
            if "auth" in s or "key" in s or "401" in s or "403" in s or "permission" in s:
                raise AuthError(f"Authentication error: {e}")
            raise


class GrokBackend(OpenAIBackend):
    def __init__(self, api_key: str, model: str = "grok-beta"):
        super().__init__(api_key, model, base_url="https://api.x.ai/v1")


# ─── Agent ─────────────────────────────────────────────────────────────────────

class ResearchPaperAgent:
    def __init__(self, **kwargs):
        self.gemini_api_key   = kwargs.get("gemini_api_key", "")
        self.openai_api_key   = kwargs.get("openai_api_key", "")
        self.grok_api_key     = kwargs.get("grok_api_key", "")
        self.current_backend  = kwargs.get("backend", Backend.GEMINI)
        # Build preferred order so chosen backend always goes first
        if self.current_backend == Backend.HUGGINGFACE:
            self.preferred_order = [Backend.HUGGINGFACE, Backend.GEMINI]
        else:
            self.preferred_order = [Backend.GEMINI, Backend.HUGGINGFACE]
        self.selected_models  = kwargs.get("selected_models", {})
        
        self.hf_model_id      = kwargs.get("hf_model_id", "")
        self.hf_token         = kwargs.get("hf_token", "")
        self.local_model_path = kwargs.get("local_model_path", "")
        self.n_gpu_layers     = kwargs.get("n_gpu_layers", -1)
        
        self._gemini_history  = []
        self._local_history   = []
        self.paper_loaded     = False
        self.pdf_path         = ""
        self.paper_summary    = ""
        self.github_link      = ""
        self.cascaded         = False
        self.active_backend_enum = None
        
        self.backends = {}
        self._init_backends()

    @staticmethod
    def scan_local_models() -> list:
        """Scan the models/ folder (relative to project root) for downloaded HF models.
        Returns a list of absolute path strings, sorted by name."""
        script_dir = pathlib.Path(__file__).resolve().parent.parent
        candidates = [script_dir / "models", pathlib.Path.cwd() / "models"]
        found = []
        for base in candidates:
            if not base.exists():
                continue
            for entry in sorted(base.iterdir()):
                if entry.is_dir() and (entry / "config.json").exists():
                    p = str(entry)
                    if p not in found:
                        found.append(p)
        return found

    def _init_backends(self):
        self.backends = {}

        # Gemini
        if self.gemini_api_key.strip():
            try:
                self.backends[Backend.GEMINI] = GeminiBackend(
                    self.gemini_api_key.strip(),
                    self.selected_models.get(Backend.GEMINI)
                )
            except Exception as e:
                print(f"[Agent] Failed to init Gemini: {e}")

        # HuggingFace — auto-discover from models/ if no explicit model_id set
        hf_id = self.hf_model_id.strip()
        if not hf_id:
            local = self.scan_local_models()
            if local:
                hf_id = local[0]
                self.hf_model_id = hf_id
                print(f"[Agent] Auto-discovered local model: {hf_id}")
        if hf_id:
            try:
                self.backends[Backend.HUGGINGFACE] = HuggingFaceBackend(hf_id, self.hf_token)
            except Exception as e:
                print(f"[Agent] Failed to init HF: {e}")

        # Build preferred_order with current_backend first so it is used as primary
        if self.current_backend == Backend.HUGGINGFACE:
            self.preferred_order = [Backend.HUGGINGFACE, Backend.GEMINI]
        else:
            self.preferred_order = [Backend.GEMINI, Backend.HUGGINGFACE]

    def load_active_backend(self, progress_callback=None):
        """Initialise the active backend — for Gemini this is instant (just validates key).
        For HuggingFace, model loading is deferred until first actual use."""
        b = self.active_backend_enum or self.current_backend
        backend = self.backends.get(b)
        if not backend:
            for bev in self.preferred_order:
                be = self.backends.get(bev)
                if be and be.is_available():
                    backend = be
                    self.active_backend_enum = bev
                    break

        # Only eagerly init non-HF backends (Gemini just checks API key)
        if backend and not isinstance(backend, HuggingFaceBackend):
            if hasattr(backend, "_init"):
                backend._init()

        if progress_callback:
            name = b.value if b else "none"
            progress_callback(f"Backend {name} ready.")

    def update_settings(self, **kwargs):
        for k, v in kwargs.items():
            if hasattr(self, k): setattr(self, k, v)
        if "selected_models" in kwargs: self.selected_models.update(kwargs["selected_models"])
        # Recompute preferred order based on (possibly updated) current_backend
        if self.current_backend == Backend.HUGGINGFACE:
            self.preferred_order = [Backend.HUGGINGFACE, Backend.GEMINI]
        else:
            self.preferred_order = [Backend.GEMINI, Backend.HUGGINGFACE]
        self._init_backends()

    def reset(self):
        self._gemini_history = []
        self._local_history  = []
        self.paper_loaded    = False
        self.paper_summary   = ""

    def load_paper(self, pdf_path, progress_callback=None, stream_callback=None,
                   cascade_callback=None):
        if not os.path.exists(pdf_path): return {"success": False, "error": "File not found"}
        self.reset()
        self.pdf_path = pdf_path
        
        last_error = "No available backends."
        for b_enum in self.preferred_order:
            backend = self.backends.get(b_enum)
            if not backend:
                if progress_callback: progress_callback(f"Skipping {b_enum.value} (not initialized)")
                continue
            
            if not backend.is_available():
                if progress_callback: progress_callback(f"Skipping {b_enum.value} (missing API key or config)")
                continue
            
            try:
                if b_enum == Backend.HUGGINGFACE:
                    model_name = getattr(backend, "model_id", b_enum.value)
                    if progress_callback: progress_callback(f"Loading local model: {model_name}...")
                else:
                    if progress_callback: progress_callback(f"Attempting {b_enum.value}...")
                summary = backend.analyze_paper(pdf_path, progress_callback, stream_callback)
                self.paper_loaded = True
                self.paper_summary = summary
                self.active_backend_enum = b_enum
                self.cascaded = (b_enum != self.preferred_order[0])
                self.github_link = self._extract_github_url(summary)
                return {"success": True, "summary": summary, "github_link": self.github_link}
            except AuthError as e:
                # Auth/config error — do NOT cascade, surface immediately
                return {"success": False, "error": f"Gemini auth error: {e}\n\nCheck your API key and that the Gemini API is enabled for this Google project."}
            except QuotaExhaustedError as e:
                last_error = str(e)
                err_str = str(e)
                report = err_str[len("__QUOTA__:"):] if err_str.startswith("__QUOTA__:") else err_str
                if progress_callback: progress_callback(f"{b_enum.value} quota exhausted — trying next backend...")
                if cascade_callback:
                    next_b = self._next_available_backend(b_enum)
                    cascade_callback(report, next_b)
                continue
            except Exception as e:
                # Show the real error — don't silently cascade
                err_msg = str(e)
                if progress_callback:
                    progress_callback(f"Gemini error: {err_msg}")
                last_error = err_msg
                # Only continue (try HF) if it looks like a transient error
                # Config/setup errors should surface, not cascade
                setup_keywords = ["not found", "does not exist", "model", "invalid",
                                  "file", "upload", "mime", "not supported"]
                if any(k in err_msg.lower() for k in setup_keywords):
                    return {"success": False, "error": f"Gemini error: {err_msg}"}
                continue
        return {"success": False, "error": last_error}

    def _next_available_backend(self, failed_enum) -> str:
        """Return human-readable name of the next usable backend after failed_enum."""
        found_failed = False
        for b_enum in self.preferred_order:
            if b_enum == failed_enum:
                found_failed = True
                continue
            if not found_failed:
                continue
            backend = self.backends.get(b_enum)
            if backend and backend.is_available():
                # Get model name
                if hasattr(backend, "model_id"):
                    return backend.model_id
                if hasattr(backend, "model"):
                    return backend.model
                return b_enum.value
        return "local model"

    def chat(self, user_message: str, progress_callback=None, stream_callback=None,
             json_mode=False, cascade_callback=None) -> str:
        if not self.paper_loaded: return "No paper loaded."
        b = self.active_backend_enum or self.current_backend
        backend = self.backends.get(b)
        if not backend: return "Error: Backend not found."
        
        try:
            if b == Backend.GEMINI:
                resp = backend.chat(self._gemini_history, user_message, progress_callback, stream_callback, json_mode)
            else:
                resp = backend.chat(self._local_history, user_message, progress_callback, stream_callback, json_mode)
            
            self._gemini_history.append({"role": "user", "content": user_message})
            self._gemini_history.append({"role": "model", "content": resp})
            self._local_history.append({"role": "user", "content": user_message})
            self._local_history.append({"role": "assistant", "content": resp})
            return resp
        except AuthError as e:
            return f"Gemini auth error: {e}\n\nCheck your API key and that the Gemini API is enabled for this Google project."
        except QuotaExhaustedError as e:
            err_str = str(e)
            report = err_str[len("__QUOTA__:"):] if err_str.startswith("__QUOTA__:") else err_str
            # Cascade to next available backend
            next_b_enum = None
            for candidate in self.preferred_order:
                if candidate == b: continue
                cb = self.backends.get(candidate)
                if cb and cb.is_available():
                    next_b_enum = candidate
                    break
            if next_b_enum:
                next_backend = self.backends[next_b_enum]
                next_name = getattr(next_backend, "model_id", next_b_enum.value)
                if cascade_callback:
                    cascade_callback(report, next_name)
                self.active_backend_enum = next_b_enum
                self.cascaded = True
                try:
                    resp = next_backend.chat(self._local_history, user_message, progress_callback, stream_callback, json_mode)
                    self._local_history.append({"role": "user", "content": user_message})
                    self._local_history.append({"role": "assistant", "content": resp})
                    return resp
                except Exception as e2:
                    return f"Error after cascade: {e2}"
            return f"All Gemini quota exhausted and no fallback available.\n\n{report}"
        except Exception as e:
            return f"Error: {e}"

    def _extract_github_url(self, text):
        m = re.findall(r'https?://github\.com/[^\s\)\]\>\"\'`]+', text)
        return m[0] if m else ""

    def get_paper_info(self):
        b_enum = self.active_backend_enum or self.current_backend
        backend = self.backends.get(b_enum)
        usage = getattr(backend, "usage", {"input": 0, "output": 0})
        
        # Get active model name
        model_name = "unknown"
        if hasattr(backend, "active_model"):
            model_name = backend.active_model
        elif hasattr(backend, "model"):
            model_name = backend.model
        elif hasattr(backend, "model_id"):
            model_name = backend.model_id
            
        limit = ModelMetadataRegistry.get_limits(model_name)[0]
        used = usage["input"] + usage["output"]
        return {
            "filename": os.path.basename(self.pdf_path) if self.pdf_path else "None",
            "backend": b_enum.value,
            "cascaded": self.cascaded,
            "usage": usage,
            "model": model_name,
            "limit": limit,
            "percent": (used / limit * 100) if limit > 0 else 0
        }

    def fetch_available_models(self, b_enum):
        backend = self.backends.get(b_enum)
        return backend.list_models() if backend and hasattr(backend, "list_models") else []
    def verify_arxiv_id(self, title, hint_id=""):
        return _verify_arxiv_id_for_title(title, hint_id)

    def get_l2_citations(self, title, limit=10):
        return _s2_references(title, limit)

    def enrich_nodes_with_arxiv(self, nodes):
        return _enrich_nodes_with_arxiv(nodes)

