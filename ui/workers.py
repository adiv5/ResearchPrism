"""
Background worker threads for non-blocking AI calls.
Supports streaming via stream_signal (emitted per token).
"""

from PyQt5.QtCore import QThread, pyqtSignal


class LoadPaperWorker(QThread):
    progress  = pyqtSignal(str)
    stream    = pyqtSignal(str)   # token-by-token
    finished  = pyqtSignal(dict)
    cascaded  = pyqtSignal(str, str)  # (exhaustion_report, next_model_name)

    def __init__(self, agent, pdf_path: str):
        super().__init__()
        self.agent    = agent
        self.pdf_path = pdf_path

    def run(self):
        result = self.agent.load_paper(
            self.pdf_path,
            progress_callback=lambda msg: self.progress.emit(msg),
            stream_callback=lambda token: self.stream.emit(token),
            cascade_callback=lambda report, next_m: self.cascaded.emit(report, next_m),
        )
        self.finished.emit(result)


class ChatWorker(QThread):
    progress = pyqtSignal(str)
    stream   = pyqtSignal(str)   # token-by-token
    finished = pyqtSignal(str)
    cascaded = pyqtSignal(str, str)  # (exhaustion_report, next_model_name)

    def __init__(self, agent, message: str, json_mode: bool = False):
        super().__init__()
        self.agent     = agent
        self.message   = message
        self.json_mode = json_mode

    def run(self):
        response = self.agent.chat(
            self.message,
            progress_callback=lambda msg: self.progress.emit(msg),
            stream_callback=lambda token: self.stream.emit(token),
            json_mode=self.json_mode,
            cascade_callback=lambda report, next_m: self.cascaded.emit(report, next_m),
        )
        self.finished.emit(response)


class BackendWorker(QThread):
    """Eagerly loads the active AI backend in the background so first use is fast."""
    progress = pyqtSignal(str)
    finished = pyqtSignal(bool)   # True = success

    def __init__(self, agent):
        super().__init__()
        self.agent = agent

    def run(self):
        try:
            self.agent.load_active_backend(
                progress_callback=lambda msg: self.progress.emit(msg)
            )
            self.finished.emit(True)
        except Exception as e:
            self.progress.emit(f"Backend init error: {e}")
            self.finished.emit(False)


class GitHubWorker(QThread):
    """
    Fetches a GitHub repository's file tree AND the content of every relevant
    source file.  Emits the raw file contents so RepoMapWorker can then use
    AI to map paper-structure → real repo files.
    """
    progress = pyqtSignal(str)
    finished = pyqtSignal(dict)   # {"success": bool, "owner": str, "repo": str,
                                  #  "files": {path: content}, "error": ""}

    # File extensions worth reading
    _EXTENSIONS = {
        ".py", ".ipynb", ".sh", ".yaml", ".yml",
        ".toml", ".cfg", ".txt", ".md", ".json",
    }
    # Paths/names to skip
    _SKIP = {"__pycache__", ".git", "node_modules", ".github", "dist", "build",
             ".eggs", "*.egg-info"}
    # Max file size to fetch (bytes) — skip huge files like datasets
    _MAX_SIZE = 150_000
    # Max total files to fetch content for
    _MAX_FILES = 80

    def __init__(self, repo_url: str):
        super().__init__()
        self.repo_url = repo_url.rstrip("/")

    def run(self):
        try:
            owner, repo, files = self._fetch_repo_contents()
            self.finished.emit({"success": True, "owner": owner,
                                "repo": repo, "files": files, "error": ""})
        except Exception as e:
            self.finished.emit({"success": False, "owner": "", "repo": "",
                                "files": {}, "error": str(e)})

    def _parse_owner_repo(self):
        import re
        m = re.match(r'https?://github\.com/([^/]+)/([^/]+)', self.repo_url)
        if not m:
            raise ValueError(f"Cannot parse GitHub URL: {self.repo_url}")
        return m.group(1), m.group(2).removesuffix(".git")

    def _fetch_repo_contents(self):
        import urllib.request, json, os

        owner, repo = self._parse_owner_repo()
        api = (f"https://api.github.com/repos/{owner}/{repo}"
               f"/git/trees/HEAD?recursive=1")

        self.progress.emit(f"Fetching file tree for {owner}/{repo}...")
        req = urllib.request.Request(api, headers={"User-Agent": "ResearchWorkbench"})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read())

        tree = data.get("tree", [])
        # Filter to relevant blobs
        candidates = []
        for item in tree:
            if item.get("type") != "blob":
                continue
            path = item["path"]
            size = item.get("size", 0)
            # Skip hidden/unwanted dirs
            parts = path.split("/")
            if any(p.startswith(".") or p in self._SKIP for p in parts):
                continue
            ext = os.path.splitext(path)[1].lower()
            if ext not in self._EXTENSIONS:
                continue
            if size > self._MAX_SIZE:
                continue
            candidates.append(path)

        # Prioritise: root files first, then deeper
        candidates.sort(key=lambda p: (p.count("/"), p))
        candidates = candidates[:self._MAX_FILES]

        self.progress.emit(f"Fetching {len(candidates)} files from {owner}/{repo}...")
        files = {}
        base_raw = f"https://raw.githubusercontent.com/{owner}/{repo}/HEAD/"
        for i, path in enumerate(candidates):
            try:
                url = base_raw + path
                req2 = urllib.request.Request(url, headers={"User-Agent": "ResearchWorkbench"})
                with urllib.request.urlopen(req2, timeout=10) as r:
                    content = r.read().decode("utf-8", errors="replace")
                files[path] = content
                if (i + 1) % 10 == 0:
                    self.progress.emit(f"  Fetched {i+1}/{len(candidates)} files...")
            except Exception:
                pass  # skip unreadable files

        self.progress.emit(f"✅ Fetched {len(files)} files from {owner}/{repo}")
        return owner, repo, files


class RepoMapWorker(QThread):
    """
    Uses AI to map paper's desired code structure onto the real GitHub repo.
    For each file in the paper's code plan, it either:
      (A) finds the matching file(s) in the real repo and copies/assembles the code, or
      (B) generates the file from scratch if no good match exists.

    Emits one file at a time via file_ready so the UI can update progressively.
    """
    progress  = pyqtSignal(str)
    file_ready = pyqtSignal(str, str)   # (filename, code_content)
    finished  = pyqtSignal()

    def __init__(self, agent, paper_title: str, code_specs: list,
                 repo_files: dict, owner: str, repo: str):
        """
        agent       — ResearchPaperAgent (for AI calls)
        paper_title — title of the paper
        code_specs  — list of {filename, description, prompt, category} dicts
        repo_files  — {path: content} from GitHubWorker
        owner/repo  — GitHub owner and repo name
        """
        super().__init__()
        self.agent       = agent
        self.paper_title = paper_title
        self.code_specs  = code_specs
        self.repo_files  = repo_files
        self.owner       = owner
        self.repo        = repo

    def run(self):
        if not self.repo_files or not self.code_specs:
            self.finished.emit()
            return

        # Build a compact repo manifest (path + first 3 lines) for the AI
        manifest_lines = []
        for path, content in self.repo_files.items():
            preview = content[:200].replace("\n", " ").strip()
            manifest_lines.append(f"  {path}: {preview}")
        manifest = "\n".join(manifest_lines[:60])

        for spec in self.code_specs:
            filename = spec["filename"]
            description = spec.get("description", "")
            self.progress.emit(f"Mapping {filename} from repo {self.owner}/{self.repo}...")

            # Ask AI which repo file(s) best match this paper file
            mapping_prompt = (
                f"You are mapping a GitHub repository onto a clean implementation structure "
                f"for the paper \"{self.paper_title}\".\n\n"
                f"Target file: **{filename}** — {description}\n\n"
                f"Repository: github.com/{self.owner}/{self.repo}\n"
                f"Files available in the repo:\n{manifest}\n\n"
                f"Task: Identify which repo file(s) should be used as the source for "
                f"**{filename}**. Return ONLY a JSON object:\n"
                f'{{"match": ["path/to/file1.py", ...], "confidence": "high|medium|none", '
                f'"reason": "brief explanation"}}\n\n'
                f"If confidence is \"none\", return an empty match list.\n"
                f"Return ONLY the JSON object, no explanation."
            )

            try:
                mapping_json = self.agent.chat(
                    mapping_prompt,
                    progress_callback=lambda m: self.progress.emit(m),
                    json_mode=True
                )
                import json, re
                # Strip markdown fences if present
                clean = re.sub(r"```[a-zA-Z]*\n?", "", mapping_json).strip()
                clean = re.sub(r"\n?```\s*$", "", clean).strip()
                mapping = json.loads(clean)
            except Exception as e:
                self.progress.emit(f"  Mapping parse error for {filename}: {e}")
                mapping = {"match": [], "confidence": "none"}

            confidence = mapping.get("confidence", "none")
            matched_paths = mapping.get("match", [])

            if confidence != "none" and matched_paths:
                # Assemble content from matched repo files
                assembled_parts = []
                for rpath in matched_paths:
                    # Fuzzy match — the AI might slightly mis-spell the path
                    best = self._fuzzy_find(rpath)
                    if best:
                        assembled_parts.append(
                            f"# ── Source: {best} (from github.com/{self.owner}/{self.repo}) ──\n"
                            + self.repo_files[best]
                        )

                if assembled_parts:
                    if len(assembled_parts) == 1:
                        raw_code = assembled_parts[0]
                    else:
                        # Multiple files → ask AI to merge/adapt them
                        merge_prompt = (
                            f"Combine the following files from the paper's GitHub repo into a single "
                            f"clean **{filename}** for the paper \"{self.paper_title}\".\n\n"
                            f"Remove duplicate imports, resolve any conflicts, and ensure the result "
                            f"is a standalone, runnable Python file.\n\n"
                            + "\n\n".join(assembled_parts)
                            + "\n\nReturn ONLY the complete Python code."
                        )
                        raw_code = self.agent.chat(
                            merge_prompt,
                            progress_callback=lambda m: self.progress.emit(m),
                        )
                else:
                    # Paths matched but content not found → fall back to AI gen
                    confidence = "none"

            if confidence == "none" or not matched_paths:
                # No repo match — generate from paper description
                self.progress.emit(f"  No repo match for {filename} — generating from paper...")
                raw_code = self.agent.chat(
                    spec.get("prompt", f"Write {filename} for the paper \"{self.paper_title}\"."),
                    progress_callback=lambda m: self.progress.emit(m),
                )

            # Clean code fences
            import re
            code = raw_code.strip()
            code = re.sub(r"^```[a-zA-Z]*\n?", "", code, flags=re.MULTILINE)
            code = re.sub(r"\n?```\s*$", "", code, flags=re.MULTILINE)
            self.file_ready.emit(filename, code.strip())

        self.progress.emit("✅ All files mapped/generated from repository")
        self.finished.emit()

    def _fuzzy_find(self, target: str) -> str | None:
        """Find the closest repo file path to target."""
        if target in self.repo_files:
            return target
        target_lower = target.lower().replace("\\", "/")
        # Exact basename match
        import os
        target_base = os.path.basename(target_lower)
        for path in self.repo_files:
            if os.path.basename(path.lower()) == target_base:
                return path
        # Partial path containment
        for path in self.repo_files:
            if target_lower in path.lower() or path.lower().endswith(target_lower):
                return path
        return None
