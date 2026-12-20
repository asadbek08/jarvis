"""Local filesystem and document (PDF, DOCX, XLSX, PPTX, text/code) tools with surgical edit_file."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from jarvis.tools.base import ToolRegistry, ToolResult, ToolSpec


def _read_xlsx_text(p: Path, max_chars: int) -> tuple[str, dict[str, Any]]:
    try:
        import openpyxl  # type: ignore

        wb = openpyxl.load_workbook(str(p), data_only=False, read_only=True)
        chunks: list[str] = []
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows_out: list[str] = [f"=== Sheet: {sheet_name} ==="]
            for r_idx, row in enumerate(ws.iter_rows(values_only=True), 1):
                if r_idx > 250:
                    rows_out.append("... (truncated after 250 rows)")
                    break
                vals = ["" if v is None else str(v) for v in row]
                if any(v.strip() for v in vals):
                    rows_out.append("\t".join(vals))
            chunks.append("\n".join(rows_out))
        wb.close()
        text = "\n\n".join(chunks)
        return text[:max_chars], {"path": str(p), "sheets": wb.sheetnames, "total_chars": len(text)}
    except ImportError:
        pass

    # Pure-stdlib fallback for .xlsx XML
    chunks = []
    with zipfile.ZipFile(p, "r") as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.iter():
                if si.tag.endswith("}si") or si.tag == "si":
                    shared.append("".join(t.text or "" for t in si.iter() if t.tag.endswith("}t") or t.tag == "t"))
        sheet_files = sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
        for sf in sheet_files:
            root = ET.fromstring(zf.read(sf))
            rows_out = [f"=== {Path(sf).stem} ==="]
            for row in root.iter():
                if not (row.tag.endswith("}row") or row.tag == "row"):
                    continue
                row_vals: list[str] = []
                for c in row:
                    c_type = c.attrib.get("t", "")
                    val = ""
                    for child in c:
                        if child.tag.endswith("}v") or child.tag == "v":
                            raw_v = child.text or ""
                            if c_type == "s" and raw_v.isdigit() and int(raw_v) < len(shared):
                                val = shared[int(raw_v)]
                            else:
                                val = raw_v
                        elif child.tag.endswith("}is") or child.tag == "is":
                            val = "".join(t.text or "" for t in child.iter() if t.tag.endswith("}t") or t.tag == "t")
                    row_vals.append(val)
                if any(v.strip() for v in row_vals):
                    rows_out.append("\t".join(row_vals))
            chunks.append("\n".join(rows_out))
    text = "\n\n".join(chunks)
    return text[:max_chars], {"path": str(p), "sheets": len(chunks), "total_chars": len(text)}


def _read_pptx_text(p: Path, max_chars: int) -> tuple[str, dict[str, Any]]:
    chunks: list[str] = []
    with zipfile.ZipFile(p, "r") as zf:
        slides = sorted(
            (n for n in zf.namelist() if n.startswith("ppt/slides/slide") and n.endswith(".xml")),
            key=lambda s: int("".join(ch for ch in Path(s).stem if ch.isdigit()) or "0"),
        )
        for idx, sf in enumerate(slides, 1):
            root = ET.fromstring(zf.read(sf))
            texts = [t.text.strip() for t in root.iter() if (t.tag.endswith("}t") or t.tag == "t") and (t.text or "").strip()]
            if texts:
                chunks.append(f"--- Slide {idx} ---\n" + "\n".join(texts))
    text = "\n\n".join(chunks)
    return text[:max_chars], {"path": str(p), "slides": len(chunks), "total_chars": len(text)}


def register_file_tools(registry: ToolRegistry) -> None:
    def read_file(
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
        max_chars: int = 16000,
    ) -> ToolResult:
        p = Path(os.path.expanduser(path)).resolve()
        if not p.exists():
            return ToolResult(ok=False, output=f"File not found: {p}")
        if p.is_dir():
            return ToolResult(ok=False, output=f"Path is a directory, use list_directory: {p}")

        suffix = p.suffix.lower()
        if suffix == ".pdf":
            reader = PdfReader(str(p))
            chunks = []
            for i, page in enumerate(reader.pages, 1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    chunks.append(f"--- Page {i} ---\n{txt}")
            text = "\n\n".join(chunks)
            return ToolResult(
                ok=True,
                output=text[:max_chars],
                data={"path": str(p), "pages": len(reader.pages), "total_chars": len(text)},
            )

        if suffix == ".docx":
            try:
                import docx  # type: ignore
            except ImportError:
                return ToolResult(
                    ok=False,
                    output="python-docx not installed. Run: pip install python-docx",
                )
            doc = docx.Document(str(p))
            text = "\n".join(para.text for para in doc.paragraphs if para.text.strip())
            return ToolResult(ok=True, output=text[:max_chars], data={"path": str(p)})

        if suffix == ".xlsx":
            text, meta = _read_xlsx_text(p, max_chars=max_chars)
            return ToolResult(ok=True, output=text, data=meta)

        if suffix == ".pptx":
            text, meta = _read_pptx_text(p, max_chars=max_chars)
            return ToolResult(ok=True, output=text, data=meta)

        text = p.read_text(encoding="utf-8", errors="replace")
        if start_line is not None or end_line is not None:
            all_lines = text.splitlines()
            total = len(all_lines)
            s_idx = max(1, int(start_line or 1))
            e_idx = min(total, int(end_line or total))
            if s_idx > total and total > 0:
                return ToolResult(ok=False, output=f"start_line {s_idx} exceeds file length ({total} lines).")
            slice_lines = all_lines[s_idx - 1 : e_idx]
            numbered = "\n".join(f"{i}: {ln}" for i, ln in enumerate(slice_lines, s_idx))
            header = f"Showing lines {s_idx}-{e_idx} of {total} ({p}):\n"
            return ToolResult(
                ok=True,
                output=(header + numbered)[:max_chars],
                data={"path": str(p), "start_line": s_idx, "end_line": e_idx, "total_lines": total},
            )

        return ToolResult(
            ok=True,
            output=text[:max_chars],
            data={"path": str(p), "total_chars": len(text), "total_lines": len(text.splitlines())},
        )

    def edit_file(
        path: str,
        target: str = "",
        replacement: str = "",
        edits: list[dict[str, str]] | None = None,
    ) -> ToolResult:
        """Surgical atomic search-and-replace editing (Orca/Antigravity style)."""
        p = Path(os.path.expanduser(path)).resolve()
        if not p.exists():
            return ToolResult(ok=False, output=f"File not found: {p}")
        if p.is_dir():
            return ToolResult(ok=False, output=f"Path is a directory: {p}")

        pairs: list[tuple[str, str]] = []
        if edits and isinstance(edits, list):
            for item in edits:
                if isinstance(item, dict) and item.get("target"):
                    pairs.append((str(item["target"]), str(item.get("replacement", ""))))
        elif target:
            pairs.append((str(target), str(replacement)))

        if not pairs:
            return ToolResult(ok=False, output="Provide either `target` + `replacement` or a non-empty `edits` list.")

        original = p.read_text(encoding="utf-8", errors="replace")
        missing: list[str] = []
        for idx, (t, _) in enumerate(pairs, 1):
            if t not in original:
                preview = t.splitlines()[0][:80] if t.splitlines() else t[:80]
                missing.append(f"Edit #{idx} target not found: {preview!r}")
        if missing:
            return ToolResult(ok=False, output="No edits applied:\n" + "\n".join(missing))

        updated = original
        total_replacements = 0
        for t, r in pairs:
            cnt = updated.count(t)
            if cnt == 0:
                return ToolResult(
                    ok=False,
                    output="Aborted: overlapping edits caused a later target to disappear. Combine neighboring edits into one.",
                )
            updated = updated.replace(t, r)
            total_replacements += cnt

        p.write_text(updated, encoding="utf-8")
        old_lines = len(original.splitlines())
        new_lines = len(updated.splitlines())
        delta = new_lines - old_lines
        delta_str = f"+{delta}" if delta >= 0 else str(delta)
        return ToolResult(
            ok=True,
            output=f"Applied {len(pairs)} edit(s) ({total_replacements} replacement(s)) to {p} ({delta_str} lines).",
            data={"path": str(p), "edits": len(pairs), "replacements": total_replacements, "line_delta": delta},
        )

    def write_file(path: str, content: str, append: bool = False) -> ToolResult:
        p = Path(os.path.expanduser(path)).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with p.open(mode, encoding="utf-8") as f:
            f.write(content)
        return ToolResult(
            ok=True,
            output=f"{'Appended to' if append else 'Wrote'} {len(content)} chars to {p}",
            data={"path": str(p), "bytes": len(content.encode("utf-8"))},
        )

    def list_directory(path: str = ".", show_hidden: bool = False) -> ToolResult:
        p = Path(os.path.expanduser(path)).resolve()
        if not p.exists() or not p.is_dir():
            return ToolResult(ok=False, output=f"Directory not found: {p}")
        entries = []
        for item in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
            if not show_hidden and item.name.startswith("."):
                continue
            kind = "DIR " if item.is_dir() else "FILE"
            size = item.stat().st_size if item.is_file() else 0
            entries.append(f"{kind}  {size:>10} B  {item.name}")
        return ToolResult(
            ok=True,
            output=f"Directory: {p}\n" + "\n".join(entries[:200]),
            data={"path": str(p), "count": len(entries)},
        )

    def search_files(
        directory: str = ".",
        pattern: str = "*",
        contains_text: str = "",
        max_results: int = 50,
    ) -> ToolResult:
        root = Path(os.path.expanduser(directory)).resolve()
        if not root.exists():
            return ToolResult(ok=False, output=f"Directory not found: {root}")
        matches: list[str] = []
        needle = contains_text.lower()
        for item in root.rglob(pattern):
            if len(matches) >= max_results:
                break
            if any(part.startswith(".") or part in ("node_modules", "__pycache__", ".venv") for part in item.parts):
                continue
            if not needle:
                matches.append(str(item))
            elif item.is_file() and item.stat().st_size < 2_000_000:
                try:
                    txt = item.read_text(encoding="utf-8", errors="ignore")
                    if needle in txt.lower():
                        matches.append(str(item))
                except OSError:
                    continue
        return ToolResult(
            ok=True,
            output="\n".join(matches) if matches else "No matching files found.",
            data={"count": len(matches), "matches": matches},
        )

    registry.register(
        ToolSpec(
            name="read_file",
            description=(
                "Read a local text, Markdown, code, PDF, DOCX, XLSX, or PPTX file. "
                "Supports optional 1-indexed start_line/end_line slicing for code and large text files."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to file (supports ~)."},
                    "start_line": {"type": "integer", "description": "Optional 1-indexed start line (inclusive)."},
                    "end_line": {"type": "integer", "description": "Optional 1-indexed end line (inclusive)."},
                    "max_chars": {"type": "integer", "description": "Max characters to return (default 16000)."},
                },
                "required": ["path"],
            },
            handler=read_file,
            category="files",
            risk_level="low",
        )
    )

    registry.register(
        ToolSpec(
            name="edit_file",
            description=(
                "Surgically edit an existing text/code file via exact search-and-replace without rewriting the whole file. "
                "Pass target + replacement for one edit, or edits=[{target, replacement}, ...] for atomic multi-edits."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to existing file to modify."},
                    "target": {"type": "string", "description": "Exact existing text to replace (including whitespace)."},
                    "replacement": {"type": "string", "description": "Replacement text (empty string deletes target)."},
                    "edits": {
                        "type": "array",
                        "description": "List of {target, replacement} pairs applied atomically.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "target": {"type": "string"},
                                "replacement": {"type": "string"},
                            },
                            "required": ["target", "replacement"],
                        },
                    },
                },
                "required": ["path"],
            },
            handler=edit_file,
            category="files",
            risk_level="medium",
        )
    )

    registry.register(
        ToolSpec(
            name="write_file",
            description="Create a new file, overwrite an existing file, or append content to a local file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Destination file path."},
                    "content": {"type": "string", "description": "Content to write."},
                    "append": {"type": "boolean", "description": "Append instead of overwrite."},
                },
                "required": ["path", "content"],
            },
            handler=write_file,
            category="files",
            risk_level="medium",
        )
    )

    registry.register(
        ToolSpec(
            name="list_directory",
            description="List files and folders inside a directory.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path (default current dir)."},
                    "show_hidden": {"type": "boolean", "description": "Include dotfiles."},
                },
            },
            handler=list_directory,
            category="files",
            risk_level="low",
        )
    )

    registry.register(
        ToolSpec(
            name="search_files",
            description="Search for files by glob pattern and optional text content.",
            parameters={
                "type": "object",
                "properties": {
                    "directory": {"type": "string", "description": "Root directory to search."},
                    "pattern": {"type": "string", "description": "Glob pattern like '*.pdf' or '*.py'."},
                    "contains_text": {"type": "string", "description": "Optional substring to search inside files."},
                    "max_results": {"type": "integer", "description": "Maximum matches (default 50)."},
                },
            },
            handler=search_files,
            category="files",
            risk_level="low",
        )
    )
