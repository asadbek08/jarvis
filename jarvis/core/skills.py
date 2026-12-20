"""Open-source Agent Skills (SKILL.md) manager with progressive disclosure for JARVIS OS.

Downloads, stores, indexes, and dynamically injects battle-tested SKILL.md workflows from
flagship open-source repositories (`anthropics/skills`, `obra/superpowers`,
`addyosmani/agent-skills`, `vercel-labs/agent-skills`) into ~/.jarvis-os/skills/.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from jarvis.config import JarvisSettings


_CATEGORY_DEFAULT_TOOLS: dict[str, list[str]] = {
    "documents": ["files", "system"],
    "browser": ["browser", "files", "system"],
    "web": ["files", "system", "browser"],
    "comms": ["email", "telegram", "files"],
    "engineering": ["files", "system"],
    "security": ["files", "system"],
    "memory": ["memory"],
    "planning": ["files", "memory"],
    "writing": ["files"],
    "brain": ["memory"],
}


@dataclass
class InstalledSkill:
    name: str
    description: str
    source_repo: str
    category: str
    tags: list[str]
    path: Path
    body: str
    enabled: bool = True
    slug: str = ""
    tool_categories: list[str] = field(default_factory=list)
    always_on: bool = False

    def to_summary(self) -> dict[str, Any]:
        return {
            "slug": self.slug or self.name,
            "name": self.name,
            "description": self.description,
            "source_repo": self.source_repo,
            "category": self.category,
            "tags": self.tags,
            "tool_categories": self.tool_categories,
            "always_on": self.always_on,
            "path": str(self.path),
            "chars": len(self.body),
            "enabled": self.enabled,
        }


# Orca / Antigravity / Codex-distilled core brain skills tailored natively for JARVIS OS
BUILTIN_ORCA_BRAIN_SKILLS: list[dict[str, Any]] = [
    {
        "name": "model-and-effort-routing",
        "repo": "orca-jarvis/builtin",
        "category": "brain",
        "tags": [
            "model", "brain", "effort", "speed", "quota", "deep", "claude",
            "codex", "gemini", "openrouter", "fast", "reasoning", "route",
            "settings", "switch model", "which model",
        ],
        "tool_categories": ["memory"],
        "always_on": False,
    },
    {
        "name": "tool-selection-and-execution",
        "repo": "orca-jarvis/builtin",
        "category": "brain",
        "tags": [
            "tool", "tools", "execute", "command", "search", "fetch", "browser",
            "file", "shell", "python", "run", "automate", "workflow", "delegate",
            "parallel", "launch", "inspect",
        ],
        "tool_categories": ["browser", "files", "system", "apps", "memory"],
        "always_on": False,
    },
    {
        "name": "code-review-defect-first",
        "repo": "orca-jarvis/builtin",
        "category": "engineering",
        "tags": [
            "review", "code review", "pr", "diff", "audit", "regression",
            "bug check", "inspect diff", "commit", "pull request",
        ],
        "tool_categories": ["files", "system"],
        "always_on": False,
    },
    {
        "name": "memory-hygiene",
        "repo": "orca-jarvis/builtin",
        "category": "memory",
        "tags": [
            "memory", "remember", "forget", "recall", "preference", "preferences",
            "profile", "saved facts", "what do you know about me",
        ],
        "tool_categories": ["memory"],
        "always_on": False,
    },
    {
        "name": "document-deliverables-qa",
        "repo": "orca-jarvis/builtin",
        "category": "documents",
        "tags": [
            "deliverable", "spreadsheet", "excel", "xlsx", "docx", "word",
            "pptx", "slides", "pdf", "template", "report", "formula",
        ],
        "tool_categories": ["files", "system"],
        "always_on": False,
    },
    {
        "name": "interactive-ui-artifacts",
        "repo": "orca-jarvis/builtin",
        "category": "web",
        "tags": [
            "visual", "visualize", "chart", "diagram", "dashboard", "interactive",
            "widget", "html", "mockup", "graph", "simulator",
        ],
        "tool_categories": ["files", "system", "browser"],
        "always_on": False,
    },
    {
        "name": "task-decomposition-and-verification",
        "repo": "orca-jarvis/builtin",
        "category": "planning",
        "tags": [
            "decompose", "break down", "steps", "checklist", "multi-step",
            "complex task", "coordinate", "verify", "end-to-end", "ship",
        ],
        "tool_categories": ["files", "system", "memory"],
        "always_on": False,
    },
]


# Top 22 most-used open-source Agent Skills curated specifically for a daily autonomous laptop JARVIS
CURATED_ESSENTIAL_SKILLS: list[dict[str, Any]] = [
    # --- Official Anthropic Skills (anthropics/skills) ---
    {
        "name": "pdf",
        "repo": "anthropics/skills",
        "subpath": "skills/pdf/SKILL.md",
        "category": "documents",
        "tags": ["pdf", "document", "extract", "merge", "split", "form", "lecture", "slides", "paper", "study"],
    },
    {
        "name": "docx",
        "repo": "anthropics/skills",
        "subpath": "skills/docx/SKILL.md",
        "category": "documents",
        "tags": ["docx", "word", "document", "report", "essay", "assignment", "resume", "cv"],
    },
    {
        "name": "pptx",
        "repo": "anthropics/skills",
        "subpath": "skills/pptx/SKILL.md",
        "category": "documents",
        "tags": ["pptx", "powerpoint", "slides", "presentation", "deck", "pitch"],
    },
    {
        "name": "xlsx",
        "repo": "anthropics/skills",
        "subpath": "skills/xlsx/SKILL.md",
        "category": "documents",
        "tags": ["xlsx", "excel", "spreadsheet", "csv", "table", "budget", "formula", "chart", "data"],
    },
    {
        "name": "doc-coauthoring",
        "repo": "anthropics/skills",
        "subpath": "skills/doc-coauthoring/SKILL.md",
        "category": "writing",
        "tags": ["write", "draft", "proposal", "report", "thesis", "paper", "spec", "documentation"],
    },
    {
        "name": "webapp-testing",
        "repo": "anthropics/skills",
        "subpath": "skills/webapp-testing/SKILL.md",
        "category": "browser",
        "tags": ["playwright", "browser", "website", "portal", "test", "webapp", "dom", "localhost", "login"],
    },
    {
        "name": "frontend-design",
        "repo": "anthropics/skills",
        "subpath": "skills/frontend-design/SKILL.md",
        "category": "web",
        "tags": ["frontend", "ui", "ux", "html", "css", "dashboard", "website", "landing", "design", "react"],
    },
    {
        "name": "web-artifacts-builder",
        "repo": "anthropics/skills",
        "subpath": "skills/web-artifacts-builder/SKILL.md",
        "category": "web",
        "tags": ["artifact", "interactive", "webapp", "html", "quiz", "calculator", "visualizer", "widget"],
    },
    {
        "name": "internal-comms",
        "repo": "anthropics/skills",
        "subpath": "skills/internal-comms/SKILL.md",
        "category": "comms",
        "tags": ["email", "telegram", "message", "announcement", "status", "update", "professor", "reply"],
    },
    {
        "name": "skill-creator",
        "repo": "anthropics/skills",
        "subpath": "skills/skill-creator/SKILL.md",
        "category": "meta",
        "tags": ["skill", "create skill", "new skill", "plugin", "workflow", "automate"],
    },
    # --- Superpowers Engineering Workflows (obra/superpowers) ---
    {
        "name": "systematic-debugging",
        "repo": "obra/superpowers",
        "subpath": "skills/systematic-debugging/SKILL.md",
        "category": "engineering",
        "tags": ["debug", "error", "bug", "fix", "crash", "broken", "traceback", "fail", "failing"],
    },
    {
        "name": "verification-before-completion",
        "repo": "obra/superpowers",
        "subpath": "skills/verification-before-completion/SKILL.md",
        "category": "engineering",
        "tags": ["verify", "check", "test", "confirm", "deploy", "launch", "install", "run"],
    },
    {
        "name": "brainstorming",
        "repo": "obra/superpowers",
        "subpath": "skills/brainstorming/SKILL.md",
        "category": "planning",
        "tags": ["brainstorm", "idea", "design", "architect", "plan", "project", "startup", "feature"],
    },
    {
        "name": "writing-plans",
        "repo": "obra/superpowers",
        "subpath": "skills/writing-plans/SKILL.md",
        "category": "planning",
        "tags": ["plan", "roadmap", "steps", "implementation", "schedule", "strategy", "study plan"],
    },
    {
        "name": "test-driven-development",
        "repo": "obra/superpowers",
        "subpath": "skills/test-driven-development/SKILL.md",
        "category": "engineering",
        "tags": ["tdd", "pytest", "unit test", "tests", "code", "python", "script", "refactor"],
    },
    # --- Addy Osmani Agent Skills (addyosmani/agent-skills) ---
    {
        "name": "planning-and-task-breakdown",
        "repo": "addyosmani/agent-skills",
        "subpath": "skills/planning-and-task-breakdown/SKILL.md",
        "category": "planning",
        "tags": ["breakdown", "tasks", "milestone", "complex", "multi-step", "organize", "workflow"],
    },
    {
        "name": "debugging-and-error-recovery",
        "repo": "addyosmani/agent-skills",
        "subpath": "skills/debugging-and-error-recovery/SKILL.md",
        "category": "engineering",
        "tags": ["recover", "error", "dependency", "pip", "npm", "install", "port", "timeout", "log"],
    },
    {
        "name": "git-workflow-and-versioning",
        "repo": "addyosmani/agent-skills",
        "subpath": "skills/git-workflow-and-versioning/SKILL.md",
        "category": "engineering",
        "tags": ["git", "github", "clone", "commit", "branch", "pull request", "pr", "merge", "repo"],
    },
    {
        "name": "security-and-hardening",
        "repo": "addyosmani/agent-skills",
        "subpath": "skills/security-and-hardening/SKILL.md",
        "category": "security",
        "tags": ["security", "auth", "password", "token", "secret", "permission", "sudo", "firewall", "safe"],
    },
    {
        "name": "documentation-and-adrs",
        "repo": "addyosmani/agent-skills",
        "subpath": "skills/documentation-and-adrs/SKILL.md",
        "category": "writing",
        "tags": ["readme", "docs", "notes", "summary", "summarize", "architecture", "explain", "guide"],
    },
    # --- Vercel Labs Agent Skills (vercel-labs/agent-skills) ---
    {
        "name": "web-design-guidelines",
        "repo": "vercel-labs/agent-skills",
        "subpath": "skills/web-design-guidelines/SKILL.md",
        "category": "web",
        "tags": ["ui", "ux", "layout", "accessibility", "responsive", "page", "interface", "polish"],
    },
    {
        "name": "writing-guidelines",
        "repo": "vercel-labs/agent-skills",
        "subpath": "skills/writing-guidelines/SKILL.md",
        "category": "writing",
        "tags": ["write", "copy", "email", "article", "blog", "concise", "clear", "proofread", "edit"],
    },
]


def _parse_skill_md(raw_text: str, fallback_name: str) -> tuple[str, str, str]:
    """Parse optional YAML frontmatter (`name`, `description`) and body from a SKILL.md file."""
    text = raw_text.lstrip("\ufeff")
    name = fallback_name
    desc = ""
    body = text
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.DOTALL)
    if m:
        fm, body = m.group(1), m.group(2).strip()
        n_m = re.search(r"^name:\s*['\"]?(.+?)['\"]?\s*$", fm, re.MULTILINE)
        if n_m:
            name = n_m.group(1).strip()
        # Handle single-line or multi-line folded description
        d_m = re.search(r"^description:\s*['\"]?(.+?)['\"]?\s*$", fm, re.MULTILINE)
        if d_m and d_m.group(1).strip() not in ("|", ">", "|-", ">-"):
            desc = d_m.group(1).strip()
        else:
            block_m = re.search(
                r"^description:\s*[|>]-?\s*\n((?:[ \t]+.+\n?)+)", fm, re.MULTILINE
            )
            if block_m:
                desc = " ".join(line.strip() for line in block_m.group(1).splitlines()).strip()
    if not desc:
        for line in body.splitlines():
            clean = line.strip().lstrip("#").strip()
            if len(clean) >= 18:
                desc = clean[:220]
                break
    return name, desc, body


class SkillManager:
    def __init__(self, settings: JarvisSettings) -> None:
        self.settings = settings
        self.skills_dir = settings.data_dir / "skills"
        self.manifest_path = self.skills_dir / "registry.json"
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self._skills: dict[str, InstalledSkill] = {}
        self.reload()

    def _load_manifest(self) -> dict[str, Any]:
        if self.manifest_path.exists():
            try:
                return json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    def _save_manifest(self, manifest: dict[str, Any]) -> None:
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def reload(self) -> list[InstalledSkill]:
        manifest = self._load_manifest()
        builtin_by_name = {spec["name"]: spec for spec in BUILTIN_ORCA_BRAIN_SKILLS}
        found: dict[str, InstalledSkill] = {}
        if self.skills_dir.exists():
            for skill_md in sorted(self.skills_dir.glob("*/SKILL.md")):
                folder = skill_md.parent.name
                meta = manifest.get(folder, {})
                b_spec = builtin_by_name.get(folder, {})
                raw = skill_md.read_text(encoding="utf-8", errors="replace")
                parsed_name, desc, body = _parse_skill_md(raw, fallback_name=folder)
                tags = list(meta.get("tags") or b_spec.get("tags") or [])
                if not tags:
                    tags = [w for w in re.split(r"[^a-z0-9]+", f"{folder} {parsed_name}".lower()) if len(w) >= 3]
                category = str(meta.get("category") or b_spec.get("category") or "general")
                tool_cats = list(
                    meta.get("tool_categories")
                    or b_spec.get("tool_categories")
                    or _CATEGORY_DEFAULT_TOOLS.get(category, [])
                )
                found[folder] = InstalledSkill(
                    slug=folder,
                    name=parsed_name or folder,
                    description=desc,
                    source_repo=str(meta.get("repo") or b_spec.get("repo") or "local"),
                    category=category,
                    tags=tags,
                    tool_categories=tool_cats,
                    always_on=bool(meta.get("always_on", b_spec.get("always_on", False))),
                    path=skill_md,
                    body=body,
                    enabled=bool(meta.get("enabled", True)),
                )
        self._skills = found
        return list(self._skills.values())

    def list_skills(self) -> list[dict[str, Any]]:
        return [s.to_summary() for s in self._skills.values()]

    def get_skill(self, folder_or_name: str) -> InstalledSkill | None:
        key = (folder_or_name or "").strip().lower()
        if not key:
            return None
        if key in self._skills:
            return self._skills[key]
        for folder, skill in self._skills.items():
            if folder.lower() == key or skill.name.lower() == key:
                return skill
        return None

    def toggle_skill(self, folder_or_name: str, enabled: bool) -> bool:
        manifest = self._load_manifest()
        target_key = None
        for k, s in self._skills.items():
            if k == folder_or_name or s.name == folder_or_name:
                target_key = k
                break
        if not target_key:
            return False
        manifest.setdefault(target_key, {})["enabled"] = bool(enabled)
        self._save_manifest(manifest)
        self.reload()
        return True

    def install_skill_from_github(
        self,
        repo: str,
        subpath: str,
        name: str | None = None,
        category: str = "general",
        tags: list[str] | None = None,
        client: httpx.Client | None = None,
    ) -> dict[str, Any]:
        """Download a single SKILL.md from a public GitHub repo into ~/.jarvis-os/skills/<slug>/SKILL.md."""
        clean_repo = repo.strip().replace("https://github.com/", "").strip("/")
        clean_sub = subpath.strip().lstrip("/")
        if not clean_sub.endswith(".md"):
            clean_sub = f"{clean_sub}/SKILL.md"
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", (name or Path(clean_sub).parent.name or "skill").lower()).strip("-")

        owns_client = client is None
        http = client or httpx.Client(timeout=20.0, follow_redirects=True)
        content: str | None = None
        used_url = ""
        try:
            for branch in ("main", "master"):
                url = f"https://raw.githubusercontent.com/{clean_repo}/{branch}/{clean_sub}"
                resp = http.get(url)
                if resp.status_code == 200 and len(resp.text.strip()) > 40:
                    content = resp.text
                    used_url = url
                    break
        finally:
            if owns_client:
                http.close()

        if not content:
            return {"ok": False, "name": slug, "repo": clean_repo, "error": f"Could not fetch {clean_repo}/{clean_sub}"}

        dest_dir = self.skills_dir / slug
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_file = dest_dir / "SKILL.md"
        dest_file.write_text(content, encoding="utf-8")

        manifest = self._load_manifest()
        manifest[slug] = {
            "repo": clean_repo,
            "subpath": clean_sub,
            "url": used_url,
            "category": category,
            "tags": tags or [],
            "enabled": True,
            "installed_at": time.time(),
        }
        self._save_manifest(manifest)
        self.reload()
        return {"ok": True, "name": slug, "repo": clean_repo, "path": str(dest_file)}

    def install_curated_pack(self, force: bool = False) -> dict[str, Any]:
        """Download all curated open-source essential skills into ~/.jarvis-os/skills/."""
        installed: list[str] = []
        skipped: list[str] = []
        failed: list[dict[str, Any]] = []
        with httpx.Client(timeout=20.0, follow_redirects=True) as client:
            for spec in CURATED_ESSENTIAL_SKILLS:
                slug = spec["name"]
                if not force and (self.skills_dir / slug / "SKILL.md").exists():
                    skipped.append(slug)
                    continue
                res = self.install_skill_from_github(
                    repo=spec["repo"],
                    subpath=spec["subpath"],
                    name=slug,
                    category=spec["category"],
                    tags=spec["tags"],
                    client=client,
                )
                if res.get("ok"):
                    installed.append(slug)
                else:
                    failed.append(res)
        self.reload()
        return {
            "ok": True,
            "installed": installed,
            "skipped": skipped,
            "failed": failed,
            "total_available": len(self._skills),
        }

    def match_skills_for_prompt(
        self,
        user_text: str,
        max_skills: int = 3,
        max_chars_per_skill: int = 2400,
    ) -> list[InstalledSkill]:
        """Progressive disclosure: select the top skills matching the user's current request."""
        low = (user_text or "").lower()
        words = set(re.findall(r"[a-z0-9_-]{2,}", low))
        if not words:
            return [s for s in self._skills.values() if s.enabled and s.always_on][:max_skills]

        scored: list[tuple[float, InstalledSkill]] = []
        for skill in self._skills.values():
            if not skill.enabled:
                continue
            score = 3.0 if skill.always_on else 0.0
            slug_l = (skill.slug or skill.name).lower()
            if skill.name.lower() in low or slug_l in low:
                score += 6.0
            for tag in skill.tags:
                t = tag.lower()
                if " " in t:
                    if t in low:
                        score += 3.5
                elif t in words:
                    score += 2.5
                elif len(t) >= 4 and t in low:
                    score += 1.5
            desc_words = set(re.findall(r"[a-z0-9]{4,}", skill.description.lower()))
            overlap = len(words & desc_words)
            if overlap:
                score += min(3.0, overlap * 0.7)
            if score >= 2.5:
                scored.append((score, skill))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        selected = [s for _, s in scored[:max_skills]]
        return selected

    def recommended_tool_categories(self, user_text: str) -> set[str]:
        """Return union of tool categories required by any skills matched for this prompt."""
        cats: set[str] = set()
        for skill in self.match_skills_for_prompt(user_text, max_skills=3):
            cats.update(skill.tool_categories)
        return cats

    def build_prompt_block(
        self,
        user_text: str,
        max_skills: int = 3,
        max_chars_per_skill: int = 2400,
    ) -> str:
        """Render a compact skill catalog + full instructions for matched skills (progressive disclosure)."""
        if not self._skills:
            return ""
        enabled = [s for s in self._skills.values() if s.enabled]
        if not enabled:
            return ""

        matched = self.match_skills_for_prompt(user_text, max_skills=max_skills)
        lines = [
            f"INSTALLED AGENT SKILLS ({len(enabled)} loaded from ~/.jarvis-os/skills/ — "
            "call `read_skill(name)` anytime to load a skill's full instructions):"
        ]
        for s in enabled:
            short_desc = (s.description or "").strip()
            if len(short_desc) > 130:
                short_desc = short_desc[:127].rstrip() + "..."
            lines.append(f"- {s.slug or s.name}: {short_desc}" if short_desc else f"- {s.slug or s.name}")

        for s in matched:
            clipped = s.body[:max_chars_per_skill].strip()
            if len(s.body) > max_chars_per_skill:
                clipped += f'\n...[truncated — call read_skill("{s.slug or s.name}") for full instructions]'
            lines.append(f"\n### ACTIVE SKILL: {s.name} (from {s.source_repo})\n{clipped}")
        return "\n".join(lines)
