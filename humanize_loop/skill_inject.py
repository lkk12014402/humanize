"""Skill loading bridge — wraps nanobot's SkillsLoader for RLCR context injection."""

from pathlib import Path
from typing import Optional


def load_skills_from_dir(skills_dir: Path) -> list[dict[str, str]]:
    """Load all SKILL.md files from a skills directory.
    
    Works with:
    - .claude/skills/ (Claude Code format)
    - ~/.codex/skills/ (Codex format)
    - Any directory with <name>/SKILL.md structure
    
    Returns:
        List of {"name": str, "content": str} dicts.
    """
    skills = []
    if not skills_dir.exists():
        return skills

    for skill_dir in sorted(skills_dir.iterdir()):
        if not skill_dir.is_dir():
            continue
        skill_file = skill_dir / "SKILL.md"
        if skill_file.exists():
            content = skill_file.read_text(encoding="utf-8")
            skills.append({
                "name": skill_dir.name,
                "content": _strip_frontmatter(content),
            })
    return skills


def build_context_block(skills: list[dict[str, str]], plan: str = "") -> str:
    """Build a context block from skills and plan for prompt injection.
    
    This is the equivalent of what nanobot's SkillsLoader.load_skills_for_context()
    does, but formatted for the RLCR loop's prompt template.
    """
    parts = []

    if skills:
        parts.append("# Guidelines & Skills\n")
        for skill in skills:
            parts.append(f"## {skill['name']}\n\n{skill['content']}\n")

    if plan:
        parts.append(f"# Implementation Plan\n\n{plan}\n")

    return "\n".join(parts)


def try_nanobot_skills_loader(workspace: Path) -> Optional[list[dict[str, str]]]:
    """Try to use nanobot's SkillsLoader if available.
    
    Falls back to manual loading if nanobot is not installed.
    """
    try:
        from nanobot.agent.skills import SkillsLoader
        loader = SkillsLoader(workspace=workspace)
        entries = loader.list_skills()
        skills = []
        for entry in entries:
            content = loader.load_skill(entry["name"])
            if content:
                skills.append({"name": entry["name"], "content": content})
        return skills
    except ImportError:
        return None


def _strip_frontmatter(content: str) -> str:
    """Remove YAML frontmatter from skill content."""
    if not content.startswith("---"):
        return content
    lines = content.split("\n")
    for i, line in enumerate(lines[1:], 1):
        if line.strip() == "---":
            return "\n".join(lines[i + 1:]).strip()
    return content
