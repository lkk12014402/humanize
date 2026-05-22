"""Git operations for the RLCR loop.

Provides:
1. CommitManager — auto-commit per round, git clean checks
2. commit_history() — inject git log into reviewer context
3. Git state verification (uncommitted changes detection)
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional


class CommitManager:
    """Manages git operations during the RLCR loop.
    
    Responsibilities:
    - Auto-commit after each round (if enabled)
    - Check for uncommitted changes before loop exit
    - Remove stale index.lock files
    - Track base commit for diff generation
    
    Humanize enforces:
    - Block exit if uncommitted changes exist
    - Push every round (optional)
    - Git clean state before finalize
    """

    def __init__(self, project_root: Path, auto_commit: bool = True,
                 push_every_round: bool = False, base_branch: str = ""):
        self.root = project_root
        self.auto_commit = auto_commit
        self.push_every_round = push_every_round
        self.base_branch = base_branch
        self._base_commit: Optional[str] = None
        self._init_base_commit()

    def _init_base_commit(self) -> None:
        """Record the base commit at loop start."""
        try:
            result = self._git("rev-parse", "HEAD")
            self._base_commit = result.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            self._base_commit = None

    def _git(self, *args: str, check: bool = True) -> str:
        """Run a git command in the project root."""
        cmd = ["git", "-C", str(self.root), "--no-pager"] + list(args)
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            check=check, timeout=30,
        )
        return result.stdout

    def has_uncommitted_changes(self) -> tuple[bool, str]:
        """Check for uncommitted changes (staged or unstaged).
        
        Returns:
            (has_changes, details)
        """
        try:
            status = self._git("status", "--porcelain")
            if status.strip():
                return True, status.strip()
            return False, ""
        except (subprocess.CalledProcessError, FileNotFoundError):
            return False, ""

    def has_untracked_files(self) -> list[str]:
        """List untracked files."""
        try:
            output = self._git("ls-files", "--others", "--exclude-standard")
            return [f for f in output.strip().splitlines() if f]
        except (subprocess.CalledProcessError, FileNotFoundError):
            return []

    def remove_stale_lock(self) -> bool:
        """Remove stale index.lock if present (prevents git failures)."""
        lock_file = self.root / ".git" / "index.lock"
        if lock_file.exists():
            lock_file.unlink()
            return True
        return False

    def commit_round(self, round_num: int, message: Optional[str] = None) -> Optional[str]:
        """Auto-commit changes after a round.
        
        Returns:
            Commit SHA if committed, None if nothing to commit.
        """
        if not self.auto_commit:
            return None

        self.remove_stale_lock()

        has_changes, _ = self.has_uncommitted_changes()
        if not has_changes:
            return None

        try:
            # Stage all changes
            self._git("add", "-A")
            
            # Commit
            msg = message or f"[humanize-loop] Round {round_num + 1} implementation"
            self._git("commit", "-m", msg, "--no-verify")
            
            # Get the commit SHA
            sha = self._git("rev-parse", "HEAD").strip()
            
            # Push if configured
            if self.push_every_round:
                try:
                    self._git("push", check=False)
                except Exception:
                    pass  # Push failure is non-fatal
            
            return sha
        except subprocess.CalledProcessError:
            return None

    def get_commit_history(self, max_commits: int = 80) -> str:
        """Get commit history since loop start.
        
        This is injected into the reviewer's prompt for context.
        """
        try:
            if self._base_commit:
                # Verify base commit is ancestor of HEAD
                self._git("merge-base", "--is-ancestor", self._base_commit, "HEAD")
                log = self._git(
                    "log", "--oneline", "--no-decorate", "--reverse",
                    f"{self._base_commit}..HEAD"
                )
            else:
                log = self._git(
                    "log", "--oneline", "--no-decorate", "--reverse",
                    f"-{max_commits}"
                )
            
            if log.strip():
                return f"## Development History\n\n```\n{log.strip()}\n```\n"
            return ""
        except (subprocess.CalledProcessError, FileNotFoundError):
            return ""

    def get_diff_stat(self) -> str:
        """Get a diffstat of changes since base commit."""
        try:
            if self._base_commit:
                stat = self._git("diff", "--stat", self._base_commit, "HEAD")
            else:
                stat = self._git("diff", "--stat", "HEAD~5", "HEAD", check=False)
            
            if stat.strip():
                return f"## Changes Summary\n\n```\n{stat.strip()}\n```\n"
            return ""
        except (subprocess.CalledProcessError, FileNotFoundError):
            return ""

    def block_if_dirty(self) -> Optional[str]:
        """Check if loop should be blocked due to uncommitted changes.
        
        Returns blocking message or None if clean.
        """
        has_changes, details = self.has_uncommitted_changes()
        if not has_changes:
            return None

        return (
            "⚠️ BLOCKED: Uncommitted changes detected!\n\n"
            f"```\n{details}\n```\n\n"
            "Please commit all changes before the loop can exit.\n"
            "Use: git add -A && git commit -m 'your message'\n"
        )

    def ensure_clean_for_finalize(self) -> bool:
        """Ensure working tree is clean before finalize phase.
        
        Returns True if clean (or successfully cleaned).
        """
        has_changes, _ = self.has_uncommitted_changes()
        if not has_changes:
            return True

        # Try auto-commit before finalize
        if self.auto_commit:
            sha = self.commit_round(-1, "[humanize-loop] Pre-finalize commit")
            return sha is not None

        return False

    @property
    def base_commit(self) -> Optional[str]:
        return self._base_commit
