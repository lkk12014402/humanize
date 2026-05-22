"""RLCR Loop State Management.

Compatible with Humanize's .humanize/rlcr/<timestamp>/ format.
Includes file locking and corruption detection for robustness.
"""

import fcntl
import hashlib
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@contextmanager
def _file_lock(lock_path: Path, timeout: float = 10.0):
    """Acquire an exclusive file lock (prevents concurrent state corruption).
    
    Uses fcntl.flock for Unix-compatible advisory locking.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = open(lock_path, "w")
    try:
        start = time.time()
        while True:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except (IOError, OSError):
                if time.time() - start > timeout:
                    raise TimeoutError(
                        f"Could not acquire lock on {lock_path} within {timeout}s. "
                        "Another loop may be running."
                    )
                time.sleep(0.1)
        yield lock_file
    finally:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        lock_file.close()


@dataclass
class LoopState:
    """Tracks the state of an RLCR loop execution."""

    loop_dir: Path
    plan_file: str = ""
    current_round: int = 0
    max_iterations: int = 10
    implementer_model: str = ""
    reviewer_model: str = ""
    status: str = "running"  # running | complete | stopped | maxiter | error | drift_stop
    start_branch: str = ""
    base_branch: str = ""
    session_id: str = ""

    # Per-round history
    rounds: list[dict] = field(default_factory=list)

    def save(self) -> None:
        """Save state to state.md (YAML frontmatter format) with file locking."""
        self.loop_dir.mkdir(parents=True, exist_ok=True)
        state_file = self.loop_dir / "state.md"
        lock_path = self.loop_dir / ".state.lock"

        frontmatter = {
            "plan_file": self.plan_file,
            "current_round": self.current_round,
            "max_iterations": self.max_iterations,
            "implementer_model": self.implementer_model,
            "reviewer_model": self.reviewer_model,
            "status": self.status,
            "start_branch": self.start_branch,
            "base_branch": self.base_branch,
            "session_id": self.session_id,
        }

        content = "---\n"
        content += yaml.dump(frontmatter, default_flow_style=False)
        content += "---\n\n"
        content += f"# RLCR Loop State\n\nStarted: {self.loop_dir.name}\n"

        # Compute checksum for corruption detection
        checksum = hashlib.sha256(content.encode()).hexdigest()[:16]
        content += f"<!-- checksum: {checksum} -->\n"

        with _file_lock(lock_path):
            # Write atomically: write to temp, then rename
            tmp_file = state_file.with_suffix(".tmp")
            tmp_file.write_text(content)
            tmp_file.rename(state_file)

    def save_round(self, round_num: int, role: str, content: str) -> None:
        """Save a round's output to a file."""
        filename = f"round-{round_num}-{role}.md"
        (self.loop_dir / filename).write_text(content)

    def end(self, reason: str) -> None:
        """Mark loop as ended."""
        self.status = reason
        self.save()
        # Write completion marker
        (self.loop_dir / "DONE").write_text(f"reason: {reason}\n")

    @classmethod
    def create(cls, base_dir: Path, **kwargs) -> "LoopState":
        """Create a new loop state with timestamp directory."""
        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        loop_dir = base_dir / timestamp
        loop_dir.mkdir(parents=True, exist_ok=True)
        state = cls(loop_dir=loop_dir, **kwargs)
        state.save()
        return state

    @classmethod
    def find_active(cls, base_dir: Path) -> Optional["LoopState"]:
        """Find the most recent active (non-DONE) loop."""
        if not base_dir.exists():
            return None
        for loop_dir in sorted(base_dir.iterdir(), reverse=True):
            if not loop_dir.is_dir():
                continue
            if (loop_dir / "DONE").exists():
                continue
            state_file = loop_dir / "state.md"
            if state_file.exists():
                return cls._load_from_file(loop_dir, state_file)
        return None

    @classmethod
    def _load_from_file(cls, loop_dir: Path, state_file: Path) -> "LoopState":
        """Load state from a state.md file with corruption detection."""
        text = state_file.read_text()
        
        # Verify checksum if present
        if "<!-- checksum:" in text:
            for line in text.splitlines():
                if "<!-- checksum:" in line:
                    stored = line.split("<!-- checksum:")[1].split("-->")[0].strip()
                    # The checksum was computed on content BEFORE the checksum line
                    # So remove the checksum line and any trailing whitespace after it
                    lines = text.splitlines()
                    content_lines = [l for l in lines if "<!-- checksum:" not in l]
                    # Restore the trailing newline that save() had before appending checksum
                    content_without_checksum = "\n".join(content_lines) + "\n"
                    computed = hashlib.sha256(content_without_checksum.encode()).hexdigest()[:16]
                    if stored != computed:
                        import warnings
                        warnings.warn(
                            f"State file corruption detected in {state_file}. "
                            f"Stored: {stored}, Computed: {computed}"
                        )
                    break

        # Extract YAML frontmatter
        if text.startswith("---"):
            parts = text.split("---", 2)
            if len(parts) >= 3:
                data = yaml.safe_load(parts[1]) or {}
                return cls(loop_dir=loop_dir, **{
                    k: v for k, v in data.items()
                    if k in cls.__dataclass_fields__
                })
        return cls(loop_dir=loop_dir)

    @classmethod
    def cancel(cls, base_dir: Path) -> bool:
        """Cancel the active loop (mark as stopped).
        
        Returns True if a loop was cancelled, False if none active.
        """
        active = cls.find_active(base_dir)
        if active:
            active.end("cancelled")
            return True
        return False
