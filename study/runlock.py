"""Single-instance lock for the long-running scripts.

    from runlock import acquire
    acquire("scout")

Two copies of the same runner would write to the same outputs, and one could reset a collection
while the other reads it. acquire() writes the process id to study/<name>.lock and exits if a live
process already holds it. A lock left by a dead process is taken over.

The liveness check uses the Windows `tasklist` command. Where that is unavailable, any existing lock
is treated as live and must be deleted by hand.
"""
import atexit
import os
import subprocess
import sys

LOCK_DIR = "study"


def _alive(pid: int) -> bool:
    """Return whether a process with this id is running."""
    if not pid:
        return False
    try:
        r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"],
                           capture_output=True, text=True, timeout=30)
        return str(pid) in (r.stdout or "")
    except Exception:
        # Assume it is alive: refusing to start is easy to fix, overlapping runs corrupt outputs.
        return True


def acquire(name: str) -> str:
    """Claim <name>.lock and return its path, or exit if a live process holds it.

    The lock is released when the process exits.
    """
    path = os.path.join(LOCK_DIR, f"{name}.lock")
    if os.path.exists(path):
        try:
            pid = int(open(path, encoding="utf-8").read().strip() or 0)
        except Exception:
            pid = 0
        if _alive(pid):
            sys.exit(f"Another {name} is running (pid {pid}). Stop it first, or delete {path} "
                     f"if you are certain it is dead.")
        print(f"  stale {name} lock from dead pid {pid}; taking over", flush=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(str(os.getpid()))
    atexit.register(lambda: os.path.exists(path) and os.remove(path))
    return path
