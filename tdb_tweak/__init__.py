"""Hand-tune the parameters of a CALPHAD TDB against a live pycalphad phase diagram."""
import os

__version__ = "0.1.0"


def build_info() -> str:
    """Version, git commit (for a clone) and the folder the code runs from: tells which copy is running."""
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    commit = ""
    try:
        git = os.path.join(root, ".git")
        with open(os.path.join(git, "HEAD")) as f:
            head = f.read().strip()
        if head.startswith("ref: "):
            ref = head[5:]
            p = os.path.join(git, *ref.split("/"))
            if os.path.exists(p):
                with open(p) as f:
                    commit = f.read().strip()
            else:                                           # packed refs
                with open(os.path.join(git, "packed-refs")) as f:
                    commit = next((ln.split()[0] for ln in f if ln.strip().endswith(" " + ref)), "")
        else:
            commit = head
    except OSError:
        pass
    return f"{__version__}" + (f", commit {commit[:7]}" if commit else "") + f", running from {root}"
