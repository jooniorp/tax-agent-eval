"""Run-time set-up for everything in `aihf_eval` that imports the target. Imports nothing from the target itself.

`prepare()` has to run before the first `import hedge_fund`. It does four things, each of which came out of a
finding in docs/decisions.md (2026-12-21) or docs/troubleshooting.md:

1. refuses to go on below Python 3.11 or without `AIHF_DIR` (the target's checkout, outside this repository);
2. refuses to go on if Python is not in UTF-8 mode on a machine whose default encoding is not UTF-8 (the Korean
   Windows locale is cp949; the target opens files without an encoding, H5). The mode can only be set when the
   interpreter starts, so the fix is the environment variable `PYTHONUTF8=1` on the command line, not code here;
3. gives the process a throw-away home directory, because the target keeps caches and ledgers under `~/.hedge-fund`;
4. removes every `*_API_KEY` / `*_BASE_URL` variable and the x402 wallet key from the environment, so no key
   of this machine can reach the target by accident (nothing here needs one).
"""

from __future__ import annotations

import locale
import os
import sys
import tempfile

_prepared = False


def target_dir() -> str | None:
    """The target's checkout (the `AIHF_DIR` environment variable), or None when it is not set to a folder."""
    path = os.environ.get("AIHF_DIR")
    return path if path and os.path.isdir(path) else None


def utf8_problem() -> str | None:
    """A message when Python is not in UTF-8 mode on a machine that would need it, else None."""
    if sys.flags.utf8_mode:
        return None
    if locale.getpreferredencoding(False).lower().replace("-", "") == "utf8":
        return None
    return ("Python is not in UTF-8 mode and this machine's default encoding is "
            f"{locale.getpreferredencoding(False)}: run with PYTHONUTF8=1 (docs/troubleshooting.md H5).")


def prepare() -> str:
    """Put the target on sys.path and isolate the process. Safe to call twice. Returns the target's folder."""
    global _prepared
    target = target_dir()
    if sys.version_info < (3, 11):
        raise RuntimeError("aihf_eval needs Python 3.11 or newer: run it with the target's own virtual environment.")
    if target is None:
        raise RuntimeError("AIHF_DIR must point at the ai-hedge-fund checkout (outside this repository).")
    if _prepared:
        return target
    problem = utf8_problem()
    if problem:
        raise RuntimeError(problem)
    if target not in sys.path:
        sys.path.insert(0, target)
    home = tempfile.mkdtemp(prefix="aihf-home-")
    os.environ["USERPROFILE"] = home
    os.environ["HOME"] = home
    for name in list(os.environ):
        if name.endswith(("_API_KEY", "_BASE_URL")) or name == "X402_WALLET_PRIVATE_KEY":
            os.environ.pop(name)
    _prepared = True
    return target
