"""Test setup for the ai-hedge-fund test bed. Everything here needs the target and Python >= 3.11.

Run it in the target's own virtual environment (docs/decisions.md, 2026-12-21):

    $env:AIHF_DIR = "<the target checkout>"; $env:PYTHONUTF8 = "1"
    & "$env:AIHF_DIR\\.venv\\Scripts\\python.exe" -m pytest aihf_eval/tests -q -p no:cacheprovider

Without AIHF_DIR (or on Python 3.10, like the tax agent's own CI) the test modules are not collected at all.
The isolation itself (throw-away home, no provider keys, UTF-8 check) lives in `aihf_eval/env.py`.
"""

import os
import sys

_target = os.environ.get("AIHF_DIR")

if sys.version_info < (3, 11) or not _target or not os.path.isdir(_target):
    collect_ignore_glob = ["test_*.py"]
else:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from aihf_eval.env import prepare

    prepare()
