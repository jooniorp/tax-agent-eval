"""Milestone 13: evaluating an open-source agent pipeline (ai-hedge-fund) layer by layer.

This package is kept apart from `src/tax_agent` on purpose. The target needs Python >= 3.11 while the tax agent
runs on 3.10, so everything here runs in the target's own virtual environment (see docs/decisions.md,
2026-12-21), with the target checkout on `sys.path` through the `AIHF_DIR` environment variable. The target
code is never copied into this repository and never modified.

    synthetic.py   a fictional-company `DataClient` (the data layer's test bed; no keys, no network)
    truth.py       independent recomputation of the preprocessing aggregates and the PEAD rule
"""
