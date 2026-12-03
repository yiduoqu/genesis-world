"""``python -m part_aware_control`` with the hanging prompts of ``prompts/``, which state the unified gate.

Takes the planner's own arguments, e.g. ``plan --observation ... --worker-command ... --out ...``.
Run it in the planner environment, with the planner checkout on ``PYTHONPATH``.
"""

import sys
from pathlib import Path

import part_aware_control.planner as planner
from part_aware_control.__main__ import main

PROMPTS = Path(__file__).resolve().with_name("prompts")

if __name__ == "__main__":
    missing = [stage for stage in ("propose", "refine", "verify") if not (PROMPTS / f"hang_{stage}.txt").is_file()]
    if missing:
        raise SystemExit(f"missing hanging prompts in {PROMPTS}: {missing}")
    planner.PROMPTS = PROMPTS
    sys.argv[0] = "part_aware_control"
    main()
