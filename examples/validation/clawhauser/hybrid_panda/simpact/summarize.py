"""Tabulate a SIMPACT hanging campaign: one row per model and trial, and each model's totals.

Reads ``CAMPAIGN/trials/MODEL/trial-N/result.json`` (the planner's record) and the rollouts beside it,
and writes ``summary.json``, ``summary.csv`` and ``summary.md`` to the campaign directory.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

GATES = ("valid", "lifted", "placed", "released", "supported", "settled")


def closest(folder: Path):
    """The completed rollout in ``folder`` that passed the most gates, and its index."""
    best = None
    for path in sorted(folder.glob("rollout_*.json")):
        data = json.loads(path.read_text())
        outcome = data.get("outcome", {})
        if data.get("execution_status") == "rejected" or "placed" not in outcome:
            continue
        passed = sum(bool(outcome.get(gate)) for gate in GATES)
        if best is None or passed > best[0]:
            best = (passed, int(path.stem.rsplit("_", 1)[1]), outcome)
    return best


def trial_row(model: str, directory: Path) -> dict:
    row = {"model": model, "trial": int(directory.name.rsplit("-", 1)[1]), "directory": str(directory)}
    path = directory / "result.json"
    if not path.is_file():
        return row | {"status": "missing"}
    result = json.loads(path.read_text())
    row.update(
        {
            "status": result["status"],
            "success": result["success"],
            "planning_success": result["planning_success"],
            "confirmation_success": result["confirmation_success"],
            "proposals": result["actual_proposal_count"],
            "refinements": result["refinement_iterations"],
            "executions_completed": result["planning_rollouts_completed"] + result["confirmation_rollouts_completed"],
            "executions_rejected": result["planning_rollouts_rejected"] + result["confirmation_rollouts_rejected"],
            "vlm_calls": len(list((directory / "vlm").glob("response_*"))),
            "wall_time_h": round(result["wall_time_s"] / 3600, 2),
            "error": (result.get("error") or {}).get("message"),
        }
    )
    best = closest(directory / "rollouts")
    if best is not None:
        passed, index, outcome = best
        row.update(
            {
                "closest_attempt": index,
                "closest_gates_passed": passed,
                **{f"closest_{gate}": bool(outcome.get(gate)) for gate in GATES},
                "closest_hole_engagement_m": outcome.get("minimum_final_hole_engagement_m"),
                "closest_winding": outcome.get("minimum_final_absolute_winding"),
                "closest_clearance_m": outcome.get("final_clearance_m"),
            }
        )
        native = outcome.get("native_hybrid_outcome")
        if native is not None:
            row["closest_native_hybrid_success"] = native["success"]
            row["closest_native_hybrid_reason"] = native["reason"]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        trial_row(model.name, directory)
        for model in sorted((args.campaign / "trials").iterdir())
        if model.is_dir()
        for directory in sorted(model.glob("trial-*"), key=lambda p: int(p.name.rsplit("-", 1)[1]))
        if directory.is_dir()
    ]
    totals = {}
    for row in rows:
        total = totals.setdefault(row["model"], {"trials": 0, "finished": 0, "successes": 0, "errors": 0, "wall_time_h": 0.0, "vlm_calls": 0})
        total["trials"] += 1
        total["finished"] += row.get("status") in ("success", "failure")
        total["successes"] += bool(row.get("success"))
        total["errors"] += row.get("status") == "error"
        total["wall_time_h"] = round(total["wall_time_h"] + row.get("wall_time_h", 0.0), 2)
        total["vlm_calls"] += row.get("vlm_calls", 0)
    selected = args.campaign / "selected_parameters.json"
    summary = {
        "parameters": json.loads(selected.read_text()) if selected.is_file() else None,
        "totals": totals,
        "trials": rows,
    }
    (args.campaign / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (args.campaign / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    shown = ["model", "trial", "status", "success", "executions_completed", "executions_rejected", "refinements", "vlm_calls", "wall_time_h", "closest_gates_passed"]
    lines = [
        "| model | trials | finished | successes | errors | wall time [h] | VLM calls |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        *(
            f"| {m} | {t['trials']} | {t['finished']} | {t['successes']} | {t['errors']} | {t['wall_time_h']} | {t['vlm_calls']} |"
            for m, t in totals.items()
        ),
        "",
        "| " + " | ".join(shown) + " |",
        "| " + " | ".join("---" for _ in shown) + " |",
        *("| " + " | ".join(str(row.get(key, "")) for key in shown) + " |" for row in rows),
    ]
    (args.campaign / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
