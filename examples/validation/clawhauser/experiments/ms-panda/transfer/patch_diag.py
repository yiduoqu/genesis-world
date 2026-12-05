"""Add --diagnostic-continue to genesis_replay_panda.py: inverted elements are logged and mark the run invalid, but
the replay keeps going (non-finite state or contact overflow still stop it)."""
p = "/workspace/diagen/clawhauser-task/ms-panda/transfer/genesis_replay_panda.py"
s = open(p).read()
old = """                    if not report["finite"] or report["min_j"] <= 0 or report["overflow"]:
                        valid.update(valid=False, first_failure=report)
                        raise RuntimeError(f"invalid physical substep: {report}")
"""
new = """                    if not report["finite"] or report["min_j"] <= 0 or report["overflow"]:
                        if valid["first_failure"] is None:
                            valid.update(valid=False, first_failure=report)
                        valid["invalid_substeps"] = valid.get("invalid_substeps", 0) + 1
                        hard = not report["finite"] or report["overflow"]
                        if hard or not args.diagnostic_continue:
                            raise RuntimeError(f"invalid physical substep: {report}")
                        if valid["invalid_substeps"] == 1:
                            print(f"diagnostic: continuing past inverted element: {report}", flush=True)
"""
assert old in s
s = s.replace(old, new)
old_arg = """    parser.add_argument("--steps", type=int, help="stop after this many control ticks (smoke tests)")\n"""
new_arg = old_arg + """    parser.add_argument(
        "--diagnostic-continue",
        action="store_true",
        help="log inverted elements (run marked invalid) but keep replaying; non-finite state still stops",
    )\n"""
assert old_arg in s
s = s.replace(old_arg, new_arg)
s = s.replace(
    """            "reason": "stopped early" if valid["valid"] else "invalid physical substep",""",
    """            "reason": "stopped early" if valid["valid"] or args.diagnostic_continue else "invalid physical substep",""",
)
open(p, "w").write(s)
print("patched")
