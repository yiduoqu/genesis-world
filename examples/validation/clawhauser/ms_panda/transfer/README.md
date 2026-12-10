# Clawhauser Panda transfer

This checkout owns the full-FEM reference and open-loop replay for Clawhauser. The reference is the [v4 workcell](../../workcell.json) with a 75 kPa tail, 300 kPa body, and 5 MPa loop. Its SHA-256 is `e9a2319db5f0bfe362f3fb7034615ae54d44560f715528ba044535e272b54bc9`.

Pass the Newton output directory from [the Panda transfer recorder](https://github.com/yiduoqu/part-aware-sim-control/tree/main/examples/10_heterogeneous/clawhauser_1209). It contains `transfer/scene.json`, `transfer/source_mesh.npz`, and `transfer/commands.npz`. Use a planning checkout for the shared Panda and toy assets.

```bash
python examples/validation/clawhauser/ms_panda/transfer/genesis_replay_panda.py \
    --planning-root "$PLANNING_CHECKOUT" --newton "$NEWTON_RUN" --out "$REPLAY_OUT"
```

The replay checks the reference and source asset hashes and applies the nine recorded joint targets at 60 Hz. It reads the task ID from the handoff. For `hang_tail` (M1) and `hang_ring` (M2), success includes the same named-part pickup check used in Newton, measured from the Genesis FEM vertices and the Panda pad midpoint. The task verdict goes to `result.json`, and `evaluator/run.json` records the command and workcell hashes.

For new handoffs, the December 9 replay policy reports inverted tet substeps and fails on incomplete replay, nonfinite state, or contact overflow. The output also records the strict inversion verdict. Pass `--strict-inversions` to stop on a tet inversion and record a failed replay. Older handoffs use the historical strict policy.
