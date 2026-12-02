# Clawhauser calibration

The three calibration recordings of `../README.md` are fitted with the shared workflow in `examples/validation/calibration` of `hanson/usb-hub-guanxiong` at `0204e5b37b4d07b1b2473ebb7b9a786b86dc9d8d`. Its USB hub README describes the adapters and the three fits. This directory holds what differs for the Clawhauser.

| File | Use |
|---|---|
| `profile.json` | The clips, the 30 landmarks split into loop, body and tail, the fitting window from 6.0 s, the EMPM grids and the modulus priors |
| `handoff/` | The object-specific modules of the hybrid Newton replay, and `assemble.sh`, which lays out the directory `fit_newton.py --handoff` reads |
| `run_hybrid_hang.py`, `run_phystwin_hang.py`, `run_empm_hang.py` | Run the planner's Clawhauser rod task with each fitted model |

The modulus priors are the asset's 0.5 MPa for stuffed plush. They do not follow the recorder's `part_overrides`.

## Fits

From the root of a checkout of `hanson/usb-hub-guanxiong` that also contains this directory, with the two calibration submodules initialized:

```bash
task=/workspace/diagen/clawhauser-task
results=$task/calibration
scripts=examples/validation/calibration
profile=examples/validation/clawhauser/calibration/profile.json
```

The adapters and the PhysTwin fit take the same arguments as for the USB hub.

```bash
python "$scripts/prepare_data.py" --profile "$profile" --recordings "$task/recordings" --out "$results/data"
python "$scripts/prepare_contact.py" --profile "$profile" --recordings "$task/recordings" \
  --prepared "$results/data" --out "$results/contact-data"
python "$scripts/run_phystwin.py" --profile "$profile" --phystwin third-party/phystwin \
  --data "$results/contact-data" --out "$results/phystwin/official-fit"
```

The offline EMPM fit starts from the profile's first modulus prior and a Poisson ratio of 0.30. It always uses the profile's fine grid, which keeps the standard 5.73 mm spacing here and adds the tetrahedron centroids as particles. Its AdamW learning rate is `1e-4` with Young's modulus in MPa. Fifty iterations at that rate can move Young's modulus by at most 6.3 kPa and the Poisson ratio by at most 0.0063, so the selected model stays at the starting values to within about 1%. `--initial-young-pa` sets a different start.

```bash
python "$scripts/fit_empm_offline.py" --profile "$profile" --empm third-party/empm \
  --recordings "$task/recordings" --prepared "$results/contact-data" \
  --out "$results/empm/official-offline-fit"
```

The hybrid replay fits one Young's modulus shared by the tail and the body. The loop and clasp are one rigid body tied to the body's nodes. The export rescales the class densities to the recorded mass. The replay runs at the step schedule of the planner's Clawhauser rod task, 20 substeps of 160 Chebyshev iterations per 60 Hz tick, where the USB hub replay uses 40 substeps of 90 iterations. The other solver and contact settings are the USB hub handoff's.

```bash
bash examples/validation/clawhauser/calibration/handoff/assemble.sh "$task/usb-hub-handoff" \
  "$task/recordings" "$task/clawhauser-handoff"
python "$scripts/fit_newton.py" --profile "$profile" --handoff "$task/clawhauser-handoff" \
  --planner "$task/planner-e0b8091" --out "$results/newton/fit01"
python "$scripts/compare_fits.py" --profile "$profile" --prepared "$results/contact-data" \
  --recordings "$task/recordings" --phystwin "$results/phystwin/official-fit" \
  --empm "$results/empm/official-offline-fit" --newton "$results/newton/fit01" \
  --out "$results/fit_comparison.json"
```

## Newton Clawhauser-on-rod task

The three runners follow the USB hub's `run_*_drape.py`. They use the Clawhauser rod scenes of `yiduoqu/part-aware-sim-control` on `hanson/model-representation-integration` at `29bc158433bce12f864e9eecdcf5661ab4712cf2`, and that checkout's Newton environment. In all three the arm pinches the tail, lifts the toy until it hangs, slides the loop onto the rod's free end and lets go. Each run writes a video, the trajectory, the task result and `material_provenance.json`, which records that the fitted values were read back from the live solver.

- The hybrid runner builds the toy from the winning calibration asset: its per-tet materials, rigid groups, tet damping and attachment settings. The rod scene keeps its own contact settings and geometry. The runner requires the scene's 20 substeps to match the calibration and passes on the calibration's iteration count. `--grasp loop` pinches the loop instead, which only the hybrid scene supports.
- The PhysTwin runner transfers the fitted object springs and damping to the asset's rest pose at the mass of the planner's mass-spring Clawhauser. The checkpoint's controller springs are dropped.
- The EMPM runner applies the selected Young's modulus and Poisson ratio to the tail and body particles of the scene's default model, `clawhauser_coarse_e100`. The loop and clasp keep that model's values, as the housing and the plug do in the USB hub runner. The solver settings are those of the USB hub runner.

From this repository's root, set `hang` before changing into the planner checkout.

```bash
hang="$PWD/examples/validation/clawhauser/calibration"
cd /path/to/part-aware-sim-control
export PYTHONPATH="$PWD:$PWD/examples/10_heterogeneous"
export ROBOSIMSTUDIO_RENDERER=tiled

uv run --no-sync python "$hang/run_hybrid_hang.py" --fit "$results/newton/fit01" \
  --out "$results/hang/hybrid"
uv run --no-sync python "$hang/run_phystwin_hang.py" --fit "$results/phystwin/official-fit" \
  --prepared "$results/contact-data" \
  --observations "$task/recordings/calibration-1-tail-bend/observations" --out "$results/hang/phystwin"
uv run --no-sync python "$hang/run_empm_hang.py" --fit "$results/empm/official-offline-fit/result.json" \
  --out "$results/hang/empm"
```

The runners have not yet been run against completed fits of the current recordings.
