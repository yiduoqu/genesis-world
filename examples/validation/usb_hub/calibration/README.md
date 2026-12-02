# USB hub calibration

The three Genesis training recordings are under `D:/DATA/diaggen-follow-up/usb-hub-mass-spring-gpu-handoff/mass-spring-gpu-handoff/recordings`. Each has two camera videos, 60 Hz pad poses and loads, 17 tracked 3D landmarks, and the undeformed mesh. The scripts below use the 3D simulation measurements directly. They bypass RGB-D segmentation, depth reconstruction, point tracking, and Gaussian rendering.

The official PhysTwin and EMPM sources are checked out at `third-party/phystwin` and `third-party/empm`. The fit drivers check the upstream URL and the cleanliness of the source. Use a fresh environment for each project's Python and CUDA dependencies. The PhysTwin driver uses the upstream graph builder, loader, Warp solver, and differentiable loss. It searches global stiffness and damping with CMA-ES, then updates the stock trainable parameters with Adam. It resets physical state between the three recordings and uses one set of learned weights across them. Both EMPM drivers use the upstream MPM solver with moving contact regions driven by the recorded pad poses.

Both baseline fits use continuous grasp. The adapter starts at 5.1 s, where both grasps are loaded, and ends before opening. It checks every intervening 60 Hz load sample against 0.10 N on each of the four pads. It reconstructs the contact-start mesh from the measured landmarks and the undeformed mesh and checks both the 3D landmark residual and element orientation. This is an estimate of the dense initial state. Its stress and velocity start at zero.

EMPM's grid contact adapter uses the recorded table dimensions and clips
incoming velocity at the nearest face. It translates the upstream trainer's
15 mm half-width contact cuboids with the four recorded pads. Where two
cuboids overlap, the nearest center determines the grid node's velocity.
PhysTwin uses its upstream infinite
ground plane. This matters for the terminal, which hangs below the tabletop
beyond the table edge throughout the three grasp windows.

The forward-only EMPM CMA-ES search starts from the handoff's 3 MPa elastic prior and evaluates
8 and 1.5 MPa before refining Young's modulus and Poisson ratio with CMA-ES.
Each candidate is evaluated on all three grasp windows. The grid retains the
original 5.73 mm spacing and extends beyond the table. A trial that reaches
the simulator's outer grid clamp cannot be selected. The adapter preserves
the upstream trainer's damping over elapsed time and reduces the step size
as needed to keep the initial elastic Courant number at or below 0.45.
When trial replays fail, CMA-ES favors proposals that finish more frames
before failure. Use `--cma-start YOUNG_PA POISSON` to start from an earlier
trial in a new output directory and skip the initial bracket.
Resume an interrupted EMPM fit with the same settings and output directory
and add `--resume`. The driver verifies saved trials against the original
search proposals and reruns the interrupted trial.
Use `--fine-grid` to halve the cell width for the thin cable. This uses a
rectangular domain with room around the recorded trajectories and rejects any
candidate that touches the numerical domain boundary during integration.
The finer grid uses tetrahedron centroids alongside the source vertices
to keep the thin sections connected through grid transfers. Each tetrahedron
contributes the same total volume in both discretizations.

The hybrid Newton fit uses all three full recordings. It keeps the handoff's Newton and planner revisions, prescribed pad poses, solver settings, and surface contact. It evaluates up to five cable moduli and reports both the archival RGB score and a 3D landmark error. The 3D criterion weights grasp/lift, main motion and release equally, and within each phase weights housing, jacket, collar and plug equally. The search ends early when every clip is within 5 mm, or picks the lowest mean 3D error after five candidates.

From the Genesis repository root in WSL, initialize the two calibration submodules and set the handoff and output paths.

```bash
git submodule update --init third-party/phystwin third-party/empm
handoff=/mnt/d/DATA/diaggen-follow-up/usb-hub-mass-spring-gpu-handoff/mass-spring-gpu-handoff
results=/mnt/d/DATA/diaggen-follow-up/usb-calibration
scripts=examples/validation/calibration
profile=examples/validation/usb_hub/calibration/profile.json
```

Create the adapter outputs in fresh directories using a Python environment with NumPy, SciPy and trimesh.

```bash
python "$scripts/prepare_data.py" --profile "$profile" --recordings "$handoff/recordings" --out "$results/data"
python "$scripts/prepare_contact.py" --profile "$profile" --recordings "$handoff/recordings" \
  --prepared "$results/data" --out "$results/contact-data"
```

Run PhysTwin first with a CUDA environment containing its native physics dependencies. Add `--smoke` to exercise native forward and backward passes on three frames per clip. The fit writes its selected parameters and the predicted 3D tracks to the output directory.

```bash
python "$scripts/run_phystwin.py" --profile "$profile" --phystwin third-party/phystwin \
  --data "$results/contact-data" --out "$results/phystwin/official-fit"
```

Once PhysTwin finishes, run EMPM with its own CUDA environment. Both EMPM drivers use Warp 1.8.1 and the upstream physics dependencies, including jaxtyping and PyVista.

The offline EMPM fit follows the paper's AdamW setup with a learning rate of
`1e-4` and Young's modulus expressed in MPa. It starts from the 3 MPa handoff
prior and a Poisson ratio of 0.30. It uses the first 35 frames of each grasp
window, matching the upstream offline trainer's frame cap. The available
per-frame point cloud consists of the 17 measured landmarks, which also
provide the labeled correspondences for the tracking term. Mass and density
are fixed from the handoff. The integration step is constant over the fit
and uses the reachable parameter bounds for the configured AdamW iterations.
The fit records its lowest-loss iteration and
evaluates that model across all three full grasp windows.
After an interruption, repeat the command with `--resume` and the same paths
and fit options. The checkpoint keeps the AdamW state and completed clips.

```bash
python "$scripts/fit_empm_offline.py" --profile "$profile" --empm third-party/empm \
  --recordings "$handoff/recordings" --prepared "$results/contact-data" \
  --out "$results/empm/official-offline-fit"
```

For a forward-only CMA-ES fit, use the original driver. Add `--smoke` to check one video interval.

```bash
python "$scripts/run_empm.py" --profile "$profile" --empm third-party/empm \
  --recordings "$handoff/recordings" --prepared "$results/contact-data" \
  --out "$results/empm/official-fit"
```

For the hybrid replay, use the package versions in the handoff's `code/requirements.txt`. The planner directory must contain `examples/10_heterogeneous/rigid_part_body.py`, `robosimstudio_materials`, and `robosimstudio` from revision `e0b809192aea5a838a11253d4a2b4441fc19d764`. A Git archive of those paths is sufficient. The runner imports the Newton source shipped in the handoff.

```bash
python "$scripts/fit_newton.py" --profile "$profile" --handoff "$handoff" --planner /root/pm/usb-planner \
  --out "$results/newton/fit01"
```

Once a run has saved predictions, verify its scores and compare the models on
the same three grasp windows. The report also keeps the full-recording Newton
score used to select the hybrid modulus.

```bash
python "$scripts/compare_fits.py" --profile "$profile" --prepared "$results/contact-data" \
  --recordings "$handoff/recordings" --phystwin "$results/phystwin/official-fit" \
  --empm "$results/empm/official-offline-fit" --newton "$results/newton/fit01" \
  --out "$results/fit_comparison.json"
```

## Newton cable-on-rod task

The three runners use the rod scenes in the `part-aware-sim-control` checkout and its Newton environment. Run them from that checkout with the `examples/10_heterogeneous` modules on `PYTHONPATH`. Each writes a video, the trajectory, the task result and a receipt that verifies the fitted values in the live solver.

- The hybrid runner uses the winning per-tet material arrays, rigid groups and cable damping from the Newton calibration. The rod scene defines its own contact settings.
- The PhysTwin runner transfers the fitted object springs and damping to the flat starting geometry at the hub's known mass. The robot grasps through Newton contacts. The checkpoint's controller springs were used for the recorded grasp only.
- The EMPM runner applies the selected Young's modulus and Poisson ratio to the cable particles in the Newton implicit MPM asset.

From the Genesis repository root, set `drape` before changing into the planner checkout. Use the `handoff` and `results` paths defined above and substitute the actual completed fit directories.

```bash
drape="$PWD/examples/validation/usb_hub/calibration"
cd /path/to/part-aware-sim-control
export PYTHONPATH="$PWD:$PWD/examples/10_heterogeneous"
export ROBOSIMSTUDIO_RENDERER=tiled

uv run --no-sync python "$drape/run_hybrid_drape.py" --fit "$results/newton/fit01" \
  --out "$results/drape/hybrid"
uv run --no-sync python "$drape/run_phystwin_drape.py" --fit "$results/phystwin/official-fit" \
  --prepared "$results/contact-data" --observations "$handoff/recordings/calibration-1-reference/observations" \
  --out "$results/drape/phystwin"
uv run --no-sync python "$drape/run_empm_drape.py" --fit "$results/empm/official-offline-fit/result.json" \
  --out "$results/drape/empm"
```
