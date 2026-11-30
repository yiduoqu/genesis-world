# Full-FEM USB hub calibration recording

The recorder builds one implicit corotated tetrahedral body and two independently actuated AIRBOT Play arms. A stationary table supports the start of the motion. Both arms use the G2 finger collision meshes and measured joint dynamics. The distal collar and plug are free of gripper contacts. The release and any table contact are timed from the native impulses.

## Inputs and runtime

Use a dedicated Genesis checkout under a task directory. The Arrhenius worker resolves the following paths from its own checkout.

| Task-relative location | Input |
|---|---|
| `genesis/` | This feature branch, based on `cc465592a296d079bcba457c10f2cd9174493d40` of `ericchen321/genesis-world` |
| `inputs/examples/10_heterogeneous/assets/usb_hub_gen_coarse/` | The complete directory from `yiduoqu/part-aware-sim-control` at `737cb81a10f62d317c066b223e3385bc875b7569`, Git tree `2ccebb4a2f27862b1581603b4bb4fd2e8944a6b7` |
| `inputs/hag4r/` | `ericchen321/HAG4R-MPC` at `3624989aea2925f26166c33f1d09b109ed63aa80`, including the self-contained Play/G2 URDF and CAD |
| `runtime/` | Python package overlay for the existing Arrhenius GH200 module. Versions are in `runtime-arrhenius.txt` |

The worker loads `GPU/PyTorch/2.9.1-CUDA-12.9.1-eb`. Genesis uses CUDA FP64, a sparse direct implicit FEM solve and native SAP contact with a cuDSS full-Hessian solve. The packaged worker uses the system EGL driver for offscreen rendering.

## Geometry and contact

Before enabling gravity, the recorder verifies the asset manifest and reads the active GPU state. It compares every rest vertex after undoing the workcell translation, every ordered tetrahedron, every material assignment, per-element Lamé coefficients and density, connected interfaces and total mass. The original hub has 2,462 vertices and 6,974 active tetrahedra in four finite-stiffness regions. The scene bypasses the source asset's rigid groups. There are no hub pins or snap constraints.

The jacket has no interior pressure samples at the tet vertices. The opt-in tri/tet contact mode evaluates distance to the original exterior at the clipped rigid triangle's patch centroid and transforms the resulting pressure gradient by the element deformation. Native SAP distributes each impulse through the tetrahedron barycentric weights and articulated finger Jacobian. The optional tangential time scale gives a finite pre-sliding patch force proportional to slip speed. The native Coulomb cone bounds the impulse. The four original material regions, element connectivity and degrees of freedom remain those of the asset.

## Run and replay on an allocated worker

The worker expects its launcher to supply `WORKER_INDEX` and a visible GPU. Each recording writes to a fresh directory. Use a separate output path for each worker.

```bash
worker="$PWD/genesis/examples/validation/usb_hub/worker.sh"
"$worker" record --role record --out "$PWD/runs/capture"
"$worker" record --role record --replay "$PWD/runs/capture/observations/commands.npz" --out "$PWD/runs/replay"
"$worker" record --role record --replay "$PWD/runs/capture/observations/commands.npz" --substeps 16 --out "$PWD/runs/refined"
"$worker" video "$PWD/runs/capture"
"$worker" validate "$PWD/runs/capture" "$PWD/runs/replay" "$PWD/runs/refined"
"$worker" package "$PWD/runs/capture"
```

The replay reads the acquisition workcell and the recorded number of physical substeps from the evaluator receipt. It applies the archived joint reference at every tick after resetting the object and both arms. A refinement explicitly overrides the number of substeps per control interval. The Arrhenius `replay-worker.sh` entry point accepts an absolute capture directory and a fresh replay directory through the handoff launcher.

## Common observations

Supply the contents of `observations/` to each of the three future fits. The initial state is sample zero. Command `k` acts during the interval from sample `k` to sample `k+1`. Both cameras render sample `2*f` at frame `f`. Robot poses use metres, world coordinates and wxyz quaternions. The prismatic finger coordinates use metres. The aperture channel is the sum of the two measured finger displacements.

| File | Contents |
|---|---|
| `geometry/` | Original Medit mesh, bound appearance, part labels and quantized starting shape |
| `commands.npz`, `apparatus.json` | Initial joint state, both dispatched command streams, bases, gains, effort limits, timing and units |
| `sensors.npz` | Robot encoders and poses, per-pad normal loads, housing width, persistent world and housing-relative marker tracks |
| `landmarks.json` | Fixed barycentric definitions of 17 markers on the original exterior |
| `overview.mp4`, `closeup.mp4`, `cameras.json`, `image_tracks.npz` | Synchronized RGB, world-to-camera calibration, visible pixels and per-marker visibility |
| `SHA256SUMS` | Individual digests for archive verification |

`evaluator/` holds the material values, exact FEM vertex histories, native contact and solver diagnostics, and numerical settings. `validation/` holds the comparison metrics, signal plot and decoded-media checks. A marker's motion in the gripper frame includes both slip and local deformation. The housing width is the distance between two persistent opposing face markers. Accuracy below an instrument's declared resolution is reported only in the evaluator results.
