# Full-FEM Clawhauser workcell

This scene places the heterogeneous Clawhauser tetrahedral mesh on a table between two AIRBOT Play arms with G2 fingers. It reuses the USB hub recorder's FEM and SAP contact settings, arm gains and per-substep health checks. Both arms grip the toy, one on the loop and one on the tail, and one of them then moves it through a program. `programs.json` holds three calibration programs and one held-out program. `observations.py` exports a finished run's sensor files in the USB hub's observation format, and `video.py` renders it from two cameras.

The scene has four roles.

| Role | Scene | Duration | Needs the robot model |
|---|---|---|---|
| `toy` | The toy alone comes to rest on the table under gravity | 2 s | No |
| `settle` | The same, with both arms parked above their grasp centres | 2 s | Yes |
| `ring` | Arm 0 closes on the loop and holds it. Arm 1 stays parked | 5 s | Yes |
| `record` | Both arms grip the toy and one follows the program chosen with `--trajectory` | 11 or 12 s | Yes |

The SAP coupler sizes its rigid fields by degrees of freedom, and the fixed table has none. The `toy` role therefore adds a weightless 20 mm free cube one metre above the table. It touches nothing.

## Inputs and runtime

The scene reads two input directories beside the checkout. It imports nothing from HAG4R-MPC.

| Task-relative location | Input |
|---|---|
| `genesis/` | This branch, based on `yiduo/usb-hub-full-fem` |
| `inputs/examples/10_heterogeneous/assets/clawhauser/` | The complete Clawhauser asset directory from `yiduoqu/part-aware-sim-control`. `geometry.py` pins the SHA-256 of `final_mesh.mesh` and `heterogeneous_params.npz` |
| `inputs/robots/play_g2/` | A copy of `assets/robots/play_g2/` from `ericchen321/HAG4R-MPC` at `3624989aea2925f26166c33f1d09b109ed63aa80`, the commit the USB hub recorder pins: `urdf/play_g2.genesis.urdf`, the eleven STL meshes and `package.xml`. The meshes are Git LFS objects there. `arm.py` holds the joint and finger link names and pins the SHA-256 of the URDF and of both finger meshes |
| `runtime/` or `venv/` | The Python packages, as described below |

The robot package declares the Apache-2.0 license in its `package.xml`. The two finger meshes are identical to those shipped in the USB hub recordings.

`worker.sh` runs on Arrhenius with the package overlay in `runtime/`, as the USB hub recorder does. `venv-worker.sh` runs on any Linux machine with an NVIDIA GPU and `uv`. Its `setup` entry builds `venv/` with CPython 3.13, PyTorch 2.9.1 for CUDA 12.8, this checkout and the pinned NumPy, SciPy, CuPy, cuDSS and nvmath versions of `../usb_hub/runtime-arrhenius.txt`. The environment takes about 10 GB, and the uv download cache about as much again until it is cleared with `uv cache clean`.

Both launchers select the cuDSS sparse direct backend for the implicit FEM solve and the SAP contact solve.

## Layout

The toy keeps the asset frame's orientation. Its mesh origin sits at `object_translation_m`, which leaves the lowest vertex 1 mm above the table before gravity acts. The loop is at the +Y end and the tail at the -Y end. World coordinates are metres with Z up. The table top is at z = 0.

| Part | Label | Asset-frame extent along Y |
|---|---|---|
| Tail | 0 | -110 to -27 mm |
| Body | 1 | -50 to 57 mm |
| Loop and clasp | 2 | 47 to 110 mm |

Arm 0 (`ring`) stands on the -X side and reaches the loop. Arm 1 (`tail`) stands on the +X side and reaches the tail. Both jaws close along world X, across the toy's width. Each base is placed so that its grasp station has nearly the same position in the base frame as in the USB hub workcell, about 0.19 m forward and 0.24 m to the left for arm 0, and 0.21 m forward and 0.24 m to the left for arm 1.

The toy does not stay flat. Its centre of mass lies on the tail side of the belly, so the body pitches about 9° and the tail about 11° tail-down within the first two seconds, and the loop droops about 11° relative to the body at the neck. `ring_tcp_m` and `tail_tcp_m` are therefore world TCP positions measured on the settled toy. At its station the settled loop is 45 mm wide and spans z = 35 to 47 mm. The settled tail is 42 mm wide and spans z = 5 to 42 mm. The parked TCP is `park_height_m` above each station.

## Material

The toy's material is the asset's `heterogeneous_params.npz` with the rows of `part_overrides` in `workcell.json` applied. Each row is a part label, a field and a value that replaces the asset's value for every tetrahedron of that part. The fields are `youngs_modulus_pa`, `poisson_ratio` and `density_kg_m3`. `record.py` writes the resulting material to `evaluator/material.npz` and builds the toy from that file.

| Part | Young's modulus | Poisson ratio | Density | Mass |
|---|---|---|---|---|
| Tail | 0.05 MPa, where the asset has 0.5 MPa | 0.45 | 300 kg/m³ | 17.5 g |
| Body | 0.2 MPa, where the asset has 0.5 MPa | 0.45 | 300 kg/m³ | 100.5 g |
| Loop and clasp | 5 MPa | 0.49 | 300 kg/m³, where the asset has 1100 kg/m³ | 1.9 g |

The loop's density is that of `REFERENCE.part_overrides` in `examples/10_heterogeneous/clawhauser_scene.py` of `yiduoqu/part-aware-sim-control` at `e0b809192aea5a838a11253d4a2b4441fc19d764`, the settings its Clawhauser tasks start from. That table sets the tail to 0.1 MPa and keeps the body at the asset's 0.5 MPa. Both parts are softer here, because the toy looked too stiff for a stuffed plush at those values. The table's third row is a damping of the loop alone. It has no counterpart here, because the recorder's Rayleigh damping is one pair of coefficients for the whole toy. The toy weighs 119.93 g with the overrides and 125.07 g without them. The grasp stations and the numbers in this file are those of the overridden material, and a change to `part_overrides` needs the stations measured again.

### v9 ground truth (2026-12-14)

The table above predates later retunes. `workcell.json` now holds the v9 ground truth. Only object parameters changed, and the solver settings did not. `v9_gt_changes` in `workcell.json` records every change and the reason for it. The v9 toy weighs 125.07 g.

| Part | Young's modulus | Poisson ratio | Density |
|---|---|---|---|
| Tail | 75 kPa | 0.45 | asset |
| Body | 300 kPa | 0.45 | asset |
| Loop and clasp, tets with centroid y < 66 mm (neck and clasp) | 150 kPa | 0.49 | 1100 kg/m³ |
| Loop and clasp, the rest of the ring | 5 MPa | 0.49 | 1100 kg/m³ |

- A `part_overrides` row may carry a fourth element, a region such as `{"y_max_m": 0.066}`. The row then applies only to that part's tetrahedra whose centroid falls inside the region, in the asset frame.
- With the heavier loop and the soft neck, the settled loop hangs 40° below the body. Newton shows 43°, against 7° before this change. `ring_tcp_m` is re-measured on the drooped loop.
- The neck modulus comes from a sweep of the `toy` role with the loop at 1100 kg/m³:

  | Neck E | Loop droop relative to the body | Ring centre drop | Lowest ring point above the table |
  |---|---|---|---|
  | 5 MPa, loop at 300 kg/m³ (before) | 7.4° | -6.1 mm | 38 mm |
  | 5 MPa | 26.1° | 7.7 mm | 19.7 mm |
  | 1 MPa | 30.4° | 10.1 mm | 16.1 mm |
  | 300 kPa | 35.7° | 12.9 mm | 11.8 mm |
  | 150 kPa (chosen) | 40.3° | 15.2 mm | 8.1 mm |
- `fem_friction` rises from 0.8 to 1.765. Pad contact is then sqrt(1.765 × 0.85) = 1.225, which matches Newton's pad friction of 1.2247.
- The toy uses the `stable_neohookean` FEM model by default. This branch implements its gradient and its projected exact Hessian in `genesis/engine/materials/FEM/elastic.py`, and `fem_solver.py` admits the model in the per-substep safety check. Set `CLAW_FEM_MODEL=linear_corotated` to use the earlier model.
- `programs.json` adds `tail-hang` and `loop-hang`. In each, one gripper lifts the toy by that part to z = 0.18 m, carries it sideways and holds it, while the other arm stays parked. These two programs are set with `"solo": true`.
- Six recordings were made with this model:
  - `calibration-2-tail-swing`
  - `calibration-3-tail-squeeze`
  - `calibration-4-tail-lift`
  - `calibration-5-tail-hang`
  - `calibration-6-loop-hang`
  - `held-out-tail-swing-back`

  They were recorded with the cuDSS backends and three Newton iterations. They are about 43 MB each and are not in the repository.

## Grasps

Both arms hold by pad contact and friction alone, as in the USB hub recorder. The scene has no pins and no snap constraints. Each G2 finger is a wedge whose inner face is flat, 4 mm wide at the tip and wider above it. The tip is 5 mm below the TCP. The commanded jaw opening equals the distance between the two inner faces. Each TCP sits 15 mm below the middle of the part it grips, which puts the contact on a wider section of the wedge.

Arm 0 waits one second, descends with the jaw 60 mm open, and closes on the outer sides of the loop at its widest point. The 30 mm jaw command is narrower than the loop, so the 3.2 N finger force limit sets the grip. The loop narrows from 45.1 to 41.8 mm.

Arm 1 descends from 4.7 s and closes on the tail at mid-length. Its 30 mm jaw command sets the grip through the finger position gain, 3.0 N on one pad and 2.4 N on the other, under a 25 N finger force limit. The tail narrows from 42.1 to 34.1 mm. All four pads are loaded together from 5.8 s. These intervals are those of the USB hub's reference program.

The three calibration programs must share this grasp exactly. The calibration adapters rebuild the toy's shape at the start of the fitting window from the landmarks, and they require the landmarks and the pad poses at that instant to agree across the calibration recordings. A force limit holds for a whole run, so the squeeze's higher limit applies to every calibration program and the jaw command sets the grip.

The friction coefficients in `workcell.json` are starting values. The contact pressure gradient, SAP regularization and Rayleigh damping are the USB hub's. They have not been tuned for the plush.

The `penetration` array in `evaluator/samples.npz` is unreliable for the tail arm's left pad. It reports depths of metres in some ticks while the pad load stays at its limit. Measured from the toy's vertices and the pad faces, the toy crosses a pad face by at most 0.60 mm.

## Programs

Every program shares the grasps above and starts its own motion at 6.35 s. Its mover follows waypoints, each a time, an offset from the mover's grasp TCP and a jaw opening. The other arm holds still to the end. A program may override workcell values such as a grasp station or the finger force limits. The run stores the workcell it used in `evaluator/workcell.json` and the program in `evaluator/program.json`.

| Program | Use | Mover | Motion | Workcell changes |
|---|---|---|---|---|
| `tail-bend` | Calibration | Tail arm | Lifts the tail 60 mm, carries it 23 mm along +X, holds, opens and withdraws | None |
| `loop-lift` | Calibration | Loop arm | Lifts the loop 40 mm, carries it 20 mm along -X, holds, opens and withdraws | None |
| `tail-squeeze` | Calibration | Tail arm | Narrows the jaw command from 30 mm to 24 mm and then 12 mm, returns to 30 mm, opens and withdraws | None |
| `tail-tip-diagonal` | Held out | Tail arm | Grips the tail 15 mm nearer its tip, then lifts it 45 mm and carries it 18 mm along +X in one 1.6 s move | Tail grasp station, 2 N finger force limit |

The tail is four times softer than the body. In the lifting programs the body and tail turn nearly together, the neck between the loop and the body takes most of the bending, and the toy leaves the table while it hangs between the two grippers. The angles below are measured against the pose at 5.0 s, when the loop is held and the tail not yet touched. `tail-bend` bends the neck from the tail end. At its peak the body has turned 29° and the loop 11°, and the tail is bent 8° against the body. `loop-lift` bends the neck from the loop end, where the loop turns 34° while the body turns 12°. `tail-squeeze` is the program that compresses the plush. The jaw command sets the finger force through the position gain. The two steps load the pads to 5.1 N and 4.3 N and then to 10.9 N and 9.8 N. They narrow the tail from 34.1 mm at the starting grip to 30.5 mm and 24.5 mm. The tail returns to 34.1 mm at the starting grip and to its free width of 42.1 mm on release.

After release the toy lies on the table again, but not in its settled pose. The end that was carried sideways stays where it was let go, so the body ends turned about the vertical, 11° after `tail-bend`, 6° after `loop-lift` and 11° after `tail-tip-diagonal`. It also stays pitched tail-up, 3° after `tail-bend` and 12° after `tail-tip-diagonal`, held by the loop grip and by friction on the table.

The held-out program grips nearer the tip, where the tail thins between the pads as it is lifted. It closes under a 2 N finger force limit, so the force limit sets the grip and the jaw follows the tail. From 6.0 s to the start of opening, every pad of both arms carries at least 1.6 N in every control sample of all four programs. The lowest load is on the tail arm during the hold at the peak of `tail-bend`, where the lifted tail has thinned between the pads.

## Observations

`observations.py` writes the files the calibration adapters read into the run's `observations/`. They follow the USB hub's observation schema.

| File | Contents |
|---|---|
| `sensors.npz` | Time, joint positions and velocities, wrist and pad link poses, jaw openings, per-pad normal loads, tail width, landmark tracks in the world and in the ring frame |
| `landmarks.json` | The 30 landmarks, each bound to three FEM vertices of one exterior triangle by barycentric weights |
| `apparatus.json` | Table, arm bases, gains, force limits, cameras, the two pad meshes and their mounting, toy mass and placement, units and conventions |
| `recording.json` | The program with its event times, the command archive's SHA-256 and the sample count |
| `geometry/` | The rest mesh, the appearance files, the two pad meshes and the placed vertices of sample zero with the part labels |
| `commands.npz` | Written by `record.py`: the joint references of both arms |
| `overview.mp4`, `closeup.mp4`, `cameras.json`, `image_tracks.npz` | Written by `video.py`: both videos, the camera calibration, and each landmark's pixel and depth-tested visibility in every frame |

Landmark positions are rounded to 1 mm, pad loads to 0.05 N and tail width to 0.1 mm. Landmarks 0 to 6 are on the loop and clasp, 7 to 18 on the body and 19 to 29 on the tail. The ring frame has its origin midway between `loop_left` and `loop_right`, +X from left to right and +Y toward `loop_far`. The tail width is the distance between `tail_width_minus` and `tail_width_plus`, which face each other across the squeeze station.

The three calibration recordings pass `prepare_data.py` and `prepare_contact.py` of the shared calibration workflow on `hanson/usb-hub-guanxiong` with a profile that starts the fitting window at 6.0 s. The rebuilt starting mesh matches the landmarks to 0.22 mm and its smallest tetrahedron volume ratio is 0.86. `calibration/README.md` describes the fits and the Newton rod-task runs that follow.

## Run

On an allocated Arrhenius worker:

```bash
worker="$PWD/genesis/examples/validation/clawhauser/worker.sh"
"$worker" record --trajectory tail-bend --out "$PWD/runs/calibration-1-tail-bend"
```

On another Linux GPU machine, from the task directory:

```bash
worker="$PWD/genesis/examples/validation/clawhauser/venv-worker.sh"
"$worker" setup
"$worker" record --role toy --out "$PWD/runs/clawhauser-toy"
"$worker" record --trajectory tail-bend --out "$PWD/runs/calibration-1-tail-bend"
```

The run first checks the asset's mass of 125.07 g, applies the part overrides and compares the built FEM entity with the result before gravity is enabled. It checks every rest vertex, every ordered tetrahedron, the part labels, the per-element Lamé coefficients and density, the interface face counts and the total mass. It then steps the role's control ticks at 60 Hz with 12 physical substeps each. `--steps` cuts a role short. A substep that is nonfinite, inverts an element or overflows the contact buffer stops the run. `evaluator/samples.npz` holds the joint states, link poses and per-pad loads by part at every tick, and `evaluator/vertices_m.npy` the toy's vertices.

To export the observations of a finished program run and render it:

```bash
"$worker" observations "$PWD/runs/calibration-1-tail-bend"
"$worker" video "$PWD/runs/calibration-1-tail-bend"
```

The video step writes `overview.mp4`, `closeup.mp4`, `cameras.json` and `image_tracks.npz` into the run's `observations/`. Both videos are 1280 by 720 at 30 frames per second, and frame `f` shows control sample `2*f`. The toy is drawn with its textured surface mesh, each vertex following its bound FEM vertex. The arms are set to the recorded joint positions, and every link pose is checked against the recorded one. The overview camera stands on the -X side, 0.26 m above the table, and shows the whole toy and both grippers from above. The close-up camera stands on the +X side, 0.11 m above the table, and shows the toy side-on. `cameras` in `workcell.json` gives each eye, look-at point and vertical field of view. `--preview` with a list of ticks writes those frames as PNG files into `evaluator/preview/` instead.

`evaluator/settling.json` reports the result over the last ten ticks. The toy has settled when `table_load_over_weight` is close to 1 and `max_vertex_speed_m_s` is close to 0. `part_centre_drop_m` gives how far the tail, body and loop have dropped from their placed heights. `evaluator/completed.json` gives the wall time and the median time of one control tick.
