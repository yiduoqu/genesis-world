# Part-wise VLM calibration

Protocol version `partwise-vlm-v1.2` makes VLM calibration the default entry
point for hybrid FEM, mass–spring and MPM models in Newton. Run
`calibrate.py --method vlm` for this method. The other method is
`--method native`, which invokes the selected representation's existing
fitter, including its original initialization and optimization procedure.
Its mass–spring fitter is PhysTwin and its MPM fitter is EMPM.

## Task profiles and replay adapters

The VLM proposal, scoring and candidate-selection loop is independent of the
object and robot. A campaign specification supplies `observation_context`,
arbitrary integer part labels with bounds, and a `worker_task` for each
representation. The worker task names an importable `replay_adapter` as
`module:callable` and contains that adapter's scene settings. The controller
adds the representation, candidate asset path and episode reference scene.
The adapter receives the worker CLI arguments and owns command decoding,
reset, simulation and physical-validity checks. Other objects need their own
scene adapter and measured reference data.

Optional `comparison.part_colors` maps part labels to RGB values. Otherwise
colors are assigned across the observed labels. Optional `comparison.guides`
contains line segments with two world-space `points`, RGB `color` and an
optional `radius_m`. Plot bounds follow the reference data and these guides.
Markers have no assumed ordering or object-specific polyline connections.

Hybrid profiles must set `asset_options.scalar_part` to the label supplying
the existing scalar runtime stiffness and damping fields. Per-tet modulus
and density are still written for every part. Supporting independent runtime
damping across several flexible regions requires a compatible scene adapter.
The mass-spring and MPM writers retain their native asset formats.

The USB profile and AIRBOT workcell adapter are supplied by
`hpc/usb_simpact/prepare_vlm_campaign.py` in diaggen-follow-up and
`part_aware_control.usb_calibration_replay` in part-aware-sim-control.
USB geometry, colors, rigid-group assumptions and fixture locations belong
there. The shared controller has no USB task name or fixed part count.

This version requires a new frozen campaign. The completed December 3 USB
study used `partwise-vlm-v1.1` at commit `722d5b01` and worker commit
`7305d970`. Keep those versions for its saved-output audits and replay.

## Reference and split

Freeze the source revision, geometry, material archive, solver settings,
robot, workcell, command archives and observed trajectories in `protocol.json`
before evaluating the first candidate. Store SHA-256 digests of every input.
Calibration reads observed motion and images. Oracle material values are
excluded from the VLM prompt. Genesis supplies the reference observations
and evaluates each final SIMPACT plan with the frozen asset and physics.

The December 3 USB campaign uses Yiduo's published 0.25 MPa jacket/root
asset from `yiduoqu/part-aware-sim-control` revision
`5b717f580f73fd83ad3a52db2ebe72fa0cba94c4`. The published commissioning
and early-release recordings supply two independent training episodes with
different resets and commands. Both complete trajectories contribute to
candidate selection. Each new SIMPACT plan supplies a subsequent transfer
evaluation. These are new-plan evaluations on the same object and workcell.

The reference engine is Genesis revision
`16bb93fca55adfa30c9f81f02d347c4988134d00`, using the published FP64
sparse-direct FEM and SAP settings, 12 physics steps per 60 Hz command,
and the published per-part material archive. CPU and GPU executions record
their backend and numerical differences. The same robot geometry, reset,
joint targets, gains, effort limits, bench and rod coordinates are used in
Newton wherever their engine APIs support them. Record the resolved values
and any contact or discretization differences with every rollout.

## Parameters

Each model has its own parameter vector with one row per labeled part.
The four USB parts are housing, jacket/root, distal collar and plug.

| Representation | Elastic parameter | Mass parameter | Damping parameter |
| --- | --- | --- | --- |
| Hybrid | Young's modulus in Pa for flexible parts | Density in kg/m³ per tetrahedral part, including rigid groups | Tet viscosity in Pa s |
| Mass–spring | Per-part spring-stiffness multiplier | Per-part total mass in kg, distributed over its particles using fixed volume weights | Per-part dashpot multiplier |
| MPM | Young's modulus in Pa per material-point part | Density in kg/m³ per material-point part | Relaxation time in s |

The hybrid's rigid groups remain its representation choice. Their elastic
parameters are inactive and are marked fixed. Mass–spring interface springs
use the harmonic mean of their endpoint stiffness multipliers and the
geometric mean of their endpoint damping multipliers. Particle mass stays
positive and the sum for each part matches its proposed mass. MPM preserves
the EMPM-style point sampling and uniform initial point volumes and masses.
Its point volumes and graph topology stay fixed during calibration. Density changes
update both particle mass and solver inverse mass through the normal asset
loader. Hybrid density changes also update rigid-body mass and inertia.

Geometry, topology, particle sampling, contact parameters, Poisson ratio,
robot gains and integration settings are frozen during a campaign. Bounds,
initial values and the set of active parameters are written before the first
rollout. An explicit stability failure is recorded as a failed candidate.
Any stability cap inherited from the mass–spring seed is disclosed. A
proposal's requested and realized stiffness and mass are recorded together.

## Proposal, replay and selection

1. Evaluate the initial parameter vector on every training episode, always
   resetting the object and robot to that episode's initial state.
2. Render synchronized reference and predicted observations at the same
   fixed times and camera projections. Supply those images, the current
   parameter vector, bounds, measured errors and prior candidate history
   to the VLM. Include pickup, carry, rod loading and release.
3. Request one complete part-wise parameter vector and a short physical
   explanation identifying the observed discrepancy for every changed
   part. Validate the structured response against the frozen bounds.
4. Replay each proposal from initialization on every training episode.
   Measure the time-aligned 3D landmark error. Average equally over parts,
   equally over the declared motion phases and equally over episodes.
   Save each part/phase/episode contribution. Any incomplete, nonfinite
   or physically invalid rollout is ineligible for selection.
   Preserve its finite replay prefix, completed control count and failure
   reason. Include its comparison images in the next proposal when the
   search has no eligible candidate. Continue evaluating the other episode
   from its own reset. Images identify the observed prefix duration.
5. Repeat for the predeclared proposal budget. Select the eligible candidate
   with the lowest measured objective, including the initial candidate.
   Break an exact tie by the earlier candidate index. Replay is resumable
   at completed episode boundaries. Resume verifies the protocol, inputs,
   code and saved parameter digests.

The PhysTwin-style initialization retains its native neighborhood graph,
uniform initial particle masses and strain-based spring prior, converted to
Newton's extension-based spring units. The EMPM-style initialization retains
its material points, uniform initial volume/mass assignment and elastic
material prior. VLM fitting is an additional parameter-estimation method.
The existing native initialization and fitting entry points remain available.

The default budget is three VLM proposals after the initial candidate for
each representation. Each proposal uses the same model identifier, prompt
template, response schema and image-sampling times recorded in the protocol.
All proposal responses, prompts, input images, command lines and simulator
receipts are retained. Replaying the saved proposals reproduces the search
without calling the VLM. A new VLM invocation can produce a different valid
proposal, even when its model identifier and prompt are identical.

Motion constrains mass ratios and stiffness-to-density ratios. Absolute mass
can remain weakly identified, especially under prescribed tool motion.
Record measured contact loads and the model's part masses alongside the
motion fit. Report the resulting values as fitted simulation parameters.
The procedure makes no claim of uniquely identifying physical densities.

## Final artifacts

Save the selected parameter JSON, loadable Newton asset bundle, fit history,
per-episode predictions, comparison images and provenance receipt under one
campaign directory. The calibration command defaults to this VLM stage.
The December 3 campaign proceeds directly to SIMPACT after this stage.

Use the exact selected asset bundle for planning. Export the selected plan's
joint commands and replay them in the frozen Genesis reference. Retain and
decode both complete videos and store the success measurements, asset hashes
and command hashes with each transfer. Local physics runs execute serially.
Jupiter runs may execute in parallel on separate GPUs. For duplicate runs,
use the first complete, verified result and retain the origin of its receipt.
