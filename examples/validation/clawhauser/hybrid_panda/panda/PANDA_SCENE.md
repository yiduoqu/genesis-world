# Clawhauser rod hang with the Franka Panda (RoboSimStudio)

The AIRBOT (6-DOF) rejected most SIMPACT plans at IK: its wrist can only turn about world X from −21° to +48° near the rod.
This variant puts RoboSimStudio's registered `panda` (robosuite export, `franka_hand_robosuite`) into the same rod scene.

## What changes and what does not
- `arm_gripper_panda.py` has the same public interface as `examples/10_heterogeneous/arm_gripper.py`. `simpact-panda/worker.py` and `run_hang_panda.py` put it in `sys.modules["arm_gripper"]` before the scene loads.
- These stay as they are: the planner code, the rod scene, the toy, the physics, the gates, the camera, the 20 N grip cap, the finger servo, the pad friction, and the 5° / 10 mm IK tolerances. The shared `genesis/.../simpact` directory is also unchanged.
- The Panda arm uses the gains from Newton's Franka example (ke 650, kd 100) with MJCF gravcomp. After 1 s of holding, the TCP error is < 0.01 mm.
- The prompts (`simpact-panda/prompts`, diff in `prompt-panda.diff`) replace AIRBOT with Panda and add an explicit ACTION SPACE section, covering the TCP workspace and the wrist turn ranges. Both were measured with the worker's own IK. The prompts give no strategy hint.
- The geometry the planner sees reports the Panda's own pads: 8 × 16 × 16 mm, with a maximum opening of 0.079 m.

## Mount (`probe_panda.py`, `probe_results.json`)
Ranges are continuous-route wrist turns in degrees, tool down, with 5° / 2 mm tolerance.

| mount (surface frame) / grasp | loop pickup X | Y | Z | rod height X | Y | Z |
|---|---|---|---|---|---|---|
| (−0.55, 0) yaw 0 / half turn x | −100…+180 | −26…+113 | −88…+180 | −152…+180 | −57…+147 | −80…+180 |
| (−0.55, 0) yaw 0 / half turn y | ±180 | −26…+113 | ±180 | ±180 | −57…+180 | ±180 |
| **(−0.50, −0.10) yaw 10 / half turn y (chosen)** | **±180** | **−24…+140** | **±180** | **±180** | **−63…+180** | **±180** |
| (−0.45, 0) yaw 0 / half turn y | ±180 | −17…+180 | ±180 | ±180 | −34…+180 | ±180 |
| (−0.48, −0.35) yaw 40 / half turn y | −113…+177 | −177…+113 | ±180 | ±180 | ±180 | ±180 |
| (−0.13, −0.55) yaw 90 / half turn y | −67…+36 | ±152 | ±180 | −52…+60 | ±180 | ±180 |

At the tail pickup, the chosen mount reaches X ±180, Y −23…+143 and Z −180…+170.

The TCP workspace with the tool down covers world x 0.27–0.89 m, y ±0.6 m, and z from the table to at least 1.35 m.

The AIRBOT's ranges in the same scene: pickup X −34…+24, Y −38…+78, Z −77…+180; rod X −21…+48, Y −41…+92, Z −78…+180.

## Pads (measured)
- The pad faces sit at ±0.5 mm when closed and ±39.5 mm when open (`PAD_INNER_OFFSET` −0.5 mm).
- Each pad spans from 4.4 mm below the TCP (`gripper0_eef`) to 11.6 mm above it. `PAD_RISE` is +1.6 mm, so the pad bottoms land where the scene's claw pads do (1 mm above the bench).
