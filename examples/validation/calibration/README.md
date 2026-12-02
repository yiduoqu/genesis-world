# Calibration from Genesis observations

Run the scripts from the Genesis repository root using the Python environment for each solver. Every script takes a `--profile` JSON file. The profile selects the training clips, cameras, sample rates, landmark groups, and contact and scoring windows. It also sets the stiffness priors and the EMPM grid and contact parameters.

1. `prepare_data.py` reads the measured Genesis landmarks and pad poses and samples the supplied rest mesh and pad geometry. It writes per-clip tracks and combined PhysTwin inputs.
2. `prepare_contact.py` selects frames with sustained pad contact and reconstructs the grasp-start mesh from the measured landmarks. It writes the contact windows used by both baselines.
3. `run_phystwin.py` fits the native mass-spring solver across the contact windows. `run_empm.py` fits Young's modulus and Poisson ratio using the native MPM solver and recorded pad motion. `fit_newton.py` tunes the hybrid modulus against full training recordings through the supplied handoff backend.
4. `compare_fits.py` aligns the saved predictions to the measured frames, recomputes the errors, and checks the EMPM and Newton rankings. Its JSON includes a stationary baseline, the common grasp-window errors, and the full-recording Newton scores.

`fit_empm_offline.py` implements the [EMPM paper's offline fit](https://arxiv.org/html/2601.17251v1#S3.SS3).
It backpropagates through the training prefix of each clip, sums Chamfer and
squared 3D tracking losses over the measured landmarks, and uses AdamW to
estimate one Young's modulus and Poisson ratio. It selects the parameters
with the lowest training objective and replays them on the full grasp windows.
`run_empm.py` retains the separate forward-only CMA-ES fit.

Each fit writes a `result.json` receipt and per-clip `.npz` predictions. Empirical settings belong in the profile. The adapters expect the Genesis observation schema with a tetrahedral rest mesh, bound landmarks, and the same pad geometry per arm. Reuse the same profile, output directory, and flags with EMPM's `--resume` to recover completed trials after an interruption.

See the USB hub example for the profile and complete commands. [USB hub example](../usb_hub/calibration/README.md)
