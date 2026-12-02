# Calibration from Genesis observations

Run the scripts from the Genesis repository root using the Python environment for each solver. Every script takes a `--profile` JSON file. The profile selects the training clips, cameras, sample rates, landmark groups, and contact and scoring windows. It also sets the stiffness priors and the EMPM grid and contact parameters.

1. `prepare_data.py` reads the measured Genesis landmarks and pad poses and samples the supplied rest mesh and pad geometry. It writes per-clip tracks and combined PhysTwin inputs.
2. `prepare_contact.py` selects frames with sustained pad contact and reconstructs the grasp-start mesh from the measured landmarks. It writes the contact windows used by both baselines.
3. `run_phystwin.py` fits the native mass-spring solver across the contact windows. `run_empm.py` fits Young's modulus and Poisson ratio using the native MPM solver and recorded pad motion. `fit_newton.py` tunes the hybrid modulus against full training recordings through the supplied handoff backend.
4. `compare_fits.py` aligns the saved predictions to the measured frames, recomputes the errors, and checks the EMPM and Newton rankings. Its JSON includes a stationary baseline, the common grasp-window errors, and the full-recording Newton scores.

Each fit writes a `result.json` receipt and per-clip `.npz` predictions. Empirical settings belong in the profile. The adapters expect the Genesis observation schema with a tetrahedral rest mesh, bound landmarks, and the same pad geometry per arm. Reuse the same profile, output directory, and flags with EMPM's `--resume` to recover completed trials after an interruption.

See the USB hub example for the profile and complete commands. [USB hub example](../usb_hub/calibration/README.md)
