import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import calibrate
import numpy as np
import vlm_assets
from PIL import Image


class CalibrationProfiles(unittest.TestCase):
    def test_non_usb_task_with_sparse_part_labels_is_scored_and_rendered(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "candidate-000"
            episode_out = output / "fold"
            episode_out.mkdir(parents=True)
            times = np.array([0.0, 0.1, 0.2])
            points = np.tile([[2.0, 3.0, 4.0], [2.1, 3.1, 4.1]], (3, 1, 1))
            np.savez(
                root / "reference.npz",
                time_s=times,
                points_world_m=points,
                marker_world_m=points,
                marker_part_ids=[4, 9],
                point_part_ids=[4, 9],
            )
            np.savez(episode_out / "predictions.npz", time_s=times, points_world_m=points, marker_world_m=points)
            (root / "commands.npz").write_bytes(b"task-specific command archive")
            vlm_assets.save_json(
                episode_out / "result.json",
                {
                    "valid": True,
                    "complete": True,
                    "reference_sha256": vlm_assets.digest(root / "reference.npz"),
                    "command_sha256": vlm_assets.digest(root / "commands.npz"),
                },
            )
            episode = {
                "name": "fold",
                "reference": "reference.npz",
                "commands": "commands.npz",
                "scene": "scene.npz",
                "phase_boundaries_s": [0, 1],
            }
            parameters = {"9": {"young_pa": 2000}}
            definition = {
                "seed": "seed",
                "bounds": {"9": {"young_pa": [1000, 5000]}},
                "worker_task": {"name": "cloth_fold", "replay_adapter": "cloth_worker:replay", "table_size": 2.0},
            }
            protocol = {"spec": {"episodes": [episode], "representations": {"hybrid": definition}}}
            with patch.object(calibrate, "write_asset", return_value={"total_mass_kg": 0.1}):
                result = calibrate.evaluate(root, protocol, "hybrid", parameters, output, "unused")
            self.assertTrue(result["eligible"])
            self.assertAlmostEqual(result["mean_mm"], 0.0)
            task = json.loads((output / "task-fold.json").read_text())
            self.assertEqual(task["name"], "cloth_fold")
            self.assertEqual(task["replay_adapter"], "cloth_worker:replay")
            self.assertEqual(task["table_size"], 2.0)
            self.assertEqual(len(result["images"]), 2)
            for path in result["images"]:
                with Image.open(path) as image:
                    self.assertEqual(image.size, (1600, 480))

    def test_hybrid_scalar_settings_follow_the_profile_selected_part(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            seed = root / "seed"
            seed.mkdir()
            np.savez(
                seed / "heterogeneous_params.npz",
                tet_part_labels=[4, 9],
                tet_E_nu=[[100.0, 0.3], [200.0, 0.3]],
                tet_density=[10.0, 20.0],
            )
            vlm_assets.save_json(seed / "inferred_params.json", {"predictions": [{"part_index": 4}, {"part_index": 9}]})
            vlm_assets.save_json(seed / "model.json", {"value": 200, "damping_pa_s": 1})
            parameters = {
                "4": {"young_pa": 1000, "density_kg_m3": 100, "damping_pa_s": 2},
                "9": {"young_pa": 2000, "density_kg_m3": 200, "damping_pa_s": 8},
            }
            output = root / "asset"
            with patch.object(vlm_assets, "part_volumes", return_value={4: 0.01, 9: 0.02}):
                receipt = vlm_assets.write_asset("hybrid", seed, output, parameters, {"scalar_part": "9"})
            metadata = json.loads((output / "model.json").read_text())
            self.assertEqual(metadata["value"], 2000)
            self.assertEqual(metadata["damping_pa_s"], 8)
            self.assertEqual(metadata["scalar_part"], "9")
            self.assertAlmostEqual(receipt["total_mass_kg"], 5.0)
            with np.load(output / "heterogeneous_params.npz") as arrays:
                np.testing.assert_allclose(arrays["tet_E_nu"][:, 0], [1000, 2000])
                np.testing.assert_allclose(arrays["tet_density"], [100, 200])


if __name__ == "__main__":
    unittest.main()
