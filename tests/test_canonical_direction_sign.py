"""CPU-only regression for canonical latent signed-axis bookkeeping."""
import unittest

from diagnostics.meshy_prep_20261213.verify_leftcanon_direction import audit


class CanonicalDirectionTests(unittest.TestCase):
    def test_latent_004_is_a_180_degree_latent_rotation_not_camera_view_index(self):
        result = audit()
        self.assertFalse(result["checkpoint_loaded"])
        self.assertFalse(result["inference_run"])
        self.assertEqual(
            result["latent_004_semantics"],
            "canonical occupancy rotated by 180 degrees",
        )
        self.assertEqual(result["head_after_latent_rotation180"], [0.0, 1.0, 0.0])
        self.assertEqual(result["head_after_internal_to_formal_glb"], [0.0, 0.0, -1.0])
        projections = result["head_screen_projection_by_side_camera_yaw"]
        self.assertLess(projections["90"], 0.0)
        self.assertGreater(projections["270"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
