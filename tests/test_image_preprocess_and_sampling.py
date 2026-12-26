"""CPU contracts for the shared image preprocessing and balanced SS view sampling."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from trellis2.datasets.sparse_structure_latent_views import (
    ImageConditionedSparseStructureLatentViews,
)
from trellis2.utils.image_preprocessing import prepare_condition_image


class ImagePreprocessTests(unittest.TestCase):
    def test_transparent_input_is_square_and_premultiplied(self):
        rgba = np.zeros((12, 16, 4), dtype=np.uint8)
        rgba[:, :, :3] = 255
        rgba[3:9, 4:12, :3] = (200, 40, 20)
        rgba[3:9, 4:12, 3] = 255
        output = prepare_condition_image(Image.fromarray(rgba))
        self.assertEqual(output.mode, "RGB")
        self.assertEqual(output.width, output.height)
        pixels = np.asarray(output)
        self.assertEqual(tuple(pixels[0, 0]), (0, 0, 0))
        self.assertGreater(int(pixels[pixels.shape[0] // 2, pixels.shape[1] // 2, 0]), 0)

    def test_opaque_input_uses_background_remover(self):
        source = Image.new("RGB", (20, 10), (255, 255, 255))

        def remover(image):
            rgba = np.zeros((image.height, image.width, 4), dtype=np.uint8)
            rgba[2:8, 5:15, :3] = (10, 100, 200)
            rgba[2:8, 5:15, 3] = 255
            return Image.fromarray(rgba)

        output = prepare_condition_image(source, background_remover=remover)
        self.assertEqual(output.width, output.height)
        pixels = np.asarray(output)
        self.assertGreater(int(pixels[:, :, 2].max()), 0)
        self.assertEqual(tuple(pixels[0, 0]), (0, 0, 0))

    def test_empty_foreground_has_deterministic_fallback(self):
        source = Image.new("RGB", (20, 10), (80, 90, 100))

        def remover(image):
            return Image.new("RGBA", image.size, (0, 0, 0, 0))

        output = prepare_condition_image(source, background_remover=remover)
        self.assertEqual(output.width, output.height)
        self.assertEqual(output.mode, "RGB")

    def test_training_can_require_transparent_render_alpha(self):
        source = Image.new("RGB", (16, 16), (100, 120, 140))
        with self.assertRaisesRegex(ValueError, "no informative alpha"):
            prepare_condition_image(source, require_informative_alpha=True)

    def test_training_rejects_empty_transparent_render(self):
        source = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
        with self.assertRaisesRegex(ValueError, "contains no foreground"):
            prepare_condition_image(source, require_informative_alpha=True)

    def test_training_and_inference_helpers_are_identical(self):
        root = Path("trellis2/utils/image_preprocessing.py").read_bytes()
        package = Path("infer_package/trellis2/utils/image_preprocessing.py").read_bytes()
        self.assertEqual(hashlib.sha256(root).hexdigest(), hashlib.sha256(package).hexdigest())


class BalancedSamplingTests(unittest.TestCase):
    def _fixture(self, td):
        root = Path(td) / "data"
        render_root = root / "renders_cond"
        latent_root = root / "ss_latents_views_canon"
        canonical_root = root / "canonical"
        obj = "object-a"
        (render_root / obj).mkdir(parents=True)
        (latent_root / obj).mkdir(parents=True)
        canonical_root.mkdir()
        frames = []
        for view in range(4):
            filename = f"{view:03d}.png"
            frames.append({"file_path": filename, "yaw_deg": view * 90})
            image = np.zeros((16, 16, 4), dtype=np.uint8)
            image[4:12, 2:14, :3] = 255
            image[4:12, 2:14, 3] = 255
            Image.fromarray(image).save(render_root / obj / filename)
        (render_root / obj / "transforms.json").write_text(json.dumps({"frames": frames}))
        np.savez(canonical_root / f"{obj}.npz", mean=np.zeros((8, 4, 4, 4), np.float32))
        roots = {
            "train": {
                "base": str(root),
                "ss_view_latent": str(latent_root),
                "render_cond": str(render_root),
            }
        }
        return roots, canonical_root

    def test_balanced_sampling_expands_each_valid_view_once(self):
        with tempfile.TemporaryDirectory() as td:
            roots, canonical_root = self._fixture(td)
            dataset = ImageConditionedSparseStructureLatentViews(
                roots,
                image_size=32,
                num_views=4,
                latent_frame="canonical",
                canonical_latent_root=str(canonical_root),
                view_sampling="balanced",
            )
            self.assertEqual(len(dataset.object_records), 1)
            self.assertEqual(len(dataset), 4)
            self.assertEqual([item[3] for item in dataset.instances], [[0], [1], [2], [3]])
            for index in range(len(dataset)):
                sample = dataset[index]
                self.assertEqual(tuple(sample["cond"].shape), (3, 32, 32))
                self.assertEqual(tuple(sample["x_0"].shape), (8, 4, 4, 4))


if __name__ == "__main__":
    unittest.main(verbosity=2)
