#!/usr/bin/env python3
"""CPU-only signed-axis audit for the left-canonical SS target.

This verifies the data transform convention without loading a checkpoint or
running model inference. Latent file index 004 means a 180-degree rotation of
the canonical occupancy; it is not the same thing as rendered camera frame 004.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data_toolkit.canonical_frame import native_gltf_to_internal, internal_to_formal_glb


def rotate_grid_xy(vector, yaw_degrees):
    """Continuous equivalent of build_meshy_prepared_810.py::rot for one marker."""
    angle = np.deg2rad(yaw_degrees)
    c, s = np.cos(angle), np.sin(angle)
    depth, length, up = np.asarray(vector, dtype=np.float64)
    return np.array([c * depth + s * length, -s * depth + c * length, up])


def clean_vector(vector):
    vector = np.round(np.asarray(vector, dtype=np.float64), 12)
    vector[np.abs(vector) < 1e-12] = 0.0
    return vector.tolist()


def camera_screen_right(yaw_degrees):
    """Camera local +X for renderer camera orbiting in world XY, with Z up."""
    angle = np.deg2rad(yaw_degrees)
    return np.array([-np.sin(angle), np.cos(angle), 0.0])


def audit():
    # Use an asymmetric marker at native +X as the vehicle head and native -X as tail.
    head_native = np.array([[1.0, 0.0, 0.0]])
    tail_native = -head_native

    head_canonical = native_gltf_to_internal(head_native, yaw_degrees=90.0)[0]
    tail_canonical = native_gltf_to_internal(tail_native, yaw_degrees=90.0)[0]
    head_view004 = rotate_grid_xy(head_canonical, 180.0)
    tail_view004 = rotate_grid_xy(tail_canonical, 180.0)

    # The renderer's side cameras are yaw 90 and 270. Record which side the
    # native +X head projects to in the corresponding rendered input image.
    image_head_projection = {
        str(yaw): float(np.round(np.dot(head_native[0], camera_screen_right(yaw)), 12))
        for yaw in (90, 270)
    }
    head_formal_glb = internal_to_formal_glb(head_view004[None])[0]

    np.testing.assert_allclose(head_canonical, [0.0, -1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(tail_canonical, [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(head_view004, [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(tail_view004, [0.0, -1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(head_formal_glb, [0.0, 0.0, -1.0], atol=1e-12)
    assert image_head_projection["90"] < 0.0   # screen-left
    assert image_head_projection["270"] > 0.0  # screen-right

    return {
        "schema": "trellis.leftcanon-direction-audit.v1",
        "checkpoint_loaded": False,
        "inference_run": False,
        "evaluation_logic_changed": False,
        "latent_004_semantics": "canonical occupancy rotated by 180 degrees",
        "rendered_camera_004_semantics": "camera yaw 180 degrees; a separate concept",
        "head_marker_native": clean_vector(head_native[0]),
        "head_after_native_to_internal_yaw90": clean_vector(head_canonical),
        "head_after_latent_rotation180": clean_vector(head_view004),
        "head_after_internal_to_formal_glb": clean_vector(head_formal_glb),
        "head_screen_projection_by_side_camera_yaw": image_head_projection,
        "interpretation": (
            "The +X head marker changes from internal -length to internal +length "
            "under latent 004's 180-degree rotation. The corresponding formal GLB "
            "signed axis is -Z. Whether that is called image-left depends on the "
            "chosen output camera/view convention."
        ),
    }


def main():
    print(json.dumps(audit(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
