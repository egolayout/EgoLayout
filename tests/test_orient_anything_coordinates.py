from __future__ import annotations

import unittest

from egolayout.annotation.orient_anything_coordinates import OA_TO_OPENCV_BASIS, rotation_oa_to_opencv

try:
    import numpy as np
except ImportError:
    np = None


class OrientAnythingCoordinatesTest(unittest.TestCase):
    @unittest.skipIf(np is None, "numpy is required")
    def test_zero_angles_map_local_axes_to_opencv_camera(self) -> None:
        rotation = rotation_oa_to_opencv(np.eye(3), np=np)

        np.testing.assert_allclose(rotation, np.asarray(OA_TO_OPENCV_BASIS), atol=1e-7)
        np.testing.assert_allclose(rotation @ [1.0, 0.0, 0.0], [0.0, 0.0, -1.0], atol=1e-7)
        np.testing.assert_allclose(rotation @ [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], atol=1e-7)
        np.testing.assert_allclose(rotation @ [0.0, 0.0, 1.0], [0.0, -1.0, 0.0], atol=1e-7)

    @unittest.skipIf(np is None, "numpy is required")
    def test_official_positive_azimuth_sign(self) -> None:
        angle = np.deg2rad(-90.0)
        rotation_oa = np.asarray(
            [
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )

        rotation = rotation_oa_to_opencv(rotation_oa, np=np)

        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-7)
        self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0, places=7)
        np.testing.assert_allclose(rotation @ [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
