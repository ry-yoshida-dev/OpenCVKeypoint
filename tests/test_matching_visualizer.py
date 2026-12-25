"""Unit tests for drawing matches."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from kp_matching import MatchingVisualizer


class TestMatchingVisualizer(unittest.TestCase):
    keypoints: list[cv2.KeyPoint] = [cv2.KeyPoint(20.0, 20.0, 5.0)]
    match: cv2.DMatch = cv2.DMatch(0, 0, 1.0)

    def test_draws_images_side_by_side_without_changing_them(self) -> None:
        img1 = np.zeros((60, 80), dtype=np.uint8)
        img2 = np.zeros((40, 50), dtype=np.uint8)

        drawn = MatchingVisualizer().draw_matches(
            img1, self.keypoints, img2, self.keypoints, [self.match]
        )

        self.assertEqual(drawn.shape, (60, 130, 3))
        self.assertEqual(drawn.dtype, np.uint8)
        # The line runs between the keypoints, across the border of the images.
        self.assertTrue(np.any(drawn[20:21, 60:61]))
        self.assertEqual(np.count_nonzero(img1), 0)
        self.assertEqual(np.count_nonzero(img2), 0)

    def test_draws_the_best_match_of_a_knn_group(self) -> None:
        image = np.zeros((60, 80, 3), dtype=np.uint8)
        keypoints = [*self.keypoints, cv2.KeyPoint(20.0, 50.0, 5.0)]
        group = [self.match, cv2.DMatch(0, 1, 2.0)]

        drawn = MatchingVisualizer().draw_matches(
            image, self.keypoints, image, keypoints, [group]
        )

        self.assertTrue(np.any(drawn[20:21, 60:61]))
        self.assertFalse(np.any(drawn[45:]))


if __name__ == "__main__":
    _ = unittest.main()
