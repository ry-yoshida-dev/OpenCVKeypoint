"""Tests for filtering outlier matches by a geometric constraint."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from kp_detection import KPDetectionMethod
from kp_detection.results import ArrayKPDetectionResult
from kp_matching import GeometricConstraint, MatchResult, PairedDetectionResult

_POINT_COUNT = 100
_OUTLIER_COUNT = 30


def _pair_with_outliers() -> PairedDetectionResult:
    """Pair points by a homography, except the last ``_OUTLIER_COUNT`` pairs."""
    homography = np.array([[1.1, 0.05, 20.0], [-0.03, 0.95, -10.0], [1e-5, 2e-5, 1.0]])
    generator = np.random.default_rng(0)
    query = generator.uniform(0.0, 1000.0, (_POINT_COUNT, 1, 2))
    shift = np.zeros_like(query)
    shift[-_OUTLIER_COUNT:] = generator.uniform(50.0, 200.0, (_OUTLIER_COUNT, 1, 2))
    gallery = np.add(cv2.perspectiveTransform(query, homography), shift)
    return PairedDetectionResult(
        query_det_result=ArrayKPDetectionResult(
            method=KPDetectionMethod.SHI_TOMASHI,
            keypoints=query.astype(np.float32),
            descriptors=None,
        ),
        gallery_det_result=ArrayKPDetectionResult(
            method=KPDetectionMethod.SHI_TOMASHI,
            keypoints=gallery.astype(np.float32),
            descriptors=None,
        ),
        match_result=MatchResult(
            matches=[cv2.DMatch(i, i, 0.0) for i in range(_POINT_COUNT)]
        ),
    )


class TestFilterOutliers(unittest.TestCase):
    def test_homography_with_the_default_method_keeps_only_inliers(self) -> None:
        filtered = _pair_with_outliers().filter_outliers(
            geometric_constraint=GeometricConstraint.HOMOGRAPHY
        )
        self.assertEqual(
            [match.queryIdx for match in filtered.match_result],
            list(range(_POINT_COUNT - _OUTLIER_COUNT)),
        )


if __name__ == "__main__":
    _ = unittest.main()
