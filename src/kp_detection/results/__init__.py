from __future__ import annotations

from typing import TypeAlias

from ..result import KPT, KeyPointDetectionResult, KPDetectionStep, KPElem
from .array import ArrayKPDetectionResult
from .cv2_keypoint import CV2KPDetectionResult

DetectionResultUnion: TypeAlias = CV2KPDetectionResult | ArrayKPDetectionResult

__all__ = [
    "KPT",
    "KPElem",
    "KeyPointDetectionResult",
    "KPDetectionStep",
    "DetectionResultUnion",
    "CV2KPDetectionResult",
    "ArrayKPDetectionResult",
]
