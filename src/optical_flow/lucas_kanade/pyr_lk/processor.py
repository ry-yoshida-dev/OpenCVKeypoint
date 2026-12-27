from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from typing_extensions import override

from ...method import OpticalFlowMethod
from ...utils import OpticalFlowPreprocessor
from ..processor import LucasKanadeFlowProcessor
from .parameter import PyrLKParameters


@dataclass(repr=False, eq=False)
class PyrLKFlowProcessor(LucasKanadeFlowProcessor[PyrLKParameters]):
    """
    Sparse optical flow processor backed by ``cv2.calcOpticalFlowPyrLK``.

    Attributes
    ----------
    params: PyrLKParameters
        PyrLK flow parameters including image scale factor.
    """

    params: PyrLKParameters

    @override
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        return OpticalFlowPreprocessor.to_grayscale(image)

    @property
    @override
    def method(self) -> OpticalFlowMethod:
        """Optical flow method implemented by this processor."""
        return OpticalFlowMethod.LUCAS_KANADE
