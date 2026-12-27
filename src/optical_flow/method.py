from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .parameter import OpticalFlowParameters
    from .processor import OpticalFlowProcessor


class OpticalFlowMethod(Enum):
    """
    OpticalFlowMethod is the method of the optical flow processor.

    Attributes
    ----------
    FARNEBACK: Farneback method.
    LUCAS_KANADE: Lucas-Kanade method.
    SPARSE_LUCAS_KANADE: Sparse Lucas-Kanade method.
    """

    FARNEBACK = "Farneback"
    LUCAS_KANADE = "Lucas-Kanade"
    SPARSE_LUCAS_KANADE = "SparseLucas-Kanade"

    @property
    def processor_class(
        self,
    ) -> type[OpticalFlowProcessor[OpticalFlowParameters, object]]:
        """
        Get the processor class for the method.

        Returns
        -------
        type[OpticalFlowProcessor[OpticalFlowParameters, object]]
            The processor class for the method.
        """
        match self:
            case OpticalFlowMethod.FARNEBACK:
                from .farneback import FarnebackFlowProcessor

                return FarnebackFlowProcessor
            case OpticalFlowMethod.LUCAS_KANADE:
                from .lucas_kanade.pyr_lk import PyrLKFlowProcessor

                return PyrLKFlowProcessor
            case OpticalFlowMethod.SPARSE_LUCAS_KANADE:
                from .lucas_kanade.sparse_rlof import SparseRLOFFlowProcessor

                return SparseRLOFFlowProcessor
