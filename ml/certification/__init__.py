"""VIGIL finite-sample certification engine: bounds, spending, TAIL_H, Held, FPR zone, PACE."""

from ml.certification.bounds import (
    clopper_pearson_lower,
    clopper_pearson_upper,
    hypergeom_upper_bound,
    min_negatives_for_np,
    np_rank,
    np_threshold,
)
from ml.certification.fpr_zone import select_zone_threshold
from ml.certification.held import HeldRecertifier, HeldRecertResult
from ml.certification.pace import Certificate, PACEEngine
from ml.certification.spending import ErrorSpendingSchedule
from ml.certification.tail_h import TAILHAuditor, TAILHResult

__all__ = [
    "Certificate",
    "ErrorSpendingSchedule",
    "HeldRecertResult",
    "HeldRecertifier",
    "PACEEngine",
    "TAILHAuditor",
    "TAILHResult",
    "clopper_pearson_lower",
    "clopper_pearson_upper",
    "hypergeom_upper_bound",
    "min_negatives_for_np",
    "np_rank",
    "np_threshold",
    "select_zone_threshold",
]
