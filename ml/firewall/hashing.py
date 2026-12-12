"""Deterministic cryptographic hashing for Data Firewall and TAIL_H/Held sampling.

All hash functions take only immutable identifiers (work_id, phase_id, topic_id, stratum)
and never inspect scores or labels, satisfying Assumption 1.
"""

from __future__ import annotations

import hashlib

SALT_CURRENT_EXAM = "vigil_curr_exam_v1"
SALT_TAILH_ANCHOR = "vigil_tailh_anchor_v1"
SALT_HELD_RECHECK = "vigil_held_recheck_v1"


def deterministic_unit_hash(salt: str, *parts: str) -> float:
    """Map (salt, *parts) deterministically to a float in [0.0, 1.0) using BLAKE2b."""
    hasher = hashlib.blake2b(digest_size=8)
    hasher.update(salt.encode("utf-8"))
    for part in parts:
        hasher.update(b"\x1f")
        hasher.update(part.encode("utf-8"))
    value = int.from_bytes(hasher.digest(), "big")
    return value / (1 << 64)


def select_by_hash(salt: str, prob: float, *parts: str) -> bool:
    """Deterministically include an item with probability `prob`."""
    if prob <= 0.0:
        return False
    if prob >= 1.0:
        return True
    return deterministic_unit_hash(salt, *parts) < prob
