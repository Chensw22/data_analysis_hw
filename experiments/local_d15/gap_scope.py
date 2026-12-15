"""Select the frozen population for restoring historical predictions."""

import os

SCOPE = os.environ.get("ML1_GAP_SCOPE", "earth")
if SCOPE not in ("earth", "remaining"):
    raise ValueError(SCOPE)
REMAINING = SCOPE == "remaining"
PROTOCOL = "73038bba" if REMAINING else "72926699"
SIZES = (8, 2, 5, 5, 1) if REMAINING else (38, 33, 35, 34)
ORDERS = 21 if REMAINING else 132
PREFIX = "remaining" if REMAINING else "gap"
