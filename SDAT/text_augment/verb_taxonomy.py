"""Verb taxonomy for LIBERO-style task descriptions.

Groups define semantic categories; substitutions define what to replace with
and the difficulty level (2=antonym/related, 3=fully unrelated).

Design notes
------------
- VERB_PREFIXES is ordered longest-match-first so "pick up" is tried before
  any hypothetical single-word "pick".
- NEG_SUBSTITUTIONS deliberately avoids same-group substitutions (those are
  soft-positives, not hard negatives).
- SOFT_POS_PAIRS encodes semantic equivalences used to build soft-positive
  labels in seq_soft_nce.
"""

from __future__ import annotations
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Verb prefix list  (checked in order – longest match wins)
# ---------------------------------------------------------------------------
VERB_PREFIXES: List[str] = [
    "pick up",    # must precede hypothetical "pick"
    "turn on",    # must precede "turn"
    "turn off",
    "put",
    "place",
    "open",
    "close",
    "push",
    "slide",
    "move",
    "lift",
    "grab",
    "pull",
]

# ---------------------------------------------------------------------------
# Semantic groups  (entries share similar meaning → soft-positive candidates)
# ---------------------------------------------------------------------------
# TRANSFER  : move an object to a destination
# PICKUP    : grasp an object (often precedes TRANSFER as "pick up X and place it Y")
# OPEN      : open a container / drawer
# CLOSE     : close a container / drawer  (antonym of OPEN)
# TURN_ON   : activate a device
# TURN_OFF  : deactivate a device         (antonym of TURN_ON)
# PUSH      : push/slide object
VERB_GROUPS: Dict[str, List[str]] = {
    "TRANSFER":  ["put", "place", "move"],
    "PICKUP":    ["pick up", "grab", "lift"],
    "OPEN":      ["open"],
    "CLOSE":     ["close"],
    "TURN_ON":   ["turn on"],
    "TURN_OFF":  ["turn off"],
    "PUSH":      ["push", "slide", "pull"],
}

# Reverse mapping: verb → group name
VERB_TO_GROUP: Dict[str, str] = {
    v: g for g, verbs in VERB_GROUPS.items() for v in verbs
}

# ---------------------------------------------------------------------------
# Hard-negative substitutions
# Format: verb → [(replacement_verb, difficulty_level), ...]
#   level 2 = semantically related but wrong (antonym, adjacent group)
#   level 3 = semantically unrelated (maximally disruptive)
# Replacements stay in different groups from the source verb.
# ---------------------------------------------------------------------------
NEG_SUBSTITUTIONS: Dict[str, List[Tuple[str, int]]] = {
    # TRANSFER group
    "put":    [("open",    3), ("turn on", 3), ("push",    2)],
    "place":  [("open",    3), ("turn on", 3), ("push",    2)],
    "move":   [("open",    3), ("turn on", 3), ("push",    2)],

    # PICKUP group
    "pick up":[("turn on", 3), ("open",    3), ("push",    2)],
    "grab":   [("turn on", 3), ("open",    3), ("push",    2)],
    "lift":   [("turn on", 3), ("open",    3), ("push",    2)],

    # OPEN group  (antonym = close → level 2)
    "open":   [("put",     3), ("turn on", 3), ("close",   2)],

    # CLOSE group  (antonym = open → level 2)
    "close":  [("put",     3), ("turn on", 3), ("open",    2)],

    # TURN_ON group  (antonym = turn off → level 2)
    "turn on":[("put",     3), ("open",    3), ("turn off",2)],

    # TURN_OFF group
    "turn off":[("put",    3), ("open",    3), ("turn on", 2)],

    # PUSH group
    "push":   [("put",     2), ("open",    3), ("turn on", 3)],
    "slide":  [("put",     2), ("open",    3), ("turn on", 3)],
    "pull":   [("put",     2), ("open",    3), ("turn on", 3)],
}

# ---------------------------------------------------------------------------
# Soft-positive equivalences
# Each tuple (a, b, sim) means texts with verb a and verb b should be treated
# as soft positives with the given similarity score.
# ---------------------------------------------------------------------------
SOFT_POS_PAIRS: List[Tuple[str, str, float]] = [
    # "put X on Y"  ≈  "place X on Y"
    ("put",     "place",   0.90),
    # "pick up X and place it Y"  ≈  "put X Y"  (semantic containment)
    ("pick up", "put",     0.85),
    ("pick up", "place",   0.85),
    # open ↔ close  (they are antonyms – should NOT be soft-positive)
    # turn on ↔ turn off  (antonyms – NOT soft-positive)
]
