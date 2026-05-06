"""Verb-swap augmentation for LIBERO-style task descriptions.

All logic is pure Python (no ML dependencies).  The module is designed to run
offline (once) via build_table.py, so training code only needs to do a simple
dict lookup.

Supported surface patterns (LIBERO covers all of these):
  1. PUT       : "put {obj} {loc}"
  2. PICKUP    : "pick up {obj} and place it {loc}"
  3. OPEN      : "open {obj}"
  4. OPEN_PUT  : "open {obj} and put {subobj} {loc}"   (e.g. "open top drawer and put bowl inside")
  5. TURN_ON   : "turn on {obj}"
  6. TURN_PUT  : "turn on {stove} and put {obj} on it"
  7. PUSH      : "push {obj} {loc}"
  8. PUT_CLOSE : "put {obj} {loc} and close it"
  9. GENERIC   : anything else – extract first verb by prefix, swap it

For patterns with two sub-actions (OPEN_PUT, TURN_PUT, PUT_CLOSE) we swap
only the *first* (main) verb so the sentence remains grammatical enough to
serve as a negative contrast.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from .verb_taxonomy import (
    NEG_SUBSTITUTIONS,
    SOFT_POS_PAIRS,
    VERB_PREFIXES,
    VERB_TO_GROUP,
)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_verb(text: str) -> Tuple[Optional[str], str]:
    """Return (verb_phrase, remainder_text) via longest-prefix match.

    The remainder includes the leading space that follows the verb.
    Example:
        "pick up the apple and place it in the basket"
        → ("pick up", " the apple and place it in the basket")
    Returns (None, text) if no known verb prefix matches.
    """
    t = text.lower()
    for verb in VERB_PREFIXES:
        prefix = verb + " "
        if t.startswith(prefix):
            return verb, text[len(verb):]
        if t == verb:
            return verb, ""
    return None, text


def _capitalize_first(s: str) -> str:
    """Capitalize the very first character, leave the rest unchanged."""
    return s[0].upper() + s[1:] if s else s


def _swap_first_verb(text: str, new_verb: str) -> Optional[str]:
    """Replace the leading verb phrase with *new_verb* and return the result.

    Preserves original capitalisation style of the source text.
    Returns None if no verb is found.
    """
    verb, remainder = _extract_verb(text)
    if verb is None:
        return None
    # Detect if original started with capital letter
    original_cap = text[0].isupper()
    reconstructed = new_verb + remainder
    if original_cap:
        reconstructed = _capitalize_first(reconstructed)
    return reconstructed


# ---------------------------------------------------------------------------
# Special-case: "pick up X and place it Y"  →  "put X Y"  (soft positive)
# ---------------------------------------------------------------------------

_PICKUP_PLACE_RE = re.compile(
    r"^pick up (.+?)\s+and place it\s+(.+)$", re.IGNORECASE
)


def _pickup_place_to_put(text: str) -> Optional[str]:
    """Convert 'pick up X and place it Y' → 'put X Y' if pattern matches."""
    m = _PICKUP_PLACE_RE.match(text.strip())
    if m:
        obj, loc = m.group(1).strip(), m.group(2).strip()
        return f"put {obj} {loc}"
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_hard_negatives(
    text: str,
    max_per_level: int = 1,
) -> List[Dict]:
    """Generate hard-negative variants by verb substitution.

    Args:
        text: Original task description.
        max_per_level: Maximum negatives to emit per difficulty level.

    Returns:
        List of dicts with keys:
            text  (str)  – the augmented text
            level (int)  – 2 (antonym/related) or 3 (unrelated)
            type  (str)  – always "verb_swap" for now
    """
    verb, _ = _extract_verb(text)
    if verb is None:
        return []

    substitutions = NEG_SUBSTITUTIONS.get(verb, [])
    results: List[Dict] = []
    seen_levels: Dict[int, int] = {}

    for repl_verb, level in substitutions:
        count = seen_levels.get(level, 0)
        if count >= max_per_level:
            continue
        swapped = _swap_first_verb(text, repl_verb)
        if swapped is None or swapped.lower() == text.lower():
            continue
        results.append({"text": swapped, "level": level, "type": "verb_swap"})
        seen_levels[level] = count + 1

    return results


def generate_soft_positives(text: str) -> List[Dict]:
    """Generate soft-positive variants that should receive high similarity.

    Currently handles:
      - "pick up X and place it Y"  →  "put X Y"   (semantic containment)

    More rules can be added here later without touching training code.

    Returns:
        List of dicts with keys:
            text  (str)   – the augmented text
            sim   (float) – suggested similarity score for soft labels
            type  (str)   – transformation type label
    """
    verb, _ = _extract_verb(text)
    results: List[Dict] = []

    # Rule 1: pickup+place → put (semantic equivalence)
    if verb == "pick up":
        put_form = _pickup_place_to_put(text)
        if put_form:
            results.append({"text": put_form, "sim": 0.85, "type": "sem_equiv"})

    return results


def augment(text: str, max_neg_per_level: int = 1) -> Dict:
    """Full augmentation for a single task description.

    Returns:
        {
            "hard_neg": [{"text": ..., "level": ..., "type": ...}, ...],
            "soft_pos": [{"text": ..., "sim":   ..., "type": ...}, ...],
        }
    """
    return {
        "hard_neg": generate_hard_negatives(text, max_per_level=max_neg_per_level),
        "soft_pos": generate_soft_positives(text),
    }
