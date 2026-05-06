"""Hierarchical pairwise preference loss for verb-swap text augmentation.

This module is intentionally isolated from the model code so it can be
unit-tested and reused independently.

Loss semantics (mirrors VideoComp Eq. 2)
-----------------------------------------
For each sample i in the batch we have:
  - logits[i, i]              : positive pair (action i ↔ original text i)
  - logits[i, neg_col_L2]    : level-2 neg (antonym / closely related verb)
  - logits[i, neg_col_L3]    : level-3 neg (completely unrelated verb)

Desired ordering:
  sim(pos) > sim(neg_L2) > sim(neg_L3)

The loss penalizes violations:
  L_pref = Σ_i [
      max(sim(neg_L2) - sim(pos) + margin, 0)   # pos > L2
    + max(sim(neg_L3) - sim(pos) + margin, 0)   # pos > L3
    + max(sim(neg_L3) - sim(neg_L2) + margin, 0) # L2 > L3
  ]
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor


def hierarchical_pref_loss(
    logits: Tensor,
    aug_meta: List[List[Dict]],
    n_orig: int,
    margin: float = 0.1,
    pref_weight: float = 1.0,
) -> Tensor:
    """Hierarchical pairwise preference loss.

    Args:
        logits:      [B, B + N_aug]  full pair-logit matrix
        aug_meta:    aug_meta[i] = list of {"level": int, "type": str} dicts
                     describing the hard-neg texts appended after the original B
                     texts.  aug_meta[i][k] corresponds to the column at index
                     B + sum(len(aug_meta[j]) for j < i) + k.
        n_orig:      B – number of original (un-augmented) texts.
        margin:      Margin for hinge ranking loss.
        pref_weight: Scale factor for the returned loss value.

    Returns:
        Scalar loss tensor (0 if no aug_meta entries or all empty).
    """
    if not aug_meta:
        return torch.zeros((), device=logits.device, dtype=logits.dtype)

    B = n_orig
    device = logits.device
    dtype = logits.dtype
    violations: List[Tensor] = []

    aug_col = B  # running column index into the augmented part
    for i, neg_list in enumerate(aug_meta):
        if not neg_list:
            continue

        pos_logit = logits[i, i]  # logit for the matching positive pair

        # Group column indices by level
        level2_cols: List[int] = []
        level3_cols: List[int] = []
        for meta in neg_list:
            col = aug_col
            aug_col += 1
            if meta["level"] == 2:
                level2_cols.append(col)
            else:
                level3_cols.append(col)

        # ── Constraint 1: positive > each negative ─────────────────────────
        for col in level2_cols + level3_cols:
            neg_logit = logits[i, col]
            violations.append(F.relu(neg_logit - pos_logit + margin))

        # ── Constraint 2: level-2 neg > level-3 neg ────────────────────────
        # Level-2 (antonym) is less disruptive → should have slightly higher
        # similarity than fully-unrelated level-3 negatives.
        for col_l2 in level2_cols:
            for col_l3 in level3_cols:
                violations.append(F.relu(logits[i, col_l3] - logits[i, col_l2] + margin))

    if not violations:
        return torch.zeros((), device=device, dtype=dtype)

    loss = torch.stack(violations).mean()
    return loss * pref_weight
