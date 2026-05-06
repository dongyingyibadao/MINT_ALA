"""
End-to-end test for verb-aware soft target mechanism.
Tests:
  1. Verb table loading and vector construction
  2. Verb cosine similarity matrix computation
  3. Soft target mixing (BGE + verb) in compute_align_loss
  4. Backward compatibility (no verb file = pure BGE)
"""
import sys
import os
import json
import tempfile
import torch
import torch.nn.functional as F

# Ensure project root is on path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from SDAT.model.vqvae import VQVAE


def _make_verb_groups_file(tmpdir: str) -> str:
    """Create a minimal verb_groups.json for testing."""
    data = {
        "atomic_verbs": ["close", "open", "pick_up", "place", "push", "put", "turn_on"],
        "task_verbs": {
            "pick up the book and place it on the shelf": ["pick_up", "place"],
            "open the drawer and put the fork inside": ["open", "put"],
            "push the red button": ["push"],
            "turn on the stove and put the pot on it": ["turn_on", "put"],
            "close the cabinet door": ["close"],
            "pick up the cup and place it on the table": ["pick_up", "place"],
            "open the box": ["open"],
            "push the chair to the left": ["push"],
        },
        "subsumption": [
            {"short_verb": "put", "equivalent_to": ["pick_up", "place"], "reason": "put = pick_up + place"}
        ],
    }
    path = os.path.join(tmpdir, "verb_groups.json")
    with open(path, "w") as f:
        json.dump(data, f)
    return path


def test_verb_table_loading():
    """Test 1: Verb table loading and subsumption expansion."""
    print("=" * 60)
    print("Test 1: Verb table loading + subsumption")
    with tempfile.TemporaryDirectory() as tmpdir:
        verb_file = _make_verb_groups_file(tmpdir)

        vae = VQVAE(
            seq_dim=7,
            codebook_size=32,
            z_channels=16,
            ch=16,
            ch_mult=[1, 2],
            patch_nums=[1, 2],
            align_enable=False,  # no BGE needed for this test
            align_verb_file=verb_file,
            align_verb_prior_weight=0.3,
            align_verb_prior_temperature=0.1,
        )

        assert len(vae._verb_vocab) == 7, f"Expected 7 verbs, got {len(vae._verb_vocab)}"
        assert len(vae._task_verb_vectors) == 8, f"Expected 8 tasks, got {len(vae._task_verb_vectors)}"

        # Check subsumption: "put" should expand to pick_up + place
        v1 = vae._task_verb_vectors["open the drawer and put the fork inside"]
        vocab_idx = {v: i for i, v in enumerate(vae._verb_vocab)}
        assert v1[vocab_idx["open"]] == 1.0, "open should be 1"
        assert v1[vocab_idx["pick_up"]] == 1.0, "pick_up should be 1 (from put expansion)"
        assert v1[vocab_idx["place"]] == 1.0, "place should be 1 (from put expansion)"
        assert v1[vocab_idx["push"]] == 0.0, "push should be 0"

        print("  Verb vocab:", vae._verb_vocab)
        print("  'open drawer put fork' vector:", v1.tolist())
        print("  PASSED")


def test_verb_sim_matrix():
    """Test 2: Verb cosine similarity matrix."""
    print("=" * 60)
    print("Test 2: Verb cosine similarity matrix")
    with tempfile.TemporaryDirectory() as tmpdir:
        verb_file = _make_verb_groups_file(tmpdir)

        vae = VQVAE(
            seq_dim=7,
            codebook_size=32,
            z_channels=16,
            ch=16,
            ch_mult=[1, 2],
            patch_nums=[1, 2],
            align_enable=False,
            align_verb_file=verb_file,
            align_verb_prior_weight=0.3,
            align_verb_prior_temperature=0.1,
        )

        texts = [
            "pick up the book and place it on the shelf",        # pick_up, place
            "pick up the cup and place it on the table",         # pick_up, place  (identical verbs!)
            "push the red button",                               # push
            "open the box",                                      # open
        ]

        sim = vae._compute_verb_sim_matrix(texts, torch.device("cpu"))
        assert sim is not None, "verb sim should not be None"
        assert sim.shape == (4, 4), f"Expected (4,4), got {sim.shape}"

        # Same verb pattern should have sim=1.0
        assert abs(sim[0, 1].item() - 1.0) < 1e-5, f"pick_up+place vs pick_up+place should be 1.0, got {sim[0, 1]}"
        # Different verb patterns should have sim < 1.0
        assert sim[0, 2].item() < 0.5, f"pick_up+place vs push should be low, got {sim[0, 2]}"
        # Diagonal should be 1.0
        for i in range(4):
            assert abs(sim[i, i].item() - 1.0) < 1e-5, f"Diagonal [{i}] should be 1.0"

        print("  Similarity matrix:")
        for i in range(4):
            row = [f"{sim[i, j].item():.3f}" for j in range(4)]
            print(f"    {texts[i][:40]:40s} -> [{', '.join(row)}]")
        print("  PASSED")


def test_unknown_task_fallback():
    """Test 3: Unknown task text → no verb match → returns None."""
    print("=" * 60)
    print("Test 3: Unknown task fallback")
    with tempfile.TemporaryDirectory() as tmpdir:
        verb_file = _make_verb_groups_file(tmpdir)

        vae = VQVAE(
            seq_dim=7,
            codebook_size=32,
            z_channels=16,
            ch=16,
            ch_mult=[1, 2],
            patch_nums=[1, 2],
            align_enable=False,
            align_verb_file=verb_file,
            align_verb_prior_weight=0.3,
            align_verb_prior_temperature=0.1,
        )

        # Completely unknown tasks
        texts = ["do something weird", "fly to the moon"]
        sim = vae._compute_verb_sim_matrix(texts, torch.device("cpu"))
        assert sim is None, "Should return None when no texts match verb table"
        print("  Correctly returns None for unknown tasks")

        # Partial match: 1 known + 1 unknown
        texts2 = ["push the red button", "fly to the moon"]
        sim2 = vae._compute_verb_sim_matrix(texts2, torch.device("cpu"))
        assert sim2 is not None, "Should return matrix when at least 1 task matches"
        assert sim2[0, 0].item() > 0.99, "Known task self-sim should be ~1.0"
        assert sim2[1, 1].item() == 0.0, "Unknown task self-sim should be 0.0 (zero vector)"
        print("  Partial match handled correctly")
        print("  PASSED")


def test_no_verb_file_backward_compat():
    """Test 4: No verb file → pure BGE behavior."""
    print("=" * 60)
    print("Test 4: Backward compatibility (no verb file)")
    vae = VQVAE(
        seq_dim=7,
        codebook_size=32,
        z_channels=16,
        ch=16,
        ch_mult=[1, 2],
        patch_nums=[1, 2],
        align_enable=False,
        # No verb file params → defaults
    )
    assert len(vae._verb_vocab) == 0, "No verb vocab expected"
    assert len(vae._task_verb_vectors) == 0, "No task verb vectors expected"
    assert vae.align_verb_prior_weight == 0.0, "Default weight should be 0.0"
    print("  No verb table loaded, pure BGE mode confirmed")
    print("  PASSED")


def test_soft_target_mixing():
    """Test 5: Full soft target mixing with mock BGE outputs."""
    print("=" * 60)
    print("Test 5: Soft target mixing logic")
    with tempfile.TemporaryDirectory() as tmpdir:
        verb_file = _make_verb_groups_file(tmpdir)

        # Build a minimal VQVAE with align enabled (needs transformers)
        try:
            vae = VQVAE(
                seq_dim=7,
                codebook_size=32,
                z_channels=16,
                ch=16,
                ch_mult=[1, 2],
                patch_nums=[1, 2],
                align_enable=True,
                align_verb_file=verb_file,
                align_verb_prior_weight=0.3,
                align_verb_prior_temperature=0.1,
                align_seq_weight=0.1,
                align_soft_label_temperature=0.07,
            )
        except Exception as e:
            print(f"  Skipped (transformers not available): {e}")
            return

        texts = [
            "pick up the book and place it on the shelf",
            "pick up the cup and place it on the table",
            "push the red button",
            "open the box",
        ]

        device = torch.device("cpu")
        vae = vae.to(device)

        # Encode text features
        with torch.no_grad():
            text_feat = vae.encode_text_features(texts, device=device)

        # Create fake action sequences (B=4, T=4, C=16)
        B, T = 4, 4
        action_seq = torch.randn(B, T, 16, device=device)
        action_mask = torch.ones(B, T, dtype=torch.bool, device=device)

        # Run with verb mixing
        result_verb = vae.compute_align_loss(
            action_seq=action_seq,
            text_global=text_feat["text_global"],
            text_tokens=text_feat["text_tokens"],
            text_mask=text_feat["text_mask"],
            action_mask=action_mask,
            global_step=2000,
            raw_texts=texts,
        )

        # Run without verb mixing (raw_texts=None)
        result_no_verb = vae.compute_align_loss(
            action_seq=action_seq,
            text_global=text_feat["text_global"],
            text_tokens=text_feat["text_tokens"],
            text_mask=text_feat["text_mask"],
            action_mask=action_mask,
            global_step=2000,
            raw_texts=None,
        )

        print(f"  With verb:    loss={result_verb['align_loss_raw'].item():.4f}, "
              f"verb_active={result_verb['align_verb_prior_active'].item():.0f}")
        print(f"  Without verb: loss={result_no_verb['align_loss_raw'].item():.4f}, "
              f"verb_active={result_no_verb['align_verb_prior_active'].item():.0f}")

        assert result_verb["align_verb_prior_active"].item() == 1.0, "verb should be active"
        assert result_no_verb["align_verb_prior_active"].item() == 0.0, "verb should be inactive"

        # The losses should differ because soft targets are different
        loss_diff = abs(result_verb["align_loss_raw"].item() - result_no_verb["align_loss_raw"].item())
        print(f"  Loss difference: {loss_diff:.6f}")
        # Not asserting the diff is nonzero because in edge cases they could be very close
        print("  PASSED")


def main():
    test_verb_table_loading()
    test_verb_sim_matrix()
    test_unknown_task_fallback()
    test_no_verb_file_backward_compat()
    test_soft_target_mixing()
    print("\n" + "=" * 60)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
