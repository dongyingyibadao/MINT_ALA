from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from .basic_vae import Decoder, Encoder, PatchwiseEmbedding1D, PatchwiseProjection1D
from .quant import VectorQuantizer2
from SDAT.text_augment.pref_loss import hierarchical_pref_loss


def _lookup_hard_negs(
    texts: List[str],
    augment_table: Dict,
) -> Tuple[List[str], List[List[Dict]]]:
    """Look up hard-negative text strings from the pre-built augment table.

    Args:
        texts:         Original task descriptions for the current batch.
        augment_table: Dict loaded from augment_table.json.

    Returns:
        aug_texts_flat: flat list of all hard-neg strings (ordered: all negs of
                        sample-0 first, then sample-1, …).
        aug_meta:       aug_meta[i] is a list of ``{level, type}`` dicts for
                        sample i (empty list when no entry in table).
    """
    aug_texts_flat: List[str] = []
    aug_meta: List[List[Dict]] = []
    for text in texts:
        entry = augment_table.get(text, {})
        negs: List[Dict] = entry.get("hard_neg", [])
        aug_meta.append(negs)
        for neg in negs:
            aug_texts_flat.append(neg["text"])
    return aug_texts_flat, aug_meta


class VerbAwareTextAdapter(nn.Module):
    """Lightweight trainable adapter stacked on top of a frozen text encoder (e.g. BGE).

    Architecture:
    - Bottleneck MLP (residual):
        LayerNorm → Linear(H→dim_b) → GELU → Linear(dim_b→H) → residual add
        Re-weights token feature dimensions at a per-token level.
        The ``up`` projection is zero-initialised so the adapter starts as
        a strict identity: training always begins from valid BGE features.
    - Attention pooler:
        A single learnable query vector attends over the (adapted) token
        sequence to produce one global vector.  This replaces naive mean
        pooling, allowing the model to focus on verb-indicative positions.

    When trained with a gradually-annealed verb prior the adapter internalises
    verb sensitivity so that the prior can be removed without losing it.

    Returns ``(adapted_tokens, adapted_global)`` where:
      - ``adapted_tokens`` (B, L, H): per-token features for pair_logits
      - ``adapted_global`` (B, H):    pooled vector for soft-target computation
    """

    def __init__(self, hidden_dim: int = 1024, bottleneck_dim: int = 128) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(hidden_dim)
        self.down = nn.Linear(hidden_dim, bottleneck_dim)
        self.up = nn.Linear(bottleneck_dim, hidden_dim)
        self.attn_query = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.scale = hidden_dim ** -0.5

        # Explicit init required: build_vqvae_model globally disables reset_parameters()
        # so nn.LayerNorm / nn.Linear weights are left uninitialised (garbage GPU memory).
        nn.init.ones_(self.ln.weight)
        nn.init.zeros_(self.ln.bias)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.down.bias)
        # Zero-init ``up`` so adapter starts as identity (no impact on pretrained BGE)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        nn.init.normal_(self.attn_query, std=0.02)

    def forward(
        self,
        tokens: torch.Tensor,   # (B, L, H)
        mask: torch.Tensor,     # (B, L) bool, True = valid token
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Bottleneck residual transformation
        residual = self.up(F.gelu(self.down(self.ln(tokens))))
        adapted_tokens = tokens + residual                              # (B, L, H)

        # Learned attention pooling
        q = self.attn_query.expand(tokens.shape[0], 1, -1)             # (B, 1, H)
        attn = (q @ adapted_tokens.transpose(-1, -2)) * self.scale     # (B, 1, L)
        if mask is not None:
            attn = attn.masked_fill(~mask.unsqueeze(1), float("-inf"))
        attn_w = torch.nan_to_num(attn.softmax(dim=-1), nan=0.0)       # (B, 1, L)
        adapted_global = (attn_w @ adapted_tokens).squeeze(1)          # (B, H)

        return adapted_tokens, adapted_global


class VQVAE(nn.Module):
    def __init__(
        self,
        seq_dim,
        codebook_size=4096,
        z_channels=32,
        ch=128,
        dropout=0.0,
        beta=0.25,
        znorm=False,
        quant_conv_ks=3,
        quant_resi=0.5,
        share_quant_resi=0,
        default_qresi_counts=0,
        patch_nums=(4, 8, 16, 32),
        ch_mult=(1, 2, 2, 4),
        upsample_mode='linear',
        downsample_mode='area',
        test_mode=True,
        # NEW: patchwise config
        patchwise: dict | None = None,
        # Optional semantic alignment branch.
        align_enable: bool = False,
        align_model_name: str = "BAAI/bge-large-en-v1.5",
        align_proj_dim: int = 256,
        align_warmup_steps: int = 1000,
        align_max_length: int = 64,
        align_objective: str = "seq_soft_nce",
        align_seq_weight: float = 0.1,
        align_seq_temperature: float = 0.07,
        align_soft_label_temperature: float = 0.07,
        align_seq_pooling_mode: str = "token_max",
        align_action_pooling_mode: str = "token_lse",
        align_action_lse_temperature: float = 0.5,
        align_soft_label_mix: float = 1.0,
        # Verb-aware soft target mixing
        align_verb_file: str = "",
        align_verb_prior_weight: float = 0.0,
        align_verb_prior_temperature: float = 0.1,
        # Trainable language-side adapter (stacked on frozen BGE)
        align_text_adapter_enable: bool = False,
        align_text_adapter_bottleneck_dim: int = 128,
        codebook_reset: Optional[dict] = None,
        **kwargs,

    ):
        super().__init__()
        self.test_mode = test_mode
        self.V, self.Cvae = codebook_size, z_channels
        self.patch_nums = patch_nums
        # store training configs on the module for trainer access

        self.patchwise_cfg = patchwise or {'enable': False}


        ddconfig = dict(
            dropout=dropout,
            ch=ch,
            z_channels=z_channels,
            in_dims=seq_dim,
            ch_mult=ch_mult,
            num_res_blocks=2,
            using_sa=True,
            using_mid_sa=True,
            patchwise_cfg=self.patchwise_cfg,
        )

        # Patchwise embedding (if enabled)
        if self.patchwise_cfg.get('enable', False):
            self.patchwise_embed = PatchwiseEmbedding1D(
                d_embed=self.patchwise_cfg.get('d_embed', 64),
                dropout=dropout,
                norm_type=self.patchwise_cfg.get('norm', 'layer'),
            )
            self.patchwise_proj = PatchwiseProjection1D(
                d_embed=self.patchwise_cfg.get('d_embed', 64),
                dropout=dropout,
            )
        else:
            self.patchwise_embed = None
            self.patchwise_proj = None

        self.encoder = Encoder(double_z=False, **ddconfig)
        self.decoder = Decoder(**ddconfig)

        self.codebook_size = codebook_size
        self.quantizer = VectorQuantizer2(
            codebook_size=codebook_size,
            Cvae=self.Cvae,
            znorm=znorm,
            beta=beta,
            default_qresi_counts=default_qresi_counts,
            patch_nums=patch_nums,
            quant_resi=quant_resi,
            share_quant_resi=share_quant_resi,
            upsample_mode=upsample_mode,
            downsample_mode=downsample_mode,
        )
        self.quant_conv = nn.Conv1d(self.Cvae, self.Cvae, quant_conv_ks, padding=quant_conv_ks // 2)
        self.post_quant_conv = nn.Conv1d(self.Cvae, self.Cvae, quant_conv_ks, padding=quant_conv_ks // 2)

        self.align_enable = bool(align_enable)
        self.align_model_name = str(align_model_name)
        self.align_proj_dim = int(align_proj_dim)
        self.align_warmup_steps = int(align_warmup_steps)
        self.align_max_length = int(align_max_length)
        self.align_objective = str(align_objective).lower().strip()
        self.align_seq_weight = float(align_seq_weight)
        self.align_seq_temperature = float(align_seq_temperature)
        self.align_soft_label_temperature = float(align_soft_label_temperature)
        self.align_seq_pooling_mode = str(align_seq_pooling_mode).lower().strip()
        self.align_action_pooling_mode = str(align_action_pooling_mode).lower().strip()
        self.align_action_lse_temperature = float(align_action_lse_temperature)
        self.align_soft_label_mix = float(align_soft_label_mix)

        # Verb-aware soft target params
        self.align_verb_file = str(align_verb_file) if align_verb_file else ""
        self.align_verb_prior_weight = float(align_verb_prior_weight)
        self.align_verb_prior_temperature = float(align_verb_prior_temperature)

        # Trainable language-side adapter
        self.align_text_adapter_enable = bool(align_text_adapter_enable)
        self.align_text_adapter_bottleneck_dim = int(align_text_adapter_bottleneck_dim)
        self.align_text_adapter: Optional[VerbAwareTextAdapter] = None

        if self.align_objective not in {"seq_soft_nce"}:
            raise ValueError("align_objective must be 'seq_soft_nce'")
        if self.align_seq_weight < 0.0:
            raise ValueError("align_seq_weight must be >= 0")
        if self.align_seq_temperature <= 0.0:
            raise ValueError("align_seq_temperature must be > 0")
        if self.align_soft_label_temperature <= 0.0:
            raise ValueError("align_soft_label_temperature must be > 0")
        if self.align_seq_pooling_mode not in {"token_max", "token_logsumexp"}:
            raise ValueError("align_seq_pooling_mode must be one of {'token_max', 'token_logsumexp'}")
        if self.align_action_pooling_mode not in {"token_mean", "token_lse"}:
            raise ValueError("align_action_pooling_mode must be one of {'token_mean', 'token_lse'}")
        if self.align_action_lse_temperature <= 0.0:
            raise ValueError("align_action_lse_temperature must be > 0")
        if self.align_soft_label_mix < 0.0 or self.align_soft_label_mix > 1.0:
            raise ValueError("align_soft_label_mix must be in [0, 1]")

        self.align_action_proj: Optional[nn.Module] = None
        self.align_text_proj: Optional[nn.Module] = None
        self.text_tokenizer = None
        self.text_encoder = None
        if self.align_enable:
            self._init_text_alignment_modules()

        # Verb table (populated from JSON file, not a learnable parameter)
        self._verb_vocab: List[str] = []
        self._task_verb_vectors: Dict[str, torch.Tensor] = {}
        if self.align_verb_file and self.align_verb_prior_weight > 0.0:
            self._load_verb_table(self.align_verb_file)

    def _init_text_alignment_modules(self):
        try:
            from transformers import AutoModel, AutoTokenizer
        except Exception as exc:
            raise RuntimeError("transformers is required when align_enable=True") from exc

        self.text_tokenizer = AutoTokenizer.from_pretrained(self.align_model_name)
        self.text_encoder = AutoModel.from_pretrained(self.align_model_name)
        self.text_encoder.eval()
        for p in self.text_encoder.parameters():
            p.requires_grad = False

        text_hidden = int(self.text_encoder.config.hidden_size)
        self.align_action_proj = nn.Linear(self.Cvae, self.align_proj_dim)
        self.align_text_proj = nn.Linear(text_hidden, self.align_proj_dim)

        # build_vqvae_model disables default reset_parameters globally, so we must
        # initialize newly added projection heads explicitly to avoid undefined values.
        nn.init.trunc_normal_(self.align_action_proj.weight, std=0.02)
        nn.init.constant_(self.align_action_proj.bias, 0.0)
        nn.init.trunc_normal_(self.align_text_proj.weight, std=0.02)
        nn.init.constant_(self.align_text_proj.bias, 0.0)

        # Trainable adapter (optional, stacked on frozen BGE)
        if self.align_text_adapter_enable:
            self.align_text_adapter = VerbAwareTextAdapter(
                hidden_dim=text_hidden,
                bottleneck_dim=self.align_text_adapter_bottleneck_dim,
            )

    @staticmethod
    def _masked_mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
        summed = (last_hidden_state * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-6)
        return summed / denom

    # ── verb table loading ──────────────────────────────────────────────
    def _load_verb_table(self, verb_file: str) -> None:
        """Load verb groups JSON and build boolean verb vectors per task."""
        with open(verb_file, "r") as f:
            data = json.load(f)

        self._verb_vocab = list(data["atomic_verbs"])
        vocab_idx = {v: i for i, v in enumerate(self._verb_vocab)}
        V = len(self._verb_vocab)

        # Handle subsumption: expand short verbs to their equivalents
        subsumption_map: Dict[str, List[str]] = {}
        for entry in data.get("subsumption", []):
            subsumption_map[entry["short_verb"]] = entry["equivalent_to"]

        task_verbs_raw: Dict[str, List[str]] = data.get("task_verbs", {})
        self._task_verb_vectors = {}
        for task_text, verbs in task_verbs_raw.items():
            vec = torch.zeros(V, dtype=torch.float32)
            for v in verbs:
                # Apply subsumption expansion
                expanded = subsumption_map.get(v, [v])
                for ev in expanded:
                    idx = vocab_idx.get(ev)
                    if idx is not None:
                        vec[idx] = 1.0
            self._task_verb_vectors[task_text] = vec

    def _compute_verb_sim_matrix(
        self,
        raw_texts: List[str],
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Compute [B,B] cosine similarity matrix from verb boolean vectors.

        Returns None if verb table is not loaded or no texts matched.
        """
        if not self._verb_vocab or not self._task_verb_vectors:
            return None

        B = len(raw_texts)
        V = len(self._verb_vocab)
        vecs = torch.zeros(B, V, dtype=torch.float32, device=device)
        matched = 0
        for i, text in enumerate(raw_texts):
            if text in self._task_verb_vectors:
                vecs[i] = self._task_verb_vectors[text].to(device)
                matched += 1

        if matched == 0:
            return None

        # Cosine similarity (handles zero vectors gracefully via normalize)
        norms = vecs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        vecs_normed = vecs / norms
        return vecs_normed @ vecs_normed.T

    @torch.no_grad()
    def encode_text_features(self, texts: List[str], device: Optional[torch.device] = None) -> Dict[str, torch.Tensor]:
        if not self.align_enable or self.text_encoder is None or self.text_tokenizer is None:
            raise RuntimeError("Text encoder is not initialized. Set align_enable=True.")
        if len(texts) == 0:
            raise ValueError("texts cannot be empty")

        dev = device if device is not None else next(self.parameters()).device
        tokenized = self.text_tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.align_max_length,
            return_tensors="pt",
        )
        tokenized = {k: v.to(dev) for k, v in tokenized.items()}

        self.text_encoder = self.text_encoder.to(dev)
        out = self.text_encoder(**tokenized)
        return {
            "text_global": self._masked_mean_pool(out.last_hidden_state, tokenized["attention_mask"]),
            "text_tokens": out.last_hidden_state,
            "text_mask": tokenized["attention_mask"].bool(),
        }

    def encode_to_latent(self, inp: torch.Tensor) -> torch.Tensor:
        x = inp
        if self.patchwise_embed is not None:
            x = self.patchwise_embed(x)
        return self.quant_conv(self.encoder(x))

    def decode_from_latent(self, f_hat: torch.Tensor) -> torch.Tensor:
        rec = self.decoder(self.post_quant_conv(f_hat))
        if self.patchwise_proj is not None:
            rec = self.patchwise_proj(rec)
        return rec

    @staticmethod
    def _get_warmup_weight(base_weight: float, warmup_steps: int, global_step: Optional[int]) -> float:
        if warmup_steps <= 0:
            return float(base_weight)
        if global_step is None:
            return float(base_weight)
        ratio = min(1.0, float(global_step) / float(warmup_steps))
        return float(base_weight) * ratio

    @staticmethod
    def _build_bool_mask(mask: Optional[torch.Tensor], shape: Tuple[int, int], device: torch.device) -> torch.Tensor:
        if mask is None:
            return torch.ones(shape, device=device, dtype=torch.bool)
        m = mask.to(device)
        if m.ndim == 1:
            if m.shape[0] != shape[0]:
                return torch.ones(shape, device=device, dtype=torch.bool)
            m = m.unsqueeze(1)
        if m.ndim >= 3:
            m = m.reshape(m.shape[0], m.shape[1], -1)[..., 0]
        if m.ndim != 2:
            return torch.ones(shape, device=device, dtype=torch.bool)
        if m.shape[0] != shape[0]:
            return torch.ones(shape, device=device, dtype=torch.bool)
        if m.dtype != torch.bool:
            m = m > 0
        if m.shape[1] > shape[1]:
            m = m[:, : shape[1]]
        elif m.shape[1] < shape[1]:
            pad = torch.zeros((shape[0], shape[1] - m.shape[1]), dtype=torch.bool, device=device)
            m = torch.cat([m, pad], dim=1)
        return m

    def _compute_seq_pair_logits(
        self,
        action_tok_feat: torch.Tensor,
        text_tok_feat: torch.Tensor,
        action_mask: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> torch.Tensor:
        # (i, j, t, l): action tokens from sample i versus text tokens from sample j.
        sim = torch.einsum("itc,jlc->ijtl", action_tok_feat, text_tok_feat)
        sim = sim.masked_fill(~text_mask[None, :, None, :], -1e4)

        if self.align_seq_pooling_mode == "token_logsumexp":
            tau_t = self.align_seq_temperature
            lse_text = torch.logsumexp(sim / tau_t, dim=-1) * tau_t  # (B, B, T_a)
            # Normalize by valid text token count to remove length bias:
            # log-mean-exp = τ·log(Σexp/N) = τ·logΣexp - τ·log(N)
            valid_text_count = text_mask[None, :, None, :].to(sim.dtype).sum(dim=-1).clamp(min=1.0)  # (1,B,1)
            pooled_text = lse_text - tau_t * torch.log(valid_text_count)
        else:
            pooled_text = sim.max(dim=-1).values

        if self.align_action_pooling_mode == "token_lse":
            tau_a = self.align_action_lse_temperature
            masked = pooled_text.masked_fill(~action_mask[:, None, :], -1e4)
            lse = torch.logsumexp(masked / tau_a, dim=-1) * tau_a
            valid_count = action_mask[:, None, :].to(pooled_text.dtype).sum(dim=-1).clamp(min=1.0)
            return lse - tau_a * torch.log(valid_count)

        pooled_text = pooled_text.masked_fill(~action_mask[:, None, :], 0.0)
        denom = action_mask[:, None, :].to(pooled_text.dtype).sum(dim=-1).clamp(min=1.0)
        return pooled_text.sum(dim=-1) / denom

    @staticmethod
    def _soft_ce(logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits, dim=-1)
        return -(soft_targets * logp).sum(dim=-1).mean()

    def compute_align_loss(
        self,
        action_seq: torch.Tensor,
        text_global: torch.Tensor,
        text_tokens: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
        global_step: Optional[int] = None,
        raw_texts: Optional[List[str]] = None,
        verb_prior_weight_override: Optional[float] = None,
        # ── Hard-negative augmentation ──────────────────────────────────────
        aug_text_tokens: Optional[torch.Tensor] = None,  # [N_aug, L, D]
        aug_text_mask: Optional[torch.Tensor] = None,    # [N_aug, L]
        aug_meta: Optional[List[List[Dict]]] = None,     # metadata per sample
        pref_weight: float = 1.0,
        pref_margin: float = 0.1,
    ) -> Dict[str, torch.Tensor]:
        if self.align_action_proj is None or self.align_text_proj is None:
            raise RuntimeError("Align projection heads are not initialized.")
        if action_seq.shape[0] != text_global.shape[0]:
            raise ValueError(
                f"Batch size mismatch for alignment: action={action_seq.shape[0]}, text={text_global.shape[0]}"
            )
        if text_tokens is None:
            raise ValueError("text_tokens is required for seq_soft_nce objective")

        dev = action_seq.device
        bsz, token_len, _ = action_seq.shape
        action_mask_bool = self._build_bool_mask(action_mask, (bsz, token_len), dev)
        _, text_len, _ = text_tokens.shape
        text_mask_bool = self._build_bool_mask(text_mask, (bsz, text_len), text_tokens.device)
        feat_scale = max(float(self.align_proj_dim) ** 0.5, 1.0)

        # ── Language-side adapter (optional trainable module on top of frozen BGE) ──
        if self.align_text_adapter is not None:
            # adapter produces verb-sensitive adapted tokens + global pooling
            text_tokens_in, text_global_in = self.align_text_adapter(
                tokens=text_tokens.to(dev),
                mask=text_mask_bool,
            )
        else:
            text_tokens_in = text_tokens
            text_global_in = text_global

        action_tok_feat = torch.tanh(self.align_action_proj(action_seq))
        text_tok_feat = torch.tanh(self.align_text_proj(text_tokens_in))
        pair_logits = self._compute_seq_pair_logits(
            action_tok_feat=action_tok_feat,
            text_tok_feat=text_tok_feat,
            action_mask=action_mask_bool,
            text_mask=text_mask_bool,
        )
        pair_logits = pair_logits / max(self.align_seq_temperature * feat_scale, 1e-6)
        pair_logits = torch.nan_to_num(pair_logits, nan=0.0, posinf=30.0, neginf=-30.0)

        text_global_feat = torch.tanh(self.align_text_proj(text_global_in))
        text_global_feat = F.normalize(text_global_feat, dim=-1)
        text_sim = text_global_feat @ text_global_feat.transpose(0, 1)
        bge_soft = F.softmax(text_sim / self.align_soft_label_temperature, dim=-1)

        # ── Verb-aware soft target mixing ──
        # verb_prior_weight_override allows caller (trainer) to pass an annealed alpha
        alpha = self.align_verb_prior_weight if verb_prior_weight_override is None else float(verb_prior_weight_override)
        verb_sim = None
        if alpha > 0.0 and raw_texts is not None:
            verb_sim = self._compute_verb_sim_matrix(raw_texts, dev)
        if verb_sim is not None and alpha > 0.0:
            verb_soft = F.softmax(verb_sim / self.align_verb_prior_temperature, dim=-1)
            soft_targets = (1.0 - alpha) * bge_soft + alpha * verb_soft
        else:
            soft_targets = bge_soft

        if self.align_soft_label_mix < 1.0:
            eye = torch.eye(bsz, device=dev, dtype=soft_targets.dtype)
            soft_targets = self.align_soft_label_mix * soft_targets + (1.0 - self.align_soft_label_mix) * eye

        soft_targets = soft_targets / soft_targets.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        soft_targets = soft_targets.detach()

        loss_a2t = self._soft_ce(pair_logits, soft_targets)
        loss_t2a = self._soft_ce(pair_logits.transpose(0, 1), soft_targets.transpose(0, 1))
        raw_seq = 0.5 * (loss_a2t + loss_t2a)
        raw_seq = torch.nan_to_num(raw_seq, nan=0.0, posinf=0.0, neginf=0.0)

        w_seq = self._get_warmup_weight(self.align_seq_weight, self.align_warmup_steps, global_step)
        weighted_seq = raw_seq * w_seq

        # ── Hard-negative pairwise preference loss ───────────────────────────
        # Computed on the FULL [B, B + N_aug] logit matrix; the original [B, B]
        # InfoNCE loss above is unchanged so existing training is unaffected.
        raw_pref = torch.zeros((), device=dev, dtype=raw_seq.dtype)
        if aug_text_tokens is not None and aug_text_mask is not None and aug_meta is not None:
            # Project aug tokens through the same text projection head
            aug_mask_bool = aug_text_mask.to(dev).bool()
            if self.align_text_adapter is not None:
                aug_tok_in, _ = self.align_text_adapter(
                    tokens=aug_text_tokens.to(dev),
                    mask=aug_mask_bool,
                )
            else:
                aug_tok_in = aug_text_tokens.to(dev)
            aug_tok_feat = torch.tanh(self.align_text_proj(aug_tok_in))

            # Extended text features: [B + N_aug, L, D] and [B + N_aug, L]
            ext_text_tok_feat = torch.cat([text_tok_feat, aug_tok_feat], dim=0)
            ext_text_mask_bool = torch.cat([text_mask_bool, aug_mask_bool], dim=0)

            # Full pair logits [B, B + N_aug]
            full_pair_logits = self._compute_seq_pair_logits(
                action_tok_feat=action_tok_feat,
                text_tok_feat=ext_text_tok_feat,
                action_mask=action_mask_bool,
                text_mask=ext_text_mask_bool,
            )
            full_pair_logits = full_pair_logits / max(self.align_seq_temperature * feat_scale, 1e-6)
            full_pair_logits = torch.nan_to_num(full_pair_logits, nan=0.0, posinf=30.0, neginf=-30.0)

            raw_pref = hierarchical_pref_loss(
                logits=full_pair_logits,
                aug_meta=aug_meta,
                n_orig=bsz,
                margin=pref_margin,
                pref_weight=pref_weight,
            )
            raw_pref = torch.nan_to_num(raw_pref, nan=0.0, posinf=0.0, neginf=0.0)

        total_loss = weighted_seq + raw_pref

        soft_target_entropy = -(soft_targets * (soft_targets.clamp(min=1e-9).log())).sum(dim=-1).mean().detach()
        align_sim_diag = torch.diagonal(pair_logits).mean().detach()

        return {
            "align_loss": total_loss,
            "align_loss_raw": (raw_seq + raw_pref).detach(),
            "align_weight": torch.tensor(w_seq, device=dev, dtype=raw_seq.dtype),
            "align_seq_loss": weighted_seq,
            "align_seq_loss_raw": raw_seq.detach(),
            "align_seq_weight": torch.tensor(w_seq, device=dev, dtype=raw_seq.dtype),
            "align_pref_loss": raw_pref.detach(),
            "align_soft_target_entropy": soft_target_entropy,
            "align_sim_diag": align_sim_diag,
            "align_verb_prior_active": torch.tensor(float(verb_sim is not None), device=dev),
            "align_verb_prior_weight_eff": torch.tensor(alpha, device=dev, dtype=raw_seq.dtype),
            "align_text_adapter_active": torch.tensor(float(self.align_text_adapter is not None), device=dev),
        }

    def get_text_adapter_state_dict(self) -> Optional[Dict[str, Any]]:
        """Return trainable language-side weights for independent evaluation.

        Only saved when the VerbAwareTextAdapter is actually enabled; the text
        projection head weights are already included in the full vae-ckpt-N.pth,
        so there is no need to save a separate file when no adapter is present.

        Load order for evaluation::

            sd = torch.load("text-adapter-ckpt-N.pth")
            model.align_text_adapter.load_state_dict(sd["text_adapter"])
            model.align_text_proj.load_state_dict(sd["text_proj"])
        """
        if self.align_text_proj is None or self.align_text_adapter is None:
            return None
        out: Dict[str, Any] = {}
        if self.align_text_adapter is not None:
            out["text_adapter"] = self.align_text_adapter.state_dict()
        out["text_proj"] = self.align_text_proj.state_dict()
        out["align_text_adapter_enable"] = self.align_text_adapter_enable
        out["align_text_adapter_bottleneck_dim"] = self.align_text_adapter_bottleneck_dim
        out["align_proj_dim"] = self.align_proj_dim
        return out

    def forward(
        self,
        inp,
        ret_usages: bool = False,
        ret_ms_l1: bool = False,
        action_mask: Optional[torch.Tensor] = None,
        texts: Optional[List[str]] = None,
        global_step: Optional[int] = None,
        return_aux: bool = False,
        augment_table: Optional[Dict] = None,
    ):
        f = self.encode_to_latent(inp)

        aux: Dict[str, torch.Tensor] = {}

        q_out = self.quantizer(
            f,
            ret_usages=ret_usages,
            ret_fhat_scales=ret_ms_l1,
        )
        if ret_ms_l1:
            # quantizer returns 4-tuple when ret_fhat_scales=True
            f_hat, usages, vq_loss, fhat_scales = q_out
        else:
            f_hat, usages, vq_loss = q_out

        if self.align_enable and texts is not None and len(texts) > 0:
            # ── Augmented text lookup (verb-swap hard negatives) ──────────────
            aug_meta: Optional[List[List[Dict]]] = None
            aug_feat: Optional[Dict[str, torch.Tensor]] = None

            if augment_table is not None:
                aug_texts_flat, aug_meta = _lookup_hard_negs(texts, augment_table)
                if aug_texts_flat:
                    all_texts = list(texts) + aug_texts_flat
                    all_feat = self.encode_text_features(all_texts, device=f.device)
                    n = len(texts)
                    txt_feat = {k: v[:n] for k, v in all_feat.items()}
                    aug_feat = {k: v[n:] for k, v in all_feat.items()}
                else:
                    txt_feat = self.encode_text_features(texts, device=f.device)
                    aug_meta = None  # nothing to augment
            else:
                txt_feat = self.encode_text_features(texts, device=f.device)

            action_seq = f.transpose(1, 2).contiguous()
            aux.update(
                self.compute_align_loss(
                    action_seq=action_seq,
                    text_global=txt_feat["text_global"],
                    text_tokens=txt_feat["text_tokens"],
                    text_mask=txt_feat["text_mask"],
                    action_mask=action_mask,
                    global_step=global_step,
                    raw_texts=list(texts),
                    aug_text_tokens=aug_feat["text_tokens"] if aug_feat is not None else None,
                    aug_text_mask=aug_feat["text_mask"] if aug_feat is not None else None,
                    aug_meta=aug_meta,
                )
            )

        rec = self.decode_from_latent(f_hat)
        
        if ret_ms_l1:
            rec_scales: List[torch.Tensor] = []
            for fh in fhat_scales:
                rec_s = self.decode_from_latent(fh)
                rec_scales.append(rec_s)
            if return_aux:
                return rec, usages, vq_loss, rec_scales, aux
            return rec, usages, vq_loss, rec_scales

        if return_aux:
            return rec, usages, vq_loss, aux
        return rec, usages, vq_loss

    def inp_to_idxBl(self, inp_seq_no_grad: torch.Tensor, patch_nums: Optional[Sequence[Union[int, Tuple[int, int]]]] = None) -> List[torch.LongTensor]:
        # Patchwise embedding if enabled
        if self.patchwise_embed is not None:
            inp_seq_no_grad = self.patchwise_embed(inp_seq_no_grad)
        
        f = self.quant_conv(self.encoder(inp_seq_no_grad))
        return self.quantizer.f_to_idxBl_or_fhat(f, to_fhat=False, patch_nums=patch_nums)

    def load_state_dict(self, state_dict: Dict[str, Any], strict=True, assign=False):
        if 'quantizer.ema_vocab_hit_SV' in state_dict and state_dict['quantizer.ema_vocab_hit_SV'].shape[0] != self.quantizer.ema_vocab_hit_SV.shape[0]:
            state_dict['quantizer.ema_vocab_hit_SV'] = self.quantizer.ema_vocab_hit_SV
        return super().load_state_dict(state_dict=state_dict, strict=strict, assign=assign)
