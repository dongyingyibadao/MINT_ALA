from typing import Any, List, Optional, Tuple, Union, cast
import math
from copy import deepcopy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from SDAT.optim.amp_opt import AmpOptimizer
from SDAT.utils.misc import MetricLogger

from SDAT.model import VQVAE, VectorQuantizer2

Ten = torch.Tensor

class VQVAETrainer(object):
    def __init__(
        self,
        vae_wo_ddp: VQVAE,
        vae: nn.Module,
        vae_opt: AmpOptimizer,
        ema_ratio: float,
        is_ema: bool,
        dct_loss_weight: float = 0.05,
        use_dct_loss: bool = True,
        # Representation distillation (Method B): prevent alignment forgetting during reconstruction
        teacher_encoder: Optional[nn.Module] = None,
        distill_loss_weight: float = 0.1,
        use_distill_loss: bool = False,
        # Annealing: linearly decay distill weight from distill_loss_weight → distill_anneal_end_weight
        # over distill_anneal_epochs reconstruction epochs. 0 = no annealing (constant).
        distill_anneal_epochs: int = 0,
        distill_anneal_end_weight: float = 0.0,
        # Verb-swap hard-negative text augmentation table (pre-built offline)
        augment_table: Optional[dict] = None,
    ):

        super(VQVAETrainer, self).__init__()

        ### models - vae
        self.vae, self.vae_opt = vae, vae_opt
        self.vae_wo_ddp: VQVAE = vae_wo_ddp
        self.vae_params: Tuple[nn.Parameter, ...] = tuple(self.vae_wo_ddp.parameters())

        ### ema for vae
        self.ema_ratio = ema_ratio
        self.is_ema = is_ema
        self.vae_ema: Optional[VQVAE]
        if self.is_ema:
            self.vae_ema = deepcopy(vae_wo_ddp).eval()
        else:
            self.vae_ema = None

        ### params - vae
        self.w_l1=1.0
        self.w_l2=1.0 
        self.w_vq=1 
        self.w_dct = dct_loss_weight # set from config
        self.use_dct_loss = use_dct_loss
        self.SN = len(getattr(self.vae, 'patch_nums', [])) if hasattr(self.vae, 'patch_nums') else 0

        ### representation distillation (Method B)
        self.use_distill_loss = use_distill_loss
        self.w_distill = distill_loss_weight
        self.distill_loss_weight_init = distill_loss_weight   # initial weight (for annealing reset)
        self.distill_anneal_epochs = int(distill_anneal_epochs)
        self.distill_anneal_end_weight = float(distill_anneal_end_weight)
        self._distill_recon_ep = 0   # counts reconstruction epochs elapsed (for annealing)

        ### verb-swap hard-negative augmentation
        self.augment_table: Optional[dict] = augment_table
        # Frozen teacher: a snapshot of the Stage-1 full encode_to_latent path
        # (patchwise_embed → encoder → quant_conv) kept fixed as reference.
        # Stored as a callable wrapper so device movement is handled once.
        self.teacher_encoder: Optional[nn.Module] = None
        if use_distill_loss and teacher_encoder is not None:
            self.teacher_encoder = deepcopy(teacher_encoder).eval()
            for p in self.teacher_encoder.parameters():
                p.requires_grad_(False)

        self._dct_cache: dict[int, torch.Tensor] = {}

    @torch.no_grad()
    def eval_ep(self, ld_val: DataLoader, max_batches: int = 10) -> dict:
        """Run a lightweight eval over up to max_batches from ld_val.
        Returns averaged metrics: loss_rec_l1, loss_rec_l2, loss_vq, loss_vae.
        """
        self.vae.eval()
        n = 0
        sum_rec_l1 = 0.0
        sum_rec_l2 = 0.0
        sum_vq = 0.0
        sum_total = 0.0
        for i, obj in enumerate(ld_val):
            if i >= max_batches:
                break
            inp = obj['actions'] if isinstance(obj, dict) else obj
            if isinstance(inp, torch.Tensor) and inp.dim() == 2:
                # ensure shape [B, L, C] if dataset returns [B, L] for actions
                inp = inp.unsqueeze(-1)
            out = self.vae(inp=inp, ret_usages=False, ret_ms_l1=False)

            if isinstance(out, (list, tuple)) and len(out) >= 3:
                rec_inp, usages, loss_vq = out[0], out[1], out[2]
            else:
                # Fallback: some implementations may return dict
                rec_inp = out["rec_inp"] if isinstance(out, dict) else out
                usages = None
                loss_vq = torch.tensor(0.0, device=inp.device)

            rec_inp = cast(torch.Tensor, rec_inp)
            loss_vq = cast(torch.Tensor, loss_vq)
            
            # Helper to check patchwise status
            is_patchwise = getattr(self.vae_wo_ddp, 'patchwise_cfg', {}).get('enable', False)
            
            if is_patchwise and rec_inp.shape[-1] == 8:
                # Patchwise with gripper classification
                l1_pos = F.l1_loss(rec_inp[..., :3], inp[..., :3])
                l1_rot = F.l1_loss(rec_inp[..., 3:6], inp[..., 3:6])
                # Gripper Classification
                rec_grip_logits = rec_inp[..., 6:8].reshape(-1, 2)
                inp_grip = (inp[..., 6] > 0).long().reshape(-1)
                l1_grip = F.cross_entropy(rec_grip_logits, inp_grip)
                
                loss_rec_l1 = (l1_pos + l1_rot) / 2.0  # Just continuous parts
                loss_rec_l2 = F.mse_loss(rec_inp[..., :6], inp[..., :6])
                
                # Combined metric for VQ
                loss_vae = (self.w_vq * loss_vq +
                            self.w_l1 * (l1_pos + l1_rot + l1_grip) + 
                            self.w_l2 * loss_rec_l2)
            else:
                loss_rec_l1 = F.l1_loss(input=rec_inp, target=inp)
                loss_rec_l2 = F.mse_loss(input=rec_inp, target=inp)
                loss_vae = (self.w_vq * loss_vq +
                            self.w_l1 * loss_rec_l1 +
                            self.w_l2 * loss_rec_l2)
            
            bsz = inp.shape[0]
            n += bsz
            sum_rec_l1 += float(loss_rec_l1.item()) * bsz
            sum_rec_l2 += float(loss_rec_l2.item()) * bsz
            sum_vq += float(loss_vq.item()) * bsz
            sum_total += float(loss_vae.item()) * bsz
        if n == 0:
            return {}
        return {
            'loss_rec_l1': sum_rec_l1 / n,
            'loss_rec_l2': sum_rec_l2 / n,
            'loss_vq': sum_vq / n,
            'loss_vae': sum_total / n,
        }

    def train_step(
        self,
        it: int,
        g_it: int,
        stepping: bool,
        me_lg: MetricLogger,
        inp: torch.Tensor,  # input batch (e.g., images) from VAEDataset
        texts: Optional[List[str]] = None,
        action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[Union[torch.Tensor, float]], Optional[float], Optional[dict]]:
        is_loggable = (it in me_lg.log_iters and it > 0)

        ### VAE
        # automatic mixed precision
        with self.vae_opt.amp_ctx:
            # ensure training mode
            self.vae.train(True)
            align_enabled = bool(getattr(self.vae_wo_ddp, 'align_enable', False))
            if align_enabled:
                out = self.vae(
                    inp=inp,
                    ret_usages=is_loggable,
                    ret_ms_l1=True,
                    action_mask=action_mask,
                    texts=texts,
                    global_step=g_it + 1,
                    return_aux=True,
                    augment_table=self.augment_table,
                )
                if isinstance(out, (list, tuple)) and len(out) == 5:
                    rec_inp, usages, loss_vq, ms_l1_list, aux = out
                elif isinstance(out, (list, tuple)) and len(out) == 4:
                    rec_inp, usages, loss_vq, aux = out
                    ms_l1_list = None
                else:
                    rec_inp, usages, loss_vq = out
                    ms_l1_list = None
                    aux = {}
            else:
                out = self.vae(inp=inp, ret_usages=is_loggable, ret_ms_l1=True)
                if isinstance(out, (list, tuple)) and len(out) == 4:
                    rec_inp, usages, loss_vq, ms_l1_list = out
                else:
                    rec_inp, usages, loss_vq = out
                    ms_l1_list = None
                aux = {}

            align_loss = aux.get('align_loss', torch.zeros((), device=inp.device, dtype=loss_vq.dtype))
            if not torch.is_tensor(align_loss):
                align_loss = torch.tensor(float(align_loss), device=inp.device, dtype=loss_vq.dtype)
            align_loss = torch.nan_to_num(align_loss, nan=0.0, posinf=0.0, neginf=0.0)

            rec_inp = cast(torch.Tensor, rec_inp)
            loss_vq = cast(torch.Tensor, loss_vq)

            if not isinstance(aux, dict):
                aux = {}

            if not isinstance(ms_l1_list, (list, tuple)) and ms_l1_list is not None:
                ms_l1_list = None
            
            # Detect patchwise mode
            is_patchwise = hasattr(self.vae_wo_ddp, 'patchwise_cfg') and self.vae_wo_ddp.patchwise_cfg.get('enable', False)

            if is_patchwise and rec_inp.shape[-1] == 8:
                # We calculate specific losses later for optimization
                loss_rec_l1 = F.l1_loss(rec_inp[..., :6], inp[..., :6]) 
                loss_rec_l2 = F.mse_loss(rec_inp[..., :6], inp[..., :6])
            else:
                loss_rec_l1 = F.l1_loss(input=rec_inp, target=inp)
                loss_rec_l2 = F.mse_loss(input=rec_inp, target=inp)

            B, L, C = inp.shape
            
            # --- Multi-scale DCT Loss ---
            loss_ms_dct = torch.tensor(0.0, device=inp.device)
            
            if self.use_dct_loss and ms_l1_list is not None:
                # Prepare DCT matrix
                D = self._get_dct_ortho_matrix(L, inp.device, torch.float32)
                # Target DCT
                inp_perm = inp.transpose(1, 2).to(torch.float32) # (B, C, L)
                target_dct = torch.matmul(inp_perm, D.transpose(0, 1)) # (B, C, L)
                
                for rec_s in ms_l1_list:
                    # rec_s: (B, L, C) -> (B, C, L)
                    rec_s_perm = rec_s.transpose(1, 2).to(torch.float32)
                    rec_s_dct = torch.matmul(rec_s_perm, D.transpose(0, 1))
                    
                    # L1 loss in frequency domain
                    # We can optionally mask out some dims (like gripper)
                    # For now apply to all or match rec logic
                    if is_patchwise and rec_s.shape[-1] == 8:
                        # Only constrain continuous dims (0-6)
                        loss_ms_dct += F.mse_loss(rec_s_dct[:, :6, :], target_dct[:, :6, :])
                    else:
                        loss_ms_dct += F.mse_loss(rec_s_dct[:, :6, :], target_dct[:, :6, :])
                
                loss_ms_dct = loss_ms_dct / len(ms_l1_list)

            # Combine losses
            # Optional per-branch weights from config
            w_pos = w_rot = w_grip = 1.0
            if hasattr(self.vae_wo_ddp, 'patchwise_cfg') and self.vae_wo_ddp.patchwise_cfg.get('enable', False):
                pbw = self.vae_wo_ddp.patchwise_cfg.get('per_branch_weights', None)
                if isinstance(pbw, (list, tuple)) and len(pbw) == 3:
                    w_pos, w_rot, w_grip = float(pbw[0]), float(pbw[1]), float(pbw[2])

            # Branch-wise Loss
            if is_patchwise and rec_inp.shape[-1] == 8:
                l1_pos = F.l1_loss(rec_inp[..., :3], inp[..., :3])
                l1_rot = F.l1_loss(rec_inp[..., 3:6], inp[..., 3:6])
                
                # Gripper Classification Loss
                rec_grip_logits = rec_inp[..., 6:8].reshape(-1, 2)
                inp_grip = (inp[..., 6] > 0).long().reshape(-1)
                l1_grip = F.cross_entropy(rec_grip_logits, inp_grip)
                l1_rec = (w_pos * l1_pos + w_rot * l1_rot + w_grip * l1_grip)
            else:
                l1_rec = F.l1_loss(rec_inp, inp)

            # --- Representation Distillation Loss (Method B) ---
            # Reuse the latent already computed inside vae.forward() to avoid a second
            # encoder forward pass.  The student latent z_student is retrieved from aux
            # (set in vqvae.forward when return_aux=True), falling back to encode_to_latent
            # only when aux does not carry it.
            loss_distill = torch.tensor(0.0, device=inp.device, dtype=loss_vq.dtype)
            if self.use_distill_loss and self.teacher_encoder is not None:
                with torch.no_grad():
                    self.teacher_encoder.to(inp.device)
                    z_teacher = self.teacher_encoder.encode_to_latent(inp)  # (B, C, L)
                # Prefer latent cached from the vae forward pass above (no extra compute)
                z_student = aux.get('latent_z', None)
                if z_student is None:
                    z_student = self.vae_wo_ddp.encode_to_latent(inp)  # fallback
                z_s_flat = F.normalize(z_student.reshape(z_student.shape[0], -1).float(), dim=-1)
                z_t_flat = F.normalize(z_teacher.reshape(z_teacher.shape[0], -1).float(), dim=-1)
                loss_distill = (1.0 - (z_s_flat * z_t_flat).sum(dim=-1)).mean().to(loss_vq.dtype)

            loss_vae = (self.w_vq * loss_vq + 
                       self.w_l1 * l1_rec +
                       self.w_dct * loss_ms_dct +
                       self.w_distill * loss_distill +
                       align_loss)

            # In dual-stream mode, reconstruction-only iterations may skip align heads.
            # Touch align projection params with a zero-weight term to keep DDP graphs stable.
            if align_enabled and (texts is None or len(texts) == 0):
                vae_for_align = cast(VQVAE, self.vae.module) if hasattr(self.vae, "module") else self.vae_wo_ddp
                dummy = torch.zeros((), device=inp.device, dtype=loss_vae.dtype)
                if getattr(vae_for_align, "align_action_proj", None) is not None:
                    dummy = dummy + 0.0 * vae_for_align.align_action_proj.weight.sum()
                    if vae_for_align.align_action_proj.bias is not None:
                        dummy = dummy + 0.0 * vae_for_align.align_action_proj.bias.sum()
                if getattr(vae_for_align, "align_text_proj", None) is not None:
                    dummy = dummy + 0.0 * vae_for_align.align_text_proj.weight.sum()
                    if vae_for_align.align_text_proj.bias is not None:
                        dummy = dummy + 0.0 * vae_for_align.align_text_proj.bias.sum()
                loss_vae = loss_vae + dummy


        # Optimizer step when accumulation boundary reached
        grad_norm, scale_log2 = None, None
        if stepping:
            grad_norm, scale_log2 = self.vae_opt.backward_clip_step(loss=loss_vae, stepping=True)

        ### UPDATE EMA
        if stepping and self.is_ema:
            self.ema_update(g_it)

        ### LOG to metric
        if it in me_lg.log_iters and it > 0:
            me_lg.update(
                loss_rec_l1=loss_rec_l1.item(),
                loss_rec_l2=loss_rec_l2.item(),
                loss_vq=loss_vq.item(),
                loss_vae=loss_vae.item(),
                loss_ms_dct=loss_ms_dct.item(),
                loss_distill=loss_distill.item(),
                align_loss=float(align_loss.item()),
                )

            if 'align_seq_loss' in aux:
                me_lg.update(align_seq_loss=float(aux['align_seq_loss'].item()))
            if 'align_seq_loss_raw' in aux:
                me_lg.update(align_seq_loss_raw=float(aux['align_seq_loss_raw'].item()))
            if 'align_seq_weight' in aux:
                me_lg.update(align_seq_weight=float(aux['align_seq_weight'].item()))
            if 'align_soft_target_entropy' in aux:
                me_lg.update(align_soft_target_entropy=float(aux['align_soft_target_entropy'].item()))
            if 'align_sim_diag' in aux:
                me_lg.update(align_sim_diag=float(aux['align_sim_diag'].item()))
            if 'align_weight' in aux:
                me_lg.update(align_weight=float(aux['align_weight'].item()))
            if 'align_pref_loss' in aux:
                me_lg.update(align_pref_loss=float(aux['align_pref_loss'].item()))
            
            # Branch-wise logging if patchwise enabled
            if hasattr(self.vae_wo_ddp, 'patchwise_cfg') and self.vae_wo_ddp.patchwise_cfg.get('enable', False):
                with torch.no_grad():
                    me_lg.update(l1_pos=l1_pos.item(), l1_rot=l1_rot.item(), l1_grip=l1_grip.item())
            
            if usages is not None:
                if isinstance(usages, (list, tuple)):
                    for i, usage in enumerate(usages):
                        val = usage.detach().item() if torch.is_tensor(usage) else float(usage)
                        me_lg.update(**{f'vae_usage_{i}': val})
                else: 
                    me_lg.update(vae_usage=float(usages.item()))
            # Disable ms-scale logging for stability


        log_dict = None
        if is_loggable:
            log_dict = {
                'loss_rec_l1': float(loss_rec_l1.item()),
                'loss_rec_l2': float(loss_rec_l2.item()),
                'loss_vq': float(loss_vq.item()),
                'loss_vae': float(loss_vae.item()),
                'align_loss': float(align_loss.item()),
            }

            if 'align_seq_loss' in aux:
                log_dict['align_seq_loss'] = float(aux['align_seq_loss'].item())
            if 'align_seq_loss_raw' in aux:
                log_dict['align_seq_loss_raw'] = float(aux['align_seq_loss_raw'].item())
            if 'align_seq_weight' in aux:
                log_dict['align_seq_weight'] = float(aux['align_seq_weight'].item())
            if 'align_soft_target_entropy' in aux:
                log_dict['align_soft_target_entropy'] = float(aux['align_soft_target_entropy'].item())
            if 'align_sim_diag' in aux:
                log_dict['align_sim_diag'] = float(aux['align_sim_diag'].item())
            if 'align_weight' in aux:
                log_dict['align_weight'] = float(aux['align_weight'].item())
            if 'align_pref_loss' in aux:
                log_dict['align_pref_loss'] = float(aux['align_pref_loss'].item())
            
            # Branch-wise logging for wandb
            if hasattr(self.vae_wo_ddp, 'patchwise_cfg') and self.vae_wo_ddp.patchwise_cfg.get('enable', False):
                with torch.no_grad():
                    log_dict['l1_pos'] = float(l1_pos.item())
                    log_dict['l1_rot'] = float(l1_rot.item())
                    log_dict['l1_grip'] = float(l1_grip.item())
            
            if 'loss_ms_dct' in locals():
                log_dict['loss_ms_dct'] = float(loss_ms_dct.item())
            if 'loss_distill' in locals():
                log_dict['loss_distill'] = float(loss_distill.item())
                log_dict['distill_weight'] = float(self.w_distill)
            

            if usages is not None:
                if isinstance(usages, (list, tuple)):
                    for i, u in enumerate(usages):
                        val = u.detach().item() if torch.is_tensor(u) else float(u)
                        log_dict[f'vae_usage_{i}'] = val
                else:
                    log_dict['vae_usage'] = float(usages.item())


        gn = float(grad_norm) if isinstance(grad_norm, torch.Tensor) else (float(grad_norm) if grad_norm is not None else None)
        sc = float(scale_log2) if isinstance(scale_log2, torch.Tensor) else (float(scale_log2) if scale_log2 is not None else None)

        return gn, sc, log_dict

    @staticmethod
    def _concat_chunk_tokens_by_episode(
        chunk_tokens: torch.Tensor,
        owners: torch.Tensor,
        batch_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        token_lists = [[] for _ in range(batch_size)]
        for i in range(chunk_tokens.shape[0]):
            owner = int(owners[i].item())
            token_lists[owner].append(chunk_tokens[i])

        token_dim = int(chunk_tokens.shape[-1])
        max_tokens = max(sum(int(t.shape[0]) for t in ls) for ls in token_lists)
        all_tokens = chunk_tokens.new_zeros((batch_size, max_tokens, token_dim))
        all_masks = torch.zeros((batch_size, max_tokens), dtype=torch.bool, device=chunk_tokens.device)

        for b, seq_list in enumerate(token_lists):
            if not seq_list:
                continue
            seq = torch.cat(seq_list, dim=0)
            t = int(seq.shape[0])
            all_tokens[b, :t] = seq
            all_masks[b, :t] = True

        return all_tokens, all_masks

    def train_step_episode_align(
        self,
        it: int,
        g_it: int,
        stepping: bool,
        me_lg: MetricLogger,
        chunk_inp: torch.Tensor,
        chunk_owners: torch.Tensor,
        episode_texts: List[str],
        verb_prior_weight_override: Optional[float] = None,
    ) -> Tuple[Optional[Union[torch.Tensor, float]], Optional[float], Optional[dict]]:
        is_loggable = (it in me_lg.log_iters and it > 0)

        with self.vae_opt.amp_ctx:
            self.vae.train(True)
            out = self.vae(
                inp=chunk_inp,
                ret_usages=is_loggable,
                ret_ms_l1=True,
                action_mask=None,
                texts=None,
                global_step=g_it + 1,
                return_aux=True,
            )
            if isinstance(out, (list, tuple)) and len(out) == 5:
                rec_inp, usages, loss_vq, ms_l1_list, _ = out
            elif isinstance(out, (list, tuple)) and len(out) == 4:
                rec_inp, usages, loss_vq, _ = out
                ms_l1_list = None
            else:
                rec_inp, usages, loss_vq = out
                ms_l1_list = None

            rec_inp = cast(torch.Tensor, rec_inp)
            loss_vq = cast(torch.Tensor, loss_vq)

            if not isinstance(ms_l1_list, (list, tuple)) and ms_l1_list is not None:
                ms_l1_list = None

            is_patchwise = hasattr(self.vae_wo_ddp, 'patchwise_cfg') and self.vae_wo_ddp.patchwise_cfg.get('enable', False)

            if is_patchwise and rec_inp.shape[-1] == 8:
                loss_rec_l1 = F.l1_loss(rec_inp[..., :6], chunk_inp[..., :6])
                loss_rec_l2 = F.mse_loss(rec_inp[..., :6], chunk_inp[..., :6])
            else:
                loss_rec_l1 = F.l1_loss(input=rec_inp, target=chunk_inp)
                loss_rec_l2 = F.mse_loss(input=rec_inp, target=chunk_inp)

            _, L, _ = chunk_inp.shape
            loss_ms_dct = torch.tensor(0.0, device=chunk_inp.device)

            if ms_l1_list is not None:
                D = self._get_dct_ortho_matrix(L, chunk_inp.device, torch.float32)
                inp_perm = chunk_inp.transpose(1, 2).to(torch.float32)
                target_dct = torch.matmul(inp_perm, D.transpose(0, 1))

                for rec_s in ms_l1_list:
                    rec_s_perm = rec_s.transpose(1, 2).to(torch.float32)
                    rec_s_dct = torch.matmul(rec_s_perm, D.transpose(0, 1))
                    if is_patchwise and rec_s.shape[-1] == 8:
                        loss_ms_dct += F.mse_loss(rec_s_dct[:, :6, :], target_dct[:, :6, :])
                    else:
                        loss_ms_dct += F.mse_loss(rec_s_dct[:, :6, :], target_dct[:, :6, :])
                loss_ms_dct = loss_ms_dct / len(ms_l1_list)

            w_pos = w_rot = w_grip = 1.0
            if hasattr(self.vae_wo_ddp, 'patchwise_cfg') and self.vae_wo_ddp.patchwise_cfg.get('enable', False):
                pbw = self.vae_wo_ddp.patchwise_cfg.get('per_branch_weights', None)
                if isinstance(pbw, (list, tuple)) and len(pbw) == 3:
                    w_pos, w_rot, w_grip = float(pbw[0]), float(pbw[1]), float(pbw[2])

            if is_patchwise and rec_inp.shape[-1] == 8:
                l1_pos = F.l1_loss(rec_inp[..., :3], chunk_inp[..., :3])
                l1_rot = F.l1_loss(rec_inp[..., 3:6], chunk_inp[..., 3:6])
                rec_grip_logits = rec_inp[..., 6:8].reshape(-1, 2)
                inp_grip = (chunk_inp[..., 6] > 0).long().reshape(-1)
                l1_grip = F.cross_entropy(rec_grip_logits, inp_grip)
                l1_rec = (w_pos * l1_pos + w_rot * l1_rot + w_grip * l1_grip)
            else:
                l1_rec = F.l1_loss(rec_inp, chunk_inp)

            align_aux = {}
            align_loss = torch.zeros((), device=chunk_inp.device, dtype=loss_vq.dtype)
            align_enabled = bool(getattr(self.vae_wo_ddp, 'align_enable', False))
            if align_enabled and len(episode_texts) > 0:
                vae_for_align: VQVAE
                if hasattr(self.vae, "module"):
                    vae_for_align = cast(VQVAE, self.vae.module)
                else:
                    vae_for_align = self.vae_wo_ddp
                text_feat = vae_for_align.encode_text_features(episode_texts, device=chunk_inp.device)
                latent = vae_for_align.encode_to_latent(chunk_inp)
                chunk_latent_seq = latent.transpose(1, 2).contiguous()

                demo_tokens, demo_token_mask = self._concat_chunk_tokens_by_episode(
                    chunk_latent_seq,
                    chunk_owners,
                    batch_size=len(episode_texts),
                )

                align_aux = vae_for_align.compute_align_loss(
                    action_seq=demo_tokens,
                    text_global=text_feat["text_global"],
                    text_tokens=text_feat["text_tokens"],
                    text_mask=text_feat["text_mask"],
                    action_mask=demo_token_mask,
                    global_step=g_it + 1,
                    raw_texts=episode_texts,
                    verb_prior_weight_override=verb_prior_weight_override,
                )
                align_loss = align_aux.get("align_loss", align_loss)

            loss_vae = (self.w_vq * loss_vq + self.w_l1 * l1_rec + self.w_dct * loss_ms_dct + align_loss)

        grad_norm, scale_log2 = None, None
        if stepping:
            grad_norm, scale_log2 = self.vae_opt.backward_clip_step(loss=loss_vae, stepping=True)

        if stepping and self.is_ema:
            self.ema_update(g_it)

        if it in me_lg.log_iters and it > 0:
            me_lg.update(
                loss_rec_l1=loss_rec_l1.item(),
                loss_rec_l2=loss_rec_l2.item(),
                loss_vq=loss_vq.item(),
                loss_vae=loss_vae.item(),
                loss_ms_dct=loss_ms_dct.item(),
                align_loss=float(align_loss.item()),
                episode_demo_count=float(len(episode_texts)),
                episode_chunk_count=float(chunk_inp.shape[0]),
            )

            if 'align_seq_loss' in align_aux:
                me_lg.update(align_seq_loss=float(align_aux['align_seq_loss'].item()))
            if 'align_seq_loss_raw' in align_aux:
                me_lg.update(align_seq_loss_raw=float(align_aux['align_seq_loss_raw'].item()))
            if 'align_seq_weight' in align_aux:
                me_lg.update(align_seq_weight=float(align_aux['align_seq_weight'].item()))
            if 'align_soft_target_entropy' in align_aux:
                me_lg.update(align_soft_target_entropy=float(align_aux['align_soft_target_entropy'].item()))
            if 'align_sim_diag' in align_aux:
                me_lg.update(align_sim_diag=float(align_aux['align_sim_diag'].item()))
            if 'align_weight' in align_aux:
                me_lg.update(align_weight=float(align_aux['align_weight'].item()))

            if hasattr(self.vae_wo_ddp, 'patchwise_cfg') and self.vae_wo_ddp.patchwise_cfg.get('enable', False):
                with torch.no_grad():
                    me_lg.update(l1_pos=l1_pos.item(), l1_rot=l1_rot.item(), l1_grip=l1_grip.item())

            if usages is not None:
                if isinstance(usages, (list, tuple)):
                    for i, usage in enumerate(usages):
                        val = usage.detach().item() if torch.is_tensor(usage) else float(usage)
                        me_lg.update(**{f'vae_usage_{i}': val})
                else:
                    me_lg.update(vae_usage=float(usages.item()))

        log_dict = None
        if is_loggable:
            log_dict = {
                'loss_rec_l1': float(loss_rec_l1.item()),
                'loss_rec_l2': float(loss_rec_l2.item()),
                'loss_vq': float(loss_vq.item()),
                'loss_vae': float(loss_vae.item()),
                'align_loss': float(align_loss.item()),
                'episode_demo_count': float(len(episode_texts)),
                'episode_chunk_count': float(chunk_inp.shape[0]),
            }

            if 'align_seq_loss' in align_aux:
                log_dict['align_seq_loss'] = float(align_aux['align_seq_loss'].item())
            if 'align_seq_loss_raw' in align_aux:
                log_dict['align_seq_loss_raw'] = float(align_aux['align_seq_loss_raw'].item())
            if 'align_seq_weight' in align_aux:
                log_dict['align_seq_weight'] = float(align_aux['align_seq_weight'].item())
            if 'align_soft_target_entropy' in align_aux:
                log_dict['align_soft_target_entropy'] = float(align_aux['align_soft_target_entropy'].item())
            if 'align_sim_diag' in align_aux:
                log_dict['align_sim_diag'] = float(align_aux['align_sim_diag'].item())
            if 'align_weight' in align_aux:
                log_dict['align_weight'] = float(align_aux['align_weight'].item())

            if hasattr(self.vae_wo_ddp, 'patchwise_cfg') and self.vae_wo_ddp.patchwise_cfg.get('enable', False):
                with torch.no_grad():
                    log_dict['l1_pos'] = float(l1_pos.item())
                    log_dict['l1_rot'] = float(l1_rot.item())
                    log_dict['l1_grip'] = float(l1_grip.item())

            log_dict['loss_ms_dct'] = float(loss_ms_dct.item())

            if usages is not None:
                if isinstance(usages, (list, tuple)):
                    for i, u in enumerate(usages):
                        val = u.detach().item() if torch.is_tensor(u) else float(u)
                        log_dict[f'vae_usage_{i}'] = val
                else:
                    log_dict['vae_usage'] = float(usages.item())

        gn = float(grad_norm) if isinstance(grad_norm, torch.Tensor) else (float(grad_norm) if grad_norm is not None else None)
        sc = float(scale_log2) if isinstance(scale_log2, torch.Tensor) else (float(scale_log2) if scale_log2 is not None else None)

        return gn, sc, log_dict

    def train_step_episode_align_only(
        self,
        it: int,
        g_it: int,
        stepping: bool,
        me_lg: MetricLogger,
        chunk_inp: torch.Tensor,
        chunk_owners: torch.Tensor,
        episode_texts: List[str],
        loss_scale: float = 1.0,
        inject_step: Optional[int] = None,
        inject_log_every: int = 5,
        verb_prior_weight_override: Optional[float] = None,
    ) -> Tuple[Optional[Union[torch.Tensor, float]], Optional[float], Optional[dict]]:
        is_loggable = (it in me_lg.log_iters and it > 0)
        inject_log_every = max(1, int(inject_log_every))
        inject_step_i = int(inject_step) if inject_step is not None else None
        inject_log_hit = (inject_step_i is not None) and (inject_step_i % inject_log_every == 0)

        if loss_scale <= 0.0 or len(episode_texts) == 0:
            return None, None, None

        with self.vae_opt.amp_ctx:
            self.vae.train(True)

            vae_for_align: VQVAE
            if hasattr(self.vae, "module"):
                vae_for_align = cast(VQVAE, self.vae.module)
            else:
                vae_for_align = self.vae_wo_ddp
            text_feat = vae_for_align.encode_text_features(episode_texts, device=chunk_inp.device)
            latent = vae_for_align.encode_to_latent(chunk_inp)
            chunk_latent_seq = latent.transpose(1, 2).contiguous()

            demo_tokens, demo_token_mask = self._concat_chunk_tokens_by_episode(
                chunk_latent_seq,
                chunk_owners,
                batch_size=len(episode_texts),
            )

            align_aux = vae_for_align.compute_align_loss(
                action_seq=demo_tokens,
                text_global=text_feat["text_global"],
                text_tokens=text_feat["text_tokens"],
                text_mask=text_feat["text_mask"],
                action_mask=demo_token_mask,
                global_step=g_it + 1,
                raw_texts=episode_texts,
                verb_prior_weight_override=verb_prior_weight_override,
            )

            # align_loss is already weighted by warmup/align_seq_weight in compute_align_loss.
            weighted_align_loss = align_aux.get("align_loss", torch.zeros((), device=chunk_inp.device))
            if not torch.is_tensor(weighted_align_loss):
                weighted_align_loss = torch.tensor(float(weighted_align_loss), device=chunk_inp.device)
            weighted_align_loss = torch.nan_to_num(weighted_align_loss, nan=0.0, posinf=0.0, neginf=0.0)

            raw_seq_loss = align_aux.get("align_seq_loss_raw", weighted_align_loss.detach())
            if not torch.is_tensor(raw_seq_loss):
                raw_seq_loss = torch.tensor(float(raw_seq_loss), device=chunk_inp.device)
            raw_seq_loss = torch.nan_to_num(raw_seq_loss, nan=0.0, posinf=0.0, neginf=0.0)

            seq_weight = align_aux.get("align_seq_weight", torch.tensor(1.0, device=chunk_inp.device))
            if not torch.is_tensor(seq_weight):
                seq_weight = torch.tensor(float(seq_weight), device=chunk_inp.device)
            seq_weight = torch.nan_to_num(seq_weight, nan=0.0, posinf=0.0, neginf=0.0)

            scaled_align_loss = weighted_align_loss * float(loss_scale)

        grad_norm, scale_log2 = None, None
        if stepping and bool(getattr(scaled_align_loss, "requires_grad", False)):
            grad_norm, scale_log2 = self.vae_opt.backward_clip_step(loss=scaled_align_loss, stepping=True)

        if stepping and self.is_ema and bool(getattr(scaled_align_loss, "requires_grad", False)):
            self.ema_update(g_it)

        if inject_log_hit:
            me_lg.update(
                align_inject_loss=float(scaled_align_loss.item()),
                align_inject_loss_weighted=float(weighted_align_loss.item()),
                align_inject_loss_raw=float(raw_seq_loss.item()),
                align_inject_seq_weight=float(seq_weight.item()),
                align_inject_scale=float(loss_scale),
                align_inject_demo_count=float(len(episode_texts)),
                align_inject_chunk_count=float(chunk_inp.shape[0]),
            )
            if inject_step_i is not None:
                me_lg.update(align_inject_step=float(inject_step_i))
            if "align_seq_loss" in align_aux:
                me_lg.update(align_inject_seq_loss=float((align_aux["align_seq_loss"] * float(loss_scale)).item()))

        log_dict = None
        if is_loggable or inject_log_hit:
            log_dict = {
                "align_inject_loss": float(scaled_align_loss.item()),
                "align_inject_loss_weighted": float(weighted_align_loss.item()),
                "align_inject_loss_raw": float(raw_seq_loss.item()),
                "align_inject_seq_weight": float(seq_weight.item()),
                "align_inject_scale": float(loss_scale),
                "align_inject_demo_count": float(len(episode_texts)),
                "align_inject_chunk_count": float(chunk_inp.shape[0]),
            }
            if inject_step_i is not None:
                log_dict["align_inject_step"] = float(inject_step_i)
            if "align_seq_loss" in align_aux:
                log_dict["align_inject_seq_loss"] = float((align_aux["align_seq_loss"] * float(loss_scale)).item())

        gn = float(grad_norm) if isinstance(grad_norm, torch.Tensor) else (float(grad_norm) if grad_norm is not None else None)
        sc = float(scale_log2) if isinstance(scale_log2, torch.Tensor) else (float(scale_log2) if scale_log2 is not None else None)
        return gn, sc, log_dict

    def _get_dct_ortho_matrix(self, L: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Build and cache orthonormal DCT-II matrix of size (L, L).
        For norm='ortho', inverse is its transpose (IDCT-III).
        """
        key = (L, device, dtype)
        # Simple cache by L only; if device/dtype differs, rebuild
        mat = self._dct_cache.get(L, None)
        if mat is None or mat.device != device or mat.dtype != dtype:
            n = torch.arange(L, device=device, dtype=dtype)
            k = torch.arange(L, device=device, dtype=dtype).unsqueeze(1)  # (L,1)
            # Cosine kernel: cos(pi/N * (n + 0.5) * k)
            cos_arg = (math.pi / L) * (n + 0.5)  # (L,)
            mat = torch.cos(k * cos_arg)  # (L, L)
            # Orthonormal scaling: sqrt(2/N) * alpha(k)
            scale = torch.ones(L, device=device, dtype=dtype)
            scale[0] = 1.0 / math.sqrt(2.0)
            mat = mat * (math.sqrt(2.0 / L) * scale).unsqueeze(1)  # scale per-row k
            self._dct_cache[L] = mat
        return self._dct_cache[L]


    def ema_update(self, g_it):
        """
        @func:
        ema update in order to get a more stable version
        """
        if self.vae_ema is None:
            return

        ## init
        ema_ratio = min(self.ema_ratio, (g_it//2 + 1) / (g_it//2 + 10))
        ## params
        for p_ema, p in zip(self.vae_ema.parameters(), self.vae_wo_ddp.parameters()):
            if p.requires_grad:
                p_ema.data.mul_(ema_ratio).add_(p.data, alpha=1-ema_ratio)
        ## buffer
        for p_ema, p in zip(self.vae_ema.buffers(), self.vae_wo_ddp.buffers()):
            p_ema.data.copy_(p.data)
        ## codebook
        quant, quant_ema = self.vae_wo_ddp.quantizer, self.vae_ema.quantizer
        quant: VectorQuantizer2
        if hasattr(quant, 'using_ema') and quant.using_ema:
            if hasattr(quant, 'using_restart') and quant.using_restart:
                quant_ema.embedding.weight.data.copy_(quant.embedding.weight.data)
            else:
                quant_ema.embedding.weight.data.mul_(ema_ratio).add_(quant.embedding.weight.data, alpha=1-ema_ratio)

    def get_config(self):
        """
        @func:
        get the loss and ema config of the model
        """
        cfg = {
            'ema_ratio': self.ema_ratio,
            'w_l1': self.w_l1,
            'w_l2': self.w_l2,
            'w_vq': self.w_vq,
        }
        # multiscale removed
        return cfg

    def state_dict(self):
        """
        @func:
        fetch the models needed to reserve
        """
        state = {'config': self.get_config()}
        for k in ('vae_wo_ddp', 'vae_ema', 'vae_opt'):
            m = getattr(self, k)
            if m is not None:
                if hasattr(m, '_orig_mod'):
                    m = m._orig_mod
                state[k] = m.state_dict()
        return state

    def load_state_dict(self, state, strict=True):
        """
        @func:
        load the models needed
        """
        for k in ('vae_wo_ddp', 'vae_ema', 'vae_opt'):
            if k not in state:
                continue
            m = getattr(self, k)
            if m is not None:

                # model
                if hasattr(m, '_orig_mod'):
                    m = m._orig_mod

                # load_state_dict
                ret = m.load_state_dict(state[k], strict=strict)
                if ret is not None:
                    missing, unexpected = ret
                    print(f'[VAETr.load_state_dict] {k} missing:  {missing}')
                    print(f'[VAETr.load_state_dict] {k} unexpected:  {unexpected}')

        config: dict = state.pop('config', None)
        if config is not None:
            for k, v in self.get_config().items():
                if config.get(k, None) != v:
                    err = f'[VAETr.load_state_dict] config mismatch:  this.{k}={v} (ckpt.{k}={config.get(k, None)})'
                    if strict:
                        raise AttributeError(err)
                    else:
                        print(err)
