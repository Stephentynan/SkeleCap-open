"""Individually-normalised masked pose loss (user, 2026-11-30: "punish each individually to avoid breaking the model").

Normalisation hierarchy for every per-keypoint term l[b,k] with weight w[b,k]:
  0. individual                       → optional per-sample weight b["iw"] = 1 / (copies of this identity in its group
                                         in the batch), so repeating one subject (many frames of one person) can't
                                         raise its share; pose/train.py's collate fills it in.
  1. group  g = (body plan, source)   → each group is averaged on its own, then groups are averaged with equal weight
                                         (or given sampler weights), so a plan/source with more samples can't dominate.
  2. keypoint k within a group        → mean over only the samples where k is defined+labelled, then mean over the
                                         keypoints present, so rare keypoints aren't drowned and common ones don't dominate.
  3. head h                           → each head's group-averaged loss gets a learned uncertainty weight
                                         exp(-s_h)·L_h + s_h (Kendall et al. 2018), so no head swamps the backbone.
                                         Only for heads whose loss is bounded below by 0 (KL, BCE, cosine). The Laplace
                                         NLL heads (coord, depth) already carry their own learned per-keypoint σ and are
                                         unbounded below (|e|/σ + log σ < 0 once σ < 1 px or 1 m); with a Kendall weight
                                         on top, exp(-s)·L with L < 0 is minimised by s → -∞ and the total diverges.
Robustness: per-element losses are capped at a detached robust threshold (max(5·median, median + 8·MAD) of the active
elements of the batch; capped elements get zero gradient), coordinates use a robust Laplace penalty, and non-finite
elements are zeroed and counted (the trainer also skips the step if the total or the gradient norm is non-finite).

"Defined" (in the source schema) vs "labelled" vs "visible":
  - not defined          → zero loss everywhere
  - defined, not visible → visibility head trained (target 0); location loss weight OCCLUDED_W
  - approx map points    → location weight × quality (0.5) until Hungarian-verified
  - outside the crop     → no 2D location loss (SimCC can't represent it); visibility (target 0) and 3D still train
"""
from __future__ import annotations
import torch, torch.nn as nn, torch.nn.functional as F

OCCLUDED_W = 0.3
CAP_MULT = 5.0
HEADS = ("simcc", "coord", "depth", "vis", "bone", "zbin")
NLL_HEADS = ("coord", "depth")      # self-calibrated by their own σ: no Kendall weight (see docstring)
UNCAPPED_HEADS = ("bone",)          # 1-cos ∈ [0, 2] is bounded, so it can't spike; a 5×median cap would instead zero
                                    # the gradient of genuinely wrong bones (e.g. a depth-flipped limb) early in training


def group_mean(l: torch.Tensor, w: torch.Tensor, group: torch.Tensor, per_group: dict | None = None):
    """l, w: (B,K); group: (B,) int. Returns (mean over groups of per-group keypoint-balanced mean, n_groups).
    Per group: for each keypoint, weighted mean over the group's samples; then mean over keypoints with weight>0.
    per_group (optional dict) receives {group id: detached per-group value} for logging."""
    total, n = l.new_zeros(()), 0
    for g in torch.unique(group):
        sel = group == g
        lw, ww = (l[sel] * w[sel]).sum(0), w[sel].sum(0)           # (K,)
        present = ww > 0
        if present.any():
            v = (lw[present] / ww[present]).mean()
            total = total + v
            n += 1
            if per_group is not None:
                per_group[int(g)] = float(v.detach())
    return (total / max(n, 1)), n


def robust_cap(l: torch.Tensor, w: torch.Tensor, return_mask: bool = False):
    """Cap elementwise losses at a detached robust threshold max(5·median, median + 8·1.4826·MAD) of active elements.
    Unlike a quantile cap this holds however many of one bad sample's keypoints are wrong; capped elements get zero
    gradient, so a corrupt label is ignored instead of dragging the model. return_mask: also return the (B,K) bool
    mask of capped active elements (for flagging samples for review)."""
    act = l[w > 0].detach().float()
    if act.numel() < 8:
        return (l, torch.zeros_like(l, dtype=torch.bool)) if return_mask else l
    med = act.median()
    mad = (act - med).abs().median()
    cap = torch.maximum(CAP_MULT * med, med + 8 * 1.4826 * mad).to(l.dtype)
    out = torch.minimum(l, cap)
    return (out, (l.detach() > cap) & (w > 0)) if return_mask else out


def finite_guard(l: torch.Tensor, w: torch.Tensor, stats: dict, name: str):
    bad = ~torch.isfinite(l)
    if bad.any():
        stats[f"nonfinite/{name}"] = int(bad.sum())
        l = torch.where(bad, torch.zeros_like(l), l)
        w = torch.where(bad, torch.zeros_like(w), w)
    return l, w


def simcc_targets(coord: torch.Tensor, n_bins: int, split: float, sigma_px: torch.Tensor):
    """Gaussian SimCC target over bins (bin centre j/split in crop px). coord: (B,K); sigma_px: (K,) or scalar."""
    centres = torch.arange(n_bins, device=coord.device, dtype=torch.float32) / split
    d = centres[None, None, :] - coord[..., None]
    t = torch.exp(-0.5 * (d / sigma_px.reshape(1, -1, 1)) ** 2)
    return t / t.sum(-1, keepdim=True).clamp_min(1e-12)


def soft_argmax(logits: torch.Tensor, split: float):
    p = logits.float().softmax(-1)
    centres = torch.arange(logits.shape[-1], device=logits.device, dtype=torch.float32) / split
    return (p * centres).sum(-1)


def z_centres(n_bins: int, z_range: float, device=None):
    """Root-relative depth bin centres in metres, uniform over [-z_range, z_range]."""
    return torch.linspace(-z_range, z_range, n_bins, device=device)


class PoseLoss(nn.Module):
    """pred: simcc_x (B,K,Wb), simcc_y (B,K,Hb), depth (B,K), log_sigma (B,K,3) [x,y,z Laplace scale, log px / log m],
    vis (B,K) logits; optional z_logits (B,K,Zb) (z-bin head; trained with a Gaussian-target KL when z_range is set).
    batch: see pose/dataset.py (+ optional iw (B,) per-individual weight).
    parents: (K,) family-local parent index for bone terms (-1 = none), or (P,K) one row per family body plan
    (selected per sample by batch["plan"])."""

    def __init__(self, split: float, simcc_sigma_px: float, parents, head_weights=None,
                 z_range: float | None = None, z_sigma: float = 0.05):
        super().__init__()
        self.split, self.sig = split, simcc_sigma_px
        self.z_range, self.z_sigma = z_range, z_sigma
        self.register_buffer("parents", torch.as_tensor(parents, dtype=torch.long))
        self.log_var = nn.ParameterDict({h: nn.Parameter(torch.zeros(())) for h in HEADS})  # Kendall per-head
        self.base = {"simcc": 1.0, "coord": 1.0, "depth": 1.0, "vis": 0.5, "bone": 0.5, "zbin": 0.5} | (head_weights or {})
        self.last_capped = None   # (B,) bool after forward: samples with any capped element (trainer logs them)

    def forward(self, pred: dict, b: dict):
        stats = {}
        group = b["plan"] * 1000 + b["source"]
        # sanitise targets BEFORE any maths: zeroing a NaN loss afterwards still back-propagates NaN gradients
        ok2 = torch.isfinite(b["kp"]).all(-1)
        ok3 = torch.isfinite(b["kp3d"]).all(-1)
        if not bool(ok2.all() and ok3.all()):
            stats["nonfinite/targets"] = int((~ok2).sum() + (~ok3).sum())
        b = dict(b, kp=torch.where(ok2[..., None], b["kp"], torch.zeros_like(b["kp"])),
                 kp3d=torch.where(ok3[..., None], b["kp3d"], torch.zeros_like(b["kp3d"])),
                 labelled=b["labelled"] * ok2, has3d=b["has3d"] * ok3)
        lab, vis, q = b["labelled"], b["vis"], b["quality"]
        iw = b.get("iw")                                     # per-individual weight (identity repeats in a group)
        sx, sy = pred["simcc_x"].float(), pred["simcc_y"].float()
        # SimCC bins cover the crop frame only ([-0.5, W-0.5] × [-0.5, H-0.5]); a labelled point outside it has no
        # representable target (its Gaussian target is empty), so it gets no location loss — visibility still trains.
        Wc, Hc = sx.shape[-1] / self.split, sy.shape[-1] / self.split
        kx, ky = b["kp"][..., 0], b["kp"][..., 1]
        inb = ((kx >= -0.5) & (kx <= Wc - 0.5) & (ky >= -0.5) & (ky <= Hc - 0.5)).to(lab.dtype)
        w_loc = lab * q * inb * torch.where(vis > 0, 1.0, OCCLUDED_W)
        terms = {}

        # 1) SimCC KL (per axis) — the precise sub-pixel term
        tx = simcc_targets(b["kp"][..., 0], sx.shape[-1], self.split, torch.tensor(self.sig, device=sx.device))
        ty = simcc_targets(b["kp"][..., 1], sy.shape[-1], self.split, torch.tensor(self.sig, device=sy.device))
        l = (F.kl_div(sx.log_softmax(-1), tx, reduction="none").sum(-1) +
             F.kl_div(sy.log_softmax(-1), ty, reduction="none").sum(-1))
        terms["simcc"] = (l, w_loc)

        # 2) decoded-coordinate Laplace NLL with predicted σ (calibrated confidence for the smoother)
        xy = torch.stack([soft_argmax(sx, self.split), soft_argmax(sy, self.split)], -1)
        ls = pred["log_sigma"].float()
        err = (xy - b["kp"]).abs()
        l = (err / ls[..., :2].exp() + ls[..., :2]).sum(-1)
        terms["coord"] = (l, w_loc)

        # 3) root-relative depth (Laplace NLL), only where 3D exists
        w3 = b["has3d"] * lab * q
        l = (pred["depth"].float() - b["kp3d"][..., 2]).abs() / ls[..., 2].exp() + ls[..., 2]
        terms["depth"] = (l, w3)

        # 3b) z-bin classification (Gaussian target over depth bins), when the model has a z-bin head
        if self.z_range is not None and "z_logits" in pred:
            zl = pred["z_logits"].float()
            c = z_centres(zl.shape[-1], self.z_range, zl.device)
            zt = b["kp3d"][..., 2].clamp(-self.z_range, self.z_range)
            t = torch.exp(-0.5 * ((c[None, None] - zt[..., None]) / self.z_sigma) ** 2)
            t = t / t.sum(-1, keepdim=True).clamp_min(1e-12)
            terms["zbin"] = (F.kl_div(zl.log_softmax(-1), t, reduction="none").sum(-1), w3)

        # 4) visibility: every defined+labelled keypoint, visible or not
        l = F.binary_cross_entropy_with_logits(pred["vis"].float(), vis, reduction="none")
        terms["vis"] = (l, lab)

        # 5) 3D bone direction (cosine) on bones whose both ends have 3D
        par = self.parents
        B, K = w3.shape
        par = par.expand(B, K) if par.dim() == 1 else par[b["plan"]]
        has_par = par >= 0
        if has_par.any():
            pp = par.clamp_min(0)
            gt = b["kp3d"]
            pred3 = torch.cat([b["kp3d"][..., :2], pred["depth"].float()[..., None]], -1)  # depth-only bone signal
            g3 = lambda t: torch.gather(t, 1, pp[..., None].expand(-1, -1, t.shape[-1]))
            v_p, v_g = pred3 - g3(pred3), gt - g3(gt)
            l_b = 1 - F.cosine_similarity(v_p, v_g, dim=-1, eps=1e-6)
            wb = w3 * torch.gather(w3, 1, pp) * has_par
            terms["bone"] = (torch.where(has_par, l_b, torch.zeros_like(l_b)), wb)

        total = 0.0
        capped = torch.zeros(B, dtype=torch.bool, device=w3.device)
        for h, (l, w) in terms.items():
            if iw is not None:                               # applied once per term (bone weights are products)
                w = w * iw.to(w.dtype)[:, None]
            l, w = finite_guard(l, w, stats, h)
            if h not in UNCAPPED_HEADS:
                l, cm = robust_cap(l, w, return_mask=True)
                capped |= cm.any(1)
            pg = {}
            L, n = group_mean(l, w, group, pg)
            stats[f"loss/{h}"] = float(L.detach())
            for g, v in pg.items():                          # per (plan, source) group, for per-plan logging
                stats[f"group/{h}/{g // 1000}/{g % 1000}"] = v
            if h in NLL_HEADS:
                total = total + self.base[h] * L
            else:
                s = self.log_var[h]
                total = total + self.base[h] * (torch.exp(-s) * L + s)
        self.last_capped = capped
        stats["capped_samples"] = int(capped.sum())
        stats["loss/total"] = float(total.detach()) if torch.is_tensor(total) else float(total)
        return total, stats
