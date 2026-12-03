"""Family pose model: DINOv3 (timm) backbone → deconv neck → per-keypoint tokens → SimCC x/y, z-bins,
visibility, per-keypoint σ; conditioned on a family-local body-plan embedding. Outputs are in the family's local
keypoint order (pose/families.Family.superset_idx maps them back to superset indices).

Input-size decision (patch 14):
  The dataset, labels, loss and SimCC bins all live in the CROP frame (pixel-centre coords, e.g. 384 w × 512 h for
  the reference size). 512 and 384 are not multiples of 14, so the model bilinearly resizes the crop *inside forward* to the
  nearest multiples of 14 at or above the crop size (384×512 → 392×518 = 28×37 patches; DINOv2's native 518 height).
  The SimCC heads are fully connected over the neck features, so their bins are defined directly on the crop frame:
  bin j ↔ crop x = j / split (Wb = crop_w·split bins, Hb = crop_h·split). Mapping back to the crop is therefore the
  identity and exact — no rescale of predictions, and pose/dataset.py needs no change. The 1–2 % anisotropic stretch
  only affects what the backbone sees, never the label geometry. DINOv2 interpolates its position embeddings to the
  37×28 grid itself (Hugging Face Dinov2Model, interpolate_pos_encoding).
  We resize rather than pad: no grey border tokens, and the whole token grid covers image content.
  DINOv3 (patch 16): 384×512 is an exact 24×32 grid, so no resize at the reference size.

Progressive resolution (`set_backbone_wh`): the backbone can be fed a smaller image (e.g. 288×384, 18×24 patches;
DINOv3 uses RoPE, so any grid works). The token map is bilinearly upsampled to the full-size grid after the 1×1
projection, so the neck, the per-keypoint FC and the SimCC bins keep their shapes and the label frame never changes.
Switching back to full size is a pure input change: no weights are re-shaped.

Head warm-up (`freeze_backbone`): the backbone runs under no_grad, so its grads stay None and AdamW leaves it alone.
"""
from __future__ import annotations
import math
import torch, torch.nn as nn, torch.nn.functional as F

from pose.loss import z_centres

import os
from pathlib import Path

BACKBONES = {  # name → (HF repo, hidden size)
    "dinov2-s": ("facebook/dinov2-small", 384),
    "dinov2-b": ("facebook/dinov2-base", 768),
    "dinov2-l": ("facebook/dinov2-large", 1024),
}
# DINOv3 (Meta DINOv3 License): timm arch + Meta's LVD-1689M checkpoint file (timm converts the keys on load).
# The file is looked up in $DINOV3_DIR, then weights/, then ~/Downloads.
DINOV3 = {
    "dinov3-l": ("vit_large_patch16_dinov3", "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"),
    "dinov3-b": ("vit_base_patch16_dinov3", "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"),
}


def dinov3_weights(fname: str) -> str:
    here = Path(__file__).resolve().parents[1]
    for d in (os.environ.get("DINOV3_DIR"), here / "weights", Path.home() / "Downloads"):
        if d and (Path(d) / fname).exists():
            return str(Path(d) / fname)
    raise FileNotFoundError(f"{fname} not found in $DINOV3_DIR, weights/ or ~/Downloads")


def patch_size_of(name: str) -> int:
    return 16 if name.startswith("dinov3") or name == "tiny-dinov3" else 14


def patch_multiple(n: int, p: int = 14) -> int:
    return int(math.ceil(n / p) * p)


def build_backbone(name: str, pretrained: bool = True):
    """DINOv3 via timm (dinov3-l|b, 'tiny-dinov3' = 2-layer random, for tests) or DINOv2 via Hugging Face
    transformers (dinov2-s|b|l, 'tiny-random' = 2-layer random)."""
    if name in DINOV3 or name == "tiny-dinov3":
        import timm
        if name == "tiny-dinov3":
            return timm.create_model("vit_small_patch16_dinov3", pretrained=False, num_classes=0, depth=2,
                                     embed_dim=64, num_heads=2)
        arch, fname = DINOV3[name]
        kw = dict(pretrained_cfg_overlay=dict(file=dinov3_weights(fname))) if pretrained else {}
        return timm.create_model(arch, pretrained=pretrained, num_classes=0, **kw)
    from transformers import Dinov2Config, Dinov2Model
    if name == "tiny-random":
        cfg = Dinov2Config(hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128,
                           patch_size=14, image_size=224)
        return Dinov2Model(cfg)
    repo = BACKBONES[name][0]
    if pretrained:
        return Dinov2Model.from_pretrained(repo)
    return Dinov2Model(Dinov2Config.from_pretrained(repo))


class SafeLayerNorm(nn.LayerNorm):
    """LayerNorm over the last dim written out in float32. On this PC's ROCm build the native LayerNorm backward returns
    wrong weight / bias gradients (up to 1e4x off, sometimes NaN, fp32 and bf16) although the loss is right; this form
    matches the CPU gradients to < 3e-4 relative in fp32 (measured 2026-12-02). Same parameters and state_dict."""

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            t = x.float()
            t = t - t.mean(-1, keepdim=True)
            y = t / torch.sqrt(t.square().mean(-1, keepdim=True) + self.eps)
            if self.weight is not None:
                y = y * self.weight.float()
            if self.bias is not None:
                y = y + self.bias.float()
        return y.to(x.dtype)


def use_safe_layernorm(module: nn.Module) -> int:
    """Swap every last-dim nn.LayerNorm (and timm's subclass) in `module` for SafeLayerNorm, in place."""
    n = 0
    for m in module.modules():
        if isinstance(m, nn.LayerNorm) and not isinstance(m, SafeLayerNorm):
            if len(m.normalized_shape) != 1:
                raise ValueError(f"LayerNorm over {m.normalized_shape}: only last-dim norms are handled")
            m.__class__ = SafeLayerNorm
            n += 1
    return n


class PoseModel(nn.Module):
    def __init__(self, K: int, n_plans: int, crop_wh=(384, 512), backbone="dinov3-l", pretrained=True, split=2.0,
                 z_bins=64, z_range=1.2, neck_ch=256, hidden=256, deconv=2,
                 log_sigma_px=(-2.0, 5.0), log_sigma_m=(-6.0, 0.5)):
        super().__init__()
        self.K, self.n_plans, self.split = K, n_plans, split
        self.crop_wh = tuple(crop_wh)
        self.patch = patch_size_of(backbone)
        self.timm = backbone in DINOV3 or backbone == "tiny-dinov3"
        self.full_wh = (patch_multiple(crop_wh[0], self.patch), patch_multiple(crop_wh[1], self.patch))
        self.grid = (self.full_wh[1] // self.patch, self.full_wh[0] // self.patch)   # (h, w) head grid (fixed)
        self.set_backbone_wh(None)
        self.freeze_backbone = False
        self.Wb, self.Hb = int(round(crop_wh[0] * split)), int(round(crop_wh[1] * split))
        self.z_bins, self.z_range = z_bins, z_range
        self.ls_px, self.ls_m = log_sigma_px, log_sigma_m

        self.backbone = build_backbone(backbone, pretrained)
        if self.timm:
            C, self.n_layers = self.backbone.embed_dim, len(self.backbone.blocks)
        else:
            C, self.n_layers = self.backbone.config.hidden_size, self.backbone.config.num_hidden_layers

        # neck: 1x1 proj + body-plan embedding, then `deconv` ×2 upsampling stages
        self.proj = nn.Conv2d(C, neck_ch, 1)
        self.plan_emb = nn.Embedding(max(n_plans, 1), neck_ch)
        nn.init.zeros_(self.plan_emb.weight)
        ups = []
        for _ in range(deconv):
            ups += [nn.ConvTranspose2d(neck_ch, neck_ch, 4, 2, 1, bias=False), nn.GroupNorm(32, neck_ch), nn.GELU()]
        self.neck = nn.Sequential(*ups)
        self.kp_conv = nn.Conv2d(neck_ch, K, 3, padding=1)
        fh, fw = self.grid[0] * 2 ** deconv, self.grid[1] * 2 ** deconv
        # per-keypoint token from its own spatial map (RTMPose-style flatten → FC)
        self.to_token = nn.Linear(fh * fw, hidden)
        self.kp_emb = nn.Parameter(torch.zeros(K, hidden))
        self.plan_tok = nn.Embedding(max(n_plans, 1), hidden)
        nn.init.zeros_(self.plan_tok.weight)
        self.mlp = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden * 2), nn.GELU(),
                                 nn.Linear(hidden * 2, hidden))
        self.norm = nn.LayerNorm(hidden)
        self.head_x = nn.Linear(hidden, self.Wb)
        self.head_y = nn.Linear(hidden, self.Hb)
        self.head_z = nn.Linear(hidden, z_bins)
        self.head_vis = nn.Linear(hidden, 1)
        self.head_sigma = nn.Linear(hidden, 3)
        for h in (self.head_x, self.head_y, self.head_z, self.head_sigma):
            nn.init.normal_(h.weight, std=0.01); nn.init.zeros_(h.bias)
        use_safe_layernorm(self)

    # ---------------------------------------------------------------- forward
    def set_backbone_wh(self, wh=None):
        """Backbone input size (w, h); None = full size. Rounded up to the patch size."""
        wh = self.full_wh if wh is None else (patch_multiple(wh[0], self.patch), patch_multiple(wh[1], self.patch))
        self.in_wh = tuple(int(v) for v in wh)
        self.in_grid = (self.in_wh[1] // self.patch, self.in_wh[0] // self.patch)

    def features(self, img):
        x = img
        if (x.shape[-1], x.shape[-2]) != self.in_wh:
            x = F.interpolate(x, size=(self.in_wh[1], self.in_wh[0]), mode="bilinear", align_corners=False)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_backbone):
            if self.timm:
                tok = self.backbone.forward_features(x)[:, self.backbone.num_prefix_tokens:]
            else:
                tok = self.backbone(pixel_values=x).last_hidden_state
                n_reg = getattr(self.backbone.config, "num_register_tokens", 0) or 0
                tok = tok[:, 1 + n_reg:]
        B, N, C = tok.shape
        h, w = self.in_grid
        assert N == h * w, (N, h, w)
        return tok.transpose(1, 2).reshape(B, C, h, w)

    def forward(self, img, plan=None):
        B = img.shape[0]
        if plan is None:
            plan = torch.zeros(B, dtype=torch.long, device=img.device)
        f = self.proj(self.features(img))
        if tuple(f.shape[-2:]) != self.grid:     # low-res backbone stage: back to the fixed head grid
            f = F.interpolate(f, size=self.grid, mode="bilinear", align_corners=False)
        f = f + self.plan_emb(plan)[:, :, None, None]
        f = self.kp_conv(self.neck(f))                                    # (B,K,fh,fw)
        t = self.to_token(f.flatten(2)) + self.kp_emb + self.plan_tok(plan)[:, None]
        t = self.norm(t + self.mlp(t))
        z_logits = self.head_z(t)
        zc = z_centres(self.z_bins, self.z_range, img.device).to(z_logits.dtype)
        depth = (z_logits.float().softmax(-1) * zc.float()).sum(-1)
        r = torch.sigmoid(self.head_sigma(t).float())                    # bounded log σ (no collapse / blow-up)
        lo = torch.tensor([self.ls_px[0], self.ls_px[0], self.ls_m[0]], device=img.device)
        hi = torch.tensor([self.ls_px[1], self.ls_px[1], self.ls_m[1]], device=img.device)
        return {"simcc_x": self.head_x(t), "simcc_y": self.head_y(t), "z_logits": z_logits, "depth": depth,
                "vis": self.head_vis(t).squeeze(-1), "log_sigma": lo + (hi - lo) * r}

    # ---------------------------------------------------------------- optimiser helpers
    def layer_id(self, name: str) -> int:
        """Layer index for layer-wise LR decay: embeddings 0, block i → i+1, everything after the blocks → L+1."""
        if name.startswith(("backbone.embeddings", "backbone.patch_embed", "backbone.cls_token", "backbone.reg_token",
                            "backbone.pos_embed", "backbone.rope", "backbone.mask_token")):
            return 0
        if name.startswith("backbone.encoder.layer."):
            return int(name.split(".")[3]) + 1
        if name.startswith("backbone.blocks."):
            return int(name.split(".")[2]) + 1
        return self.n_layers + 1


# -------------------------------------------------------------------- decoding / flip
def decode_simcc(logits: torch.Tensor, split: float, method: str = "dark"):
    """(…, n_bins) logits → crop-frame coordinate (…). 'dark': argmax + 3-point parabola on the log-softmax
    (exact for Gaussian-shaped outputs, unbiased near the crop border, unlike a global soft-argmax); 'soft': soft-argmax."""
    if method == "soft":
        p = logits.float().softmax(-1)
        c = torch.arange(logits.shape[-1], device=logits.device, dtype=torch.float32) / split
        return (p * c).sum(-1)
    lp = logits.float().log_softmax(-1)
    n = lp.shape[-1]
    j = lp.argmax(-1)
    jc = j.clamp(1, n - 2)          # at the first/last bin fit through the 3 innermost bins (vertex may sit outside)
    l0, lm, lpp = (lp.gather(-1, i[..., None]).squeeze(-1) for i in (jc, jc - 1, jc + 1))
    den = lm - 2 * l0 + lpp
    off = torch.where(den < -1e-9, 0.5 * (lm - lpp) / den.clamp(max=-1e-9), (j - jc).float())
    off = torch.clamp(off, -1.5, 1.5)
    return (jc.float() + off) / split


def flip_simcc_x(logits: torch.Tensor, crop_w: int, split: float):
    """Horizontally flip x-logits so bin j ↔ x = j/split maps to x' = (W-1) - x (the repo's UDP flip), i.e.
    new[j] = old[split·(W-1) - j]. A bare .flip(-1) would give x' = (Wb-1)/split - x, off by 0.5 px at split 2."""
    n = logits.shape[-1]
    shift = n - 1 - int(round(split * (crop_w - 1)))
    out = logits.flip(-1)
    return torch.roll(out, -shift, dims=-1) if shift else out


def flip_outputs(out: dict, flip_idx, crop_w: int, split: float):
    """Map model outputs on a flipped crop back to the unflipped frame (for test-time flip averaging)."""
    fi = torch.as_tensor(flip_idx, dtype=torch.long, device=out["simcc_x"].device)
    r = {k: v[:, fi] for k, v in out.items()}
    r["simcc_x"] = flip_simcc_x(r["simcc_x"], crop_w, split)
    return r
