import contextlib
import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _valid_num_groups(num_channels: int, max_groups: int = 32) -> int:
    """Restituisce il più grande divisore di num_channels <= max_groups per GroupNorm."""
    for g in range(min(max_groups, num_channels), 0, -1):
        if num_channels % g == 0:
            return g
    return 1


class FrozenMultiModalExtractor(nn.Module):
    """
    Estrattore congelato online per DINOv2 (patch token) e YOLO26m (P3, P4, P5).
    - Non richiede spazio su disco (nessuna pre-estrazione offline).
    - Mantiene entrambi i modelli sempre in .eval() anche durante model.train().
    - Gestisce il padding destro (senza distorsioni geometriche) e le normalizzazioni separate.
    """

    def __init__(
        self,
        yolo_weights: str = "yolo26m.pt",
        dino_name: str = "dinov2_vitb14_reg",
        target_hw: Tuple[int, int] = (14, 25),
        dino_input_hw: Optional[Tuple[int, int]] = (196, 350),  # (224, 392) per più dettaglio, None = nativa
        yolo_pool: str = "max",          # "max" (consigliato per il pallone), "avg", "avg_max_mean"
        input_is_imagenet_norm: bool = False,
        chunk_size: int = 16,            # micro-batch per limitare il picco di VRAM
        use_amp: bool = False,           # FP32 è molto più veloce su TITAN X (Pascal)
        use_dino: bool = True,
        use_yolo: bool = True,
    ):
        super().__init__()
        self.target_hw = target_hw
        self.dino_input_hw = dino_input_hw
        self.yolo_pool = yolo_pool
        self.input_is_imagenet_norm = input_is_imagenet_norm
        self.chunk_size = chunk_size
        self.use_amp = use_amp
        self.use_dino = use_dino
        self.use_yolo = use_yolo

        # Buffer non persistenti (non appesantiscono i checkpoint)
        self.register_buffer(
            "imagenet_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )

        # --- DINOv2 ---
        self.dino_name = dino_name
        self.dinov2 = None
        self.dino_patch_size = 14
        self.dino_dim = 0
        if self.use_dino:
            self.load_dino()

        # --- YOLO26m ---
        if self.use_yolo:
            from ultralytics import YOLO

            yolo_wrapper = YOLO(yolo_weights)
            self.yolo = yolo_wrapper.model
            self.yolo.eval()
            for p in self.yolo.parameters():
                p.requires_grad = False
            self.yolo_dim = self._infer_yolo_dim()
        else:
            self.yolo = None
            self.yolo_dim = 0

    def _run_yolo(self, x_y: torch.Tensor):
        feats = []

        def _hook(module, inputs):
            inp = inputs[0]
            if isinstance(inp, (list, tuple)):
                feats.extend(t.detach() for t in inp)
            else:
                feats.append(inp.detach())

        # Hook locale alla singola chiamata: sicuro anche con nn.DataParallel
        hook = self.yolo.model[-1].register_forward_pre_hook(_hook)
        try:
            _ = self.yolo(x_y)
        finally:
            hook.remove()
        return feats

    def _infer_yolo_dim(self) -> int:
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 128, 128)
            feats = self._run_yolo(dummy)
        if len(feats) < 3:
            raise RuntimeError(
                f"Attese >= 3 feature map [P3, P4, P5] da YOLO, trovate {len(feats)}"
            )
        return sum(f.shape[1] for f in feats[:3])

    def train(self, mode: bool = True):
        """Impedisce a model.train() di riattivare BatchNorm/Dropout nei modelli congelati."""
        super().train(mode)
        if self.dinov2 is not None:
            self.dinov2.eval()
        if self.yolo is not None:
            self.yolo.eval()
        return self

    def _capture_yolo_feats(self, module, inputs):
        x = inputs[0]
        if isinstance(x, (list, tuple)):
            self._yolo_feats = [t.detach() for t in x]
        else:
            self._yolo_feats = [x.detach()]

    def _to_dino_input(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_is_imagenet_norm:
            return x
        mean = self.imagenet_mean.to(dtype=x.dtype, device=x.device)
        std = self.imagenet_std.to(dtype=x.dtype, device=x.device)
        return (x - mean) / std

    def _to_yolo_input(self, x: torch.Tensor) -> torch.Tensor:
        if not self.input_is_imagenet_norm:
            return x.clamp(0.0, 1.0)
        mean = self.imagenet_mean.to(dtype=x.dtype, device=x.device)
        std = self.imagenet_std.to(dtype=x.dtype, device=x.device)
        return (x * std + mean).clamp(0.0, 1.0)

    def _pool_yolo_map(self, feat: torch.Tensor) -> torch.Tensor:
        if feat.shape[-2:] == self.target_hw:
            return feat
        if self.yolo_pool == "max":
            return F.adaptive_max_pool2d(feat, self.target_hw)
        if self.yolo_pool == "avg":
            return F.adaptive_avg_pool2d(feat, self.target_hw)
        if self.yolo_pool == "avg_max_mean":
            return 0.5 * (
                F.adaptive_avg_pool2d(feat, self.target_hw)
                + F.adaptive_max_pool2d(feat, self.target_hw)
            )
        raise ValueError(f"yolo_pool non valido: {self.yolo_pool}")

    def _build_dinov2(self, dino_name: str):
        local_repo = os.path.join(torch.hub.get_dir(), "facebookresearch_dinov2_main")
        if os.path.isdir(local_repo):
            print(f"Caricamento {dino_name} dalla cache locale ({local_repo})...")
            model = torch.hub.load(local_repo, dino_name, source="local")
        else:
            print(f"Cache locale non trovata, scarico {dino_name} da GitHub...")
            model = torch.hub.load("facebookresearch/dinov2:main", dino_name)
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        return model

    def load_dino(self, device=None):
        if self.dinov2 is None:
            self.dinov2 = self._build_dinov2(self.dino_name)
        if device is not None:
            self.dinov2 = self.dinov2.to(device)
        self.dinov2.eval()
        patch_size = getattr(self.dinov2, "patch_size", 14)
        self.dino_patch_size = patch_size[0] if isinstance(patch_size, tuple) else patch_size
        self.dino_dim = self.dinov2.embed_dim
        self.use_dino = True

    def unload_dino(self):
        self.use_dino = False
        self.dinov2 = None
        
        
    def forward(
        self,
        frames_flat: torch.Tensor,
        out_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        frames_flat: (B*T, 3, H, W)   es. (64, 3, 448, 796)
        return:
            dino_map: (B*T, 768, 14, 25)  o None
            yolo_map: (B*T, 1280, 14, 25) o None  (P3:256 + P4:512 + P5:512)
        """
        n_frames = frames_flat.shape[0]
        target_dtype = out_dtype if out_dtype is not None else frames_flat.dtype
        amp_enabled = self.use_amp and frames_flat.is_cuda

        dino_chunks = [] if self.use_dino else None
        yolo_chunks = [] if self.use_yolo else None

        if frames_flat.is_cuda:
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.float16)
                if amp_enabled
                else torch.amp.autocast("cuda", enabled=False)
            )
        else:
            amp_ctx = contextlib.nullcontext()

        with torch.no_grad(), amp_ctx:
            for i in range(0, n_frames, self.chunk_size):
                chunk = frames_flat[i : i + self.chunk_size]
                if not amp_enabled:
                    chunk = chunk.float()

                # 1) DINOv2: resize in ingresso (196x350 -> griglia nativa 14x25)
                if self.use_dino:
                    x_d = self._to_dino_input(chunk)
                    if self.dino_input_hw is not None and x_d.shape[-2:] != self.dino_input_hw:
                        x_d = F.interpolate(
                            x_d,
                            size=self.dino_input_hw,
                            mode="bilinear",
                            align_corners=False,
                        )
                    _, _, h, w = x_d.shape
                    p = self.dino_patch_size
                    pad_h = (p - h % p) % p
                    pad_w = (p - w % p) % p
                    if pad_h > 0 or pad_w > 0:
                        x_d = F.pad(x_d, (0, pad_w, 0, pad_h), mode="replicate")
                    h_g, w_g = x_d.shape[-2] // p, x_d.shape[-1] // p

                    out_d = self.dinov2.forward_features(x_d)
                    tokens = out_d["x_norm_patchtokens"]  # (c, h_g*w_g, 768)
                    feat_d = (
                        tokens.reshape(tokens.shape[0], h_g, w_g, -1)
                        .permute(0, 3, 1, 2)
                        .contiguous()
                    )
                    if feat_d.shape[-2:] != self.target_hw:
                        feat_d = F.interpolate(
                            feat_d.float(),
                            size=self.target_hw,
                            mode="bilinear",
                            align_corners=False,
                        )
                    dino_chunks.append(feat_d.to(dtype=target_dtype))

                # 2) YOLO26m: resta a piena risoluzione (pad destro 796 -> 800 -> [P3, P4, P5] -> 14x25)
                if self.use_yolo:
                    x_y = self._to_yolo_input(chunk)
                    _, _, h, w = x_y.shape
                    pad_h = (32 - h % 32) % 32
                    pad_w = (32 - w % 32) % 32
                    if pad_h > 0 or pad_w > 0:
                        x_y = F.pad(x_y, (0, pad_w, 0, pad_h), mode="replicate")

                    feats = self._run_yolo(x_y)
                    if len(feats) < 3:
                        raise RuntimeError(
                            f"Attese >= 3 feature map [P3, P4, P5] da YOLO, trovate {len(feats)}"
                        )
                    p3, p4, p5 = feats[0], feats[1], feats[2]
                    pooled = [self._pool_yolo_map(f.float()) for f in (p3, p4, p5)]
                    feat_y = torch.cat(pooled, dim=1).to(dtype=target_dtype)
                    yolo_chunks.append(feat_y)

        dino_map = torch.cat(dino_chunks, dim=0) if dino_chunks is not None else None
        yolo_map = torch.cat(yolo_chunks, dim=0) if yolo_chunks is not None else None
        return dino_map, yolo_map

    def close(self):
        """Rimuove il hook se l'oggetto viene dismesso manualmente."""
        if self._yolo_hook is not None:
            self._yolo_hook.remove()
            self._yolo_hook = None


class SpatialAttentionPool(nn.Module):
    """Attention pooling spaziale sulla griglia 14x25 (softmax calcolata in fp32)."""

    def __init__(self, channels: int, hidden_ratio: int = 4):
        super().__init__()
        mid = max(channels // hidden_ratio, 32)
        self.attn = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(mid, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.attn(x).flatten(2)  # (N, 1, H*W)
        weights = torch.softmax(logits.float(), dim=-1).to(dtype=x.dtype)
        return (x.flatten(2) * weights).sum(dim=-1)  # (N, C)


class AvgMaxSpatialPool(nn.Module):
    """Alternativa all'attention pooling: AvgPool + MaxPool concatenati e proiettati."""

    def __init__(self, channels: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(channels * 2),
            nn.Linear(channels * 2, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_p = x.mean(dim=(-2, -1))
        max_p = x.amax(dim=(-2, -1))
        return self.proj(torch.cat([avg_p, max_p], dim=-1))


class MidLevelSpatialFusion(nn.Module):
    """
    Fonde RegNetY-400MF+GSF (440 ch) + DINOv2 (768 -> 128 ch) + YOLO26m (1280 -> 128 ch)
    sulla griglia spaziale comune (14x25) e restituisce (B, T, out_dim=512) per il Transformer.
    """

    def __init__(
        self,
        rgb_in_ch: int = 440,            # RegNetY-400MF Stage 4 (368 per 200MF)
        dino_in_ch: int = 768,           # 0 per disattivare DINOv2 (ablation)
        yolo_in_ch: int = 1280,          # 0 per disattivare YOLO26m (ablation)
        branch_proj_ch: int = 128,
        out_dim: int = 512,              # d del Transformer di FAANTRA
        fuse_kernel: int = 3,            # 3 (Conv 3x3) oppure 1 (Conv 1x1)
        pool_type: str = "attention",    # "attention" oppure "avg_max"
        dropout: float = 0.1,
    ):
        super().__init__()
        self.rgb_norm = nn.GroupNorm(_valid_num_groups(rgb_in_ch), rgb_in_ch)
        concat_ch = rgb_in_ch

        if dino_in_ch > 0:
            self.dino_adapter = nn.Sequential(
                nn.GroupNorm(_valid_num_groups(dino_in_ch), dino_in_ch),
                nn.Conv2d(dino_in_ch, branch_proj_ch, kernel_size=1, bias=False),
                nn.GroupNorm(_valid_num_groups(branch_proj_ch), branch_proj_ch),
                nn.GELU(),
            )
            concat_ch += branch_proj_ch
        else:
            self.dino_adapter = None

        if yolo_in_ch > 0:
            self.yolo_adapter = nn.Sequential(
                nn.GroupNorm(_valid_num_groups(yolo_in_ch), yolo_in_ch),
                nn.Conv2d(yolo_in_ch, branch_proj_ch, kernel_size=1, bias=False),
                nn.GroupNorm(_valid_num_groups(branch_proj_ch), branch_proj_ch),
                nn.GELU(),
            )
            concat_ch += branch_proj_ch
        else:
            self.yolo_adapter = None

        padding = fuse_kernel // 2
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(concat_ch, out_dim, kernel_size=fuse_kernel, padding=padding, bias=False),
            nn.GroupNorm(_valid_num_groups(out_dim), out_dim),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

        if pool_type == "attention":
            self.pool = SpatialAttentionPool(out_dim)
        elif pool_type == "avg_max":
            self.pool = AvgMaxSpatialPool(out_dim)
        else:
            raise ValueError(f"pool_type non supportato: {pool_type}")

    def forward(
        self,
        rgb_map: torch.Tensor,
        dino_map: Optional[torch.Tensor],
        yolo_map: Optional[torch.Tensor],
        batch_size: int,
        seq_len: int,
    ) -> torch.Tensor:
        target_hw = rgb_map.shape[-2:]
        feats = [self.rgb_norm(rgb_map)]

        if self.dino_adapter is not None:
            if dino_map is None:
                raise ValueError("dino_in_ch > 0 ma dino_map è None")
            if dino_map.shape[-2:] != target_hw:
                dino_map = F.interpolate(
                    dino_map, size=target_hw, mode="bilinear", align_corners=False
                )
            feats.append(self.dino_adapter(dino_map))

        if self.yolo_adapter is not None:
            if yolo_map is None:
                raise ValueError("yolo_in_ch > 0 ma yolo_map è None")
            if yolo_map.shape[-2:] != target_hw:
                yolo_map = F.adaptive_max_pool2d(yolo_map, target_hw)
            feats.append(self.yolo_adapter(yolo_map))

        fused = torch.cat(feats, dim=1)          # (B*T, 696, 14, 25)
        fused = self.fusion_conv(fused)          # (B*T, 512, 14, 25)
        pooled = self.pool(fused)                # (B*T, 512)
        return pooled.view(batch_size, seq_len, -1)  # (B, T, 512)


def strip_frozen_keys(state_dict: dict, token: str = "mm_extractor.") -> dict:
    """Rimuove i pesi congelati di DINOv2/YOLO."""
    return {
        k: v
        for k, v in state_dict.items()
        if not (k.startswith(token) or f".{token}" in k)
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true", help="Usa DINOv2 e YOLO26m reali")
    parser.add_argument("--yolo", type=str, default="yolo26m.pt")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    B, T, H, W = 2, 32, 448, 796
    x_rgb = torch.rand(B, T, 3, H, W, device=device)          # input [0, 1]
    rgb_map = torch.randn(B * T, 440, 14, 25, device=device)  # uscita simulata RegNetY-400MF

    if args.real:
        extractor = FrozenMultiModalExtractor(
            yolo_weights=args.yolo,
            target_hw=(14, 25),
            input_is_imagenet_norm=False,
            chunk_size=16,
        ).to(device)
        extractor.eval()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        dino_map, yolo_map = extractor(x_rgb.view(B * T, 3, H, W))
        print("DINOv2 map:", tuple(dino_map.shape), dino_map.dtype)
        print("YOLO26m map:", tuple(yolo_map.shape), yolo_map.dtype)
        if device == "cuda":
            print(f"Picco VRAM estrazione: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    else:
        dino_map = torch.randn(B * T, 768, 14, 25, device=device)
        yolo_map = torch.randn(B * T, 1280, 14, 25, device=device)

    fusion = MidLevelSpatialFusion(
        rgb_in_ch=440,
        dino_in_ch=768,
        yolo_in_ch=1280,
        out_dim=512,
    ).to(device)

    out_tokens = fusion(rgb_map, dino_map, yolo_map, batch_size=B, seq_len=T)
    n_params = sum(p.numel() for p in fusion.parameters() if p.requires_grad)
    print("Output per Transformer Encoder:", tuple(out_tokens.shape))
    print(f"Parametri trainabili modulo fusione: {n_params / 1e6:.2f} M")