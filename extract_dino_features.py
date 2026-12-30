import argparse
import contextlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    from torchvision.io import ImageReadMode, read_image
    _HAS_TV_READ = True
except ImportError:
    _HAS_TV_READ = False
    from PIL import Image


DINO_DIMS = {
    "dinov2_vits14": 384,
    "dinov2_vits14_reg": 384,
    "dinov2_vitb14": 768,
    "dinov2_vitb14_reg": 768,
    "dinov2_vitl14": 1024,
    "dinov2_vitl14_reg": 1024,
    "dinov2_vitg14": 1536,
    "dinov2_vitg14_reg": 1536,
}

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def natural_sort_key(name: str):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def find_clip_dirs(root: Path, clips_filter: Optional[set] = None) -> List[Tuple[str, List[Path]]]:
    """Trova tutte le cartelle contenenti frame immagine, con ordinamento numerico."""
    clips = []
    root_str = str(root)
    for dirpath, dirnames, filenames in os.walk(root_str):
        dirnames.sort(key=natural_sort_key)
        img_names = [f for f in filenames if Path(f).suffix.lower() in IMG_EXTS]
        if not img_names:
            continue
        rel = os.path.relpath(dirpath, root_str)
        if clips_filter is not None and rel not in clips_filter:
            continue
        img_names.sort(key=natural_sort_key)
        d = Path(dirpath)
        clips.append((rel, [d / f for f in img_names]))
    clips.sort(key=lambda x: natural_sort_key(x[0]))
    return clips


def load_rgb_u8(path: Path) -> torch.Tensor:
    """Restituisce un tensore (3, H, W) uint8 in RGB."""
    if _HAS_TV_READ:
        return read_image(str(path), mode=ImageReadMode.RGB)
    with Image.open(path) as img:
        arr = np.array(img.convert("RGB"), copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def atomic_save_npy(path: Path, arr: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        with open(tmp_path, "wb") as f:
            np.save(f, arr)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def quantize_int8(feat: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """
    Quantizzazione simmetrica int8 per-frame e per-canale.
    feat: (N, C, H, W) float32 -> q: (N, C, H, W) int8, scale: (N, C) float16
    """
    max_abs = feat.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    scale = (max_abs / 127.0).to(torch.float16)
    q = torch.round(feat / scale.float()).clamp(-127, 127).to(torch.int8)
    return q.cpu().numpy(), scale.squeeze(-1).squeeze(-1).cpu().numpy()


def bytes_per_frame(embed_dim: int, save_hw: Tuple[int, int], dtype: str) -> int:
    h, w = save_hw
    if dtype == "fp16":
        return embed_dim * h * w * 2
    if dtype == "int8":
        return embed_dim * h * w + embed_dim * 2  # + scala fp16 (C,)
    raise ValueError(f"dtype non supportato: {dtype}")


class ClipFramesDataset(Dataset):
    def __init__(self, items: List[Tuple[str, List[Path]]], stride: int, offset: int):
        self.items = items
        self.stride = stride
        self.offset = offset

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        rel, all_paths = self.items[idx]
        selected_paths = all_paths[self.offset :: self.stride]
        if not selected_paths:
            return rel, None, len(all_paths)

        frames = []
        ref_hw = None
        for p in selected_paths:
            t = load_rgb_u8(p)
            if ref_hw is None:
                ref_hw = t.shape[-2:]
            elif t.shape[-2:] != ref_hw:
                t = F.interpolate(
                    t.unsqueeze(0).float(),
                    size=ref_hw,
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0).round().clamp(0, 255).to(torch.uint8)
            frames.append(t)

        return rel, torch.stack(frames, dim=0), len(all_paths)


def parse_args():
    p = argparse.ArgumentParser(description="Pre-estrazione offline feature DINOv2 (FP32 su Pascal).")
    p.add_argument("--frames-root", type=Path, required=True,
                   help="Cartella radice dello split (es. data/soccernetball/720p/train)")
    p.add_argument("--out-dir", type=Path, required=True,
                   help="Cartella di output per i file .npy (es. data/dino_feats/train)")
    p.add_argument("--clips-json", type=Path, default=None,
                   help="Opzionale: JSON con lista di clip/video da includere (chiave 'video').")
    p.add_argument("--dino-name", type=str, default="dinov2_vitb14_reg",
                   help="Es. dinov2_vitb14_reg (768 ch) o dinov2_vits14_reg (384 ch).")
    p.add_argument("--input-hw", type=int, nargs=2, default=[196, 350], metavar=("H", "W"),
                   help="Resize in ingresso a DINOv2 (196 350 -> griglia nativa 14x25; 224 392 -> 16x28).")
    p.add_argument("--save-hw", type=int, nargs=2, default=[14, 25], metavar=("H", "W"),
                   help="Griglia spaziale salvata su disco (es. 14 25, 10 18, 7 13).")
    p.add_argument("--stride", type=int, default=4,
                   help="Passo temporale: 4 = 6.25 fps partendo da 25 fps.")
    p.add_argument("--offset", type=int, default=0,
                   help="Indice di partenza (0..stride-1).")
    p.add_argument("--dtype", choices=["fp16", "int8"], default="fp16",
                   help="Formato di salvataggio su disco (default: fp16).")
    p.add_argument("--chunk-size", type=int, default=32,
                   help="Frame per forward pass GPU (32 ok su TITAN X con 196x350).")
    p.add_argument("--num-workers", type=int, default=4,
                   help="Worker DataLoader per decodificare i JPEG.")
    p.add_argument("--min-free-gb", type=float, default=50.0,
                   help="Soglia minima di sicurezza in GiB liberi prima di fermarsi.")
    p.add_argument("--max-clips", type=int, default=None,
                   help="Opzionale: elabora al massimo N clip (utile per test velocità).")
    p.add_argument("--dry-run", action="store_true",
                   help="Stima frame e GiB richiesti senza caricare il modello né scrivere file.")
    return p.parse_args()


def main():
    args = parse_args()
    input_hw = tuple(args.input_hw)
    save_hw = tuple(args.save_hw)

    if not args.frames_root.exists():
        raise FileNotFoundError(f"frames-root non esiste: {args.frames_root}")

    clips_filter = None
    if args.clips_json is not None:
        with open(args.clips_json, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, list):
            clips_filter = {
                item["video"] if isinstance(item, dict) else str(item)
                for item in raw
            }
        else:
            raise ValueError(f"Formato non gestito in {args.clips_json}")

    print(f"Scansione clip in {args.frames_root} ...")
    all_clips = find_clip_dirs(args.frames_root, clips_filter=clips_filter)
    if not all_clips:
        raise RuntimeError(f"Nessuna cartella con frame trovata in {args.frames_root}")

    # Filtra clip già estratte (resume automatico)
    pending_clips = []
    total_frames_all = 0
    total_frames_pending = 0
    for rel, paths in all_clips:
        n_sel = len(paths[args.offset :: args.stride])
        total_frames_all += n_sel
        out_path = args.out_dir / f"{rel}.npy"
        scale_path = args.out_dir / f"{rel}_scales.npy"
        already_done = out_path.exists() and (args.dtype != "int8" or scale_path.exists())
        if not already_done:
            pending_clips.append((rel, paths))
            total_frames_pending += n_sel

    if args.max_clips is not None:
        pending_clips = pending_clips[: args.max_clips]
        total_frames_pending = sum(len(p[args.offset :: args.stride]) for _, p in pending_clips)

    embed_dim = DINO_DIMS.get(args.dino_name, 768)
    bpf = bytes_per_frame(embed_dim, save_hw, args.dtype)
    est_all_gib = (total_frames_all * bpf) / (1024 ** 3)
    est_pending_gib = (total_frames_pending * bpf) / (1024 ** 3)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(args.out_dir).free / (1024 ** 3)

    print(f"Clip trovate        : {len(all_clips)} (da fare: {len(pending_clips)})")
    print(f"Frame campionati    : {total_frames_all:,} (da fare: {total_frames_pending:,}) | stride={args.stride}")
    print(f"Formato output      : {args.dino_name} | C={embed_dim} | input={input_hw} | save={save_hw} | dtype={args.dtype}")
    print(f"Byte/frame          : {bpf / 1024:.2f} KiB")
    print(f"Spazio tot. stimato : {est_all_gib:.2f} GiB (mancanti: {est_pending_gib:.2f} GiB)")
    print(f"Spazio libero disco : {free_gib:.2f} GiB (soglia min: {args.min_free_gb:.1f} GiB)")

    if args.dry_run:
        if est_pending_gib + args.min_free_gb > free_gib:
            print("\n[ATTENZIONE] Lo spazio libero NON basta con questi parametri!")
            print("Opzioni: riduci --save-hw (es. 10 18 o 7 13), usa --dtype int8, oppure --dino-name dinov2_vits14_reg.")
        else:
            print("\n[OK] Lo spazio libero è sufficiente per completare l'estrazione.")
        return

    if not pending_clips:
        print("Tutte le clip sono già state estratte.")
        return

    if est_pending_gib + args.min_free_gb > free_gib:
        raise RuntimeError(
            f"Spazio insufficiente: servono {est_pending_gib:.2f} GiB + {args.min_free_gb:.1f} GiB "
            f"di margine, ma sono liberi {free_gib:.2f} GiB."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nCaricamento {args.dino_name} su {device} (FP32 forzato)...")
    # model = torch.hub.load("facebookresearch/dinov2", args.dino_name).to(device).eval()
    local_repo = os.path.join(torch.hub.get_dir(), "facebookresearch_dinov2_main")
    if os.path.isdir(local_repo):
        print(f"Caricamento {args.dino_name} dalla cache locale ({local_repo})...")
        model = torch.hub.load(local_repo, args.dino_name, source="local").to(device).eval()
    else:
        print(f"Cache locale non trovata, scarico {args.dino_name} da GitHub...")
        model = torch.hub.load("facebookresearch/dinov2:main", args.dino_name).to(device).eval()
    for param in model.parameters():
        param.requires_grad = False

    patch_size = getattr(model, "patch_size", 14)
    patch_size = patch_size[0] if isinstance(patch_size, tuple) else patch_size
    real_embed_dim = model.embed_dim
    if real_embed_dim != embed_dim:
        embed_dim = real_embed_dim
        bpf = bytes_per_frame(embed_dim, save_hw, args.dtype)
        est_pending_gib = (total_frames_pending * bpf) / (1024 ** 3)
        if est_pending_gib + args.min_free_gb > free_gib:
            raise RuntimeError(f"embed_dim reale={embed_dim}: servono {est_pending_gib:.2f} GiB!")

    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    meta = {
        "frames_root": str(args.frames_root.resolve()),
        "dino_name": args.dino_name,
        "embed_dim": embed_dim,
        "input_hw": list(input_hw),
        "save_hw": list(save_hw),
        "stride": args.stride,
        "offset": args.offset,
        "dtype": args.dtype,
        "quantization": "symmetric_per_frame_channel_fp16scale" if args.dtype == "int8" else "none",
        "layout": "(N_sampled, C, H, W)",
        "num_clips_total": len(all_clips),
    }
    meta_path = args.out_dir / "extract_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    ds = ClipFramesDataset(pending_clips, stride=args.stride, offset=args.offset)
    dl_kwargs = dict(
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=lambda b: b[0],
        pin_memory=(device.type == "cuda"),
    )
    if args.num_workers > 0:
        dl_kwargs["prefetch_factor"] = 1
        dl_kwargs["persistent_workers"] = True
    loader = DataLoader(ds, **dl_kwargs)

    amp_ctx = (
        torch.amp.autocast("cuda", enabled=False)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )

    t_start = time.perf_counter()
    done_frames = 0

    with torch.no_grad(), amp_ctx:
        pbar = tqdm(loader, total=len(pending_clips), desc="Estrazione DINOv2")
        for rel, frames_u8, _orig_len in pbar:
            if frames_u8 is None:
                continue

            cur_free_gib = shutil.disk_usage(args.out_dir).free / (1024 ** 3)
            if cur_free_gib < args.min_free_gb:
                raise RuntimeError(
                    f"Arresto di sicurezza: spazio libero sceso a {cur_free_gib:.2f} GiB "
                    f"(< {args.min_free_gb:.1f} GiB)."
                )

            n = frames_u8.shape[0]
            out_chunks = []
            scale_chunks = [] if args.dtype == "int8" else None

            for i in range(0, n, args.chunk_size):
                x = frames_u8[i : i + args.chunk_size].to(
                    device=device, dtype=torch.float32, non_blocking=True
                ) / 255.0

                if x.shape[-2:] != input_hw:
                    x = F.interpolate(x, size=input_hw, mode="bilinear", align_corners=False)

                x = (x - mean) / std

                _, _, h, w = x.shape
                pad_h = (patch_size - h % patch_size) % patch_size
                pad_w = (patch_size - w % patch_size) % patch_size
                if pad_h > 0 or pad_w > 0:
                    x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
                h_g, w_g = x.shape[-2] // patch_size, x.shape[-1] // patch_size

                tokens = model.forward_features(x)["x_norm_patchtokens"]
                feat = (
                    tokens.reshape(tokens.shape[0], h_g, w_g, -1)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                )
                if feat.shape[-2:] != save_hw:
                    feat = F.interpolate(
                        feat.float(), size=save_hw, mode="bilinear", align_corners=False
                    )

                if args.dtype == "fp16":
                    out_chunks.append(feat.to(torch.float16).cpu().numpy())
                else:
                    q_np, s_np = quantize_int8(feat.float())
                    out_chunks.append(q_np)
                    scale_chunks.append(s_np)

            out_arr = np.concatenate(out_chunks, axis=0)
            atomic_save_npy(args.out_dir / f"{rel}.npy", out_arr)
            if scale_chunks is not None:
                atomic_save_npy(args.out_dir / f"{rel}_scales.npy", np.concatenate(scale_chunks, axis=0))

            done_frames += n
            elapsed = time.perf_counter() - t_start
            fps_proc = done_frames / max(elapsed, 1e-6)
            pbar.set_postfix(fps=f"{fps_proc:.1f}", free_GiB=f"{cur_free_gib:.1f}")

    print(f"\nCompletato: {done_frames:,} frame in {(time.perf_counter() - t_start) / 60:.1f} min.")


if __name__ == "__main__":
    main()