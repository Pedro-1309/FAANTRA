import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import transforms

# 1. DINOv2 con Registers
device = "cuda" if torch.cuda.is_available() else "cpu"
model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_reg").to(device)
model.eval()

# 2. 796x448 -> 798x448
frame_path = "/home/fpedrini/FAANTRA/data/soccernetball/720p/train/clip_4587/frame745.jpg"
img_pil = Image.open(frame_path).convert("RGB")

H_grid, W_grid = 32, 57
H_in, W_in = H_grid * 14, W_grid * 14  # 448 x 798
num_patches = H_grid * W_grid

transform = transforms.Compose([
    transforms.Resize((H_in, W_in)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

img_tensor = transform(img_pil).unsqueeze(0).to(device)

# 3. Cattura QKV dell'ultimo layer
qkv_out = []
hook = model.blocks[-1].attn.qkv.register_forward_hook(
    lambda m, inp, out: qkv_out.append(out.detach())
)

with torch.no_grad():
    _ = model.forward_features(img_tensor)

hook.remove()

# 4. Calcola le 12 mappe di attenzione ([CLS] -> patches)
qkv = qkv_out[0]
B, N, three_C = qkv.shape
num_heads = model.blocks[-1].attn.num_heads
head_dim = (three_C // 3) // num_heads

qkv = qkv.reshape(B, N, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
q, k = qkv[0], qkv[1]
attn = (q @ k.transpose(-2, -1)) * (head_dim ** -0.5)
attn = attn.softmax(dim=-1)  # (1, 12, N, N)

# Estrai e upsampla tutte le 12 head (1, 12, H_grid, W_grid) -> (12, H_in, W_in)
heads_grid = attn[0, :, 0, -num_patches:].reshape(1, num_heads, H_grid, W_grid)
heads_up = F.interpolate(
    heads_grid, size=(H_in, W_in), mode="bilinear", align_corners=False
).squeeze(0).cpu().numpy()

# 5. Plot griglia 3x4 delle 12 head
bg_img = np.array(img_pil.resize((W_in, H_in)))
fig, axes = plt.subplots(3, 4, figsize=(20, 9))

for idx, ax in enumerate(axes.flat):
    h_map = heads_up[idx]
    # Normalizza tagliando i picchi estremi (es. logo TV / scoreboard)
    vmin = h_map.min()
    vmax = np.percentile(h_map, 99.5)
    h_norm = np.clip((h_map - vmin) / (vmax - vmin + 1e-8), 0, 1)

    ax.imshow(bg_img)
    ax.imshow(h_norm, cmap="inferno", alpha=0.6)
    ax.set_title(f"Head {idx}")
    ax.axis("off")

plt.tight_layout()
plt.savefig("dinov2_12_heads745.png", dpi=200)
print("Salvato dinov2_12_heads745.png")