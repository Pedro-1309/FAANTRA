import torch
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import transforms
from sklearn.decomposition import PCA

# 1. DINOv2 con Registers
device = "cuda" if torch.cuda.is_available() else "cpu"
model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_reg").to(device)
model.eval()

# 2. 796x448 -> 798x448 per avere multipli di 14
frame_path = "/home/fpedrini/FAANTRA/data/soccernetball/720p/train/clip_4586/frame1.jpg"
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

# 3. Aggancia un hook all'ultimo blocco di attenzione per catturare QKV
qkv_out = []
hook = model.blocks[-1].attn.qkv.register_forward_hook(
    lambda m, inp, out: qkv_out.append(out.detach())
)

with torch.no_grad():
    out = model.forward_features(img_tensor)
    patch_tokens = out["x_norm_patchtokens"].squeeze(0).cpu().numpy()  # (1824, 768)

hook.remove()

# 4. Mappa di self-attention ([CLS] -> patch tokens)
qkv = qkv_out[0]  # (1, N, 3 * dim)
B, N, three_C = qkv.shape
num_heads = model.blocks[-1].attn.num_heads
head_dim = (three_C // 3) // num_heads

qkv = qkv.reshape(B, N, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
q, k = qkv[0], qkv[1]
attn = (q @ k.transpose(-2, -1)) * (head_dim ** -0.5)
attn = attn.softmax(dim=-1)  # (1, heads, N, N)

# Prende gli ultimi `num_patches` token (escludendo [CLS] e register tokens)
cls_attn = attn[0, :, 0, -num_patches:].mean(dim=0).cpu().numpy()
attn_img = cls_attn.reshape(H_grid, W_grid)

# 5. PCA a 3 componenti (RGB) con scikit-learn
pca = PCA(n_components=3)
pca_features = pca.fit_transform(patch_tokens)
pca_rgb = (pca_features - pca_features.min(0)) / (pca_features.max(0) - pca_features.min(0) + 1e-8)
pca_img = pca_rgb.reshape(H_grid, W_grid, 3)

# 6. Salva in file
fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
axes[0].imshow(img_pil.resize((W_in, H_in)))
axes[0].set_title("Frame originale (798x448)")
axes[0].axis("off")

axes[1].imshow(pca_img)
axes[1].set_title("DINOv2 PCA (Patch Tokens)")
axes[1].axis("off")

axes[2].imshow(img_pil.resize((W_in, H_in)))
axes[2].imshow(
    Image.fromarray(attn_img).resize((W_in, H_in), resample=Image.BILINEAR),
    cmap="inferno",
    alpha=0.55
)
axes[2].set_title("Self-Attention ([CLS] -> Patches)")
axes[2].axis("off")

plt.tight_layout()
plt.savefig("dinov2_frame1_check.png", dpi=200)
print("Salvato dinov2_frame1_check.png")