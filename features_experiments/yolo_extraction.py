import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import transforms
from sklearn.decomposition import PCA
from ultralytics import YOLO

# 1. Checkpoint Ultralytics YOLO
device = "cuda" if torch.cuda.is_available() else "cpu"
model = YOLO("yolo11m.pt")

# 2. 796x448 -> 800x448 per avere multipli esatti di 32
frame_path = "/home/fpedrini/FAANTRA/data/soccernetball/720p/train/clip_4586/frame5.jpg"
img_pil = Image.open(frame_path).convert("RGB")
H_in, W_in = 448, 800
img_resized = img_pil.resize((W_in, H_in))

# YOLO vuole input RGB normalizzato in [0, 1] (senza mean/std di ImageNet)
img_tensor = transforms.ToTensor()(img_resized).unsqueeze(0).to(device)

# 3. Feature map [P3, P4, P5] in ingresso alla testa Detect tramite pre-hook
feats = []
pt_model = model.model.to(device).eval()

def hook_fn(module, inputs):
    x = inputs[0]
    if isinstance(x, (list, tuple)):
        feats.extend([t.detach().cpu() for t in x])
    else:
        feats.append(x.detach().cpu())

hook = pt_model.model[-1].register_forward_pre_hook(hook_fn)
with torch.no_grad():
    _ = pt_model(img_tensor)
hook.remove()

print("Forme feature map catturate:", [tuple(f.shape) for f in feats])
p3 = feats[0].squeeze(0)  # (C3, 56, 100)
p4 = feats[1].squeeze(0)  # (C4, 28, 50)

# def compute_pca_rgb(feat_chw, border=2):
#    C, H, W = feat_chw.shape
#    arr = feat_chw.numpy()
#    # Esclude il bordo per non far guidare la PCA dagli artefatti di padding
#    inner = arr[:, border:H-border, border:W-border] if border > 0 else arr
#
#    pca = PCA(n_components=3)
#    pca.fit(inner.reshape(C, -1).T)
#    proj = pca.transform(arr.reshape(C, -1).T)
#
#    # Normalizzazione robusta con clipping ai percentili 1°-99°
#    p_low = np.percentile(proj, 1, axis=0, keepdims=True)
#    p_high = np.percentile(proj, 99, axis=0, keepdims=True)
#    proj_norm = np.clip((proj - p_low) / (p_high - p_low + 1e-8), 0, 1)
#    return proj_norm.reshape(H, W, 3)

def compute_pca_rgb(feat_chw):
    C, H, W = feat_chw.shape
    flat = feat_chw.numpy().reshape(C, -1).T  # (H*W, C)
    pca_out = PCA(n_components=3).fit_transform(flat)
    pca_norm = (pca_out - pca_out.min(0)) / (pca_out.max(0) - pca_out.min(0) + 1e-8)
    return pca_norm.reshape(H, W, 3)

def compute_activation_map(feat_chw, target_hw):
    # Norma L2 sui canali -> upsampling bilineare + clipping al 99.5° percentile
    l2 = torch.norm(feat_chw, dim=0, keepdim=True).unsqueeze(0)  # (1, 1, H, W)
    l2_up = F.interpolate(l2, size=target_hw, mode="bilinear", align_corners=False)
    amap = l2_up.squeeze().numpy()
    vmin, vmax = amap.min(), np.percentile(amap, 99.5)
    return np.clip((amap - vmin) / (vmax - vmin + 1e-8), 0, 1)

# 4. PCA e mappa di attivazione
pca_p3 = compute_pca_rgb(p3)
pca_p4 = compute_pca_rgb(p4)
act_p3 = compute_activation_map(p3, (H_in, W_in))

# 5. Disegnare le bounding box
# (con pesi COCO, classes=[0, 32] per tenere solo person e sports ball)
results = model.predict(
    source=np.array(img_resized)[:, :, ::-1],  # PIL RGB -> BGR per Ultralytics
    imgsz=(H_in, W_in),
    conf=0.25,
    device=device,
    verbose=False,
)
boxes_rgb = results[0].plot()[:, :, ::-1]  # BGR -> RGB per matplotlib

fig, axes = plt.subplots(2, 2, figsize=(16, 9))
axes[0, 0].imshow(boxes_rgb)
axes[0, 0].set_title("YOLO Detection (Bounding Box)")

axes[0, 1].imshow(pca_p3)
axes[0, 1].set_title(f"PCA Feature P3 ({p3.shape[1]}x{p3.shape[2]})")

axes[1, 0].imshow(pca_p4)
axes[1, 0].set_title(f"PCA Feature P4 ({p4.shape[1]}x{p4.shape[2]})")

axes[1, 1].imshow(img_resized)
axes[1, 1].imshow(act_p3, cmap="inferno", alpha=0.55)
axes[1, 1].set_title("Activation Map L2 su P3")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()
plt.savefig("yolo_frame_5.png", dpi=200)
print("Salvato yolo_frame_5.png")