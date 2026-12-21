# ===================== ADIM 10: HATA ANALİZİ, ÖRNEK GÖRSELLER VE TAHMİN GÖSTERİMİ (CPU) =====================
# Bütün veri yüklenmez: yalnızca gereken parçalar doğrudan TIF dosyalarından okunur.
import os, glob, json, random
import numpy as np, pandas as pd, torch
from PIL import Image
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from skimage.morphology import binary_opening, binary_closing, binary_dilation, binary_erosion, disk
SEED = 42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
CIKTI = "/kaggle/working"; FIG = f"{CIKTI}/figurler"; os.makedirs(FIG, exist_ok=True)
ANA = [a for a in glob.glob("/kaggle/input/**/95-cloud_training_only_additional_to38-cloud", recursive=True)
       if os.path.isdir(os.path.join(a, "train_red_additional_to38cloud"))][0]
BANT = ["red", "green", "blue", "nir"]
def oku(ad):
    x = np.stack([np.array(Image.open(f"{ANA}/train_{b}_additional_to38cloud/{b}_{ad}.TIF")) for b in BANT])
    m = np.array(Image.open(f"{ANA}/train_gt_additional_to38cloud/gt_{ad}.TIF")) > 0
    return x, m, (x > 0).any(0)
DISK = {r: disk(r) for r in (1, 2, 3)}
def morfoloji(m, r): return m if r == 0 else binary_closing(binary_opening(m, DISK[r]), DISK[r])
def rgb(x, g):
    v = np.moveaxis(x[:3], 0, -1).astype(np.float32)
    if g.any():
        a, u = np.percentile(v[g], [2, 98]); v = np.clip((v - a) / (u - a + 1e-6), 0, 1)
    v[~g] = 0; return v
def hata_haritasi(t, m, g):
    # Yeşil: doğru bulut (TP), kırmızı: yanlış alarm (FP), mavi: kaçırılan bulut (FN), siyah: doğru açık (TN)
    h = np.zeros(t.shape + (3,), np.float32)
    h[t & m] = (0.2, 0.75, 0.3); h[t & ~m & g] = (0.9, 0.15, 0.15); h[~t & m & g] = (0.2, 0.4, 0.95)
    return h

import collections
_adlar = sorted(f[4:-4] for f in os.listdir(f"{ANA}/train_red_additional_to38cloud") if f.endswith(".TIF"))
_dolu = set(pd.read_csv(f"{ANA}/training_patches_95-cloud_nonempty.csv").iloc[:, 0])
_say = collections.Counter(a[a.index("LC08"):] for a in _adlar)
TUM_ADLAR = [a for a in _adlar if a in _dolu and _say[a[a.index("LC08"):]] >= 10]
print("Temiz parça:", len(TUM_ADLAR))
# --- 4) EDA: rastgele 8 parça ve bant dağılımları ---
ornek = pd.Series(TUM_ADLAR).sample(8, random_state=SEED).tolist()
fig, e = plt.subplots(2, 8, figsize=(16, 4.6))
for i, ad in enumerate(ornek):
    x, m, g = oku(ad); e[0, i].imshow(rgb(x, g)); e[1, i].imshow(m, cmap="gray", vmin=0, vmax=1)
    e[1, i].set_xlabel(f"%{100 * m[g].mean():.0f} bulut")
for a in e.flat: a.set_xticks([]); a.set_yticks([])
e[0, 0].set_ylabel("Görüntü"); e[1, 0].set_ylabel("Maske"); fig.suptitle("Rastgele 8 parça ve bulut maskeleri (beyaz = bulut)")
fig.tight_layout(); fig.savefig(f"{FIG}/eda_1_ornek_parcalar.png", dpi=110); plt.close(fig)
H = np.zeros((4, 2, 256))
for ad in pd.Series(TUM_ADLAR).sample(500, random_state=SEED):
    x, m, g = oku(ad)
    for b in range(4):
        v = np.minimum(x[b] // 256, 255).astype(np.int64)
        H[b, 0] += np.bincount(v[g & ~m], minlength=256); H[b, 1] += np.bincount(v[g & m], minlength=256)
np.save(f"{CIKTI}/bant_histogram.npy", H)

print("Bitti")
