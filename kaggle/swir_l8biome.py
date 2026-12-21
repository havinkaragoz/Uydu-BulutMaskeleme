# ===================== BONUS 2: SWIR DENEYİ (L8 Biome, kar/buz sahneleri) =====================
# Soru: SWIR-1 bandı (Landsat 8 B6) eklenince kar üzerindeki yanlış alarm ne kadar düşer?
# Aynı U-Net-small ve aynı eğitim ayarları (ana deneyde seçilen A0: BCE, artırma yok, en fazla 12 tur, sabır 3),
# sadece giriş kanalı farklı: 4 bant (R, G, B, NIR) ve 5 bant (+ SWIR-1). Sahne bazlı 3 katlı çapraz doğrulama.
import os, glob, json, time, random, subprocess, sys, platform
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import rasterio
SEED = 42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
CIKTI = "/kaggle/working"; T0 = time.time(); CIHAZ = "cuda"
def log(*a): print(f"[{(time.time() - T0) / 60:5.1f} dk]", *a, flush=True)

# Ortam bilgisi (README için)
import sklearn, skimage, PIL
log("Ortam:", "Python", platform.python_version(), "| torch", torch.__version__, "| CUDA", torch.version.cuda,
    "| numpy", np.__version__, "| pandas", pd.__version__, "| scikit-learn", sklearn.__version__,
    "| scikit-image", skimage.__version__, "| pillow", PIL.__version__, "| rasterio", rasterio.__version__,
    "| GPU", torch.cuda.get_device_name(0))

# --- 1) Veri: TorchGeo'nun L8 Biome kopyası (Hugging Face), yalnız kar/buz biyomu, uint8 ---
URL = "https://huggingface.co/datasets/torchgeo/l8biome/resolve/main/snow_ice.tar.gz"
os.makedirs("/tmp/l8", exist_ok=True)
subprocess.run(f"wget -q -O /tmp/l8/s.tar.gz {URL} && tar -xzf /tmp/l8/s.tar.gz -C /tmp/l8 && rm /tmp/l8/s.tar.gz", shell=True, check=True)
SAHNELER = sorted(os.path.basename(p) for p in glob.glob("/tmp/l8/l8biome/snow_ice/*"))
log("Sahne sayısı:", len(SAHNELER))

# Landsat 8 bantları dosyada B1..B11 sırasıyla: B2 mavi, B3 yeşil, B4 kırmızı, B5 NIR, B6 SWIR-1
BANT_SIRA = [4, 3, 2, 5, 6]  # rasterio 1'den sayar: kırmızı, yeşil, mavi, NIR, SWIR-1
P = 384
X_list, Y_list, G_list, sahne_list = [], [], [], []
for s in SAHNELER:
    with rasterio.open(f"/tmp/l8/l8biome/snow_ice/{s}/{s}.TIF") as r:
        img = r.read(BANT_SIRA)
    with rasterio.open(f"/tmp/l8/l8biome/snow_ice/{s}/{s}_fixedmask.TIF") as r:
        m = r.read(1)
    H, W = m.shape
    n0 = len(X_list)
    # Üst üste binmeyen 384x384 parçalar; %20'den fazlası dolgu (maske 0) olan parçalar atılır
    for i in range(0, H - P + 1, P):
        for j in range(0, W - P + 1, P):
            mm = m[i:i + P, j:j + P]; g = mm > 0
            if g.mean() < 0.8: continue
            X_list.append(img[:, i:i + P, j:j + P]); Y_list.append(np.isin(mm, (192, 255))); G_list.append(g); sahne_list.append(s)
    log(s, "parça:", len(X_list) - n0, "| değerler:", np.unique(m).tolist())
X = np.stack(X_list); Y = np.stack(Y_list); G = np.stack(G_list); sahne = np.array(sahne_list)
del X_list, Y_list, G_list
log("Toplam parça:", len(X), "| bulut oranı (ince + kalın):", round(float(Y[G].mean()), 3))

# --- 2) Sahne bazlı 3 kat: her katta 4 sahne test; kalan 8 sahneden 2'si doğrulama, 6'sı eğitim ---
rng = random.Random(SEED); karisik = SAHNELER[:]; rng.shuffle(karisik)
KATLAR = [karisik[i::3] for i in range(3)]
json.dump(KATLAR, open(f"{CIKTI}/swir_katlar.json", "w"), indent=1)

class CiftKonv(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.blok = nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                                  nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))
    def forward(self, x): return self.blok(x)
class UNetSmall(nn.Module):
    def __init__(self, giris=4, taban=16):
        super().__init__()
        k = [taban * 2 ** i for i in range(5)]
        self.kodlayici = nn.ModuleList([CiftKonv(giris, k[0])] + [CiftKonv(k[i], k[i + 1]) for i in range(3)])
        self.havuz = nn.MaxPool2d(2); self.dip = CiftKonv(k[3], k[4])
        self.buyut = nn.ModuleList([nn.ConvTranspose2d(k[i + 1], k[i], 2, stride=2) for i in reversed(range(4))])
        self.cozucu = nn.ModuleList([CiftKonv(k[i] * 2, k[i]) for i in reversed(range(4))])
        self.cikis = nn.Conv2d(k[0], 1, 1)
    def forward(self, x):
        atl = []
        for b in self.kodlayici:
            x = b(x); atl.append(x); x = self.havuz(x)
        x = self.dip(x)
        for u, b, a in zip(self.buyut, self.cozucu, reversed(atl)):
            x = b(torch.cat([u(x), a], 1))
        return self.cikis(x)

class Veri(Dataset):
    def __init__(self, ind, kanal, ort, std):
        self.ind, self.kanal, self.ort, self.std = ind, kanal, ort[:, None, None], std[:, None, None]
    def __len__(self): return len(self.ind)
    def __getitem__(self, i):
        j = self.ind[i]; g = G[j].astype(np.float32)
        x = (X[j, :self.kanal].astype(np.float32) - self.ort) / self.std * g  # z-skor; dolgu 0 kalır
        return torch.from_numpy(x), torch.from_numpy(Y[j].astype(np.float32))[None], torch.from_numpy(g)[None]

def istatistik(ind, kanal):
    v = np.concatenate([X[j, :kanal][:, G[j]].astype(np.float64) for j in ind[:400]], 1)
    return v.mean(1).astype(np.float32), v.std(1).astype(np.float32)

def bce(logit, h, g):
    return (F.binary_cross_entropy_with_logits(logit, h, reduction="none") * g).sum() / g.sum().clamp(min=1)

def olasilik(model, yk):
    model.eval(); P_ = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x, _, _ in yk: P_.append(torch.sigmoid(model(x.to(CIHAZ))).float().cpu())
    return torch.cat(P_)[:, 0].numpy()

def sayilar(p, ind, t):
    tp = fp = fn = tn = 0
    for i, j in enumerate(ind):
        g = G[j]; y = Y[j][g]; b = (p[i] > t)[g]
        tp += int((b & y).sum()); fp += int((b & ~y).sum()); fn += int((~b & y).sum()); tn += int((~b & ~y).sum())
    return tp, fp, fn, tn

sonuc, gecmis_hepsi = [], []
for k in range(3):
    test = np.where(np.isin(sahne, KATLAR[k]))[0]
    kalan = [s for s in SAHNELER if s not in KATLAR[k]]; random.Random(SEED + k).shuffle(kalan)
    dog = np.where(np.isin(sahne, kalan[:2]))[0]; egt = np.where(np.isin(sahne, kalan[2:]))[0]
    for kanal in (4, 5):
        ad = f"SWIR_{kanal}bant_kat{k}"
        torch.manual_seed(SEED)
        ort, std = istatistik(egt, kanal)
        yk = lambda ind, s: DataLoader(Veri(ind, kanal, ort, std), batch_size=16, shuffle=s, num_workers=2, pin_memory=True)
        ey, dy = yk(egt, True), yk(dog, False)
        model = UNetSmall(kanal).to(CIHAZ); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3); olcek = torch.amp.GradScaler()
        en_iyi, bekle = 1e9, 0
        for tur in range(12):
            model.train(); top = 0
            for x, h, g in ey:
                x, h, g = x.to(CIHAZ), h.to(CIHAZ), g.to(CIHAZ); opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16): logit = model(x)
                l = bce(logit.float(), h, g); olcek.scale(l).backward(); olcek.step(opt); olcek.update(); top += l.item() * len(x)
            model.eval(); vt = 0
            with torch.no_grad():
                for x, h, g in dy:
                    x, h, g = x.to(CIHAZ), h.to(CIHAZ), g.to(CIHAZ)
                    with torch.autocast("cuda", dtype=torch.float16): logit = model(x)
                    vt += bce(logit.float(), h, g).item() * len(x)
            el, vl = top / len(egt), vt / len(dog); sched.step(vl)
            gecmis_hepsi.append({"deney": ad, "tur": tur + 1, "egitim_kaybi": el, "dogrulama_kaybi": vl})
            log(f"{ad} tur {tur + 1}: eğitim {el:.4f} doğrulama {vl:.4f}")
            if vl < en_iyi - 1e-4:
                en_iyi, bekle = vl, 0; torch.save(model.state_dict(), f"{CIKTI}/{ad}.pt")
            else:
                bekle += 1
                if bekle >= 3: log("Erken durdurma"); break
        model.load_state_dict(torch.load(f"{CIKTI}/{ad}.pt"))
        # Olasılık eşiği doğrulama sahnelerinde seçilir
        pd_ = olasilik(model, dy); best_t, best_iou = 0.5, -1
        for t in np.arange(0.3, 0.71, 0.05):
            tp, fp, fn, tn = sayilar(pd_, dog, t); iou = tp / max(tp + fp + fn, 1)
            if iou > best_iou: best_t, best_iou = float(t), iou
        pt = olasilik(model, yk(test, False)); tp, fp, fn, tn = sayilar(pt, test, best_t)
        e = 1e-9
        r = {"kat": k, "kanal": kanal, "esik": best_t, "dogrulama_IoU": best_iou, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
             "IoU": tp / (tp + fp + fn + e), "Dice": 2 * tp / (2 * tp + fp + fn + e), "Precision": tp / (tp + fp + e),
             "Recall": tp / (tp + fn + e), "Accuracy": (tp + tn) / (tp + fp + fn + tn), "YanlisAlarm": fp / (fp + tn + e),
             "test_sahneleri": ",".join(KATLAR[k]), "test_parca": len(test)}
        sonuc.append(r); log("SONUÇ", {a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items() if a not in ("test_sahneleri",)})
        pd.DataFrame(sonuc).to_csv(f"{CIKTI}/swir_sonuclar.csv", index=False)
        pd.DataFrame(gecmis_hepsi).to_csv(f"{CIKTI}/swir_egitim_gecmisi.csv", index=False)
        del model; torch.cuda.empty_cache()

d = pd.DataFrame(sonuc)
print(d.groupby("kanal")[["IoU", "Dice", "Precision", "Recall", "Accuracy", "YanlisAlarm"]].agg(["mean", "std"]).round(3).to_string())
log("Bitti")
