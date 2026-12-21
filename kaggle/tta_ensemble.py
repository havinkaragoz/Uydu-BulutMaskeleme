# ===================== ORTAK KISIM (veri yükleme, bölme, metrikler) =====================
# Kaggle'da internet kapalı olduğu için ortak fonksiyonlar her script'in başına kopyalanır.
import os, glob, json, time, random
from multiprocessing import Pool
from collections import Counter
import numpy as np, pandas as pd
from PIL import Image

SEED = 42
random.seed(SEED); np.random.seed(SEED)
CIKTI = "/kaggle/working"
T0 = time.time()
def log(*a):
    # Kaggle günlüğünde ilerlemeyi görebilmek için zaman damgasıyla yaz ve hemen boşalt
    print(f"[{(time.time() - T0) / 60:5.1f} dk]", *a, flush=True)

# Veri setinin yeri
ANA = [a for a in glob.glob("/kaggle/input/**/95-cloud_training_only_additional_to38-cloud", recursive=True)
       if os.path.isdir(os.path.join(a, "train_red_additional_to38cloud"))][0]
GIRDI_BANTLARI = ["red", "green", "blue", "nir"]
def dosya_yolu(bant, ad):
    return os.path.join(ANA, f"train_{bant}_additional_to38cloud", f"{bant}_{ad}.TIF")
def sahne_id(ad):
    return ad[ad.index("LC08"):]
def sahne_kisa(s):
    p = s.split("_"); return p[2] + "_" + p[3]

# Gözle onaylanan 17 karlı sahne (Adım 3)
KARLI = ["028001_20160611","055012_20160421","028010_20160611","048016_20160420","013002_20160720","064018_20160420",
         "066011_20160520","018247_20160520","035031_20160120","066012_20160520","065017_20161020","006248_20160820",
         "031001_20160920","044017_20160220","044027_20160220","044030_20160220","061009_20160720"]
# Adım 4'te üretilen bölme: grup (yörünge_tarih) -> kat. -1 = son test seti (en sona kadar kullanılmaz)
GRUP_KAT = {"006_20160820": 4, "007_20170729": 4, "012_20170801": 1, "013_20160720": -1, "016_20161216": 0, "018_20160520": 4, "019_20161221": 2, "021_20170731": 0, "022_20160820": 1, "025_20161215": 3, "026_20161222": 1, "026_20170803": 0, "027_20161229": 2, "028_20160611": 2, "028_20161220": 4, "028_20170801": 4, "030_20161218": -1, "030_20170815": 3, "031_20160920": 2, "032_20160420": 3, "033_20161020": 1, "033_20170804": -1, "034_20160520": 0, "035_20160120": 2, "036_20161228": 2, "039_20160320": 4, "039_20170814": 2, "044_20160220": 0, "045_20160720": 3, "047_20160920": 4, "048_20160420": 1, "049_20161020": 0, "050_20160520": 1, "054_20160820": 2, "055_20160320": 3, "055_20160421": 3, "061_20160720": 1, "064_20160420": 3, "065_20161020": 4, "066_20160520": 3}

# Temiz liste: dolu + tekil olmayan sahne (Adım 1'de hatalı ve kopya parça çıkmadı)
adlar = sorted(f[4:-4] for f in os.listdir(os.path.join(ANA, "train_red_additional_to38cloud")) if f.endswith(".TIF"))
dolu = set(pd.read_csv(os.path.join(ANA, "training_patches_95-cloud_nonempty.csv")).iloc[:, 0])
say = Counter(sahne_id(a) for a in adlar)
bolme = pd.DataFrame({"ad": [a for a in adlar if a in dolu and say[sahne_id(a)] >= 10]})
bolme["sahne"] = bolme["ad"].map(sahne_id)
bolme["kisa"] = bolme["sahne"].map(sahne_kisa)
bolme["grup"] = bolme["kisa"].str[:3] + "_" + bolme["kisa"].str[7:]
bolme["kat"] = bolme["grup"].map(GRUP_KAT).astype(int)
bolme["karli"] = bolme["kisa"].isin(KARLI)
assert len(bolme) == 16344 and bolme["kisa"].nunique() == 57
N = len(bolme)
log("Parça:", N, "| kat dağılımı:", bolme["kat"].value_counts().sort_index().to_dict())

# Adım 5: bütün parçaları diskte duran iki büyük diziye topla (X: 4 bant, Y: maske)
VERI = "/tmp/veri"; os.makedirs(VERI, exist_ok=True)
np.lib.format.open_memmap(f"{VERI}/X.npy", mode="w+", dtype=np.uint16, shape=(N, 4, 384, 384)).flush()
np.lib.format.open_memmap(f"{VERI}/Y.npy", mode="w+", dtype=np.uint8, shape=(N, 384, 384)).flush()
def _yaz(araliK):
    X = np.load(f"{VERI}/X.npy", mmap_mode="r+"); Y = np.load(f"{VERI}/Y.npy", mmap_mode="r+")
    for i in range(*araliK):
        ad = bolme["ad"].iat[i]
        for j, b in enumerate(GIRDI_BANTLARI):
            X[i, j] = np.array(Image.open(dosya_yolu(b, ad)))
        Y[i] = (np.array(Image.open(dosya_yolu("gt", ad))) > 0)
    X.flush(); Y.flush()
araliklar = [(s, min(s + 200, N)) for s in range(0, N, 200)]
with Pool(os.cpu_count()) as h:
    for _ in h.imap_unordered(_yaz, araliklar):
        pass
X = np.load(f"{VERI}/X.npy", mmap_mode="r"); Y = np.load(f"{VERI}/Y.npy", mmap_mode="r")
log("X.npy ve Y.npy hazır")

# Kat k için indeksler: test = k, doğrulama = (k+1) mod 5, eğitim = kalan 3 kat
def kat_indeksleri(k):
    kat = bolme["kat"].values
    return (np.where((kat != k) & (kat != (k + 1) % 5) & (kat >= 0))[0],
            np.where(kat == (k + 1) % 5)[0], np.where(kat == k)[0])
SON_TEST = np.where(bolme["kat"].values == -1)[0]

# Bir parça için karışıklık sayıları (siyah kenar hariç)
def sayilar(tahmin, gercek, gecerli):
    t, g = tahmin[gecerli], gercek[gecerli]
    return [int((t & g).sum()), int((t & ~g).sum()), int((~t & g).sum()), int((~t & ~g).sum())]

# Toplam sayılardan metrikler: bütün geçerli pikseller birlikte sayılır
def metrikler(tp, fp, fn, tn):
    e = 1e-9
    dice = 2 * tp / (2 * tp + fp + fn + e); f1_acik = 2 * tn / (2 * tn + fp + fn + e)
    return {"IoU": tp / (tp + fp + fn + e), "Dice": dice, "Precision": tp / (tp + fp + e),
            "Recall": tp / (tp + fn + e), "MacroF1": (dice + f1_acik) / 2, "YanlisAlarm": fp / (fp + tn + e)}

from skimage.morphology import binary_opening, binary_closing, disk
DISK = {r: disk(r) for r in (1, 2, 3)}
def morfoloji(m, r):
    # Açma küçük gürültüyü siler, kapama bulut içindeki küçük delikleri doldurur
    return m if r == 0 else binary_closing(binary_opening(m, DISK[r]), DISK[r])
# ===================== ORTAK KISIM SONU =====================
# ===================== TTA (test zamanı artırma) VE ENSEMBLE =====================
# Yeniden eğitim yok: seçilen A0 modelleri (5 kat) kullanılır.
# TTA: her parça 8 yönde (4 döndürme x aynalama) tahmin edilir, olasılıklar geri çevrilip ortalanır.
# Eşik ve morfoloji yarıçapı yine DOĞRULAMA katında seçilir; TTA'nın işe yarayıp yaramadığına doğrulamada bakılır.
# Ensemble: 5 katın modellerinin son test seti üzerindeki olasılıklarının ortalaması.
import torch, torch.nn as nn
CIHAZ = "cuda"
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
def bul(ad): return glob.glob(f"/kaggle/input/**/{ad}", recursive=True)[0]
sec = pd.concat([pd.read_csv(f) for f in glob.glob("/kaggle/input/**/unet_secimler.csv", recursive=True)])
sec = sec[sec.deney == "A0"].drop_duplicates("kat").set_index("kat")
MODEL, IST = {}, {}
for k in range(5):
    m = UNetSmall().to(CIHAZ); m.load_state_dict(torch.load(bul(f"A0_fold{k}.pt"), map_location=CIHAZ)); m.eval(); MODEL[k] = m
    i = json.load(open(bul(f"istatistik_fold{k}.json"))); IST[k] = (np.array(i["ort"], np.float32), np.array(i["std"], np.float32))

def olasiliklar(k, ind, tta, bs=16):
    ort, std = IST[k]; ort = torch.tensor(ort, device=CIHAZ)[None, :, None, None]; std = torch.tensor(std, device=CIHAZ)[None, :, None, None]
    out = np.zeros((len(ind), 384, 384), np.float16)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for s in range(0, len(ind), bs):
            jj = ind[s:s + bs]
            x = torch.from_numpy(X[jj].astype(np.float32)).to(CIHAZ); g = (x > 0).any(1, keepdim=True).float()
            x = (x - ort) / std * g
            if not tta:
                p = torch.sigmoid(model_k(k)(x))
            else:
                p = 0
                for rot in range(4):
                    for ayna in (False, True):
                        xt = torch.rot90(x, rot, (2, 3)); xt = torch.flip(xt, (3,)) if ayna else xt
                        pt = torch.sigmoid(model_k(k)(xt))
                        pt = torch.flip(pt, (3,)) if ayna else pt
                        p = p + torch.rot90(pt, -rot, (2, 3))
                p = p / 8
            out[s:s + len(jj)] = p[:, 0].float().cpu().numpy()
    return out
def model_k(k): return MODEL[k]

ESIK = np.round(np.arange(0.3, 0.701, 0.05), 2)
def sec_esik_r(P, ind):
    # Doğrulamada önce eşik, sonra o eşikte morfoloji yarıçapı seçilir (ana deneydekiyle aynı yöntem)
    S = np.zeros((len(ESIK), 3))
    for i, j in enumerate(ind):
        m = Y[j].astype(bool); g = (X[j] > 0).any(0); p = P[i].astype(np.float32)[g]; mm = m[g]
        for a, t in enumerate(ESIK):
            b = p > t; S[a] += [(b & mm).sum(), (b & ~mm).sum(), (~b & mm).sum()]
    iou = S[:, 0] / S.sum(1); a = int(iou.argmax()); t = float(ESIK[a])
    R = np.zeros((4, 4))
    for i, j in enumerate(ind):
        m = Y[j].astype(bool); g = (X[j] > 0).any(0); b = (P[i].astype(np.float32) > t) & g
        for r in range(4): R[r] += sayilar(morfoloji(b, r) & g, m, g)
    riou = R[:, 0] / R[:, :3].sum(1); r = int(np.argmax(riou[1:]) + 1)
    return t, r, float(iou[a]), float(riou[r])
def say_hepsi(P, ind, t, r, k, ad):
    out = []
    for i, j in enumerate(ind):
        m = Y[j].astype(bool); g = (X[j] > 0).any(0); b = (P[i].astype(np.float32) > t) & g
        out.append([ad, k, int(j)] + sayilar(b, m, g) + sayilar(morfoloji(b, r) & g, m, g))
    return out

secimler, satir, son = [], [], []
P_son = {}
for k in range(5):
    egt, dog, tst = kat_indeksleri(k)
    Pd = olasiliklar(k, dog, True); t, r, vi, vim = sec_esik_r(Pd, dog); del Pd
    secimler.append({"deney": "A0_TTA", "kat": k, "esik": t, "r": r, "dogrulama_IoU": vi, "dogrulama_IoU_morf": vim,
                     "dogrulama_IoU_morf_TTAsiz": float(sec.loc[k, "dogrulama_IoU_morf"])})
    log("Kat", k, secimler[-1])
    Pt = olasiliklar(k, tst, True); satir += say_hepsi(Pt, tst, t, r, k, "A0_TTA"); del Pt
    P_son[(k, "tta")] = olasiliklar(k, SON_TEST, True); P_son[(k, "ham")] = olasiliklar(k, SON_TEST, False)
    son += say_hepsi(P_son[(k, "tta")], SON_TEST, t, r, k, "A0_TTA")
    secimler[-1]["esik_ham"] = float(sec.loc[k, "esik"]); secimler[-1]["r_ham"] = int(sec.loc[k, "r"])

# Ensemble (yalnız son test): 5 modelin olasılık ortalaması; eşik ve r katlarda seçilenlerin ortalaması / en sık değeri
for tur in ("ham", "tta"):
    Pm = np.mean([P_son[(k, tur)].astype(np.float32) for k in range(5)], 0)
    if tur == "ham":
        t = float(np.mean([s["esik_ham"] for s in secimler])); r = int(pd.Series([s["r_ham"] for s in secimler]).mode()[0])
    else:
        t = float(np.mean([s["esik"] for s in secimler])); r = int(pd.Series([s["r"] for s in secimler]).mode()[0])
    son += say_hepsi(Pm, SON_TEST, t, r, -9, f"ENSEMBLE_{tur}")
    log("Ensemble", tur, "eşik", round(t, 3), "r", r)

sutun = ["deney", "kat", "j"] + [f"{y}_{c}" for y in ("ham", "morf") for c in ("TP", "FP", "FN", "TN")]
for veri, dosya in ((satir, "parca_sayilari_tta.csv"), (son, "SON_TEST_parca_sayilari_tta.csv")):
    d = pd.DataFrame(veri, columns=sutun)
    d = pd.concat([bolme.iloc[d["j"]][["ad", "kisa", "karli"]].reset_index(drop=True), d], axis=1); d.to_csv(f"{CIKTI}/{dosya}", index=False)
pd.DataFrame(secimler).to_csv(f"{CIKTI}/tta_secimler.csv", index=False)
d = pd.DataFrame(satir, columns=sutun)
for k in range(5):
    a = d[d.kat == k][["morf_TP", "morf_FP", "morf_FN", "morf_TN"]].sum().values; log("TTA kat", k, "test IoU", round(metrikler(*a)["IoU"], 4))
log("Bitti")
