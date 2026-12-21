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
EKSTRA = True
DENEYLER = [("K0", k, False, False) for k in range(5)]
# ===================== ADIM 7-9: U-NET-SMALL EĞİTİMİ VE DEĞERLENDİRME =====================
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
ONCEKI_KLASOR = globals().get("ONCEKI_KLASOR", "/kaggle/input")
EN_FAZLA_TUR = globals().get("EN_FAZLA_TUR", 12); SABIR = globals().get("SABIR", 3)
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
TIP = torch.float16 if CIHAZ == "cuda" else torch.bfloat16
log("Cihaz:", torch.cuda.get_device_name(0) if CIHAZ == "cuda" else "CPU")

# --- Model: 4 seviyeli U-Net-small (16-32-64-128, dipte 256) ---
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
log("Parametre sayısı:", sum(p.numel() for p in UNetSmall(giris=7 if globals().get("EKSTRA") else 4).parameters()))

# --- Bonus 1: klasik görüntü işleme özellikleri (ek 3 kanal) ---
# parlaklık: bulutlar parlaktır; beyazlık (Zhu ve Woodcock, 2012): bulut renksizdir; NDVI: bitki örtüsünde yüksek, bulutta düşük
EKSTRA = globals().get("EKSTRA", False)
GIRIS_KANAL = 7 if EKSTRA else 4
def klasik_ozellikler(x):
    r, g, b, n = x[0], x[1], x[2], x[3]; e = 1e-6
    p = (r + g + b) / 3
    beyaz = (np.abs(r - p) + np.abs(g - p) + np.abs(b - p)) / (p + e)
    ndvi = (n - r) / (n + r + e)
    return np.stack([p, beyaz, ndvi]).astype(np.float32)

# --- Normalizasyon istatistikleri: sadece eğitim katlarından, siyah kenar hariç ---
def istatistik(ind, adet=500):
    s = np.random.default_rng(SEED).choice(ind, min(adet, len(ind)), replace=False)
    t, t2, n = 0, 0, 0
    for j in s:
        x = X[j].astype(np.float32); g = (X[j] > 0).any(0)
        if EKSTRA: x = np.concatenate([x, klasik_ozellikler(x)], 0)
        v = x[:, g].astype(np.float64)
        t += v.sum(1); t2 += (v ** 2).sum(1); n += v.shape[1]
    o = t / n; return o.astype(np.float32), np.sqrt(t2 / n - o ** 2).astype(np.float32)

class BulutVeri(Dataset):
    def __init__(self, ind, ort, std, artirma):
        self.ind, self.ort, self.std, self.artirma = ind, ort[:, None, None], std[:, None, None], artirma
    def __len__(self): return len(self.ind)
    def __getitem__(self, i):
        j = self.ind[i]; x = X[j].astype(np.float32); y = Y[j].astype(np.float32)
        g = (X[j] > 0).any(0).astype(np.float32)
        if self.artirma:  # parlaklık artırma: bütün bantlar aynı oranda ±%10
            x = x * np.random.uniform(0.9, 1.1)
        if EKSTRA:  # klasik özellikler ham değerlerden hesaplanır, sonra normalize edilir
            x = np.concatenate([x, klasik_ozellikler(x)], 0)
        x = (x - self.ort) / self.std * g  # z-skor; siyah kenar 0 kalır
        if self.artirma:  # geometrik artırma: görüntü, maske ve geçerli piksellere aynı işlem
            k = np.random.randint(4)
            x, y, g = np.rot90(x, k, (1, 2)), np.rot90(y, k), np.rot90(g, k)
            if np.random.rand() < 0.5: x, y, g = x[:, :, ::-1], y[:, ::-1], g[:, ::-1]
            if np.random.rand() < 0.5: x, y, g = x[:, ::-1], y[::-1], g[::-1]
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())[None], torch.from_numpy(g.copy())[None]

def kayip_fn(logit, h, g, dice):
    bce = F.binary_cross_entropy_with_logits(logit, h, reduction="none")
    bce = (bce * g).sum() / g.sum().clamp(min=1)
    if not dice: return bce
    p = torch.sigmoid(logit) * g; t = h * g
    return bce + 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)

ESIKLER = torch.arange(0.3, 0.701, 0.05)
def olasiliklar(model, yukleyici):
    # Bir veri kümesinin bütün parçaları için bulut olasılığı (yarı hassasiyetle bellekte tutulur)
    model.eval(); P = []
    with torch.no_grad(), torch.autocast(CIHAZ, dtype=TIP):
        for x, _, _ in yukleyici:
            P.append(torch.sigmoid(model(x.to(CIHAZ, non_blocking=True))).float().cpu().half())
    return torch.cat(P)[:, 0]

def esik_sayilari(P, ind):
    # Her eşik için toplam TP, FP, FN (doğrulamada eşik seçimi)
    S = torch.zeros(len(ESIKLER), 3, dtype=torch.float64)
    for i, j in enumerate(ind):
        m = torch.from_numpy(Y[j].astype(bool)); g = torch.from_numpy((X[j] > 0).any(0))
        p = P[i].float()[g]; mm = m[g]
        t = p[None] > ESIKLER[:, None]
        S[:, 0] += (t & mm).sum(1); S[:, 1] += (t & ~mm).sum(1); S[:, 2] += (~t & mm).sum(1)
    return S

# Önceki bir çalıştırmanın kontrol noktasını arar (Kaggle'da önceki işin çıktısı girdi olarak eklenirse)
def onceki_bul(dosya):
    b = glob.glob(f"/kaggle/input/**/{dosya}", recursive=True) + glob.glob(f"{ONCEKI_KLASOR}/**/{dosya}", recursive=True)
    return b[0] if b else None

def deney_calistir(ad, k, artirma, dice, en_fazla_tur=None, sabir=None):
    en_fazla_tur = en_fazla_tur or EN_FAZLA_TUR; sabir = sabir or SABIR
    egt, dog, tst = kat_indeksleri(k)
    ort, std = istatistik(egt)
    json.dump({"ort": ort.tolist(), "std": std.tolist()}, open(f"{CIKTI}/istatistik_fold{k}.json", "w"))
    yk = lambda ind, a, s: DataLoader(BulutVeri(ind, ort, std, a), batch_size=16, shuffle=s,
                                      num_workers=4, pin_memory=True, persistent_workers=True)
    egt_y, dog_y = yk(egt, artirma, True), yk(dog, False, False)
    model = UNetSmall(giris=GIRIS_KANAL).to(CIHAZ)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    olcek = torch.amp.GradScaler(enabled=(CIHAZ == "cuda"))
    en_iyi, bekle, gecmis, baslangic = 1e9, 0, [], 0
    # Kontrol noktası varsa kaldığı yerden devam et: model, optimizer, lr planlayıcı, ölçekleyici ve tur sayısı geri yüklenir
    kn = onceki_bul(f"{ad}_fold{k}_son.pt")
    if kn:
        d = torch.load(kn, map_location=CIHAZ, weights_only=False)
        model.load_state_dict(d["model"]); opt.load_state_dict(d["opt"]); sched.load_state_dict(d["sched"])
        olcek.load_state_dict(d["olcek"]); en_iyi, bekle, gecmis, baslangic = d["en_iyi"], d["bekle"], d["gecmis"], d["tur"]
        import shutil; shutil.copy(onceki_bul(f"{ad}_fold{k}.pt"), f"{CIKTI}/{ad}_fold{k}.pt")
        log(f"{ad} kat{k}: kontrol noktasından devam, {baslangic}. turdan sonra")
    for tur in range(baslangic, en_fazla_tur):
        model.train(); top = 0
        for x, h, g in egt_y:
            x, h, g = x.to(CIHAZ, non_blocking=True), h.to(CIHAZ), g.to(CIHAZ)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(CIHAZ, dtype=TIP):
                logit = model(x)
            l = kayip_fn(logit.float(), h, g, dice)
            olcek.scale(l).backward(); olcek.step(opt); olcek.update(); top += l.item() * len(x)
        model.eval(); vtop = 0
        with torch.no_grad():
            for x, h, g in dog_y:
                x, h, g = x.to(CIHAZ), h.to(CIHAZ), g.to(CIHAZ)
                with torch.autocast(CIHAZ, dtype=TIP):
                    logit = model(x)
                vtop += kayip_fn(logit.float(), h, g, dice).item() * len(x)
        el, vl = top / len(egt), vtop / len(dog); sched.step(vl)
        gecmis.append({"tur": tur + 1, "egitim_kaybi": el, "dogrulama_kaybi": vl, "lr": opt.param_groups[0]["lr"]})
        log(f"{ad} kat{k} tur {tur + 1}: eğitim {el:.4f} doğrulama {vl:.4f}")
        if vl < en_iyi - 1e-4:
            en_iyi, bekle = vl, 0; torch.save(model.state_dict(), f"{CIKTI}/{ad}_fold{k}.pt")
        else:
            bekle += 1
        # Her turun sonunda kontrol noktası: iş yarıda kalırsa ya da tur sayısı artırılırsa buradan devam edilir
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "olcek": olcek.state_dict(), "en_iyi": en_iyi, "bekle": bekle, "gecmis": gecmis, "tur": tur + 1},
                   f"{CIKTI}/{ad}_fold{k}_son.pt")
        if bekle >= sabir: log("Erken durdurma"); break
    pd.DataFrame(gecmis).to_csv(f"{CIKTI}/egitim_gecmisi_{ad}_fold{k}.csv", index=False)
    model.load_state_dict(torch.load(f"{CIKTI}/{ad}_fold{k}.pt"))
    # Eşik ve morfoloji r doğrulama katında seçilir (test katına bakılmaz)
    Pd = olasiliklar(model, dog_y); S = esik_sayilari(Pd, dog)
    iou = S[:, 0] / S.sum(1); a = int(iou.argmax()); t = float(ESIKLER[a])
    R = np.zeros((4, 4))
    for i, j in enumerate(dog):
        m = Y[j].astype(bool); g = (X[j] > 0).any(0); b = (Pd[i].float().numpy() > t) & g
        for r in range(4): R[r] += sayilar(morfoloji(b, r) & g, m, g)
    riou = R[:, 0] / R[:, :3].sum(1); r = int(np.argmax(riou[1:]) + 1)
    sec = {"deney": ad, "kat": k, "tur_sayisi": len(gecmis), "esik": t, "dogrulama_IoU": float(riou[0]),
           "r": r, "dogrulama_IoU_morf": float(riou[r])}
    log("Seçim:", sec); del Pd
    def degerlendir(ind):
        P = olasiliklar(model, yk(ind, False, False)); out = []
        for i, j in enumerate(ind):
            m = Y[j].astype(bool); g = (X[j] > 0).any(0); b = (P[i].float().numpy() > t) & g
            out.append([k, int(j)] + sayilar(b, m, g) + sayilar(morfoloji(b, r) & g, m, g))
        return out
    return sec, degerlendir(tst), degerlendir(SON_TEST)

secimler, satirlar, son = [], [], []
for ad, k, artirma, dice in DENEYLER:
    s, a, b = deney_calistir(ad, k, artirma, dice)
    secimler.append(s); satirlar += [[ad] + x for x in a]; son += [[ad] + x for x in b]
    sutun = ["deney", "kat", "j"] + [f"{y}_{c}" for y in ("ham", "morf") for c in ("TP", "FP", "FN", "TN")]
    for veri, dosya in ((satirlar, "parca_sayilari_unet.csv"), (son, "SON_TEST_parca_sayilari_unet.csv")):
        d = pd.DataFrame(veri, columns=sutun)
        d = pd.concat([bolme.iloc[d["j"]][["ad", "kisa", "karli"]].reset_index(drop=True), d], axis=1)
        d.to_csv(f"{CIKTI}/{dosya}", index=False)
    pd.DataFrame(secimler).to_csv(f"{CIKTI}/unet_secimler.csv", index=False)
    d = pd.DataFrame(satirlar, columns=sutun); d["karli"] = bolme["karli"].values[d["j"]]
    for kapsam, alt in (("genel", d[(d.deney == ad) & (d.kat == k)]), ("karli", d[(d.deney == ad) & (d.kat == k) & d.karli])):
        for y in ("ham", "morf"):
            log(ad, k, kapsam, y, {a_: round(v, 4) for a_, v in metrikler(*alt[[f"{y}_{c}" for c in ("TP", "FP", "FN", "TN")]].sum().values).items()})
log("Bitti")
