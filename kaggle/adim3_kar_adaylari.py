# Adım 1-3 (Kaggle CPU): temiz listeyi yeniden üret, parça özetini çıkar ve kar adaylarının görsellerini hazırla.
# Kaggle'da internet kapalı olduğu için src/veri.py içindeki fonksiyonlar buraya kopyalandı.

import os, re, glob, json, hashlib, random
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Rastgeleliği sabitle: aynı kod her çalıştığında aynı sonucu versin
SEED = 42
random.seed(SEED); np.random.seed(SEED)

# Çıktıların yazılacağı klasör (Kaggle bu klasörü çalıştırma sonunda saklar)
CIKTI = "/kaggle/working"
os.makedirs(os.path.join(CIKTI, "kar_adaylari"), exist_ok=True)

# Veri setinin Kaggle'daki yerini bul (klasör adı sürüme göre değişebildiği için aranır)
ana_aday = glob.glob("/kaggle/input/**/95-cloud_training_only_additional_to38-cloud", recursive=True)
ANA = [a for a in ana_aday if os.path.isdir(os.path.join(a, "train_red_additional_to38cloud"))][0]
KOK = ANA.split("/95-cloud_training_only")[0]
print("Veri klasörü:", ANA)

GIRDI_BANTLARI = ["red", "green", "blue", "nir"]
BANTLAR = GIRDI_BANTLARI + ["gt"]
BOYUT, EN_AZ = 384, 10

# Bir parçanın istenen bandının dosya yolu
def dosya_yolu(bant, ad):
    return os.path.join(ANA, f"train_{bant}_additional_to38cloud", f"{bant}_{ad}.TIF")

# Parça adından sahne kimliği (adın LC08 ile başlayan kısmı)
def sahne_id(ad):
    return ad[ad.index("LC08"):]

# Uzun sahne kimliğini kısalt: LC08_L1TP_028001_20160611_... -> 028001_20160611
def sahne_kisa(sahne):
    p = sahne.split("_")
    return p[2] + "_" + p[3]

# Ham değeri güneş açısına göre düzeltilmiş yansımaya çevir (Landsat 8 Collection 1 katsayıları)
def yansima(ham, gunes_acisi):
    return (np.asarray(ham, dtype=np.float32) * 2e-5 - 0.1) / np.sin(np.radians(gunes_acisi))

# Bir parçayı oku: 4 bant, bulut maskesi ve gerçek (siyah kenar olmayan) pikseller
def parca_oku(ad):
    x = np.stack([np.array(Image.open(dosya_yolu(b, ad))) for b in GIRDI_BANTLARI])
    gt = np.array(Image.open(dosya_yolu("gt", ad)))
    return x, gt > 0, (x > 0).any(axis=0), gt

# ---------------- 1. Parça listesi (Adım 1'in tekrarı) ----------------
adlar = sorted(f[4:-4] for f in os.listdir(os.path.join(ANA, "train_red_additional_to38cloud")) if f.endswith(".TIF"))
dolu = set(pd.read_csv(os.path.join(ANA, "training_patches_95-cloud_nonempty.csv")).iloc[:, 0])
sayac = Counter(sahne_id(a) for a in adlar)
aday_adlar = [a for a in adlar if a in dolu and sayac[sahne_id(a)] >= EN_AZ]
print("Toplam parça:", len(adlar), "| dolu:", len(dolu & set(adlar)), "| tekil sahne:",
      [s for s, n in sayac.items() if n < EN_AZ], "| denetlenecek:", len(aday_adlar))

# Tek parçayı denetle ve özetle; parlaklık sayaçları kar taraması için kullanılır
def isle(ad):
    k = {"ad": ad, "sahne": sahne_id(ad), "hata": ""}
    try:
        x, m, g, gt = parca_oku(ad)
    except Exception as e:
        k["hata"] = f"okunamadi: {type(e).__name__}"; return k, None
    if x.shape[1:] != (BOYUT, BOYUT) or gt.shape != (BOYUT, BOYUT):
        k["hata"] = "boyut"; return k, None
    deg = np.unique(gt).tolist()
    k["maske_degerleri"] = str(deg)
    if not set(deg) <= {0, 1, 255}:
        k["hata"] = "maske"
    k["veri_tipi"] = str(x.dtype)
    k["hash"] = hashlib.md5(x[0].tobytes() + gt.tobytes()).hexdigest()
    k["gecerli_piksel"] = int(g.sum()); k["bulut_piksel"] = int((m & g).sum())
    k["kenarda_bulut"] = int((m & ~g).sum())
    # Parlaklık = (R+G+B)/3, 256 gruba toplanır; 0: bulut değil, 1: bulut
    grup = ((x[:3].astype(np.int64).sum(0) // 3) // 256).astype(np.int64)
    h = np.stack([np.bincount(grup[g & ~m], minlength=256), np.bincount(grup[g & m], minlength=256)])
    return k, h

with Pool(os.cpu_count()) as havuz:
    sonuc = havuz.map(isle, aday_adlar, chunksize=64)
tablo = pd.DataFrame([s[0] for s in sonuc])
hata = tablo["hata"] != ""
tekrar = tablo[~hata].duplicated("hash", keep="first")
temiz_maske = ~hata & ~tekrar
ozet = tablo[temiz_maske].copy()
ozet["bulut_orani"] = ozet["bulut_piksel"] / ozet["gecerli_piksel"]
ozet["kisa"] = ozet["sahne"].map(sahne_kisa)
print("Hatalı:", int(hata.sum()), "| kopya:", int(tekrar.sum()), "| TEMİZ PARÇA:", len(ozet),
      "| SAHNE:", ozet["sahne"].nunique(), "| maske değerleri:", ozet["maske_degerleri"].value_counts().to_dict())
ozet[["ad", "sahne"]].to_csv(os.path.join(CIKTI, "temiz_liste.csv"), index=False)
ozet.drop(columns=["hash", "hata"]).to_csv(os.path.join(CIKTI, "parca_ozet.csv"), index=False)

# ---------------- 2. MTL dosyalarından enlem ve güneş açısı ----------------
def mtl_sayi(metin, anahtar):
    b = re.search(rf"\b{anahtar}\s*=\s*(-?[\d.]+)", metin)
    return float(b.group(1)) if b else np.nan

bilgi = {}
for yol in glob.glob(os.path.join(KOK, "*Metadata*", "**", "*MTL*"), recursive=True):
    metin = open(yol, encoding="utf-8", errors="ignore").read()
    kim = re.search(r"LC08_L1\w\w_\d{6}_\d{8}", os.path.basename(yol)) or re.search(r"LC08_L1\w\w_\d{6}_\d{8}", metin)
    if kim:
        enlem = np.mean([mtl_sayi(metin, f"CORNER_{c}_LAT_PRODUCT") for c in ("UL", "UR", "LL", "LR")])
        bilgi[sahne_kisa(kim.group())] = {"enlem": enlem, "gunes_acisi": mtl_sayi(metin, "SUN_ELEVATION")}

# ---------------- 3. Sahne tablosu ve parlak-bulutsuz oranı ----------------
hist = {}
for (k, h), t in zip(sonuc, temiz_maske):
    if t:
        hist[sahne_kisa(k["sahne"])] = hist.get(sahne_kisa(k["sahne"]), 0) + h
sahneler = ozet.groupby("kisa")[["gecerli_piksel", "bulut_piksel"]].sum()
sahneler["bulut_yuzde"] = 100 * sahneler["bulut_piksel"] / sahneler["gecerli_piksel"]
for s in ("enlem", "gunes_acisi"):
    sahneler[s] = [bilgi.get(k, {}).get(s, np.nan) for k in sahneler.index]
orta = np.arange(256) * 256 + 128
oran = []
for k, r in sahneler.iterrows():
    b = hist[k][0]
    ok = b.sum() > 0 and not np.isnan(r["gunes_acisi"])
    oran.append(100 * b[yansima(orta, r["gunes_acisi"]) > 0.35].sum() / b.sum() if ok else np.nan)
sahneler["parlak_bulutsuz_yuzde"] = oran
np.savez(os.path.join(CIKTI, "parlaklik_sayac.npz"), sayac=np.stack([hist[k] for k in sahneler.index]),
         sahneler=np.array(sahneler.index, dtype=str))

ONAYLI = ["028001_20160611", "055012_20160421", "028010_20160611", "048016_20160420", "013002_20160720", "064018_20160420"]
ELLE = ["066011_20160520", "018247_20160520", "035031_20160120", "066012_20160520", "065017_20161020",
        "006248_20160820", "031001_20160920", "044017_20160220", "048019_20160420"]
yeni = [k for k in sahneler.index[sahneler["parlak_bulutsuz_yuzde"] > 5] if k not in ONAYLI + ELLE]
ADAYLAR = ELLE + yeni
sahneler["durum"] = ["onaylı" if k in ONAYLI else "aday" if k in ELLE else "yeni aday" if k in yeni else "" for k in sahneler.index]
sahneler.to_csv(os.path.join(CIKTI, "sahne_bilgi.csv"))
print("Güneş açısı eksik:", sahneler.index[sahneler["gunes_acisi"].isna()].tolist())
print("Taramadan gelen yeni aday:", yeni)
print(sahneler.sort_values("parlak_bulutsuz_yuzde", ascending=False)[
    ["durum", "enlem", "gunes_acisi", "bulut_yuzde", "parlak_bulutsuz_yuzde"]].round(1).to_string())

# ---------------- 4. Aday görselleri ----------------
def parca_sec(kisa, adet=4):
    p = ozet[ozet["kisa"] == kisa]
    u = p[(p["bulut_orani"] < 0.5) & (p["gecerli_piksel"] > 0.9 * BOYUT ** 2)]
    if len(u) < adet:
        return p.nsmallest(adet, "bulut_orani")["ad"].tolist()
    return u.sample(adet, random_state=SEED)["ad"].tolist()

def sahne_goster(kisa, etiket):
    r = sahneler.loc[kisa]
    aci = r["gunes_acisi"] if not np.isnan(r["gunes_acisi"]) else 45
    fig, e = plt.subplots(2, 4, figsize=(12, 6.6), squeeze=False)
    for i, ad in enumerate(parca_sec(kisa)):
        x, m, g, _ = parca_oku(ad)
        rgb = np.moveaxis(yansima(x[:3], aci), 0, -1)
        # Bütün sahneler aynı ölçekte: 0-0,9 yansıma, 0,6 üssü karanlık yerleri biraz açar
        e[0, i].imshow(np.clip(rgb / 0.9, 0, 1) ** 0.6 * g[..., None])
        e[1, i].imshow(m, cmap="gray", vmin=0, vmax=1)
        e[1, i].set_xlabel(f"%{100 * m[g].mean():.0f} bulut")
    for a in e.flat:
        a.set_xticks([]); a.set_yticks([])
    e[0, 0].set_ylabel("Görüntü"); e[1, 0].set_ylabel("Maske (beyaz = bulut)")
    tarih = f"{kisa[13:15]}.{kisa[11:13]}.{kisa[7:11]}"
    fig.suptitle(f"{etiket}: {kisa[:6]} | {tarih} | enlem {r['enlem']:.0f}° | güneş {aci:.0f}° | "
                 f"sahne bulut %{r['bulut_yuzde']:.0f} | parlak-bulutsuz %{r['parlak_bulutsuz_yuzde']:.0f}")
    fig.tight_layout()
    fig.savefig(os.path.join(CIKTI, "kar_adaylari", f"{etiket}_{kisa}.png"), dpi=90)
    plt.close(fig)

sahne_goster("048016_20160420", "00_ORNEK_onayli")
for i, k in enumerate(ADAYLAR, 1):
    sahne_goster(k, f"{i:02d}_aday")
print("Bitti.")
