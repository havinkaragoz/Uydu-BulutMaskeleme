# ===================== ADIM 6: EŞİKLEME BASELINE'LARI (B1-B4) =====================
from skimage.filters import threshold_otsu
YONTEMLER = ["B1_sabit", "B2_sabit_morf", "B3_otsu", "B4_otsu_morf"]
KUTU = 64  # parlaklık 0-65535, 64'lük kutularda histogram

def parlaklik(j):
    x = X[j].astype(np.float32)
    return (x[0] + x[1] + x[2]) / 3, Y[j].astype(bool), (X[j] > 0).any(0)

def otsu(p, g):
    if g.sum() < 100: return np.zeros_like(g)
    return (p > threshold_otsu(p[g])) & g

# Doğrulama katında sabit eşik T için histogram (bulut ve bulut değil ayrı)
def _hist(j):
    p, m, g = parlaklik(j); b = np.minimum(p // KUTU, 1023).astype(np.int64)
    return np.stack([np.bincount(b[g & ~m], minlength=1024), np.bincount(b[g & m], minlength=1024)])

# Morfoloji yarıçapı seçimi için doğrulama parçasında r = 0..3 sayıları
def _r_dene(args):
    j, T = args
    p, m, g = parlaklik(j); out = []
    for temel in ((p > T) & g, otsu(p, g)):
        out.append([sayilar(morfoloji(temel, r) & g, m, g) for r in range(4)])
    return out

def _test(args):
    j, T, r1, r2 = args
    p, m, g = parlaklik(j)
    b1 = (p > T) & g; b3 = otsu(p, g)
    return [j] + sum([sayilar(b1, m, g), sayilar(morfoloji(b1, r1) & g, m, g),
                      sayilar(b3, m, g), sayilar(morfoloji(b3, r2) & g, m, g)], [])

secimler, satirlar, son_satirlar = [], [], []
with Pool(os.cpu_count()) as h:
    for k in range(5):
        egt, dog, tst = kat_indeksleri(k)
        H = sum(h.map(_hist, dog, chunksize=32))
        # Her T adayında: T'nin üstü bulut sayılır -> TP = bulutların T üstündeki kısmı
        tp = H[1][::-1].cumsum()[::-1]; fp = H[0][::-1].cumsum()[::-1]
        fn = H[1].sum() - tp
        iou = tp / (tp + fp + fn + 1e-9)
        T = int(np.argmax(iou)) * KUTU
        R = np.array(h.map(_r_dene, [(j, T) for j in dog], chunksize=32)).sum(0)  # (2 yöntem, 4 r, 4 sayı)
        r_iou = R[:, :, 0] / R[:, :, :3].sum(2)
        r1, r2 = int(np.argmax(r_iou[0, 1:]) + 1), int(np.argmax(r_iou[1, 1:]) + 1)
        secimler.append({"kat": k, "T": T, "dogrulama_IoU_B1": float(iou.max()),
                         "r_B2": r1, "r_B4": r2, "dogrulama_IoU_B2": float(r_iou[0, r1]), "dogrulama_IoU_B4": float(r_iou[1, r2])})
        log("Kat", k, secimler[-1])
        satirlar += [[k] + s for s in h.map(_test, [(j, T, r1, r2) for j in tst], chunksize=32)]
        # Son test seti: bu katın modeliyle (aynı T ve r) hesaplanır, ayrı dosyaya yazılır, sona kadar açılmaz
        son_satirlar += [[k] + s for s in h.map(_test, [(j, T, r1, r2) for j in SON_TEST], chunksize=32)]
        log("Kat", k, "test bitti")

sutun = ["kat", "j"] + [f"{y}_{c}" for y in YONTEMLER for c in ("TP", "FP", "FN", "TN")]
def kaydet(satir, ad):
    d = pd.DataFrame(satir, columns=sutun)
    d = pd.concat([bolme.iloc[d["j"]][["ad", "kisa", "karli"]].reset_index(drop=True), d], axis=1)
    d.to_csv(os.path.join(CIKTI, ad), index=False); return d
d = kaydet(satirlar, "parca_sayilari_baseline.csv")
kaydet(son_satirlar, "SON_TEST_parca_sayilari_baseline.csv")
pd.DataFrame(secimler).to_csv(os.path.join(CIKTI, "baseline_secimler.csv"), index=False)

# Özet: her kat için genel ve karlı metrikler, sonra ortalama ± std
ozet = []
for k in range(5):
    for kapsam, alt in (("genel", d[d.kat == k]), ("karli", d[(d.kat == k) & d.karli])):
        for y in YONTEMLER:
            s = alt[[f"{y}_{c}" for c in ("TP", "FP", "FN", "TN")]].sum().values
            ozet.append({"kat": k, "kapsam": kapsam, "yontem": y, **metrikler(*s)})
ozet = pd.DataFrame(ozet); ozet.to_csv(os.path.join(CIKTI, "cv_baseline.csv"), index=False)
print(ozet.groupby(["kapsam", "yontem"])[["IoU", "Dice", "Precision", "Recall", "MacroF1", "YanlisAlarm"]]
      .agg(["mean", "std"]).round(3).to_string())
log("Bitti")
