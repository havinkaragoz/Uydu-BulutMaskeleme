# ===================== ADIM 6b: RANDOM FOREST BASELINE (R1, R2) =====================
from sklearn.ensemble import RandomForestClassifier

# Klasik özellikler: parlaklık, beyazlık (Zhu ve Woodcock, 2012), NDVI
def ozellikler(x):
    r, g, b, n = x[0], x[1], x[2], x[3]; e = 1e-6
    p = (r + g + b) / 3
    beyaz = (np.abs(r - p) + np.abs(g - p) + np.abs(b - p)) / (p + e)
    ndvi = (n - r) / (n + r + e)
    oz = np.stack([r, g, b, n, p, beyaz, ndvi])
    return oz.reshape(7, -1).T

def ornekle(ind, parca=1000, piksel=200):
    rng = np.random.default_rng(SEED)
    oz, et = [], []
    for j in rng.choice(ind, min(parca, len(ind)), replace=False):
        x = X[j].astype(np.float32); g = (X[j] > 0).any(0).ravel()
        o = ozellikler(x)[g]; y = Y[j].ravel()[g]
        if len(y) == 0: continue
        s = rng.choice(len(y), min(piksel, len(y)), replace=False)
        oz.append(o[s]); et.append(y[s])
    return np.concatenate(oz), np.concatenate(et)

def olasilik(rf, j):
    return rf.predict_proba(ozellikler(X[j].astype(np.float32)))[:, 1].reshape(384, 384).astype(np.float32)

ESIKLER = np.round(np.arange(0.3, 0.71, 0.05), 2)
secimler, satirlar, son_satirlar = [], [], []
for k in range(5):
    egt, dog, tst = kat_indeksleri(k)
    oz, et = ornekle(egt)
    rf = RandomForestClassifier(n_estimators=50, max_depth=16, n_jobs=-1, random_state=SEED).fit(oz, et)
    log("Kat", k, "RF eğitildi:", len(et), "piksel")
    # Eşik ve r seçimi: doğrulama katından rastgele 300 parça (süreyi kısaltmak için)
    dsec = np.random.default_rng(SEED).choice(dog, min(300, len(dog)), replace=False)
    S = np.zeros((len(ESIKLER), 4, 4))
    for j in dsec:
        pr = olasilik(rf, j); m = Y[j].astype(bool); g = (X[j] > 0).any(0)
        for a, t in enumerate(ESIKLER):
            for r in range(4):
                S[a, r] += sayilar(morfoloji((pr > t) & g, r) & g, m, g)
    iou = S[:, :, 0] / S[:, :, :3].sum(2)
    a1 = int(np.argmax(iou[:, 0])); a2, r2 = np.unravel_index(np.argmax(iou[:, 1:]), iou[:, 1:].shape); r2 += 1
    t1, t2 = float(ESIKLER[a1]), float(ESIKLER[a2])
    secimler.append({"kat": k, "esik_R1": t1, "dogrulama_IoU_R1": float(iou[a1, 0]),
                     "esik_R2": t2, "r_R2": int(r2), "dogrulama_IoU_R2": float(iou[a2, r2])})
    log("Kat", k, secimler[-1])
    def test_et(ind):
        out = []
        for j in ind:
            pr = olasilik(rf, j); m = Y[j].astype(bool); g = (X[j] > 0).any(0)
            out.append([k, int(j)] + sayilar((pr > t1) & g, m, g) + sayilar(morfoloji((pr > t2) & g, r2) & g, m, g))
        return out
    satirlar += test_et(tst); log("Kat", k, "test bitti")
    son_satirlar += test_et(SON_TEST); log("Kat", k, "son test (açılmayacak) yazıldı")

YONTEMLER = ["R1_rf", "R2_rf_morf"]
sutun = ["kat", "j"] + [f"{y}_{c}" for y in YONTEMLER for c in ("TP", "FP", "FN", "TN")]
def kaydet(satir, ad):
    d = pd.DataFrame(satir, columns=sutun)
    d = pd.concat([bolme.iloc[d["j"]][["ad", "kisa", "karli"]].reset_index(drop=True), d], axis=1)
    d.to_csv(os.path.join(CIKTI, ad), index=False); return d
d = kaydet(satirlar, "parca_sayilari_rf.csv")
kaydet(son_satirlar, "SON_TEST_parca_sayilari_rf.csv")
pd.DataFrame(secimler).to_csv(os.path.join(CIKTI, "rf_secimler.csv"), index=False)
ozet = []
for k in range(5):
    for kapsam, alt in (("genel", d[d.kat == k]), ("karli", d[(d.kat == k) & d.karli])):
        for y in YONTEMLER:
            s = alt[[f"{y}_{c}" for c in ("TP", "FP", "FN", "TN")]].sum().values
            ozet.append({"kat": k, "kapsam": kapsam, "yontem": y, **metrikler(*s)})
ozet = pd.DataFrame(ozet); ozet.to_csv(os.path.join(CIKTI, "cv_rf.csv"), index=False)
print(ozet.groupby(["kapsam", "yontem"])[["IoU", "Dice", "Precision", "Recall", "MacroF1", "YanlisAlarm"]]
      .agg(["mean", "std"]).round(3).to_string())
log("Bitti")
