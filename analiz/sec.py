import pandas as pd, numpy as np
u = pd.read_csv("sonuclar/tablolar/parca_sayilari_unet.csv")
u = u[u.deney == "A0"][["ad","kisa","karli","kat","morf_TP","morf_FP","morf_FN","morf_TN"]]
u.columns = ["ad","kisa","karli","kat","TP","FP","FN","TN"]
b = pd.read_csv("sonuclar/tablolar/parca_sayilari_baseline.csv")[["ad","B2_sabit_morf_TP","B2_sabit_morf_FP","B2_sabit_morf_FN","B2_sabit_morf_TN"]]
b.columns = ["ad","bTP","bFP","bFN","bTN"]
d = u.merge(b, on="ad"); n = d[["TP","FP","FN","TN"]].sum(1); d["gec"] = n
d["bulut"] = (d.TP+d.FN)/n; d["iou"] = d.TP/(d.TP+d.FP+d.FN).clip(lower=1); d["biou"] = d.bTP/(d.bTP+d.bFP+d.bFN).clip(lower=1)
d["fa"] = d.FP/(d.FP+d.TN).clip(lower=1); d["bfa"] = d.bFP/(d.bFP+d.bTN).clip(lower=1); d["fn_or"] = d.FN/(d.TP+d.FN).clip(lower=1)
d = d[d.gec > 0.85*384*384]
rs = np.random.default_rng(42)
def al(q, key, asc, n=1, haric=()):
    c = d.query(q); c = c[~c.kisa.isin(haric)].sort_values(key, ascending=asc)
    out = []; 
    for _, r in c.iterrows():
        if r.kisa in [o.kisa for o in out]: continue
        out.append(r)
        if len(out) == n: break
    return out
kul = []
K = []
for r in al("~karli and 0.3<bulut<0.7 and iou>0.85", "biou", True, 2): K.append((r.ad, int(r.kat), "Karışık parça"))
for r in al("karli and bulut<0.05 and fa<0.05", "bfa", False, 2): K.append((r.ad, int(r.kat), "Karlı, bulutsuz parça"))
for r in al("~karli and 0.15<bulut<0.45", "iou", False, 2, haric=[k[0].split('_',6)[-1] for k in K]): K.append((r.ad, int(r.kat), "Parçalı bulut (sınır)"))
print("KARSILASTIRMA ="); [print(" ", k) for k in K]
V = []
used = []
def ekle(rs, et):
    r = rs[0]; V.append((r.ad, int(r.kat), et)); used.append(r.kisa)
    print(f"  {et}: {r.ad} kat{int(r.kat)} iou={r.iou:.2f} bulut={r.bulut:.2f} fa={r.fa:.2f} fn_or={r.fn_or:.2f} | B2 fa={r.bfa:.2f}")
print("VAKALAR:")
ekle(al("karli and bulut<0.02", "fa", False), "Kar bulut sanıldı (yanlış alarm)")
ekle(al("~karli and bulut<0.02", "fa", False, haric=used), "Parlak, karsız yüzey bulut sanıldı")
ekle(al("~karli and bulut>0.5", "fn_or", False, haric=used), "Bulut kaçırıldı (ince bulut?)")
ekle(al("kisa=='035031_20160120' and 0.1<bulut<0.6", "iou", True, haric=used), "Kar üstünde bulut: etiket belirsiz")
ekle(al("0.1<bulut<0.9", "iou", True, haric=used), "Karışık parçada düşük IoU")
print("Seçim tamam")
