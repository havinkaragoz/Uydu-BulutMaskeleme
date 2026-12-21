# Bütün yöntemlerin parça bazlı sayılarını birleştirip rapor tablolarını üretir
import pandas as pd, numpy as np, glob, json, os
T = "sonuclar/tablolar"
def metr(tp, fp, fn, tn):
    e = 1e-9; d = 2*tp/(2*tp+fp+fn+e); a = 2*tn/(2*tn+fp+fn+e)
    return {"IoU": tp/(tp+fp+fn+e), "Dice": d, "Precision": tp/(tp+fp+e), "Recall": tp/(tp+fn+e), "MacroF1": (d+a)/2, "YanlisAlarm": fp/(fp+tn+e)}
def uzun(dosya, yontemler, onek=""):
    d = pd.read_csv(dosya); out = []
    for y, ad in yontemler.items():
        t = d[["ad","kisa","karli","kat"]].copy()
        if "deney" in d: t["deney"] = d["deney"]
        for c in ("TP","FP","FN","TN"): t[c] = d[f"{y}_{c}"]
        t["yontem"] = ad if "deney" not in d else d["deney"] + ad
        out.append(t)
    return pd.concat(out)
def hepsi(onek=""):
    p = []
    p.append(uzun(f"{T}/{onek}parca_sayilari_baseline.csv", {"B1_sabit":"B1 Sabit eşik","B2_sabit_morf":"B2 Sabit eşik + morfoloji","B3_otsu":"B3 Otsu","B4_otsu_morf":"B4 Otsu + morfoloji"}))
    p.append(uzun(f"{T}/{onek}parca_sayilari_rf.csv", {"R1_rf":"R1 Random Forest","R2_rf_morf":"R2 Random Forest + morfoloji"}))
    p.append(uzun(f"{T}/{onek}parca_sayilari_unet.csv", {"ham":" U-Net","morf":" U-Net + morfoloji"}))
    d = pd.concat(p, ignore_index=True)
    return d.drop_duplicates(["yontem","kat","ad"])
if __name__ == "__main__":
    d = hepsi()
    rows = []
    for (y, k), g in d.groupby(["yontem","kat"]):
        rows.append({"yontem": y, "kat": k, "kapsam": "genel", **metr(*g[["TP","FP","FN","TN"]].sum())})
        gk = g[g.karli]; rows.append({"yontem": y, "kat": k, "kapsam": "karli", **metr(*gk[["TP","FP","FN","TN"]].sum())})
    r = pd.DataFrame(rows)
    ozet = r.groupby(["kapsam","yontem"]).agg(kat_sayisi=("kat","nunique"), **{f"{m}_ort": (m,"mean") for m in ["IoU","Dice","Precision","Recall","MacroF1","YanlisAlarm"]}, **{f"{m}_std": (m,"std") for m in ["IoU","Dice","YanlisAlarm"]})
    pd.set_option("display.width", 250); print(ozet.round(3).to_string())
    r.to_csv(f"{T}/kat_metrikleri.csv", index=False); ozet.to_csv(f"{T}/cv_ozet.csv")
