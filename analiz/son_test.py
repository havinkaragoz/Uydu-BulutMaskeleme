# Son test seti: bütün kararlar verildikten SONRA, bir kez. Her katın modeli son testte çalıştırıldı.
import pandas as pd, numpy as np
from topla import hepsi, metr
d = hepsi("SON_TEST_")
sec = ["B2 Sabit eşik + morfoloji", "R2 Random Forest + morfoloji", "A0 U-Net + morfoloji", "A2 U-Net + morfoloji"]
d = d[d.yontem.isin(sec)]
rows = []
for (y, k), g in d.groupby(["yontem", "kat"]):
    rows.append({"yontem": y, "kat": k, "kapsam": "genel", **metr(*g[["TP","FP","FN","TN"]].sum())})
    rows.append({"yontem": y, "kat": k, "kapsam": "karli", **metr(*g[g.karli][["TP","FP","FN","TN"]].sum())})
r = pd.DataFrame(rows); r.to_csv("sonuclar/tablolar/son_test_kat.csv", index=False)
o = r.groupby(["kapsam","yontem"])[["IoU","Dice","Precision","Recall","MacroF1","YanlisAlarm"]].agg(["mean","std"]).round(3)
print(o.to_string()); o.to_csv("sonuclar/tablolar/son_test_ozet.csv")
