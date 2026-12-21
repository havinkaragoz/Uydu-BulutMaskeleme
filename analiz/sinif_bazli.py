# Sınıf bazlı sonuçlar: her iki sınıfın IoU'su, ortalama IoU (mIoU) ve piksel doğruluğu (accuracy).
# Proje kökünden: PYTHONPATH=analiz python analiz/sinif_bazli.py
import pandas as pd
from topla import hepsi

YONTEMLER = ["B3 Otsu", "B2 Sabit eşik + morfoloji", "R2 Random Forest + morfoloji",
             "A0 U-Net + morfoloji", "A2 U-Net + morfoloji"]

def ozet(d, yontem):
    # Her kat ayrı hesaplanır, sonra 5 katın ortalaması ve standart sapması alınır
    g = d[d.yontem == yontem].groupby("kat")[["TP", "FP", "FN", "TN"]].sum()
    k = d[(d.yontem == yontem) & d.karli].groupby("kat")[["TP", "FP", "FN", "TN"]].sum()
    acc = (g.TP + g.TN) / g.sum(axis=1)
    iou_bulut = g.TP / (g.TP + g.FP + g.FN)
    iou_acik = g.TN / (g.TN + g.FP + g.FN)   # "bulut değil" sınıfının IoU'su
    return {"yontem": yontem, "accuracy_ort": acc.mean(), "accuracy_std": acc.std(),
            "karli_accuracy_ort": ((k.TP + k.TN) / k.sum(axis=1)).mean(),
            "IoU_bulut": iou_bulut.mean(), "IoU_bulut_degil": iou_acik.mean(),
            "mIoU": ((iou_bulut + iou_acik) / 2).mean()}

cv = pd.DataFrame([ozet(hepsi(), y) for y in YONTEMLER])
st = pd.DataFrame([ozet(hepsi("SON_TEST_"), y) for y in YONTEMLER])
cv.round(4).to_csv("sonuclar/tablolar/sinif_bazli_cv.csv", index=False)
st.round(4).to_csv("sonuclar/tablolar/sinif_bazli_son_test.csv", index=False)
print(cv.round(3).to_string(index=False)); print(st.round(3).to_string(index=False))
