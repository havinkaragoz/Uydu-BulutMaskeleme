from stil import *
import matplotlib.ticker
import pandas as pd, numpy as np, glob
from topla import hepsi, metr
r = pd.read_csv("sonuclar/tablolar/kat_metrikleri.csv")
Y = ["B2 Sabit eşik + morfoloji", "R2 Random Forest + morfoloji", "A0 U-Net + morfoloji"]
KISA = ["Eşikleme (B2)", "Random Forest (R2)", "U-Net (A0)"]
RENK = [TURUNCU, SU, MAVI]
# Şekil: IoU ve karlı sahnede yanlış alarm (iki ayrı panel, tek eksenli)
fig, e = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, (kap, m, bas) in zip(e, (("genel", "IoU", "IoU (5 kat, ortalama ± std)"), ("karli", "YanlisAlarm", "Karlı sahnelerde yanlış alarm oranı"))):
    ort = [r[(r.yontem == y) & (r.kapsam == kap)][m].mean() for y in Y]; sd = [r[(r.yontem == y) & (r.kapsam == kap)][m].std() for y in Y]
    if m == "YanlisAlarm": ort = [100*v for v in ort]; sd = [100*v for v in sd]
    ax.bar(KISA, ort, yerr=sd, color=RENK, width=0.6, capsize=4, error_kw={"ecolor": "#666666", "lw": 1})
    for i, v in enumerate(ort): ax.text(i, v/2, f"{v:.2f}" if m == "IoU" else f"%{v:.0f}", ha="center", color="white", fontsize=10, fontweight="bold")
    ax.set_title(bas, loc="left"); ax.grid(axis="y")
e[0].axhline(0.80, color="#666666", ls="--", lw=1); e[0].text(2.35, 0.81, "hedef 0,80", fontsize=8, color="#666666", ha="right")
e[1].set_ylabel("%"); fig.tight_layout(); kaydet("sonuc_1_karsilastirma.png")
# Öğrenme eğrileri (A0, 5 kat)
fig, e = plt.subplots(1, 5, figsize=(15, 3), sharey=True)
for k in range(5):
    f = f"sonuclar/tablolar/egitim_gecmisi_A0_fold{k}.csv"; h = pd.read_csv(f)
    e[k].plot(h.tur, h.egitim_kaybi, color=GRI, lw=2, marker="o", ms=4, label="Eğitim")
    e[k].plot(h.tur, h.dogrulama_kaybi, color=MAVI, lw=2, marker="o", ms=4, label="Doğrulama")
    b = h.dogrulama_kaybi.idxmin(); e[k].scatter(h.tur[b], h.dogrulama_kaybi[b], s=80, facecolor="none", edgecolor="#191919", zorder=5)
    e[k].set_title(f"Kat {k}", loc="left"); e[k].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True)); e[k].set_xlabel("Tur"); e[k].grid(axis="y")
e[0].set_ylabel("Kayıp (BCE)"); e[0].legend()
fig.suptitle("A0 U-Net öğrenme eğrileri (halka: kaydedilen en iyi model)", x=0.01, ha="left"); fig.tight_layout(); kaydet("sonuc_2_ogrenme_egrileri.png")
# Karışıklık matrisi (A0 + morfoloji, 5 test katının toplamı)
d = hepsi(); a = d[d.yontem == "A0 U-Net + morfoloji"][["TP","FP","FN","TN"]].sum()
M = np.array([[a.TN, a.FP], [a.FN, a.TP]], float); Mn = M / M.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(4.6, 3.8))
ax.imshow(Mn, cmap="Blues", vmin=0, vmax=1)
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"%{100*Mn[i,j]:.1f}\n({M[i,j]/1e6:.0f} M piksel)", ha="center", va="center", color="white" if Mn[i,j] > 0.5 else "#191919", fontsize=10)
ax.set_xticks([0,1], ["Bulut değil", "Bulut"]); ax.set_yticks([0,1], ["Bulut değil", "Bulut"])
ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek"); ax.set_title("Karışıklık matrisi, U-Net (A0), 5 test katı", loc="left")
fig.tight_layout(); kaydet("sonuc_3_karisiklik_matrisi.png")
# Sahne bazında IoU
s = d[d.yontem.isin(["A0 U-Net + morfoloji", "B2 Sabit eşik + morfoloji"])].groupby(["kisa","yontem","karli"])[["TP","FP","FN","TN"]].sum().reset_index()
s["IoU"] = s.TP/(s.TP+s.FP+s.FN).clip(lower=1); s["bulut"] = (s.TP+s.FN)/(s[["TP","FP","FN","TN"]].sum(axis=1))
p = s.pivot(index="kisa", columns="yontem", values="IoU"); p["bulut"] = s.groupby("kisa").bulut.first(); p["karli"] = s.groupby("kisa").karli.first()
p = p[p.bulut > 0.05].sort_values("A0 U-Net + morfoloji")
fig, ax = plt.subplots(figsize=(8, 9.5)); yy = np.arange(len(p))
ax.barh(yy+0.2, p["A0 U-Net + morfoloji"], height=0.38, color=MAVI, label="U-Net (A0)")
ax.barh(yy-0.2, p["B2 Sabit eşik + morfoloji"], height=0.38, color=TURUNCU, label="Eşikleme (B2)")
ax.set_yticks(yy, [f"{k[:6]} {k[7:]}" + (" *" if kr else "") for k, kr in zip(p.index, p.karli)], fontsize=7.5); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 1); ax.grid(axis="x"); ax.legend(loc="lower right"); ax.margins(y=0.01)
ax.set_xlabel("IoU"); ax.set_title("Sahne bazında IoU (bulut oranı > %5 olan test sahneleri, * karlı)", loc="left")
fig.tight_layout(); kaydet("sonuc_4_sahne_iou.png")
p.round(3).to_csv("sonuclar/tablolar/sahne_iou.csv"); print(p.head(6).round(2).to_string()); print("Toplam sahne:", len(p))
print("Karışıklık:", M.astype(int).tolist())
