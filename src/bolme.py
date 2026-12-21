# Adım 4: son test seti (~%5) + sahne grubu bazlı, sızıntısız 5 katlı bölme
import json, random
import numpy as np, pandas as pd
SEED = 42
KARLI = ["028001_20160611","055012_20160421","028010_20160611","048016_20160420","013002_20160720","064018_20160420",
         "066011_20160520","018247_20160520","035031_20160120","066012_20160520","065017_20161020","006248_20160820",
         "031001_20160920","044017_20160220","044027_20160220","044030_20160220","061009_20160720"]
temiz = pd.read_csv("veri_listeleri/parca_ozet.csv")
p = temiz["sahne"].str.split("_")
temiz["kisa"] = p.str[2] + "_" + p.str[3]
# Grup anahtarı: yörünge (path) + tarih -> aynı gün aynı yörüngede çekilen komşu sahneler ayrılmaz
temiz["grup"] = p.str[2].str[:3] + "_" + p.str[3]
temiz["karli"] = temiz["kisa"].isin(KARLI)
gruplar = temiz.groupby("grup").agg(adet=("ad","size"), karli=("karli","max"),
                                   bulut=("bulut_piksel","sum"), gecerli=("gecerli_piksel","sum")).reset_index()
rng = random.Random(SEED); grup_kat = {}
# Son test: en küçük karlı grup + rastgele karsız gruplar, toplam ~%5'e ulaşana kadar
hedef = 0.05 * len(temiz)
ilk = gruplar[gruplar["karli"]].sort_values("adet").iloc[0]
grup_kat[ilk["grup"]] = -1; toplam = int(ilk["adet"])
karsiz = sorted(gruplar[~gruplar["karli"]]["grup"]); rng.shuffle(karsiz)
for g in karsiz:
    if toplam >= hedef: break
    grup_kat[g] = -1; toplam += int(gruplar.loc[gruplar["grup"] == g, "adet"].iloc[0])
kalan = gruplar[~gruplar["grup"].isin(grup_kat)]
K = 5; kat_adet = [0] * K
# Karlı grupları büyükten küçüğe, en az parçası olan kata ver (her katta kar olsun, sayılar dengeli kalsın)
kg = kalan[kalan["karli"]].sort_values("adet", ascending=False)
for i, (_, r) in enumerate(kg.iterrows()):
    k = i % K if i < K else int(np.argmin(kat_adet))
    grup_kat[r["grup"]] = k; kat_adet[k] += int(r["adet"])
for _, r in kalan[~kalan["karli"]].sort_values("adet", ascending=False).iterrows():
    k = int(np.argmin(kat_adet)); grup_kat[r["grup"]] = k; kat_adet[k] += int(r["adet"])
temiz["kat"] = temiz["grup"].map(grup_kat)
# Kontrol: hiçbir grup iki kata bölünmemiş olmalı
assert (temiz.groupby("grup")["kat"].nunique() == 1).all()
o = temiz.groupby("kat").agg(parca=("ad","size"), sahne=("kisa","nunique"), grup=("grup","nunique"),
                             karli_sahne=("karli", lambda x: temiz.loc[x.index][x]["kisa"].nunique()),
                             bulut=("bulut_piksel","sum"), gecerli=("gecerli_piksel","sum"))
o["parca_%"] = (100 * o["parca"] / len(temiz)).round(1); o["bulut_%"] = (100 * o["bulut"] / o["gecerli"]).round(1)
print(o.drop(columns=["bulut","gecerli"]).to_string())
print("Son test sahneleri:", sorted(temiz[temiz.kat == -1]["kisa"].unique()))
for k in range(K): print(k, "karlı:", sorted(temiz[(temiz.kat == k) & temiz.karli]["kisa"].unique()))
temiz[["ad","sahne","grup","karli","kat"]].to_csv("veri_listeleri/bolme.csv", index=False)
json.dump(KARLI, open("veri_listeleri/karli_sahneler.json","w"), indent=2)
