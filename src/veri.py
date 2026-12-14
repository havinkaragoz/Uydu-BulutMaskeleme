# Veriyle ilgili ortak fonksiyonlar.
# Birçok notebook aynı işlemlere ihtiyaç duyduğu için burada bir kez yazılır, oradan çağrılır.

# os: klasör ve dosya yollarıyla çalışmak için
import os

# numpy: görüntüleri sayı tablosu olarak işlemek için
import numpy as np
# PIL: TIF görüntü dosyalarını açmak için
from PIL import Image

# Modele girdi olarak verilecek 4 bant: kırmızı, yeşil, mavi ve yakın kızılötesi (NIR)
GIRDI_BANTLARI = ["red", "green", "blue", "nir"]

# Her parçanın 5 dosyası var: 4 bant + maske (gt = ground truth, yani elle çizilmiş doğru cevap)
BANTLAR = GIRDI_BANTLARI + ["gt"]


# Bir parçanın istenen bandının dosya yolunu verir.
# ana_klasor dışarıdan alınır, çünkü verinin yeri Colab'da ve bu bilgisayarda farklıdır.
def dosya_yolu(ana_klasor, bant, ad):
    return os.path.join(ana_klasor, f"train_{bant}_additional_to38cloud", f"{bant}_{ad}.TIF")


# Parça adından sahne kimliğini çıkarır (adın "LC08" ile başlayan kısmı).
# Sahne = uydunun tek seferde çektiği büyük görüntü; parçalar onun 384x384'lük kesitleridir.
# Hangi parçanın hangi sahneden geldiğini bilmek, veriyi sızıntısız bölmek için gereklidir.
def sahne_id(ad):
    return ad[ad.index("LC08"):]


# Klasördeki bütün parçaların adlarını sıralı liste olarak verir.
# Kırmızı bant klasörüne bakmak yeterlidir, çünkü her parçanın bir kırmızı bant dosyası vardır.
def parca_adlari(ana_klasor):
    klasor = os.path.join(ana_klasor, "train_red_additional_to38cloud")
    # Sadece .TIF dosyaları alınır; baştaki "red_" ve sondaki ".TIF" atılınca parça adı kalır.
    # Sıralama, listenin her çalıştırmada aynı sırada gelmesini sağlar.
    return sorted(f[len("red_"):-len(".TIF")] for f in os.listdir(klasor) if f.endswith(".TIF"))


# Bir parçayı okuyup üç şey verir:
#   x       : 4 bant (kırmızı, yeşil, mavi, NIR), boyutu (4, 384, 384)
#   maske   : bulut olan piksellerde True
#   gecerli : gerçek görüntü olan piksellerde True, siyah kenarda False
def parca_oku(ana_klasor, ad):
    bantlar = []
    for bant in GIRDI_BANTLARI:
        with Image.open(dosya_yolu(ana_klasor, bant, ad)) as goruntu:
            bantlar.append(np.array(goruntu))
    x = np.stack(bantlar)
    with Image.open(dosya_yolu(ana_klasor, "gt", ad)) as goruntu:
        # Maskede bulut 255 ile yazılmış; 0'dan büyük olan her piksel buluttur
        maske = np.array(goruntu) > 0
    # Siyah kenarda bütün bantlar 0'dır; en az bir bant 0'dan büyükse piksel gerçektir
    gecerli = (x > 0).any(axis=0)
    return x, maske, gecerli


# 16 bitlik bantları ekranda gösterilebilecek 0-1 aralığında renkli görüntüye çevirir.
# En karanlık ve en parlak %2'lik uçlar kırpılır ki birkaç aşırı piksel görüntüyü bozmasın.
# Sadece göstermek içindir: her parça kendi içinde ölçeklendiği için iki parçanın parlaklığı
# bu görüntülere bakılarak karşılaştırılamaz.
def gorsel_rgb(x, gecerli):
    # İlk üç bant (kırmızı, yeşil, mavi) son eksene taşınır, çünkü çizim kütüphanesi öyle ister
    rgb = np.moveaxis(x[:3], 0, -1).astype(np.float32)
    if gecerli.any():
        alt, ust = np.percentile(rgb[gecerli], [2, 98])
        rgb = np.clip((rgb - alt) / (ust - alt + 1e-6), 0, 1)
    # Siyah kenar siyah kalsın
    rgb[~gecerli] = 0
    return rgb


# Uzun sahne kimliğini kısaltır: LC08_L1TP_028001_20160611_... -> 028001_20160611
def sahne_kisa(sahne):
    parcalar = sahne.split("_")
    return parcalar[2] + "_" + parcalar[3]


# Ham piksel değerini yansımaya çevirir: yüzey gelen güneş ışığının ne kadarını geri yolluyor?
# (0 = hiç, 1 = hepsi). Güneş alçaktayken aynı kar daha karanlık görünür; sinüse bölmek bunu düzeltir
# ve farklı tarihlerdeki sahneleri karşılaştırılabilir yapar.
# 0.00002 ve 0.1, Landsat 8 Collection 1 verisinin standart dönüşüm katsayılarıdır.
def yansima(ham, gunes_acisi):
    return (np.asarray(ham, dtype=np.float32) * 2e-5 - 0.1) / np.sin(np.radians(gunes_acisi))
