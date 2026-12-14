# Veriyle ilgili ortak fonksiyonlar.
# Birçok notebook aynı işlemlere ihtiyaç duyduğu için burada bir kez yazılır, oradan çağrılır.

# os: klasör ve dosya yollarıyla çalışmak için
import os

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
