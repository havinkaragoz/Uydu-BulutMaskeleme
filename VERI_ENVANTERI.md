# Veri Envanteri — GI-39 Uydu Bulut Maskeleme

## 1. Kaynaklar ve lisans

| Veri | Kaynak URL | Lisans / izin | Kullanım |
|---|---|---|---|
| 95-Cloud (ek sahneler) | https://www.kaggle.com/datasets/sorour/95cloud-cloud-segmentation-on-satellite-images | CC0: Public Domain (Kaggle sayfası, Metadata → License) | Ana veri: eğitim, doğrulama, test |
| L8 Biome, kar/buz biyomu (12 sahne) | https://huggingface.co/datasets/torchgeo/l8biome (TorchGeo kopyası, `snow_ice.tar.gz`); asıl kaynak USGS: https://doi.org/10.5066/F7251GDH | ABD kamu malı (USGS verisi) | Ek deney: SWIR bandının katkısı |
| 95-Cloud yazar atfı | Veri setiyle gelen `bibtex.txt` | — | Mohajerani ve Saeedi (2021) olarak kaynak gösterildi |

- Görüntüler Landsat 8 OLI, 30 m çözünürlüklü uydu görüntüleridir. **Kişisel veri içermez.**
- Ham veri bu repoda **paylaşılmaz** (boyut: ~14 GB). Lisans CC0 olduğu için paylaşılabilirdi; boyut nedeniyle README'de indirme yöntemi verildi.

## 2. Sınıf adları ve etiket tanımı

| Değer (dosyada) | Sınıf | Açıklama |
|---|---|---|
| 0 | bulut değil | açık yüzey, su, kar/buz, bulut gölgesi |
| 255 | bulut | kalın bulut + ince bulut/pus |

- Etiketler veri setiyle birlikte gelen, elle çizilmiş piksel maskeleridir. Kodda `maske = gt > 0` kullanılır.
- Bulut gölgesi ayrı bir sınıf değildir, "bulut değil" sayılır.
- Görüntü dışı **siyah kenar** pikselleri (4 bandın hepsi 0) eğitimde ve metriklerde **hariç** tutulur.

## 3. Sayılar ve temizleme

| Adım | Parça | Not |
|---|---|---|
| Klasördeki bütün parçalar (384×384, 4 bant + maske) | 26.301 | 60 farklı sahne kimliği |
| Veri setinin "boş olmayan" listesiyle kesişim | 16.347 | 9.954 büyük ölçüde boş (siyah) parça elendi |
| 3 hatalı tekil parça çıkarıldı | **16.344** | 035034_20160120, 039034_20160320, 044010_20160220 (her biri tek parçalık, başka sahneden) |
| Okunamayan / bozuk dosya | 0 | 5 dosyanın hepsi her parçada açıldı |
| Boyut hatası | 0 | hepsi 384×384 |
| Maske değer hatası | 0 | değerler yalnızca {0, 255} |
| Tekrar eden parça (MD5: kırmızı bant + maske) | 0 | |
| **Temiz veri** | **16.344 parça, 57 sahne** | |

Maske değeri dağılımı (parça sayısı): yalnız 0 → 4.088, yalnız 255 → 2.928, ikisi birden → 9.328.

Sınıf dağılımı (geçerli piksellerde): %47,2 bulut, %52,8 bulut değil. Siyah kenar oranı %7,0.

## 4. Karlı sahneler (etiket denetimi)

Parlak ama bulut olarak işaretlenmemiş piksel oranı yüksek sahneler taranmış, 16 aday ve 1 örnek sahne gözle incelenmiştir. Ölçüt: görüntüde kar/buz var **ve** maske o alana "bulut değil" diyor. Sonuç: **17 karlı sahne** (`veri_listeleri/karli_sahneler.json`). Reddedilen adaylar `config.yaml` içinde kayıtlıdır.

Gözle denetimde fark edilen şüpheli etiketler (hata analizinde ayrıca incelendi):
- 048019_20160420: görünür bulut olmayan bir parçada maske %12 bulut diyor (ince pus ya da etiket hatası).
- 035031_20160120: karla kaplı alanların bir kısmı maskede bulut (kar üstünde ince bulut ya da etiket hatası).

## 5. Bölme (train / validation / test)

Bölme **sahne grubu** bazındadır: aynı yörüngede (path) aynı gün çekilen komşu sahneler kısmen örtüştüğü için bir gruptur ve hiçbir grup iki kata bölünmez. Veride aynı yerin (path/row) farklı tarihli iki çekimi yoktur. Dosya: `veri_listeleri/bolme.csv` (kat = -1 son test).

| Kat | Parça | Sahne | Karlı sahne | Pay |
|---|---|---|---|---|
| Son test (-1) | 1.145 | 4 | 1 | %7,0 |
| 0 | 2.872 | 10 | 3 | %17,6 |
| 1 | 3.149 | 11 | 2 | %19,3 |
| 2 | 3.149 | 11 | 4 | %19,3 |
| 3 | 3.149 | 11 | 4 | %19,3 |
| 4 | 2.880 | 10 | 3 | %17,6 |

Her çapraz doğrulama turunda: kat *k* test, kat *(k+1) mod 5* doğrulama, kalan 3 kat eğitim (≈ %57 / %19 / %19 + %7 son test).
Son test seti (013002_20160720, 030038_20161218, 030041_20161218, 033036_20170804) bütün kararlar verildikten sonra yalnızca bir kez değerlendirildi.

## 6. Ek veri: L8 Biome (SWIR deneyi)

- 12 kar/buz sahnesi, her biri 11 bant (B1–B11), uint8, ~8.500 × 8.500 piksel, 30 m.
- Maske değerleri (kontrol edildi): 0 dolgu, 64 bulut gölgesi, 128 açık, 192 ince bulut, 255 bulut. İkili etiket: bulut = {192, 255}; bulut değil = {64, 128}; dolgu (0) geçersiz.
- Üst üste binmeyen 384×384 parçalar; %20'den fazlası dolgu olan parçalar atıldı → **3.149 parça**, geçerli piksellerin %36,8'i bulut.
- Bölme: sahne bazlı 3 kat (her katta 4 sahne test; kalan 8 sahneden 2'si doğrulama, 6'sı eğitim). Katlar: `sonuclar/tablolar/swir_katlar.json`.
- Girdi bantları: B4, B3, B2, B5 (4 bant) ve + B6 SWIR-1 (5 bant).
