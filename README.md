# GI-39 — Uydu Bulut Maskeleme

Landsat 8 uydu görüntülerinde her pikselin **bulut / bulut değil** olduğunu bulan ikili bölütleme projesi.
Parlaklık eşikleme, Random Forest ve U-Net-small, sahne grubu bazlı ve sızıntısız 5 katlı çapraz doğrulamada karşılaştırılır.
Asıl zorluk **kar**: kar da bulut gibi parlak ve beyazdır. Karlı sahnelerde yanlış alarm oranı ayrıca ölçülür.

Havin Karagöz — 240291019 — Görüntü İşleme, 2026–2027 Güz

## Sonuçlar (5 katlı çapraz doğrulama, ortalama ± std)

| Yöntem | IoU (bulut) | Dice | IoU (bulut değil) | mIoU | Accuracy | Karlı sahnede accuracy | Karlı sahnede yanlış alarm |
|---|---|---|---|---|---|---|---|
| B2 Sabit eşik + morfoloji | 0,550 ± 0,131 | 0,703 ± 0,110 | 0,471 | 0,511 | %67,9 ± 10,3 | %52,3 | %62,2 |
| R2 Random Forest + morfoloji | 0,673 ± 0,101 | 0,801 ± 0,073 | 0,673 | 0,673 | %80,1 ± 9,5 | %72,6 | %34,0 |
| **U-Net-small (A0) + morfoloji (seçilen)** | **0,718 ± 0,083** | **0,834 ± 0,056** | **0,712** | **0,715** | **%83,4 ± 6,8** | **%80,3** | **%23,8** |
| U-Net-small + artırma + Dice (ek) | 0,738 ± 0,105 | 0,846 ± 0,071 | 0,738 | 0,738 | %84,9 ± 7,2 | %80,3 | %23,5 |

Accuracy: siyah kenar hariç doğru sınıflandırılan piksellerin oranı. Bölütlemede ana ölçüt IoU'dur; accuracy tamamlayıcı bilgidir. Sınıf bazlı tablolar: `sonuclar/tablolar/sinif_bazli_cv.csv` ve `sinif_bazli_son_test.csv` (`PYTHONPATH=analiz python analiz/sinif_bazli.py`).

Son test seti (4 sahne, en sonda bir kez): IoU — U-Net 0,619 ± 0,032, Random Forest 0,598, eşikleme 0,412; accuracy — U-Net %79,5, Random Forest %77,7, eşikleme %53,3.
Hedeflerden "eşiklemeye göre +0,10 IoU" ve "karda yanlış alarmı yarıya indirme" tuttu; "IoU ≥ 0,80" tutmadı (nedenleri raporda).

Ayrıntılar: final raporu (`rapor/240291019_HavinKaragoz_GI39_FinalRaporu.pdf`), veri envanteri ve `sonuclar/` klasörü. Seçimler (eşik, morfoloji yarıçapı) her kat için doğrulamada yapıldı: `sonuclar/tablolar/*_secimler.csv`.

## Ek deneyler

**1. Klasik özellikler + U-Net** (parlaklık, beyazlık, NDVI ek kanal; 4 → 7 kanal; 5 kat, `kaggle/unet_klasik.py`)

| Model | IoU | Accuracy | Yanlış alarm | Karlı sahnede yanlış alarm | Son test IoU |
|---|---|---|---|---|---|
| U-Net, 4 kanal (seçilen) | 0,718 ± 0,083 | %83,4 | %19,6 | %23,8 | 0,619 |
| U-Net + klasik özellikler, 7 kanal | 0,714 ± 0,084 | %83,7 | %16,7 | %22,0 | 0,621 |

Sonuç: IoU değişmedi; U-Net bu özellikleri ham bantlardan zaten öğreniyor.

**2. SWIR deneyi** (L8 Biome kar/buz biyomu, 12 sahne, 3.149 parça, sahne bazlı 3 kat, `kaggle/swir_l8biome.py`)

| Model | IoU | Dice | Accuracy | Yanlış alarm |
|---|---|---|---|---|
| U-Net, 4 bant (R, G, B, NIR) | 0,323 ± 0,121 | 0,479 | %49,0 | %60,8 |
| **U-Net, 5 bant (+ SWIR-1)** | **0,644 ± 0,106** | **0,780** | **%80,6** | **%23,0** |

Sonuç: SWIR-1 eklenince kar/buz sahnelerinde yanlış alarm %61'den %23'e düştü, IoU iki katına çıktı.
Veri: TorchGeo'nun Hugging Face kopyası (`torchgeo/l8biome`, `snow_ice.tar.gz`); kaynak USGS L8 Biome Cloud Validation Masks (https://doi.org/10.5066/F7251GDH), Foga vd. (2017).

**3. Test zamanı artırma (TTA) ve ensemble** (yeniden eğitim yok, `kaggle/tta_ensemble.py`)

| Yöntem | Test katları IoU | Son test IoU | Son test accuracy |
|---|---|---|---|
| U-Net (seçilen) | 0,718 ± 0,083 | 0,619 ± 0,032 | %79,5 |
| U-Net + TTA (8 yön) | 0,721 ± 0,089 | 0,625 ± 0,037 | %79,8 |
| 5 modelin ensemble'ı | — | 0,660 | %82,0 |
| 5 modelin ensemble'ı + TTA | — | **0,666** | **%82,4** |

TTA doğrulamada fark yaratmadığı için (0,776 → 0,777) ana yöntem değiştirilmedi. Pratik kullanım için 5 modelin ensemble'ı önerilir.

## Veri

- **95-Cloud** (ek sahneler), Kaggle: https://www.kaggle.com/datasets/sorour/95cloud-cloud-segmentation-on-satellite-images
- Lisans: **CC0: Public Domain**. Kişisel veri içermez. Ham veri (~14 GB) repoya konmadı.
- Temiz veri: 57 sahne, 16.344 parça (384×384, kırmızı-yeşil-mavi-NIR, uint16). Ayrıntı: [`VERI_ENVANTERI.md`](VERI_ENVANTERI.md)
- Küçük listeler `veri_listeleri/` içinde: `temiz_liste.csv`, `bolme.csv` (kat; -1 = son test), `karli_sahneler.json`, `sahne_bilgi.csv`, `parca_ozet.csv`.

İndirme (Kaggle hesabı ve API anahtarı gerekir):
```python
import kagglehub
yol = kagglehub.dataset_download("sorour/95cloud-cloud-segmentation-on-satellite-images")
```

## Kurulum

```bash
pip install -r requirements.txt
```
Tekrarlanabilirlik: her yerde `SEED = 42`, bütün ayarlar `config.yaml` içinde.

**Ortam bilgisi** (deneylerin çalıştırıldığı Kaggle Notebooks ortamı):

| | Sürüm |
|---|---|
| Python | 3.13.16 |
| PyTorch | 2.11.0 (CUDA 13.0) |
| GPU | NVIDIA Tesla T4 (16 GB), karışık hassasiyet (AMP) |
| CPU işleri (veri hazırlığı, eşikleme, Random Forest) | Kaggle CPU oturumu |
| numpy / pandas | 2.1.3 / 2.3.3 |
| scikit-learn / scikit-image | 1.6.1 / 0.25.2 |
| pillow / rasterio | 13.0.0 / 1.5.2 |

GPU üzerinde aynı seed ile bile küçük sayısal farklar oluşabilir (cuDNN'in belirlenimci olmayan algoritmaları); bu nedenle yeniden çalıştırmada sonuçların üçüncü ondalıkta değişmesi beklenebilir.

## Çalıştırma sırası

Deneyler **Kaggle Notebooks** üzerinde script olarak çalıştırıldı (veri Kaggle'da hazır, internet kapalı). `kaggle/` klasöründeki her script tek başına çalışır, veri seti `sorour/95cloud-cloud-segmentation-on-satellite-images` girdi olarak eklenmelidir.

| Sıra | Dosya | Ne yapar | Donanım |
|---|---|---|---|
| 1 | `notebooks/01_veri_denetimi.ipynb` | Veri denetimi, temiz liste (Colab) | CPU |
| 2 | `notebooks/02_eda.ipynb` | Keşifsel veri analizi (Colab) | CPU |
| 3 | `kaggle/adim3_kar_adaylari.py` | Temiz listeyi yeniden üretir, kar adayı görselleri | CPU |
| 4 | `src/bolme.py` | Son test + sahne grubu bazlı 5 katlı bölme → `bolme.csv` | yerel |
| 5–6 | `kaggle/ortak.py` + `kaggle/baseline_govde.py` | .npy dönüşümü, eşikleme B1–B4 | CPU |
| 6b | `kaggle/ortak.py` + `kaggle/rf_govde.py` | Random Forest R1–R2 | CPU |
| 7–9 | `kaggle/unet_a0.py` (A0, A1 kat 0), `kaggle/unet_a2_5kat.py` (A2, 5 kat), `kaggle/unet_a0_kat14.py` (A0, kat 1–4) | U-Net-small eğitimi, ablasyon, 5 kat | T4 GPU |
| 9b | `kaggle/unet_klasik.py`, `kaggle/swir_l8biome.py`, `kaggle/tta_ensemble.py` | Ek deneyler: klasik özellikler, SWIR (L8 Biome, internet açık), TTA ve ensemble | T4 GPU |
| 10 | `kaggle/analiz.py`, `kaggle/eda_ornekler.py` | Hata haritaları, 5 başarısız vaka, sınır analizi, EDA örnekleri | CPU |
| 11 | `analiz/topla.py`, `analiz/son_test.py`, `analiz/sonuc_fig.py`, `analiz/eda_yerel.py`, `analiz/bant.py` | Tabloları ve grafikleri `sonuclar/` altından yeniden üretir (proje kökünden: `PYTHONPATH=analiz python analiz/topla.py`) | yerel |

Kaggle'a gönderme örneği: `kaggle kernels push -p <klasör>` (klasörde script ve `kernel-metadata.json`).

## Örnek çıkarım (inference) komutu

Model ağırlıkları (`A0_fold{k}.pt`, ~7,5 MB) ve normalizasyon dosyaları (`istatistik_fold{k}.json`) `modeller/` klasöründedir.

```bash
python src/tahmin.py --veri <yol>/95-cloud_training_only_additional_to38-cloud \
    --parca patch_143_7_by_17_LC08_L1TP_049024_20161020_20170319_01_T1 \
    --model modeller/A0_fold0.pt --istatistik modeller/istatistik_fold0.json \
    --esik 0.45 --r 3 --cikti tahmin.png
```
Çıktı: `tahmin.png` (girdi, bulut olasılığı, maske, hata haritası), `tahmin_maske.png` ve ekranda bulut oranı ile IoU.

![Tahmin örneği](sonuclar/figurler/tahmin_ornegi.png)

## Kaynakça

- Mohajerani, S., & Saeedi, P. (2021). Cloud and cloud shadow segmentation for remote sensing imagery via filtered Jaccard loss function and parametric augmentation. *IEEE JSTARS*. https://doi.org/10.1109/JSTARS.2021.3070786
- Foga, S., vd. (2017). Cloud detection algorithm comparison and validation for operational Landsat data products. *RSE*, 194, 379–390.
- U.S. Geological Survey (2016). L8 Biome Cloud Validation Masks. https://doi.org/10.5066/F7251GDH
- Mohajerani, S., & Saeedi, P. (2019). Cloud-Net: An end-to-end cloud detection algorithm for Landsat 8 imagery. *IGARSS 2019*, 1029–1032.
- Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net. *MICCAI 2015*, 234–241.
- Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Trans. SMC*, 9(1), 62–66.
- Zhu, Z., & Woodcock, C. E. (2012). Object-based cloud and cloud shadow detection in Landsat imagery. *RSE*, 118, 83–94.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
