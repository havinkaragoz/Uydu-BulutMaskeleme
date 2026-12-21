# Uydu Bulut Maskeleme: Yol Haritası

Bu dosya **ne yapacağız, hangi sırayla, nerede ve bitince elimizde ne olacak** sorularını cevaplar.
Kod ayrıntıları ve formüller ders için hazırlanan ayrıntılı proje rehberindedir.

---

## 1. Proje tek paragrafta

Uydu fotoğraflarında bulutlar yeryüzünü kapatır. Biz, bir Landsat 8 görüntüsünde **her pikselin bulut olup olmadığını** söyleyen bir program yapıyoruz. Bunu iki yolla deneyip karşılaştıracağız:

1. **Basit yöntem (eşikleme):** "Parlaksa buluttur."
2. **Yapay zekâ (U-Net-small):** Binlerce örneğe bakarak bulutu öğrenen model.

**Asıl zorluk kar:** Kar da bulut gibi beyaz ve parlaktır. Basit yöntemin karda yanılmasını, U-Net'in ise daha az yanılmasını bekliyoruz. Bunu ölçerek göstereceğiz.

**Hedefler:**
- U-Net için IoU ≥ 0,80 ve Dice ≥ 0,88
- Eşiklemeye göre IoU'da en az +0,10
- Karlı sahnelerde yanlış alarm, eşiklemenin en fazla yarısı

Hedef tutmazsa sonuç olduğu gibi yazılır ve nedeni tartışılır.

---

## 2. Nerede ne yapılıyor?

| Yer | Ne için |
|---|---|
| **Bu bilgisayar** | Kodu yazmak ve küçük yapay veriyle test etmek |
| **GitHub** | Kodun durduğu yer; Colab kodu buradan alır |
| **Google Colab** | Gerçek veriyi indirmek, işlemek ve modeli eğitmek |
| **Google Drive** | Sonuçların saklandığı yer (`GI39_bulut` klasörü) |

**Her adımda aynı döngü:**

1. Notebook yazılır ve yapay veriyle test edilir.
2. Onaydan sonra GitHub'a gönderilir.
3. Colab'da gerçek veriyle çalıştırılır.
4. Çıktılar birlikte incelenir, gerekirse düzeltilir.
5. Sonuç yorumlanır, rapora girecek cümleler not edilir.

**Havin'in yapacakları:** Google ve Kaggle girişleri, Drive izni, Colab birimi satın alma kararı, karlı sahnelerin gözle onayı, commit ve push onayı, raporun son hali.

---

## 3. Genel takvim

14 Aralık 2026'da başlandığı varsayılmıştır. Teslim tarihi belli olunca güncellenecek.

| Hafta | Tarih | Adımlar | Colab türü |
|---|---|---|---|
| 1 | 14–20 Aralık | 1–6: veriyi hazırla, basit yöntemi ölç | CPU |
| 2 | 21–27 Aralık | 7–8: U-Net'i kur, en iyi ayarı bul | GPU |
| 3 | 28 Aralık – 3 Ocak | 9–10: asıl karşılaştırma ve hata analizi | GPU |
| 4 | 4–10 Ocak | 11–12: bonus deneyler | GPU |
| 5 | 11–17 Ocak | 13–14: README, teslim paketi, rapor | CPU |

**Zaman daralırsa** ilk vazgeçilecekler sırasıyla: Adım 11'in 5 kata genişletilmesi, A4 deneyi, Adım 11, Adım 12. Adım 1–10, 13 ve 14 zorunludur. (Adım 11 ve 12 vize önerisinde yazılı olduğu için çıkarılırsa raporda nedeni belirtilmelidir.)

---

## 4. Adımlar

### BÖLÜM A: Veriyi hazırlama (1. hafta, GPU gerekmez)

#### Adım 1: Veri denetimi
- **Soru:** Veri sağlam mı?
- **Yapılacak:** 26.301 parçanın hepsi açılır; bozuk, boş, hatalı ve kopya olanlar ayıklanır.
- **Dosya:** `notebooks/01_veri_denetimi.ipynb`
- **Elimizde ne olacak:** `temiz_liste.csv`
- **Bitti sayılır:** 57 sahne ve yaklaşık 16.344 temiz parça çıkınca.
- **Sonuç (tamamlandı):** 26.301 parçanın hepsi açıldı, hatalı ya da kopya parça çıkmadı. 9.954 büyük ölçüde boş parça ve 3 hatalı tekil parça elendi; **57 sahneden 16.344 temiz parça** kaldı. Bantlar uint16, maske değerleri 0 ve 255.

#### Adım 2: Veriyi tanıma (EDA)
- **Soru:** Veri neye benziyor?
- **Yapılacak:** Örnek görüntü + maske ızgarası, bant histogramları, sahne başına bulut oranı ve parça bulut oranı grafikleri.
- **Dosya:** `notebooks/02_eda.ipynb`
- **Elimizde ne olacak:** Rapora girecek 4 grafik. Beşincisi (kar/bulut parlaklığı) Adım 3'ten sonra çizilir.
- **Bitti sayılır:** Grafikler `figurler/` klasöründe ve her biri için bir cümlelik yorum yazılınca.
- **Sonuç (tamamlandı):**
  - Gerçek piksellerin %47,2'si bulut; sınıflar dengeli. Siyah kenar %7,0 ve içinde bulut işareti yok.
  - Parçaların %25,0'ı (4.088) tamamen bulutsuz, %21,6'sı (3.530) tamamen bulutlu, %53,4'ü (8.726) karışık. Otsu'nun tek sınıflı parçalarda zorlanması beklenir.
  - Sahnelerin bulut oranı %0 ile %100 arasında değişiyor; bu yüzden sonuçlar sahne bazında da raporlanmalı.
  - Bant dağılımlarında bulut ve yer için ayrı iki tepe yok, değerler uzun bir kuyrukla birbirine karışıyor; tek eşiğin işi zor görünüyor.

#### Adım 3: Karlı sahneleri belirleme
- **Soru:** Hangi sahnelerde kar var?
- **Yapılacak:** Onaylanmış 6 sahnenin yanına 5 aday sahneye **gözle** bakılır. Kar görünüyor ve maske "bulut değil" diyorsa listeye eklenir. Sonra kar/bulut parlaklık grafiği çizilir.
- **Dosya:** `notebooks/03_karli_sahneler_ve_bolme.ipynb`
- **Elimizde ne olacak:** `karli_sahneler.json` ve 5. grafik.
- **Yeni adaylar (Adım 2'den):** 006248, 031001, 044017 ve 048019 da incelenecek. Az bulutlular ve enlem ya da mevsim olarak kar beklenebilir.
- **Dikkat:** Aday listesi ham parlaklıkla çıkarılmıştı. Kışın güneş alçakta olduğu için kar daha karanlık görünüp gözden kaçmış olabilir. Enlem ve güneş açısı MTL dosyalarından okunup adaylara bakılırken kullanılacak.
- **Dikkat:** Onaylı karlı sahnelerde neredeyse hiç bulut yok (%0–3,5). Bu yüzden orada IoU anlamlı değil, **yanlış alarm oranına** bakılacak.
- **Bitti sayılır:** Bütün adaylar için karar verilince. Sayı hedefi yok, gördüğümüz neyse o.

#### Adım 4: Veriyi 5 kata bölme
- **Soru:** Modeli hiç görmediği yerlerde nasıl test ederiz?
- **Yapılacak:** Sahneler 5 gruba (kata) ayrılır. Bir sahnenin bütün parçaları aynı katta kalır; aynı gün aynı yörüngede çekilen sahneler de ayrılmaz. Karlı sahneler katlara dağıtılır.
- **Dikkat:** Aynı yerin farklı tarihli çekimleri farklı katlara düşüyor mu diye ayrıca bakılır.
- **Dosya:** Adım 3 ile aynı notebook.
- **Elimizde ne olacak:** `bolme.csv`
- **Bitti sayılır:** Katların parça sayıları yakın, her katta en az bir karlı sahne var ve hiçbir grup iki kata bölünmemişse.

#### Adım 5: Hızlı okunan biçime çevirme
- **Soru:** Eğitim sırasında veriyi nasıl hızlı okuruz?
- **Yapılacak:** Her parçanın 5 dosyası iki büyük diziye (`X.npy`, `Y.npy`) toplanır.
- **Dikkat:** Diziler yaklaşık 22 GB tutar. CPU oturumunda veri indikten sonra 91 GB boş yer kaldığı ölçüldü, yani orada sığar. GPU oturumunun diski farklı olabileceği için önce boş yere bakılır, yetmezse TIF'ler dönüştürüldükçe silinir. Diziler Drive'a sığmadığı için **her yeni eğitim oturumunda yeniden** oluşturulur.
- **Dosya:** `src/veri.py` içine fonksiyon olarak eklenir.
- **Bitti sayılır:** Rastgele birkaç parça asıl TIF'le birebir aynı çıkınca.

#### Adım 6: Basit yöntem (baseline)
- **Soru:** Yapay zekâ olmadan ne kadar iyi sonuç alınır?
- **Yapılacak:** Dört yöntem 5 katın hepsinde ölçülür. Ayarlar doğrulama katında seçilir.

| Ad | Yöntem |
|---|---|
| B1 | Sabit parlaklık eşiği |
| B2 | B1 + küçük lekeleri temizleme (morfoloji) |
| B3 | Otsu: her parça için otomatik eşik |
| B4 | B3 + küçük lekeleri temizleme |

- **Dosya:** `notebooks/04_baseline.ipynb`, `src/baseline.py`, `src/metrikler.py`
- **Elimizde ne olacak:** U-Net'in geçmesi gereken sonuçlar.
- **Bitti sayılır:** B1–B4 için genel ve karlı sahne tabloları hazır olunca.

---

### BÖLÜM B: Yapay zekâ (2. ve 3. hafta, GPU)

#### Adım 7: U-Net-small'u kurma
- **Soru:** Model çalışıyor ve öğreniyor mu?
- **Yapılacak:** Model (yaklaşık 1,9 milyon parametre), kayıp fonksiyonu ve eğitim döngüsü yazılır. Her turdan sonra Drive'a kayıt alınır, Colab koparsa kaldığı yerden devam eder.
- **Önce küçük deneme:** Birkaç parçayı ezberleyebiliyor mu bakılır. Ezberleyemiyorsa kodda hata vardır.
- **Sonra süre ölçümü:** Tek turun süresi ölçülür ve toplam GPU ihtiyacı hesaplanır. Birim satın alma kararı **bu ölçümden sonra** verilir.
- **Dosya:** `src/model.py`, `src/egitim.py`
- **Bitti sayılır:** Küçük denemede kayıp sıfıra yaklaşınca ve koparıp devam ettirme testi geçince.

#### Adım 8: En iyi ayarı bulma (ablasyon)
- **Soru:** Hangi ekleme gerçekten işe yarıyor?
- **Yapılacak:** Sadece kat 0'da, her seferinde tek bir şey eklenir.

| Ad | İçerik | Yeni eğitim? |
|---|---|---|
| A0 | Basit U-Net | Evet |
| A1 | A0 + veri artırma (döndürme, aynalama, parlaklık) | Evet |
| A2 | A1 + Dice kaybı | Evet |
| A3 | A2 + sonuçtaki lekeleri temizleme | Hayır |
| A4 | A3 + kar ağırlığı; yalnızca **doğrulama** katında kar sorunu görülürse | Evet |

- **Dikkat:** En iyi ayar **doğrulama** sonucuna göre seçilir, test sonucuna bakılmaz.
- **Dosya:** `notebooks/05_unet_ablasyon.ipynb`
- **Elimizde ne olacak:** `ablasyon.csv` ve seçilen ayar.

#### Adım 9: Asıl karşılaştırma (5 katlı çapraz doğrulama)
- **Soru:** U-Net basit yöntemden gerçekten iyi mi?
- **Yapılacak:** Basit U-Net (A0) ve en iyi U-Net 5 katta eğitilip test edilir. Kat 0 sonuçları Adım 8'den geldiği için 10 yerine **8 yeni eğitim** yeterlidir.
- **Dosya:** `notebooks/06_capraz_dogrulama.ipynb`
- **Elimizde ne olacak:** Raporun **ana tablosu**: her yöntem için ortalama ± standart sapma, ayrıca karlı sahnelerde bütün katların toplam sonucu.
- **Bitti sayılır:** Üç hedefin tutup tutmadığı sayıyla söylenebilince.

#### Adım 10: Hata analizi
- **Soru:** Model nerede ve neden yanılıyor?
- **Yapılacak:** Renkli hata haritaları (yeşil: doğru, kırmızı: yanlış alarm, mavi: kaçırılan bulut), bulut kenarındaki hata oranı, karlı örnekler, karışıklık matrisi, en zor sahneler.
- **Dosya:** `notebooks/07_hata_analizi.ipynb`
- **Elimizde ne olacak:** Raporun en ilgi çekici görselleri.

---

### BÖLÜM C: Bonus deneyler (4. hafta, GPU)

#### Adım 11: Klasik özellikleri eklemek
- **Soru:** Parlaklık, beyazlık ve bitki indeksi (NDVI) modele hazır verilirse sonuç iyileşir mi?
- **Yapılacak:** Girdi 4 kanaldan 7'ye çıkar. Önce kat 0, vakit kalırsa 5 kat.
- **Dosya:** `notebooks/08_bonus_klasik_ozellikler.ipynb`
- **Not:** "Fark etmedi" de geçerli bir bulgudur.

#### Adım 12: SWIR bandı deneyi
- **Soru:** Karı buluttan ayıran SWIR bandı olsaydı ne kadar iyi olurdu?
- **Yapılacak:** Başka bir veri setinin (L8 Biome) 12 kar/buz sahnesinde 4 bantlı ve 5 bantlı model karşılaştırılır. 3 kat × 2 model = 6 küçük eğitim.
- **Dosya:** `notebooks/09_bonus_swir_l8biome.ipynb`
- **Elimizde ne olacak:** "SWIR eklenince yanlış alarm %X'ten %Y'ye geldi" cümlesi.

---

### BÖLÜM D: Teslim (5. hafta)

#### Adım 13: Teslim paketi
- **Yapılacak:** Bir parça verince maske, renkli harita ve bulut oranı üreten `src/tahmin.py`; README; kütüphane sürümleri.
- **Bitti sayılır:** Proje temiz bir Colab oturumunda README'ye bakarak çalıştırılabilince.

#### Adım 14: Final raporu
- **Yapılacak:** Giriş, literatür, veri, yöntem, sonuçlar, hata analizi, ek deneyler, tartışma, sonuç, kaynakça.
- **Kolaylık:** Her adımın sonunda bulgular not edileceği için rapor sıfırdan yazılmaz, toparlanır.
- **Kısıtlar bölümüne yazılacaklar:** SWIR bandının olmaması, karlı sahne sayısının azlığı, ince bulut etiketlerinin belirsizliği, ayar seçiminde kullanılan katın sonradan test katı da olması.

---

## 5. Baştan bildiğimiz riskler

| Risk | Ne yapacağız |
|---|---|
| Colab bağlantısı kopar | Her turda Drive'a kayıt, kaldığı yerden devam |
| GPU oturumunda disk yetmez | Önce boş yere bakmak, gerekirse TIF'leri dönüştürdükçe silmek |
| Eğitim beklenenden uzun sürer | Önce tek turu ölçmek, gerekirse tur ya da parça sayısını azaltıp raporda belirtmek |
| Ücretsiz GPU yetmez | Kaggle Notebooks'u denemek ya da Colab birimi almak |
| U-Net karda da yanılır | A4 deneyi ve SWIR karşılaştırması; sonucu dürüstçe yazmak |
| Sonuç şüpheli derecede iyi çıkar | Önce sızıntı kontrolü yapmak |

---

## 6. Değişmeyen kurallar

1. Kodun üstünde ne yapıldığını ve nedenini anlatan Türkçe yorum olur.
2. Her yerde `seed = 42`; ayarlar `config.yaml` içinde durur.
3. Ayarlar doğrulama katında seçilir, test katına yalnızca son ölçüm için bakılır.
4. Bütün yöntemler aynı metrik koduyla ölçülür; görüntü dışındaki siyah kenarlar sayılmaz.
5. Commit ve push'tan önce onay alınır.
6. Veri, model ağırlıkları, şifre ve anahtarlar GitHub'a konmaz.
7. Yapılmamış deney için sonuç yazılmaz.

---

## 7. İlerleme

- [x] GitHub reposu ve proje klasörü
- [x] Adım 1: kod yazıldı, yapay veriyle test edildi
- [x] Adım 1: Colab'da gerçek veriyle çalıştırıldı
- [x] Adım 2: EDA grafikleri
- [x] Adım 3: Karlı sahne listesi
- [x] Adım 4: 5 katlı bölme
- [x] Adım 5: .npy dönüşümü
- [x] Adım 6: Baseline sonuçları
- [x] Adım 7: U-Net-small ve süre ölçümü
- [x] Adım 8: Ablasyon
- [x] Adım 9: 5 katlı çapraz doğrulama
- [x] Adım 10: Hata analizi
- [ ] Adım 11: Klasik özellikler (zaman kısıtı nedeniyle yapılmadı)
- [ ] Adım 12: SWIR deneyi (zaman kısıtı nedeniyle yapılmadı)
- [x] Adım 13: Teslim paketi
- [x] Adım 14: Final raporu


**Not (21 Aralık 2026):** Tek günlük teslim süresi nedeniyle deneyler Colab yerine Kaggle Notebooks'ta script olarak çalıştırıldı; U-Net en fazla 12 tur eğitildi. Ayrıntılar README ve final raporunda.
