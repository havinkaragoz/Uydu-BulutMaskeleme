# Eğitilmiş U-Net-small ile tek bir 95-Cloud parçası için bulut maskesi üretir.
#
# Örnek çıkarım komutu (proje kök klasöründen):
#   python src/tahmin.py --veri <95-cloud_training_only_additional_to38-cloud klasörü> \
#       --parca patch_143_7_by_17_LC08_L1TP_049024_20161020_20170319_01_T1 \
#       --model modeller/A0_fold0.pt --istatistik modeller/istatistik_fold0.json \
#       --esik 0.45 --r 3 --cikti tahmin.png
#
# Çıktı: maske (PNG), olasılık haritası ve hata haritası içeren görsel, ekrana bulut oranı.

import argparse, json, os, sys

import numpy as np
import torch
from PIL import Image
from skimage.morphology import binary_opening, binary_closing, disk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import UNetSmall
from veri import parca_oku, gorsel_rgb


# Morfolojik temizlik: açma küçük gürültüyü siler, kapama bulut içindeki küçük delikleri doldurur
def morfoloji(maske, r):
    if r == 0:
        return maske
    return binary_closing(binary_opening(maske, disk(r)), disk(r))


# Herhangi bir 4 bantlı (kırmızı, yeşil, mavi, NIR) parça için maske, olasılık ve bulut oranı döndürür
def tahmin_et(model, x_ham, ort, std, esik=0.5, r=0, cihaz="cpu"):
    # Siyah kenar (görüntü dışı) pikseller değerlendirmeye katılmaz
    gecerli = (x_ham > 0).any(axis=0)
    # Eğitimdeki z-skor normalizasyonu; siyah kenar 0 kalır
    x = (x_ham.astype(np.float32) - ort[:, None, None]) / std[:, None, None] * gecerli
    with torch.no_grad():
        olasilik = torch.sigmoid(model(torch.from_numpy(x)[None].to(cihaz)))[0, 0].cpu().numpy()
    maske = morfoloji((olasilik > esik) & gecerli, r) & gecerli
    bulut_orani = float(maske[gecerli].mean()) if gecerli.any() else 0.0
    return maske, olasilik, bulut_orani


def main():
    a = argparse.ArgumentParser(description="U-Net-small ile bulut maskesi tahmini")
    a.add_argument("--veri", required=True, help="95-cloud_training_only_additional_to38-cloud klasörü")
    a.add_argument("--parca", required=True, help="parça adı (bant öneki ve .TIF olmadan)")
    a.add_argument("--model", required=True)
    a.add_argument("--istatistik", required=True, help="istatistik_fold{k}.json (normalizasyon)")
    a.add_argument("--esik", type=float, default=0.5)
    a.add_argument("--r", type=int, default=0, help="morfoloji yarıçapı (0 = yok)")
    a.add_argument("--cikti", default="tahmin.png")
    arg = a.parse_args()

    model = UNetSmall()
    model.load_state_dict(torch.load(arg.model, map_location="cpu"))
    model.eval()
    ist = json.load(open(arg.istatistik))
    x, gercek, gecerli = parca_oku(arg.veri, arg.parca)
    maske, olasilik, oran = tahmin_et(model, x, np.array(ist["ort"], np.float32), np.array(ist["std"], np.float32),
                                     arg.esik, arg.r)

    # Hata haritası: yeşil doğru bulut, kırmızı yanlış alarm, mavi kaçırılan bulut
    h = np.zeros(maske.shape + (3,), np.float32)
    h[maske & gercek] = (0.2, 0.75, 0.3)
    h[maske & ~gercek & gecerli] = (0.9, 0.15, 0.15)
    h[~maske & gercek & gecerli] = (0.2, 0.4, 0.95)
    tp = (maske & gercek & gecerli).sum(); hata = ((maske ^ gercek) & gecerli).sum()
    iou = tp / max(tp + hata, 1)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, e = plt.subplots(1, 4, figsize=(14, 3.8))
    e[0].imshow(gorsel_rgb(x, gecerli)); e[0].set_title("Girdi (RGB)")
    e[1].imshow(np.where(gecerli, olasilik, 0), cmap="viridis", vmin=0, vmax=1); e[1].set_title("Bulut olasılığı")
    e[2].imshow(maske, cmap="gray"); e[2].set_title(f"Tahmin maskesi (bulut %{100 * oran:.0f})")
    e[3].imshow(h); e[3].set_title(f"Hata haritası (IoU {iou:.2f})")
    for eksen in e:
        eksen.set_xticks([]); eksen.set_yticks([])
    fig.tight_layout(); fig.savefig(arg.cikti, dpi=110)
    Image.fromarray((maske * 255).astype(np.uint8)).save(os.path.splitext(arg.cikti)[0] + "_maske.png")
    print(f"Bulut oranı: %{100 * oran:.1f} | IoU (gerçek maskeye göre): {iou:.3f} | çıktı: {arg.cikti}")


if __name__ == "__main__":
    main()
