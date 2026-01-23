# AI Benchmark Harness (Study Case 3 – Evaluation, Export & Optimization)

Bu proje, hazır eğitilmiş bir nesne tespit modelinin PyTorch ve ONNXRuntime ortamlarında
çalıştırılarak performansının değerlendirilmesi amacıyla geliştirilmiş mini bir benchmark
altyapısıdır. Çalışma kapsamında model export, latency ölçümü, doğruluk değerlendirmesi
ve backend’ler arası tutarlılık kontrolü yapılmıştır.

---

## Proje Amacı

Bu çalışmanın amacı, bir modelin yalnızca doğruluğunu değil, gerçek sistemlerde kritik
olan gecikme süresi, format dönüşümü güvenilirliği ve farklı konfigürasyonlardaki
performans değişimlerini ölçebilen tekrar üretilebilir bir değerlendirme altyapısı kurmaktır.

---

## Kullanılan Model

- Model: YOLOv8n (Ultralytics)
- Ağırlık dosyası: `yolov8n.pt`
- Export formatı: ONNX (`yolov8n.onnx`)

---

## Dataset

- Kaynak: COCO 2017 validation
- Alt küme: 400 görsel
- Seçim yöntemi: Rastgele (seed=42)
- Script: `src/data/make_coco_subset.py`
- Amaç: Hızlı ve tekrar üretilebilir benchmark

---

## Ölçülen Metrikler

- Latency (ms): warmup + çoklu tekrar
- Doğruluk: mAP@0.5:0.95, mAP@0.5, mAP@0.75
- Parity check: PyTorch vs ONNX çıktı farkı
- Tradeoff: Çözünürlük – hız – doğruluk dengesi

---

## Çalıştırma Talimatı

```bash
Bu proje COCO 2017 val üzerinden çalışır. Aşağıdaki dosyalar bilgisayarında bulunmalı:

- `val2017/` görüntü klasörü (JPG’ler)
- `instances_val2017.json` annotation dosyası

Bunları şu yapıya yerleştir:

  data/
└── coco/
├── images/
│ └── val2017/ # COCO val2017 jpg dosyaları
└── annotations/
└── instances_val2017.json # COCO annotation


python src/data/make_coco_subset.py

make_coco_subset.py kodu çalıştırılınca COCO val2017 içinden rastgele 400 görsel seçilir ve subset oluşturulur:

data/coco/subset/
├── images/        # seçilen 400 jpg buraya kopyalanır
└── annotations/
    └── instances_val2017_subset.json
Bu komut şunları üretir:

data/coco/subset/
├── images/        # seçilen 400 jpg buraya kopyalanır
└── annotations/
    └── instances_val2017_subset.json

pip install -r requirements.txt
python benchmark.py --backend both --images 300 --out results/


```

## Üretilen Çıktı
```bash
results/
├── latency.csv # Ortalama gecikme süreleri
├── metrics.csv # mAP metrikleri
├── parity.csv # Backend tutarlılık sonuçları
└── latency_tradeoff.png # Hız karşılaştırma grafiği
```
## Dosya Yapısı
```bash
ai-benchmark-harness/
├── benchmark.py  
├── src/
│ ├── data/
│ └── make_coco_subset.py
├── data/
├── results/
└── requirements.txt
```
