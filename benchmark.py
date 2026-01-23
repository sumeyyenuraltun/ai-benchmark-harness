from pathlib import Path
from ultralytics import YOLO
import time
import csv
import onnxruntime as ort
import numpy as np
from PIL import Image
import torch
import argparse
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import json

def measure_pytorch(model, img_path, imgsz, warmup=3, runs=10):
    for _ in range(warmup):
        model.predict(source=img_path, imgsz=imgsz, device="cpu", verbose=False)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model.predict(source=img_path, imgsz=imgsz, device="cpu", verbose=False)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return np.mean(times)*1000, min(times)*1000, max(times)*1000


def preprocess_for_onnx(img_path, imgsz):
    img = Image.open(img_path).convert("RGB")
    img = img.resize((imgsz, imgsz))
    x = np.array(img, dtype=np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))
    x = np.expand_dims(x, 0)
    return x


def measure_onnx(session, input_name, x, warmup=3, runs=10):
    for _ in range(warmup):
        session.run(None, {input_name: x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, {input_name: x})
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return np.mean(times)*1000, min(times)*1000, max(times)*1000


def evaluate_coco_map(model, images, ann_json, imgsz):
    coco_gt = COCO(ann_json)
    file_to_id = {img["file_name"]: img["id"] for img in coco_gt.dataset["images"]}

    preds, used = [], []
    for p in images:
        if p.name not in file_to_id:
            continue
        img_id = file_to_id[p.name]
        used.append(img_id)

        r = model.predict(str(p), imgsz=imgsz, device="cpu", verbose=False)[0]
        if r.boxes is None:
            continue

        for (x1, y1, x2, y2), sc, c in zip(
            r.boxes.xyxy.cpu().numpy(),
            r.boxes.conf.cpu().numpy(),
            r.boxes.cls.cpu().numpy()
        ):
            preds.append({
                "image_id": img_id,
                "category_id": int(c + 1),
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(sc)
            })

    coco_dt = coco_gt.loadRes(preds)
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.params.imgIds = used
    ev.evaluate(); ev.accumulate(); ev.summarize()
    s = ev.stats
    return {"mAP_50_95": s[0], "mAP_50": s[1], "mAP_75": s[2]}

def save_latency_plot(latency_rows, results_dir):
    """latency_rows listesinden otomatik grafik üretir ve kaydeder."""
    import matplotlib.pyplot as plt

    sizes = sorted(list(set([r[2] for r in latency_rows])))
    backends = list(set([r[0] for r in latency_rows])) 
    
    plt.figure(figsize=(10, 6))
    x = np.arange(len(sizes))
    width = 0.35

    for i, b in enumerate(backends):
       
        vals = []
        for s in sizes:
           
            val = next((r[3] for r in latency_rows if r[0] == b and r[2] == s), 0)
            vals.append(val)
        
        plt.bar(x + (i * width - width/2), vals, width, label=b.upper())

    plt.ylabel('Ortalama Gecikme (ms)')
    plt.title('Gecikme Kıyaslaması: PyTorch vs ONNX')
    plt.xticks(x, sizes)
    plt.xlabel('Görüntü Boyutu (imgsz)')
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    plot_path = results_dir / "latency_tradeoff.png"
    plt.savefig(plot_path, dpi=200)
    print(f"Grafik kaydedildi: {plot_path}")

# MAIN
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="both", choices=["pytorch","onnx","both"])
    ap.add_argument("--images_dir", default="data/coco/subset/images")
    ap.add_argument("--images", type=int, default=300)
    ap.add_argument("--out", default="results")
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640,320])
    ap.add_argument("--latency_images", type=int, default=20)
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--onnx", default="yolov8n.onnx")
    ap.add_argument("--opset", type=int, default=12)
    ap.add_argument("--parity_images", type=int, default=10)
    ap.add_argument("--parity_mean_eps", type=float, default=1e-4)
    ap.add_argument("--parity_max_eps", type=float, default=1e-2)

    ap.add_argument("--parity_eps", type=float, default=1e-3)

    args = ap.parse_args()

    images = list(Path(args.images_dir).glob("*.jpg"))[:args.images]
    results_dir = Path(args.out); results_dir.mkdir(exist_ok=True)

    latency_rows = []
    metrics_rows = []

    # PYTORCH
    model = None
    if args.backend in ["pytorch","both"]:
        model = YOLO(args.weights)
        print("PyTorch ready")

        for s in args.imgsz:
            vals = []
            for p in images[:args.latency_images]:
                a,_,_ = measure_pytorch(model, p, s)
                vals.append(a)
            latency_rows.append(["pytorch","cpu",s,np.mean(vals)])

        # metrics
        ann = Path("data/coco/subset/annotations/instances_val2017_subset.json")

        if ann.exists():
            m = evaluate_coco_map(model, images, str(ann), 640)
            metrics_rows.append(["pytorch", m["mAP_50_95"], m["mAP_50"], m["mAP_75"]])


    # ONNX
    session = None
    if args.backend in ["onnx","both"]:
        onnx_path = Path(args.onnx)
        if not onnx_path.exists():
            YOLO(args.weights).export(format="onnx", dynamic=True, opset=args.opset)

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        inp = session.get_inputs()[0].name

     
        ann = Path("data/coco/subset/annotations/instances_val2017_subset.json")

        if ann.exists():
          onnx_yolo = YOLO(str(onnx_path))  
          m2 = evaluate_coco_map(onnx_yolo, images, str(ann), 640)
          metrics_rows.append(["onnx", m2["mAP_50_95"], m2["mAP_50"], m2["mAP_75"]])

        for s in args.imgsz:
            vals = []
            for p in images[:args.latency_images]:
                x = preprocess_for_onnx(p, s)
                a,_,_ = measure_onnx(session, inp, x)
                vals.append(a)
            latency_rows.append(["onnx","cpu",s,np.mean(vals)])

   # PARITY 

    parity_rows = []
    if args.backend == "both":
       n = min(args.parity_images, len(images))

       for s in args.imgsz:
          diffs_mean = []
          diffs_max = []

          for p in images[:n]:
             x = preprocess_for_onnx(p, s)

             with torch.no_grad():
                 pt = model.model(torch.from_numpy(x))[0].detach().cpu().numpy()

             ox = session.run(None, {inp: x})[0]

             diff = np.abs(pt - ox)
             diffs_mean.append(float(np.mean(diff)))
             diffs_max.append(float(np.max(diff)))

          mean_abs = float(np.mean(diffs_mean))
          max_abs = float(np.max(diffs_max))
          ok = (mean_abs <= args.parity_mean_eps) and (max_abs <= args.parity_max_eps)


          print(f"[PARITY] imgsz={s} mean_abs={mean_abs:.6g} max_abs={max_abs:.6g} "
          f"ok={ok} (mean_eps={args.parity_mean_eps:g}, max_eps={args.parity_max_eps:g})")

          parity_rows.append([s, n, mean_abs, max_abs, ok])

       # parity.csv
       with open(results_dir / "parity.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["imgsz", "n_images", "mean_abs", "max_abs", "ok"])
        w.writerows(parity_rows)

    # LATENCY CSV (FIX)

    with open(results_dir/"latency.csv","w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["backend","device","imgsz","avg_ms"])
        w.writerows(latency_rows)

    # GRAFİK ÜRETİMİ
    if len(latency_rows) > 0:
        save_latency_plot(latency_rows, results_dir)

    # METRICS CSV (PyTorch + ONNX)

    if len(metrics_rows) > 0:
        with open(results_dir/"metrics.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["backend","mAP_50_95","mAP_50","mAP_75"])
            w.writerows(metrics_rows)
    print("DONE")
 


if __name__ == "__main__":
    main()
