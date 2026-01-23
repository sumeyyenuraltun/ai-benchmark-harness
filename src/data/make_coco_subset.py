import json
import random
import shutil
from pathlib import Path

dosya_yolu = Path("data/coco/annotations/instances_val2017.json")

with open(dosya_yolu, 'r', encoding='utf-8') as file:
    data = json.load(file)
    images = data['images']
    annotations = data['annotations']

# RASTGELE 400 RESİM SEÇME
random.seed(42)
sampled_images = random.sample(images, 400)
print(len(sampled_images))

# SEÇİLEN RESİMLERE AİT ANNOTASYONLARI FİLTRELEME
sampled_image_ids = {image['id'] for image in sampled_images}
sampled_annotations = []

for annotation in annotations:
    if annotation['image_id'] in sampled_image_ids:
        sampled_annotations.append(annotation)

print("Selected annotations:", len(sampled_annotations))

# YENİ DATASET VE ANNOTASYON DOSYASI OLUŞTURMA
file_dir = Path("data/coco/subset")
images_dir = file_dir / "images"
annotations_dir = file_dir / "annotations"

images_dir.mkdir(parents=True, exist_ok=True)
annotations_dir.mkdir(parents=True, exist_ok=True)

src_images_dir = Path("data/coco/images/val2017")

copied = 0
for img in sampled_images:
    fname = img["file_name"]
    src = src_images_dir / fname
    dst = images_dir / fname

    if not src.exists():
        raise FileNotFoundError(f"Eksik resim: {src}")

    shutil.copy2(src, dst)
    copied += 1

print("Copied images:", copied)

# YENİ ANNOTASYON JSON DOSYASI OLUŞTURMA
subset_json = {
    "images": sampled_images,
    "annotations": sampled_annotations,
    "categories": data["categories"]
}

subset_json_path = annotations_dir / "instances_val2017_subset.json"
with open(subset_json_path, "w", encoding="utf-8") as f:
    json.dump(subset_json, f, ensure_ascii=False)

print("Saved subset json:", subset_json_path)
