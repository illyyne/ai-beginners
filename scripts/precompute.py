#!/usr/bin/env python3
"""Pre-compute CNN classification data for the static GitHub Pages demo.

Run from the project root:
    python scripts/precompute.py

Outputs: docs/data/ (manifest.json, aliens/, heatmaps/).
Animation is rendered in-browser — no precomputed frames.
"""

import json
import os
import shutil
import sys
from pathlib import Path

try:
    import torch
    import numpy as np
    from torchvision import transforms
    from PIL import Image
    import pandas as pd
except ImportError as exc:
    print(
        f"[ERROR] Missing dependency: {exc}\n"
        "Please install the required packages:\n"
        "    pip install torch torchvision numpy pillow pandas\n"
    )
    sys.exit(1)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = PROJECT_ROOT / "images" / "aliens"
CSV_PATH = PROJECT_ROOT / "images" / "class" / "classification.csv"
MODELS_DIR = PROJECT_ROOT / "models"

OUT_ROOT = PROJECT_ROOT / "docs" / "data"
OUT_ALIENS = OUT_ROOT / "aliens"
OUT_HEATMAPS = OUT_ROOT / "heatmaps"

sys.path.insert(0, str(PROJECT_ROOT))

from core.explainer_model import load_model, device  # noqa: E402
from core.explainer_viz import classify_image, get_species_info  # noqa: E402
from core.gradcam import compute_full_gradcam  # noqa: E402

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

LAYER_NAMES = ['layer2', 'layer3', 'layer4']


def find_image_path(img_num: int) -> Path | None:
    stem = str(img_num).zfill(3)
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        p = IMAGES_DIR / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def save_heatmap_gray(heatmap: np.ndarray, dest: Path) -> None:
    gray = (heatmap * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(gray, mode="L").save(dest)


def main() -> None:
    os.makedirs(OUT_ALIENS, exist_ok=True)
    os.makedirs(OUT_HEATMAPS, exist_ok=True)

    print(f"[*] Loading model from {MODELS_DIR} ...")
    model, metadata = load_model(str(MODELS_DIR))
    classes = metadata["classes"]
    num_classes = metadata["num_classes"]
    species_info = get_species_info()
    print(f"    Classes: {classes}")
    print(f"    Device : {device}")

    if not CSV_PATH.exists():
        print(f"[ERROR] Classification CSV not found: {CSV_PATH}")
        sys.exit(1)

    df = pd.read_csv(CSV_PATH)
    print(f"[*] Found {len(df)} entries in classification CSV")

    manifest_images = []
    total = len(df)

    for idx, row in df.iterrows():
        img_num = int(row["Image"])
        true_label = row["Label"]
        img_path = find_image_path(img_num)

        if img_path is None:
            print(f"    [{idx+1}/{total}] Image {img_num:03d} - FILE NOT FOUND, skipping")
            continue

        filename = img_path.name
        print(f"    [{idx+1}/{total}] {filename} (true: {true_label}) ...", end=" ", flush=True)

        image = Image.open(img_path).convert("RGB")

        # Classify
        pred_idx, confidence, all_probs, heatmap = classify_image(model, image, metadata)
        predicted = classes[pred_idx]
        is_correct = predicted == true_label

        probabilities = {}
        for i, cls in enumerate(classes):
            probabilities[cls] = round(all_probs[i], 4)

        # Copy original image
        dest_img = OUT_ALIENS / filename
        if not dest_img.exists():
            shutil.copy2(img_path, dest_img)

        # Default heatmap (layer4, predicted class) for backward compat
        heatmap_filename = f"{img_num:03d}.png"
        save_heatmap_gray(heatmap, OUT_HEATMAPS / heatmap_filename)

        # Full Grad-CAM: every (class × layer) combination
        image_tensor = TRANSFORM(image).unsqueeze(0).to(device)
        full_cams = compute_full_gradcam(model, image_tensor, num_classes)

        # Save and build manifest structure:
        # class_layers: { "Krythik": { "layer2": "path", "layer3": "path", "layer4": "path" }, ... }
        class_layers = {}
        for cls_idx in range(num_classes):
            cls_name = classes[cls_idx]
            class_layers[cls_name] = {}
            for layer_name in LAYER_NAMES:
                fname = f"{img_num:03d}_{cls_name.lower()}_{layer_name}.png"
                save_heatmap_gray(full_cams[cls_idx][layer_name], OUT_HEATMAPS / fname)
                class_layers[cls_name][layer_name] = f"heatmaps/{fname}"

        status = "OK" if is_correct else "WRONG"
        print(f"-> {predicted} ({confidence*100:.1f}%) [{status}]")

        manifest_images.append({
            "id": img_num,
            "filename": filename,
            "true_label": true_label,
            "predicted": predicted,
            "confidence": round(confidence, 4),
            "probabilities": probabilities,
            "is_correct": is_correct,
            "heatmap": f"heatmaps/{heatmap_filename}",
            "class_layers": class_layers,
        })

    manifest_images.sort(key=lambda x: x["id"])

    manifest_species = {}
    for cls in classes:
        info = species_info.get(cls, {})
        manifest_species[cls] = {
            "emoji": info.get("emoji", "?"),
            "color": info.get("color", "#6b7280"),
        }

    manifest = {
        "classes": classes,
        "species_info": manifest_species,
        "images": manifest_images,
    }

    manifest_path = OUT_ROOT / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    correct_count = sum(1 for img in manifest_images if img["is_correct"])
    print()
    print(f"[*] Done! Processed {len(manifest_images)} images.")
    print(f"    Correct: {correct_count}/{len(manifest_images)} ({correct_count/max(len(manifest_images),1)*100:.1f}%)")
    print(f"    Manifest: {manifest_path}")
    print(f"    Heatmaps: {OUT_HEATMAPS}")
    print(f"    Aliens:   {OUT_ALIENS}")


if __name__ == "__main__":
    main()
