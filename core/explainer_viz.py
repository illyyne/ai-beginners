import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from core.gradcam import compute_gradcam
from core.explainer_model import device


def get_species_info():
    return {
        'Krythik': {'emoji': '\U0001f98e', 'color': '#10b981'},
        'Abyssal': {'emoji': '\U0001f419', 'color': '#3b82f6'},
        'Anthroide': {'emoji': '\U0001f916', 'color': '#8b5cf6'},
        'Fluffony': {'emoji': '☁️', 'color': '#f59e0b'},
    }


def _to_rgb_numpy(image):
    image_np = np.array(image)
    if len(image_np.shape) == 2:
        image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2RGB)
    elif image_np.shape[2] == 4:
        image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2RGB)
    return image_np


def create_heatmap_visualizations(image, heatmap, predicted_class, metadata):
    image_np = _to_rgb_numpy(image)
    height, width = image_np.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (width, height))
    visualizations = []

    # 1. Classic overlay
    heatmap_colored = cv2.applyColorMap((heatmap_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    overlay_classic = cv2.addWeighted(image_np, 0.5, heatmap_colored, 0.5, 0)
    visualizations.append(("Overlay Classique", Image.fromarray(overlay_classic)))

    # 2. Intensity map
    intensity_map = (heatmap_resized * 255).astype(np.uint8)
    intensity_colored = cv2.applyColorMap(intensity_map, cv2.COLORMAP_TURBO)
    intensity_colored = cv2.cvtColor(intensity_colored, cv2.COLOR_BGR2RGB)
    visualizations.append(("Carte d'Intensité", Image.fromarray(intensity_colored)))

    # 3. Contour map
    contour_img = image_np.copy()
    for threshold in [0.3, 0.5, 0.7, 0.9]:
        contour = (heatmap_resized > threshold).astype(np.uint8) * 255
        contours, _ = cv2.findContours(contour, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if threshold > 0.7:
            color = (255, 0, 0)
        elif threshold > 0.5:
            color = (255, 165, 0)
        else:
            color = (255, 255, 0)
        cv2.drawContours(contour_img, contours, -1, color, 2)
    visualizations.append(("Contours de Décision", Image.fromarray(contour_img)))

    # 4. Highlighted regions
    mask = (heatmap_resized > 0.5).astype(np.uint8)
    mask_3d = np.stack([mask] * 3, axis=-1)
    highlighted = image_np * mask_3d
    highlighted_tinted = highlighted.copy()
    highlighted_tinted[:, :, 0] = np.clip(highlighted_tinted[:, :, 0] + mask * 50, 0, 255)
    visualizations.append(("Régions Importantes", Image.fromarray(highlighted_tinted)))

    # 5. Adaptive overlay
    alpha_channel = (heatmap_resized * 0.7).astype(np.float32)
    overlay_alpha = image_np.copy().astype(np.float32)
    for i in range(3):
        overlay_alpha[:, :, i] = (
            image_np[:, :, i] * (1 - alpha_channel)
            + heatmap_colored[:, :, i] * alpha_channel
        )
    overlay_alpha = np.clip(overlay_alpha, 0, 255).astype(np.uint8)
    visualizations.append(("Overlay Adaptatif", Image.fromarray(overlay_alpha)))

    # 6. Focus map
    blurred = cv2.GaussianBlur(image_np, (21, 21), 0)
    focus_mask = heatmap_resized[:, :, np.newaxis]
    focus_img = (image_np * focus_mask + blurred * (1 - focus_mask)).astype(np.uint8)
    visualizations.append(("Focus Intelligent", Image.fromarray(focus_img)))

    return visualizations


def overlay_heatmap(image, heatmap, alpha=0.5):
    image_np = _to_rgb_numpy(image)
    height, width = image_np.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (width, height))
    heatmap_colored = cv2.applyColorMap((heatmap_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    image_np = image_np.astype(np.uint8)
    heatmap_colored = heatmap_colored.astype(np.uint8)
    if image_np.shape != heatmap_colored.shape:
        heatmap_colored = cv2.resize(heatmap_colored, (width, height))
    overlayed = cv2.addWeighted(image_np, 1 - alpha, heatmap_colored, alpha, 0)
    return Image.fromarray(overlayed)


def create_heatmap_comparison_figure(image, visualizations, predicted_class, true_class, confidence, metadata):
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    species_info = get_species_info()
    emoji_pred = species_info[predicted_class]['emoji']
    emoji_true = species_info[true_class]['emoji']

    fig.suptitle(
        f'Analyse Grad-CAM Avancée\n{emoji_true} Vrai: {true_class} → {emoji_pred} Prédit: {predicted_class} ({confidence*100:.1f}%)',
        fontsize=20, fontweight='bold', y=0.98,
    )

    ax_orig = fig.add_subplot(gs[0:2, 0])
    ax_orig.imshow(image)
    ax_orig.set_title('\U0001f4f8 Image Originale', fontsize=16, fontweight='bold', pad=10)
    ax_orig.axis('off')
    ax_orig.add_patch(plt.Rectangle((0, 0), image.width - 1, image.height - 1,
                                     fill=False, edgecolor='#3b82f6', linewidth=4))

    positions = [(0, 1), (0, 2), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
    colors = ['#ef4444', '#f59e0b', '#10b981', '#3b82f6', '#8b5cf6', '#ec4899']

    for idx, ((title, vis_img), pos) in enumerate(zip(visualizations, positions)):
        ax = fig.add_subplot(gs[pos[0], pos[1]])
        ax.imshow(vis_img)
        ax.set_title(title, fontsize=14, fontweight='bold', pad=8)
        ax.axis('off')
        ax.add_patch(plt.Rectangle((0, 0), vis_img.width - 1, vis_img.height - 1,
                                   fill=False, edgecolor=colors[idx % len(colors)], linewidth=3))

    legend_ax = fig.add_subplot(gs[2, 0])
    legend_ax.axis('off')
    legend_text = (
        "\U0001f534 Rouge: Zones critiques (>70%)\n"
        "\U0001f7e0 Orange: Zones importantes (>50%)\n"
        "\U0001f7e1 Jaune: Zones secondaires (>30%)\n\n"
        "\U0001f4a1 Plus la zone est rouge/chaude,\n"
        "   plus elle influence la décision"
    )
    legend_ax.text(0.5, 0.5, legend_text, transform=legend_ax.transAxes,
                   fontsize=12, verticalalignment='center', horizontalalignment='center',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    return fig


def classify_image(model, image, metadata):
    if image.mode != 'RGB':
        image = image.convert('RGB')

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs, _ = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)[0]
        pred_class = torch.argmax(probabilities).item()
        confidence = probabilities[pred_class].item()

    all_probs = [probabilities[i].item() for i in range(len(metadata['classes']))]
    heatmap = compute_gradcam(model, image_tensor, pred_class)

    return pred_class, confidence, all_probs, heatmap


def load_random_images(images_dir='images/aliens', csv_path='images/class/classification.csv',
                       num=12, filter_type='all', model=None, metadata=None):
    images_dir = Path(images_dir)
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return []

    df = pd.read_csv(csv_path)

    if filter_type in ('correct', 'wrong') and model is not None and metadata is not None:
        all_images = []
        for _, row in df.iterrows():
            img_num = str(row['Image']).zfill(3)
            for ext in ['.jpg', '.jpeg', '.png', '.webp']:
                img_path = images_dir / f"{img_num}{ext}"
                if img_path.exists():
                    all_images.append({'path': str(img_path), 'label': row['Label'], 'number': row['Image']})
                    break

        filtered_images = []
        tfm = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        for img_data in all_images:
            try:
                img = Image.open(img_data['path']).convert('RGB')
                tensor = tfm(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    outputs, _ = model(tensor)
                    predicted = metadata['classes'][torch.argmax(outputs, dim=1).item()]
                is_correct = predicted == img_data['label']
                if (filter_type == 'correct' and is_correct) or (filter_type == 'wrong' and not is_correct):
                    filtered_images.append(img_data)
            except Exception:
                continue

        if filtered_images:
            indices = np.random.choice(len(filtered_images), min(num, len(filtered_images)), replace=False)
            return [filtered_images[i] for i in indices]
        return []

    samples = df.sample(min(num, len(df)))
    image_data = []
    for _, row in samples.iterrows():
        img_num = str(row['Image']).zfill(3)
        for ext in ['.jpg', '.jpeg', '.png', '.webp']:
            img_path = images_dir / f"{img_num}{ext}"
            if img_path.exists():
                image_data.append({'path': str(img_path), 'label': row['Label'], 'number': row['Image']})
                break
    return image_data
