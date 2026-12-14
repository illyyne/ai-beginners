import numpy as np
import cv2
import torch
from PIL import Image, ImageDraw, ImageFont


def _load_font(size):
    for path in [
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]:
        try:
            return ImageFont.truetype(path, size)
        except (IOError, OSError):
            continue
    return ImageFont.load_default()


def _load_fonts():
    return {
        'huge': _load_font(52),
        'title': _load_font(40),
        'large': _load_font(32),
        'med': _load_font(26),
        'small': _load_font(20),
    }


def _draw_gradient_header(draw, W, rgb_start, rgb_end, height=120):
    for y in range(height):
        alpha = y / height
        r = int(rgb_start[0] + (rgb_end[0] - rgb_start[0]) * alpha)
        g = int(rgb_start[1] + (rgb_end[1] - rgb_start[1]) * alpha)
        b = int(rgb_start[2] + (rgb_end[2] - rgb_start[2]) * alpha)
        draw.rectangle([(0, y), (W, y + 1)], fill=(r, g, b))


def _draw_progress_bar(draw, W, H, step, total, color, fonts):
    draw.rectangle([(100, H - 50), (W - 100, H - 30)], outline='#e5e7eb', width=2)
    progress_w = 100 + (step / total) * (W - 200)
    draw.rectangle([(100, H - 50), (progress_w, H - 30)], fill=color)
    draw.text((W // 2, H - 60), f"{step}/{total}", fill='#6b7280', font=fonts['small'], anchor="mm")


def _hex_to_rgb(hex_color):
    return tuple(int(hex_color[i:i + 2], 16) for i in (1, 3, 5))


def _value_to_color(val_str):
    val = float(val_str)
    normalized = (val + 2) / 4
    if normalized < 0.5:
        t = normalized * 2
        r = int(30 + (255 - 30) * t)
        g = int(144 + (255 - 144) * t)
        b = 255
        temp_emoji = "❄️"
    else:
        t = (normalized - 0.5) * 2
        r = 255
        g = int(255 - 100 * t)
        b = int(255 - 255 * t)
        temp_emoji = "\U0001f525" if t > 0.5 else "☀️"
    return (r, g, b), temp_emoji


ALL_KERNELS = [
    [['1', '0', '-1'], ['2', '0', '-2'], ['1', '0', '-1']],
    [['1', '2', '1'], ['0', '0', '0'], ['-1', '-2', '-1']],
    [['2', '1', '0'], ['1', '0', '-1'], ['0', '-1', '-2']],
    [['0', '-1', '0'], ['-1', '2', '-1'], ['0', '-1', '0']],
    [['-1', '-1', '-1'], ['-1', '2', '-1'], ['-1', '-1', '-1']],
    [['-2', '-1', '0'], ['-1', '1', '1'], ['0', '1', '2']],
]

KID_EXPLANATIONS = [
    "Le filtre cherche les lignes verticales | (debout)",
    "Le filtre cherche les lignes horizontales — (couchées)",
    "Le filtre trouve les diagonales / \\\\ (en biais)",
    "Le filtre détecte les coins ⌞⌟ (angles)",
    "Le filtre repère les contrastes forts (différences de couleur)",
    "Le filtre crée des effets de relief (3D)",
]

FILTER_NAMES = ["Bords Verticaux", "Bords Horizontaux", "Textures", "Coins", "Formes", "Patterns"]
FILTER_COLORS = ['#ec4899', '#f59e0b', '#8b5cf6', '#06b6d4', '#10b981', '#f43f5e']


def create_animation_frames(image, image_tensor, model, pred_class, metadata):
    frames = []
    W, H = 2400, 1000
    fonts = _load_fonts()

    img_np = image_tensor[0].cpu().detach().numpy().transpose(1, 2, 0)
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    img_np = np.clip(std * img_np + mean, 0, 1)
    img_np = (img_np * 255).astype(np.uint8)

    with torch.no_grad():
        layers = list(model.features.children())
        conv1_out = layers[0](image_tensor)
        features_out = model.features(image_tensor)
        pooled = model.avgpool(features_out)
        logits = model.classifier(torch.flatten(pooled, 1))
        probs = torch.nn.functional.softmax(logits, dim=1)[0]

    img_pil = Image.fromarray(img_np).resize((650, 650), Image.Resampling.LANCZOS)

    # --- FRAME 1: Input image ---
    frame1 = Image.new('RGB', (W, H), 'white')
    draw1 = ImageDraw.Draw(frame1)
    _draw_gradient_header(draw1, W, (79, 70, 229), (99, 102, 241))
    draw1.text((W // 2, 60), "ÉTAPE 1/10 • IMAGE D'ENTRÉE", fill='white', font=fonts['huge'], anchor="mm")

    for offset in range(15, 0, -2):
        draw1.rectangle([(775 - offset, 200 - offset), (1425 + offset, 850 + offset)],
                        outline=(0, 0, 0), width=2)
    frame1.paste(img_pil, (775, 200))
    draw1.rectangle([(770, 195), (1430, 855)], outline='#4f46e5', width=8)
    draw1.rectangle([(765, 190), (1435, 860)], outline='#6366f1', width=3)

    panel_x, panel_y = 150, 300
    for py in range(450):
        shade = int(255 * (0.95 + 0.05 * (py / 450)))
        draw1.rectangle([(panel_x, panel_y + py), (panel_x + 500, panel_y + py + 1)], fill=(shade, shade, shade))
    draw1.rectangle([(panel_x, panel_y), (panel_x + 500, panel_y + 450)], outline='#6366f1', width=4)
    draw1.text((panel_x + 250, panel_y + 80), "\U0001f4f8", font=fonts['huge'], anchor="mm")
    draw1.text((panel_x + 250, panel_y + 160), "IMAGE RGB", fill='#1f2937', font=fonts['title'], anchor="mm")
    draw1.text((panel_x + 250, panel_y + 240), "224 × 224 pixels", fill='#4b5563', font=fonts['large'], anchor="mm")
    draw1.text((panel_x + 250, panel_y + 300), "3 canaux (R, G, B)", fill='#4b5563', font=fonts['large'], anchor="mm")
    draw1.text((panel_x + 250, panel_y + 380), "⚡ Le voyage commence!", fill='#4f46e5', font=fonts['large'], anchor="mm")
    _draw_progress_bar(draw1, W, H, 1, 10, '#4f46e5', fonts)
    frames.append(frame1)

    # --- FRAME 2: RGB split ---
    frame2 = Image.new('RGB', (W, H), 'white')
    draw2 = ImageDraw.Draw(frame2)
    _draw_gradient_header(draw2, W, (79, 70, 229), (99, 102, 241))
    draw2.text((W // 2, 60), "ÉTAPE 2/10 • SÉPARATION RGB", fill='white', font=fonts['huge'], anchor="mm")

    img_display = img_pil.resize((450, 450), Image.Resampling.LANCZOS)
    frame2.paste(img_display, (250, 250))
    draw2.rectangle([(245, 245), (705, 705)], outline='#4f46e5', width=6)
    draw2.text((475, 730), "Original", fill='#1f2937', font=fonts['large'], anchor="mm")

    for i in range(5):
        draw2.text((850 + i * 15, 450), "→", fill=(79, 70, 229), font=fonts['huge'], anchor="mm")

    channels_data = [
        (img_np[:, :, 0], np.zeros_like(img_np[:, :, 0]), np.zeros_like(img_np[:, :, 0])),
        (np.zeros_like(img_np[:, :, 1]), img_np[:, :, 1], np.zeros_like(img_np[:, :, 1])),
        (np.zeros_like(img_np[:, :, 2]), np.zeros_like(img_np[:, :, 2]), img_np[:, :, 2]),
    ]
    colors_hex = ['#ef4444', '#10b981', '#3b82f6']
    labels = ['\U0001f534 ROUGE', '\U0001f7e2 VERT', '\U0001f535 BLEU']
    explanations = ['Tons rouges', 'Tons verts', 'Tons bleus']

    for i, (ch_data, color, label, expl) in enumerate(zip(channels_data, colors_hex, labels, explanations)):
        x, y = 1200, 220 + i * 220
        ch_img = np.stack(ch_data, axis=-1)
        ch_pil = Image.fromarray(ch_img).resize((220, 220), Image.Resampling.LANCZOS)
        frame2.paste(ch_pil, (x, y))
        draw2.rectangle([(x - 4, y - 4), (x + 224, y + 224)], outline=color, width=6)
        draw2.text((x + 110, y + 240), label, fill=color, font=fonts['large'], anchor="mm")
        draw2.text((x + 110, y + 270), expl, fill='#6b7280', font=fonts['small'], anchor="mm")

    _draw_progress_bar(draw2, W, H, 2, 10, '#4f46e5', fonts)
    frames.append(frame2)

    # --- FRAMES 3-8: Convolution filters ---
    conv1_np = conv1_out[0].cpu().numpy()
    positions = [(40, 40), (110, 40), (180, 110), (40, 180), (110, 180), (180, 180)]
    img_small = img_pil.resize((450, 450), Image.Resampling.LANCZOS)

    for filter_idx in range(6):
        frame = Image.new('RGB', (W, H), 'white')
        draw_f = ImageDraw.Draw(frame)

        color_main = FILTER_COLORS[filter_idx]
        rgb_main = _hex_to_rgb(color_main)
        rgb_start = tuple(int(c * 0.6) for c in rgb_main)
        _draw_gradient_header(draw_f, W, rgb_start, rgb_main)
        draw_f.text((W // 2, 60), f"ÉTAPE {filter_idx + 3}/10 • {FILTER_NAMES[filter_idx].upper()}",
                    fill='white', font=fonts['huge'], anchor="mm")

        frame.paste(img_small, (200, 250))
        draw_f.rectangle([(195, 245), (655, 705)], outline=color_main, width=6)
        draw_f.text((425, 730), "Entrée", fill='#6b7280', font=fonts['med'], anchor="mm")

        kx, ky = positions[filter_idx]
        px, py = 200 + int(kx * 1.8), 250 + int(ky * 1.8)
        for trail in range(3):
            offset = trail * 15
            draw_f.rectangle([(px - offset, py - offset), (px + 100 - offset, py + 100 - offset)],
                             outline=(245, 158, 11), width=3)
        draw_f.rectangle([(px, py), (px + 100, py + 100)], outline='#f59e0b', width=8)
        draw_f.text((px + 50, py + 110), "Kernel", fill='#f59e0b', font=fonts['small'], anchor="mm")

        # Pixel analysis panel
        zoom_x, zoom_y = 1850, 250
        draw_f.rectangle([(zoom_x - 10, zoom_y - 40), (zoom_x + 210, zoom_y - 10)],
                         fill='white', outline='#f59e0b', width=2)
        draw_f.text((zoom_x + 100, zoom_y - 25), "\U0001f50d Pixels analysés",
                    fill='#f59e0b', font=fonts['small'], anchor="mm")

        img_region = img_small.crop((int(kx * 1.8), int(ky * 1.8), int(kx * 1.8) + 100, int(ky * 1.8) + 100))
        img_region_resized = img_region.resize((150, 150), Image.Resampling.LANCZOS)
        img_gray = np.array(img_region_resized.convert('L'))

        for i in range(3):
            for j in range(3):
                cell_x, cell_y = zoom_x + j * 70, zoom_y + i * 70
                region_y1, region_y2 = i * 50, (i + 1) * 50
                region_x1, region_x2 = j * 50, (j + 1) * 50
                intensity = img_gray[region_y1:region_y2, region_x1:region_x2].mean()
                normalized = intensity / 255
                if normalized < 0.5:
                    t = normalized * 2
                    r, g, b = int(30 + 100 * t), int(60 + 150 * t), 255
                else:
                    t = (normalized - 0.5) * 2
                    r, g, b = 255, int(255 - 100 * t), int(50 - 50 * t)
                draw_f.rectangle([(cell_x, cell_y), (cell_x + 70, cell_y + 70)],
                                 fill=(r, g, b), outline='#374151', width=2)
                draw_f.text((cell_x + 35, cell_y + 35), f"{int(intensity)}",
                            fill='white' if normalized < 0.7 else 'black',
                            font=fonts['small'], anchor="mm")
        draw_f.text((zoom_x + 105, zoom_y + 220), "Valeurs pixel (0-255)",
                    fill='#6b7280', font=fonts['small'], anchor="mm")

        # Kernel grid
        op_x, op_y = 800, 350
        draw_f.rectangle([(op_x, op_y), (op_x + 300, op_y + 300)], fill='white', outline='#f59e0b', width=5)
        draw_f.text((op_x + 150, op_y - 50), "Kernel 3×3", fill='#f59e0b', font=fonts['title'], anchor="mm")
        draw_f.text((op_x + 150, op_y - 80), "\U0001f3a8 Filtre Coloré", fill='#6b7280', font=fonts['small'], anchor="mm")

        kernel_values = ALL_KERNELS[filter_idx]
        for i in range(3):
            for j in range(3):
                cx, cy = op_x + j * 100, op_y + i * 100
                val_str = kernel_values[i][j]
                bg_color, temp_emoji = _value_to_color(val_str)

                for grad_y in range(100):
                    a = grad_y / 100
                    shade_r = int(bg_color[0] * (0.85 + 0.15 * a))
                    shade_g = int(bg_color[1] * (0.85 + 0.15 * a))
                    shade_b = int(bg_color[2] * (0.85 + 0.15 * a))
                    draw_f.rectangle([(cx, cy + grad_y), (cx + 100, cy + grad_y + 1)],
                                     fill=(shade_r, shade_g, shade_b))

                draw_f.rectangle([(cx, cy), (cx + 100, cy + 100)], outline='#374151', width=3)
                draw_f.text((cx + 15, cy + 15), temp_emoji, font=fonts['small'], anchor="mm")
                val_color = '#1f2937' if val_str == '0' else 'white'
                draw_f.text((cx + 50, cy + 50), val_str, fill=val_color, font=fonts['title'], anchor="mm")

                label_map = {'2': "Fort+", '1': "Moyen+", '0': "Neutre", '-1': "Moyen-", '-2': "Fort-"}
                lbl = label_map.get(val_str, "")
                draw_f.text((cx + 50, cy + 80), lbl,
                            fill=val_color if val_str == '0' else 'white',
                            font=fonts['small'], anchor="mm")

        legend_x, legend_y = op_x, op_y + 320
        draw_f.rectangle([(legend_x, legend_y), (legend_x + 300, legend_y + 100)],
                         fill='#f9fafb', outline='#d1d5db', width=2)
        draw_f.text((legend_x + 150, legend_y + 15), "\U0001f393 Légende:", fill='#1f2937', font=fonts['small'], anchor="mm")
        draw_f.text((legend_x + 150, legend_y + 40), "\U0001f525 Rouge = Renforce", fill='#ef4444', font=fonts['small'], anchor="mm")
        draw_f.text((legend_x + 150, legend_y + 60), "⚪ Blanc = Neutre", fill='#6b7280', font=fonts['small'], anchor="mm")
        draw_f.text((legend_x + 150, legend_y + 80), "❄️ Bleu = Diminue", fill='#3b82f6', font=fonts['small'], anchor="mm")

        draw_f.text((1200, 450), "⊛", fill='#f59e0b', font=fonts['huge'], anchor="mm")
        draw_f.text((1200, 520), "=", fill='#6b7280', font=fonts['title'], anchor="mm")

        # Feature map output
        fmap = conv1_np[filter_idx * 2 % conv1_np.shape[0]]
        fmap = (fmap - fmap.min()) / (fmap.max() - fmap.min() + 1e-8)
        fmap = (fmap * 255).astype(np.uint8)
        fmap_colored = cv2.applyColorMap(fmap, cv2.COLORMAP_VIRIDIS)
        fmap_colored = cv2.cvtColor(fmap_colored, cv2.COLOR_BGR2RGB)
        fmap_pil = Image.fromarray(fmap_colored).resize((400, 400), Image.Resampling.LANCZOS)
        frame.paste(fmap_pil, (1400, 300))
        draw_f.rectangle([(1395, 295), (1805, 705)], outline=color_main, width=6)
        draw_f.text((1600, 730), "Feature Map", fill=color_main, font=fonts['large'], anchor="mm")

        # Kid explanation
        expl_y = H - 160
        draw_f.rectangle([(150, expl_y), (W - 150, expl_y + 120)], fill='#fef3c7', outline='#f59e0b', width=4)
        draw_f.text((220, expl_y + 60), "\U0001f476", font=fonts['huge'], anchor="mm")
        draw_f.text((380, expl_y + 35), "\U0001f4a1 Pour les enfants:", fill='#92400e', font=fonts['large'], anchor="lm")
        draw_f.text((380, expl_y + 80), KID_EXPLANATIONS[filter_idx], fill='#78350f', font=fonts['med'], anchor="lm")
        draw_f.text((1700, expl_y + 35), "\U0001f3a8 Code couleur:", fill='#92400e', font=fonts['large'], anchor="lm")
        draw_f.text((1700, expl_y + 80), "\U0001f525 Rouge=Fort • ⚪ Blanc=Moyen • ❄️ Bleu=Faible",
                    fill='#78350f', font=fonts['med'], anchor="lm")

        _draw_progress_bar(draw_f, W, H, filter_idx + 3, 10, color_main, fonts)
        frames.append(frame)

    # --- FRAME 9: Deep features ---
    frame9 = Image.new('RGB', (W, H), '#0f172a')
    draw9 = ImageDraw.Draw(frame9)
    draw9.rectangle([(0, 0), (W, 120)], fill='#1e293b')
    draw9.text((W // 2, 60), "ÉTAPE 9/10 • 512 FEATURES ABSTRAITES",
               fill='#60a5fa', font=fonts['huge'], anchor="mm")

    feat_np = features_out[0].cpu().numpy()
    grid_colors = ['#3b82f6', '#8b5cf6', '#ec4899', '#f59e0b', '#10b981', '#06b6d4']

    for i in range(36):
        fmap = feat_np[i]
        fmap = (fmap - fmap.min()) / (fmap.max() - fmap.min() + 1e-8)
        fmap_pil = Image.fromarray((fmap * 255).astype(np.uint8)).resize((130, 130), Image.Resampling.LANCZOS)
        x = 150 + (i % 6) * 150
        y = 200 + (i // 6) * 150
        glow_color = grid_colors[i % len(grid_colors)]
        rgb_glow = _hex_to_rgb(glow_color)
        for offset in range(6, 0, -1):
            draw9.rectangle([(x - offset, y - offset), (x + 130 + offset, y + 130 + offset)],
                            outline=rgb_glow, width=2)
        frame9.paste(fmap_pil, (x, y))
        draw9.rectangle([(x - 3, y - 3), (x + 133, y + 133)], outline=glow_color, width=3)

    panel_x = 1250
    draw9.rectangle([(panel_x, 250), (panel_x + 800, 700)], fill='#1e293b', outline='#60a5fa', width=5)
    draw9.text((panel_x + 400, 330), "\U0001f9e9", font=fonts['huge'], anchor="mm")
    draw9.text((panel_x + 400, 420), "ABSTRACTION", fill='#60a5fa', font=fonts['title'], anchor="mm")
    draw9.text((panel_x + 400, 480), "MAXIMALE", fill='#60a5fa', font=fonts['title'], anchor="mm")
    draw9.text((panel_x + 400, 560), "512 features × 7×7", fill='#cbd5e1', font=fonts['large'], anchor="mm")
    draw9.text((panel_x + 400, 620), "= 25,088 valeurs", fill='#4ade80', font=fonts['large'], anchor="mm")

    draw9.rectangle([(100, H - 50), (2100, H - 30)], outline='#60a5fa', width=2)
    draw9.rectangle([(100, H - 50), (1900, H - 30)], fill='#60a5fa')
    draw9.text((W // 2, H - 60), "9/10", fill='#cbd5e1', font=fonts['small'], anchor="mm")
    frames.append(frame9)

    # --- FRAME 10: Final prediction ---
    frame10 = Image.new('RGB', (W, H), 'white')
    draw10 = ImageDraw.Draw(frame10)
    _draw_gradient_header(draw10, W, (5, 150, 105), (16, 185, 129))
    draw10.text((W // 2, 60), "\U0001f3af ÉTAPE 10/10 • PRÉDICTION FINALE",
                fill='white', font=fonts['huge'], anchor="mm")

    classes = metadata['classes']
    colors_map = {'Krythik': '#10b981', 'Abyssal': '#3b82f6', 'Anthroide': '#8b5cf6', 'Fluffony': '#f59e0b'}
    emojis = {'Krythik': '\U0001f98e', 'Abyssal': '\U0001f419', 'Anthroide': '\U0001f916', 'Fluffony': '☁️'}

    for i, (cls, prob) in enumerate(zip(classes, probs.cpu().numpy())):
        y = 220 + i * 140
        bar_w = int(prob * 1500)
        color = colors_map.get(cls, '#6b7280')
        rgb = _hex_to_rgb(color)

        for bx in range(bar_w):
            shade = 0.5 + 0.5 * (bx / max(bar_w, 1))
            bar_color = tuple(int(c * shade) for c in rgb)
            draw10.rectangle([(400 + bx, y), (401 + bx, y + 90)], fill=bar_color)
        draw10.rectangle([(400, y), (400 + bar_w, y + 90)], outline=color, width=6)

        draw10.text((120, y + 45), emojis.get(cls, '?'), font=fonts['huge'], anchor="mm")
        draw10.text((250, y + 45), cls, fill='#1f2937', font=fonts['title'], anchor="mm")
        draw10.text((1950, y + 45), f"{prob * 100:.1f}%", fill=color, font=fonts['title'], anchor="mm")

        if i == pred_class:
            draw10.rectangle([(395, y - 5), (405 + bar_w, y + 95)], outline='#fbbf24', width=10)
            draw10.rectangle([(390, y - 10), (410 + bar_w, y + 100)], outline='#fcd34d', width=3)
            draw10.text((400 + bar_w + 80, y + 45), "\U0001f451", font=fonts['huge'], anchor="mm")
            draw10.text((2100, y + 45), "GAGNANT!", fill='#f59e0b', font=fonts['large'], anchor="mm")

    predicted_species = classes[pred_class]
    msg_y = H - 130
    for py in range(90):
        shade = int(255 * (0.95 - 0.15 * (py / 90)))
        draw10.rectangle([(200, msg_y + py), (2000, msg_y + py + 1)], fill=(shade, shade, 200))
    draw10.rectangle([(200, msg_y), (2000, msg_y + 90)], outline='#f59e0b', width=6)
    draw10.text(
        (W // 2, msg_y + 45),
        f"\U0001f389 C'EST UN {emojis.get(predicted_species, '')} {predicted_species.upper()} ! "
        f"Confiance: {probs[pred_class].item() * 100:.1f}%",
        fill='#92400e', font=fonts['title'], anchor="mm",
    )

    draw10.rectangle([(100, H - 50), (2100, H - 30)], outline='#10b981', width=2)
    draw10.rectangle([(100, H - 50), (2100, H - 30)], fill='#10b981')
    draw10.text((W // 2, H - 60), "10/10 ✓", fill='#6b7280', font=fonts['small'], anchor="mm")
    frames.append(frame10)

    return frames
