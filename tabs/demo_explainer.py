import gradio as gr
import numpy as np
from PIL import Image
from pathlib import Path
import pandas as pd
import cv2


_model_cache = {}

SPECIES_INFO = {
    'Krythik': {'emoji': '\U0001f98e', 'color': '#10b981', 'bg': '#d1fae5'},
    'Abyssal': {'emoji': '\U0001f419', 'color': '#3b82f6', 'bg': '#dbeafe'},
    'Anthroide': {'emoji': '\U0001f916', 'color': '#8b5cf6', 'bg': '#ede9fe'},
    'Fluffony': {'emoji': '☁️', 'color': '#f59e0b', 'bg': '#fef3c7'},
}


def _load_model():
    if 'model' not in _model_cache:
        from core.explainer_model import load_model
        m, md = load_model(models_dir=str(Path(__file__).parent.parent / "models"))
        _model_cache['model'] = m
        _model_cache['metadata'] = md
    return _model_cache['model'], _model_cache['metadata']


def _get_all_images():
    base = Path(__file__).parent.parent
    images_dir = base / "images" / "aliens"
    csv_path = base / "images" / "class" / "classification.csv"
    if not csv_path.exists() or not images_dir.exists():
        return []
    df = pd.read_csv(csv_path)
    results = []
    for _, row in df.iterrows():
        img_num = str(row['Image']).zfill(3)
        img_path = images_dir / f"{img_num}.png"
        if img_path.exists():
            results.append({'path': str(img_path), 'label': row['Label'], 'number': int(row['Image'])})
    return results


def _classify_all():
    if 'classifications' in _model_cache:
        return _model_cache['classifications']

    model, metadata = _load_model()
    from core.explainer_viz import classify_image

    all_images = _get_all_images()
    classifications = []
    for img_data in all_images:
        try:
            img = Image.open(img_data['path']).convert('RGB')
            pred_class, confidence, all_probs, _ = classify_image(model, img, metadata)
            predicted = metadata['classes'][pred_class]
            is_correct = predicted == img_data['label']
            classifications.append({
                **img_data,
                'predicted': predicted,
                'confidence': confidence,
                'is_correct': is_correct,
                'pred_class': pred_class,
                'all_probs': all_probs,
            })
        except Exception:
            continue
    _model_cache['classifications'] = classifications
    return classifications


def _build_gallery(image_list):
    gallery = []
    for d in image_list:
        sp = SPECIES_INFO.get(d['label'], {})
        gallery.append((d['path'], f"{sp.get('emoji', '')} #{d['number']} {d['label']}"))
    return gallery


def _make_prediction_html(predicted, confidence, true_label, all_probs, classes):
    sp = SPECIES_INFO.get(predicted, {})
    sp_true = SPECIES_INFO.get(true_label, {})
    is_correct = predicted == true_label
    border_color = '#10b981' if is_correct else '#ef4444'
    status_bg = '#d1fae5' if is_correct else '#fee2e2'
    status_text = 'CORRECT' if is_correct else 'INCORRECT'
    status_icon = '&#10004;' if is_correct else '&#10008;'

    html = f"""
    <div style="border: 3px solid {border_color}; border-radius: 16px; padding: 20px;
                background: linear-gradient(135deg, {status_bg}, white); margin-bottom: 16px;">
      <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;">
        <div style="text-align: center; flex: 1; min-width: 120px;">
          <div style="font-size: 2.2em;">{sp.get('emoji', '')}</div>
          <div style="font-size: 1.1em; font-weight: bold; color: {sp.get('color', '#333')};">
            {predicted}
          </div>
          <div style="font-size: 1.8em; font-weight: bold; color: #f59e0b;">{confidence*100:.1f}%</div>
          <div style="color: #888; font-size: 0.8em;">Confiance</div>
        </div>
        <div style="text-align: center; flex: 0;">
          <div style="font-size: 1.8em; padding: 8px 16px; border-radius: 12px;
                      background: {status_bg}; border: 2px solid {border_color};">
            {status_icon} {status_text}
          </div>
        </div>
        <div style="text-align: center; flex: 1; min-width: 120px;">
          <div style="font-size: 2.2em;">{sp_true.get('emoji', '')}</div>
          <div style="font-size: 1.1em; font-weight: bold; color: {sp_true.get('color', '#333')};">
            {true_label}
          </div>
          <div style="color: #888; font-size: 0.8em;">Vraie espece</div>
        </div>
      </div>
    </div>
    """

    html += '<div style="margin-top: 10px;">'
    for cls, prob in zip(classes, all_probs):
        s = SPECIES_INFO.get(cls, {})
        bar_pct = int(prob * 100)
        is_pred = cls == predicted
        border = f"3px solid {s.get('color', '#ccc')}" if is_pred else "1px solid #e5e7eb"
        html += f"""
        <div style="margin: 5px 0; padding: 8px 12px; border-radius: 10px;
                    border: {border}; background: white;">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 3px;">
            <span style="font-weight: 600;">{s.get('emoji', '')} {cls}</span>
            <span style="font-weight: bold; color: {s.get('color', '#333')};">{prob*100:.1f}%</span>
          </div>
          <div style="width: 100%; height: 8px; background: #f3f4f6; border-radius: 4px; overflow: hidden;">
            <div style="width: {bar_pct}%; height: 100%; background: {s.get('color', '#ccc')};
                        border-radius: 4px;"></div>
          </div>
        </div>
        """
    html += '</div>'
    return html


def _make_stats_html(heatmap):
    max_act = heatmap.max()
    mean_act = heatmap.mean()
    important = (heatmap > 0.5).sum() / heatmap.size * 100
    critical = (heatmap > 0.7).sum() / heatmap.size * 100

    def _metric(label, value, color, icon):
        return f"""
        <div style="text-align: center; flex: 1; padding: 12px; background: white;
                    border-radius: 12px; border: 2px solid {color}20; min-width: 90px;
                    box-shadow: 0 2px 8px {color}15;">
          <div style="font-size: 0.9em; color: #9ca3af; margin-bottom: 4px;">{icon}</div>
          <div style="font-size: 1.4em; font-weight: bold; color: {color};">{value}</div>
          <div style="font-size: 0.75em; color: #6b7280; margin-top: 2px;">{label}</div>
        </div>
        """
    return f"""
    <div style="display: flex; gap: 8px; flex-wrap: wrap; margin: 10px 0;">
      {_metric("Activation Max", f"{max_act:.3f}", "#ef4444", "&#9650;")}
      {_metric("Activation Moy.", f"{mean_act:.3f}", "#f59e0b", "&#9644;")}
      {_metric("Pixels Importants", f"{important:.1f}%", "#3b82f6", "&#9632;")}
      {_metric("Pixels Critiques", f"{critical:.1f}%", "#8b5cf6", "&#9733;")}
    </div>
    """


def _analyze_image(evt: gr.SelectData, current_images):
    if not current_images or evt.index >= len(current_images):
        return [None] * 10

    img_data = current_images[evt.index]
    image = Image.open(img_data['path']).convert('RGB')

    model, metadata = _load_model()
    from core.explainer_viz import classify_image, create_heatmap_visualizations

    pred_class, confidence, all_probs, heatmap = classify_image(model, image, metadata)
    predicted = metadata['classes'][pred_class]

    pred_html = _make_prediction_html(predicted, confidence, img_data['label'], all_probs, metadata['classes'])
    stats_html = _make_stats_html(heatmap)

    vizs = create_heatmap_visualizations(image, heatmap, predicted, metadata)
    viz_dict = {title: img for title, img in vizs}

    return (
        image,
        pred_html,
        stats_html,
        viz_dict.get("Overlay Classique"),
        viz_dict.get("Carte d'Intensité"),
        viz_dict.get("Contours de Décision"),
        viz_dict.get("Régions Importantes"),
        viz_dict.get("Overlay Adaptatif"),
        viz_dict.get("Focus Intelligent"),
        heatmap,
    )


def _apply_threshold(original_img, heatmap_state, threshold):
    if heatmap_state is None or original_img is None:
        return None
    image_np = np.array(original_img)
    h, w = image_np.shape[:2]
    heatmap_resized = cv2.resize(heatmap_state, (w, h))
    mask = (heatmap_resized > threshold).astype(np.uint8)
    mask_3d = np.stack([mask] * 3, axis=-1)
    return Image.fromarray(image_np * mask_3d)


def _apply_overlay_strength(original_img, heatmap_state, strength):
    if heatmap_state is None or original_img is None:
        return None
    from core.explainer_viz import overlay_heatmap
    return overlay_heatmap(original_img, heatmap_state, alpha=strength)


def _analyze_for_animation(evt: gr.SelectData, current_images):
    if not current_images or evt.index >= len(current_images):
        return [], ""

    img_data = current_images[evt.index]
    image = Image.open(img_data['path']).convert('RGB')

    model, metadata = _load_model()
    from core.explainer_viz import classify_image
    from core.explainer_animation import create_animation_frames
    from torchvision import transforms
    from core.explainer_model import device

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    image_tensor = transform(image).unsqueeze(0).to(device)

    pred_class, confidence, _, _ = classify_image(model, image, metadata)
    predicted = metadata['classes'][pred_class]

    frames = create_animation_frames(image, image_tensor, model, pred_class, metadata)
    sp = SPECIES_INFO.get(predicted, {})
    info = (
        f"<div style='padding: 16px; background: linear-gradient(135deg, {sp.get('bg', '#f3f4f6')}, white); "
        f"border-radius: 12px; border-left: 5px solid {sp.get('color', '#ccc')}; text-align: center; "
        f"box-shadow: 0 2px 8px rgba(0,0,0,0.1);'>"
        f"<span style='font-size: 1.8em;'>{sp.get('emoji', '')}</span> "
        f"<strong style='font-size: 1.2em;'>{predicted}</strong> "
        f"<span style='color: #f59e0b; font-weight: bold;'>({confidence*100:.1f}%)</span>"
        f"<br><small style='color: #6b7280;'>Utilisez le slider pour explorer les 10 etapes du CNN</small>"
        f"</div>"
    )
    return frames, info


def _show_frame(frames_state, frame_idx):
    if not frames_state or frame_idx is None:
        return None, "Selectionnez une image pour commencer"
    idx = int(frame_idx)
    idx = max(0, min(idx, len(frames_state) - 1))
    step_names = [
        "Image d'entree", "Separation RGB",
        "Filtre: Bords Verticaux", "Filtre: Bords Horizontaux",
        "Filtre: Textures", "Filtre: Coins",
        "Filtre: Formes", "Filtre: Patterns",
        "Features Abstraites", "Prediction Finale"
    ]
    name = step_names[idx] if idx < len(step_names) else ""
    return frames_state[idx], f"**Etape {idx + 1} / {len(frames_state)}** — {name}"


def _build_error_analysis():
    classifications = _classify_all()
    if not classifications:
        return "<p>Aucune classification disponible</p>", [], {}

    total = len(classifications)
    correct = sum(1 for c in classifications if c['is_correct'])
    wrong = total - correct
    accuracy = correct / total * 100 if total > 0 else 0

    per_species = {}
    for c in classifications:
        label = c['label']
        if label not in per_species:
            per_species[label] = {'total': 0, 'correct': 0}
        per_species[label]['total'] += 1
        if c['is_correct']:
            per_species[label]['correct'] += 1

    html = f"""
    <div style="display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 20px;">
      <div style="flex: 1; min-width: 140px; padding: 20px; border-radius: 16px;
                  background: linear-gradient(135deg, #dbeafe, white);
                  border: 2px solid #3b82f6; text-align: center;">
        <div style="font-size: 2.5em; font-weight: bold; color: #1d4ed8;">{total}</div>
        <div style="color: #3b82f6;">Images totales</div>
      </div>
      <div style="flex: 1; min-width: 140px; padding: 20px; border-radius: 16px;
                  background: linear-gradient(135deg, #d1fae5, white);
                  border: 2px solid #10b981; text-align: center;">
        <div style="font-size: 2.5em; font-weight: bold; color: #059669;">{correct}</div>
        <div style="color: #10b981;">Correctes</div>
      </div>
      <div style="flex: 1; min-width: 140px; padding: 20px; border-radius: 16px;
                  background: linear-gradient(135deg, #fee2e2, white);
                  border: 2px solid #ef4444; text-align: center;">
        <div style="font-size: 2.5em; font-weight: bold; color: #dc2626;">{wrong}</div>
        <div style="color: #ef4444;">Erreurs</div>
      </div>
      <div style="flex: 1; min-width: 140px; padding: 20px; border-radius: 16px;
                  background: linear-gradient(135deg, #fef3c7, white);
                  border: 2px solid #f59e0b; text-align: center;">
        <div style="font-size: 2.5em; font-weight: bold; color: #d97706;">{accuracy:.1f}%</div>
        <div style="color: #f59e0b;">Precision</div>
      </div>
    </div>
    """

    html += '<div style="margin-top: 16px;">'
    for species, stats in sorted(per_species.items()):
        sp = SPECIES_INFO.get(species, {})
        sp_acc = stats['correct'] / stats['total'] * 100 if stats['total'] > 0 else 0
        bar_pct = int(sp_acc)
        html += f"""
        <div style="margin: 10px 0; padding: 14px; border-radius: 12px;
                    border: 2px solid {sp.get('color', '#ccc')}; background: white;">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
            <span style="font-weight: bold; font-size: 1.1em;">
              {sp.get('emoji', '')} {species}
            </span>
            <span style="color: #6b7280;">
              {stats['correct']}/{stats['total']} correctes
              <strong style="color: {sp.get('color', '#333')}; margin-left: 8px;">{sp_acc:.1f}%</strong>
            </span>
          </div>
          <div style="width: 100%; height: 10px; background: #f3f4f6; border-radius: 5px; overflow: hidden;">
            <div style="width: {bar_pct}%; height: 100%; background: {sp.get('color', '#ccc')};
                        border-radius: 5px;"></div>
          </div>
        </div>
        """
    html += '</div>'

    errors = [c for c in classifications if not c['is_correct']]
    error_gallery = []
    for e in errors:
        sp_true = SPECIES_INFO.get(e['label'], {})
        sp_pred = SPECIES_INFO.get(e['predicted'], {})
        caption = f"{sp_true.get('emoji', '')} {e['label']} -> {sp_pred.get('emoji', '')} {e['predicted']}"
        error_gallery.append((e['path'], caption))

    return html, error_gallery, errors


def _analyze_error(evt: gr.SelectData, error_list):
    if not error_list or evt.index >= len(error_list):
        return None, ""
    err = error_list[evt.index]
    image = Image.open(err['path']).convert('RGB')

    model, metadata = _load_model()
    from core.explainer_viz import classify_image, create_heatmap_visualizations

    pred_class, confidence, all_probs, heatmap = classify_image(model, image, metadata)
    predicted = metadata['classes'][pred_class]

    vizs = create_heatmap_visualizations(image, heatmap, predicted, metadata)
    overlay = dict(vizs).get("Overlay Classique")

    sp_true = SPECIES_INFO.get(err['label'], {})
    sp_pred = SPECIES_INFO.get(predicted, {})
    html = f"""
    <div style="border: 3px solid #ef4444; border-radius: 16px; padding: 16px;
                background: linear-gradient(135deg, #fee2e2, white);">
      <div style="text-align: center; margin-bottom: 12px;">
        <span style="font-size: 1.5em; padding: 6px 20px; border-radius: 10px;
                     background: #fee2e2; border: 2px solid #ef4444;">
          &#10008; ERREUR DE CLASSIFICATION
        </span>
      </div>
      <div style="display: flex; justify-content: space-around; flex-wrap: wrap; gap: 10px;">
        <div style="text-align: center;">
          <div style="font-size: 2em;">{sp_true.get('emoji', '')}</div>
          <div style="font-weight: bold; color: {sp_true.get('color', '#333')};">{err['label']}</div>
          <div style="color: #888; font-size: 0.85em;">Vraie espece</div>
        </div>
        <div style="font-size: 2em; color: #ef4444; align-self: center;">&#8594;</div>
        <div style="text-align: center;">
          <div style="font-size: 2em;">{sp_pred.get('emoji', '')}</div>
          <div style="font-weight: bold; color: {sp_pred.get('color', '#333')};">{predicted}</div>
          <div style="color: #888; font-size: 0.85em;">Predit ({confidence*100:.1f}%)</div>
        </div>
      </div>
      <div style="margin-top: 12px;">
    """
    for cls, prob in zip(metadata['classes'], all_probs):
        s = SPECIES_INFO.get(cls, {})
        bar_pct = int(prob * 100)
        html += f"""
        <div style="margin: 4px 0; padding: 6px 10px; border-radius: 8px; background: white;
                    border: 1px solid #e5e7eb;">
          <div style="display: flex; justify-content: space-between; margin-bottom: 2px;">
            <span>{s.get('emoji', '')} {cls}</span>
            <span style="font-weight: bold; color: {s.get('color', '#333')};">{prob*100:.1f}%</span>
          </div>
          <div style="width: 100%; height: 6px; background: #f3f4f6; border-radius: 3px; overflow: hidden;">
            <div style="width: {bar_pct}%; height: 100%; background: {s.get('color', '#ccc')};
                        border-radius: 3px;"></div>
          </div>
        </div>
        """
    html += '</div></div>'
    return overlay, html


def build():
    gr.HTML("""
    <style>
    .explainer-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 24px; border-radius: 16px; color: white; text-align: center;
        margin-bottom: 20px; box-shadow: 0 8px 30px rgba(102, 126, 234, 0.3);
    }
    .explainer-header h2 { margin: 0; color: white !important; font-size: 1.8em; }
    .explainer-header p { margin: 8px 0 0; opacity: 0.9; }
    .species-row { display: flex; gap: 10px; justify-content: center; flex-wrap: wrap; margin: 12px 0; }
    .species-badge {
        padding: 6px 14px; border-radius: 20px; font-size: 0.9em;
        font-weight: 600; display: inline-flex; align-items: center; gap: 6px;
    }
    </style>
    <div class="explainer-header">
      <h2>Classificateur IA d'Especes Aliens</h2>
      <p>Exploration interactive du fonctionnement d'un reseau de neurones convolutif (CNN)</p>
      <div class="species-row">
        <span class="species-badge" style="background: #d1fae5; color: #065f46;">\U0001f98e Krythik</span>
        <span class="species-badge" style="background: #dbeafe; color: #1e40af;">\U0001f419 Abyssal</span>
        <span class="species-badge" style="background: #ede9fe; color: #5b21b6;">\U0001f916 Anthroide</span>
        <span class="species-badge" style="background: #fef3c7; color: #92400e;">☁️ Fluffony</span>
      </div>
    </div>
    """)

    initial_images = _get_all_images()[:40]

    with gr.Tabs():
        # ==================== TAB 1: Classification & Grad-CAM ====================
        with gr.Tab("Classification & Grad-CAM"):
            current_images = gr.State(initial_images)

            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("#### Galerie d'images")
                    with gr.Row():
                        btn_all = gr.Button("Toutes", size="sm", variant="primary")
                        btn_correct = gr.Button("Correctes", size="sm", variant="secondary")
                        btn_wrong = gr.Button("Erreurs", size="sm", variant="stop")

                    gallery = gr.Gallery(
                        value=_build_gallery(initial_images),
                        label="Selectionnez une image",
                        columns=4, height=450, allow_preview=False,
                    )

                with gr.Column(scale=1):
                    original_img = gr.Image(label="Image selectionnee", height=220)
                    pred_html = gr.HTML("")
                    stats_html = gr.HTML("")

            gr.Markdown("---")
            gr.Markdown("### Visualisations Grad-CAM")
            gr.HTML("""
            <div style="padding: 12px; background: #f0f9ff; border-radius: 10px;
                        border-left: 4px solid #3b82f6; margin-bottom: 12px;">
              <strong>Grad-CAM</strong> (Gradient-weighted Class Activation Mapping) montre quelles
              parties de l'image influencent le plus la decision du reseau de neurones.
              Les zones chaudes (rouge/jaune) sont celles que le modele regarde le plus.
            </div>
            """)

            with gr.Row():
                viz_overlay = gr.Image(label="Overlay Classique")
                viz_intensity = gr.Image(label="Carte d'Intensite")
                viz_contours = gr.Image(label="Contours de Decision")
            with gr.Row():
                viz_regions = gr.Image(label="Regions Importantes")
                viz_adaptive = gr.Image(label="Overlay Adaptatif")
                viz_focus = gr.Image(label="Focus Intelligent")

            heatmap_state = gr.State(None)

            gr.Markdown("---")
            gr.Markdown("### Controles avances")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("**Seuil de detection**")
                    gr.HTML("""
                    <div style="padding: 8px; background: #fffbeb; border-radius: 8px;
                                border: 1px solid #fcd34d; font-size: 0.85em;">
                      Ajustez le seuil pour ne voir que les zones avec une activation superieure.
                    </div>
                    """)
                    threshold_slider = gr.Slider(
                        minimum=0.0, maximum=1.0, value=0.5, step=0.05,
                        label="Seuil"
                    )
                    threshold_img = gr.Image(label="Masque binaire")
                with gr.Column():
                    gr.Markdown("**Force de l'overlay**")
                    gr.HTML("""
                    <div style="padding: 8px; background: #f0fdf4; border-radius: 8px;
                                border: 1px solid #86efac; font-size: 0.85em;">
                      Ajustez la transparence de la heatmap superposee sur l'image originale.
                    </div>
                    """)
                    overlay_slider = gr.Slider(
                        minimum=0.0, maximum=1.0, value=0.5, step=0.05,
                        label="Force"
                    )
                    overlay_img = gr.Image(label="Overlay personnalise")

            gr.HTML("""
            <div style="padding: 10px; background: #fafafa; border-radius: 8px;
                        border: 1px solid #e5e7eb; margin-top: 8px; font-size: 0.85em;">
              <strong>Legende des contours:</strong>
              <span style="color: #ef4444;">&#9632; Rouge: Critiques (&gt;90%)</span> &bull;
              <span style="color: #f97316;">&#9632; Orange: Tres importantes (&gt;70%)</span> &bull;
              <span style="color: #eab308;">&#9632; Jaune: Importantes (&gt;50%)</span> &bull;
              <span style="color: #9ca3af;">&#9632; Non marque: Secondaires (&lt;30%)</span>
            </div>
            """)

            def _filter_all():
                imgs = _get_all_images()[:40]
                return _build_gallery(imgs), imgs

            def _filter_correct():
                classifications = _classify_all()
                imgs = [c for c in classifications if c['is_correct']][:40]
                return _build_gallery(imgs), imgs

            def _filter_wrong():
                classifications = _classify_all()
                imgs = [c for c in classifications if not c['is_correct']][:40]
                return _build_gallery(imgs), imgs

            btn_all.click(_filter_all, outputs=[gallery, current_images])
            btn_correct.click(_filter_correct, outputs=[gallery, current_images])
            btn_wrong.click(_filter_wrong, outputs=[gallery, current_images])

            gallery.select(
                _analyze_image,
                inputs=[current_images],
                outputs=[
                    original_img, pred_html, stats_html,
                    viz_overlay, viz_intensity, viz_contours,
                    viz_regions, viz_adaptive, viz_focus,
                    heatmap_state,
                ]
            )

            threshold_slider.change(
                _apply_threshold,
                inputs=[original_img, heatmap_state, threshold_slider],
                outputs=[threshold_img],
            )
            overlay_slider.change(
                _apply_overlay_strength,
                inputs=[original_img, heatmap_state, overlay_slider],
                outputs=[overlay_img],
            )

        # ==================== TAB 2: Animation Pedagogique ====================
        with gr.Tab("Animation Pedagogique"):
            gr.HTML("""
            <div style="padding: 16px; background: linear-gradient(135deg, #ede9fe, #dbeafe);
                        border-radius: 12px; border: 2px solid #8b5cf6; margin-bottom: 16px;">
              <h3 style="margin: 0 0 8px; color: #5b21b6;">Comment un reseau de neurones voit une image</h3>
              <p style="margin: 0; color: #6b7280;">
                Selectionnez une image ci-dessous, puis utilisez le slider pour naviguer
                dans les <strong>10 etapes</strong> du traitement par le CNN (ResNet18).
                Chaque etape montre comment le reseau transforme progressivement l'image
                en une prediction.
              </p>
            </div>
            """)

            anim_images = gr.State(initial_images)
            anim_gallery = gr.Gallery(
                value=_build_gallery(initial_images),
                label="Choisir une image",
                columns=6, height=220, allow_preview=False,
            )

            anim_info = gr.HTML("")
            frames_state = gr.State([])

            frame_slider = gr.Slider(
                minimum=0, maximum=9, step=1, value=0,
                label="Naviguer dans les etapes (1: Image -> 10: Prediction)"
            )
            frame_display = gr.Image(label="Visualisation CNN", height=500)
            frame_progress = gr.Markdown("Selectionnez une image pour commencer")

            anim_gallery.select(
                _analyze_for_animation,
                inputs=[anim_images],
                outputs=[frames_state, anim_info],
            )

            frame_slider.change(
                _show_frame,
                inputs=[frames_state, frame_slider],
                outputs=[frame_display, frame_progress],
            )

        # ==================== TAB 3: Analyse des Erreurs ====================
        with gr.Tab("Analyse des Erreurs"):
            gr.HTML("""
            <div style="padding: 16px; background: linear-gradient(135deg, #fee2e2, #fef3c7);
                        border-radius: 12px; border: 2px solid #ef4444; margin-bottom: 16px;">
              <h3 style="margin: 0 0 8px; color: #991b1b;">Analyse des erreurs du modele</h3>
              <p style="margin: 0; color: #6b7280;">
                Explorez les images que le modele a mal classees.
                Cliquez sur une erreur pour voir la heatmap Grad-CAM et comprendre
                pourquoi le modele s'est trompe.
              </p>
            </div>
            """)

            analyze_btn = gr.Button("Lancer l'analyse", variant="primary", size="lg")
            error_stats_html = gr.HTML("")

            gr.Markdown("### Images mal classees")
            error_list_state = gr.State([])
            error_gallery = gr.Gallery(
                label="Erreurs de classification",
                columns=5, height=350, allow_preview=False,
            )

            with gr.Row():
                error_overlay = gr.Image(label="Grad-CAM de l'erreur", height=300)
                error_detail_html = gr.HTML("")

            def _run_analysis():
                html, gallery_items, error_list = _build_error_analysis()
                return html, gallery_items, error_list

            analyze_btn.click(
                _run_analysis,
                outputs=[error_stats_html, error_gallery, error_list_state],
            )

            error_gallery.select(
                _analyze_error,
                inputs=[error_list_state],
                outputs=[error_overlay, error_detail_html],
            )
