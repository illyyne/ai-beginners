import numpy as np
import cv2


def compute_gradcam(model, image_tensor, target_class, target_layer=None, output_size=(224, 224)):
    if target_layer is None:
        target_layer = model.features[-1]

    model.eval()
    x = image_tensor.clone().requires_grad_(True)

    gradients = []
    activations = []

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)

    output, _ = model(x)
    target_score = output[0, target_class]

    model.zero_grad()
    target_score.backward(retain_graph=True)

    forward_handle.remove()
    backward_handle.remove()

    grads = gradients[0][0].cpu().data.numpy()
    acts = activations[0][0].cpu().data.numpy()

    weights = np.mean(grads, axis=(1, 2))

    cam = np.zeros(acts.shape[1:], dtype=np.float32)
    for i in range(len(weights)):
        cam += weights[i] * acts[i]

    cam = np.maximum(cam, 0)
    if cam.max() > 0:
        cam = cam / cam.max()

    if output_size is not None:
        cam = cv2.resize(cam, output_size, interpolation=cv2.INTER_CUBIC)
        cam = np.clip(cam, 0, 1)

    return cam


LAYER_KEYS = {
    'layer2': -3,  # 28x28
    'layer3': -2,  # 14x14
    'layer4': -1,  # 7x7
}


def compute_full_gradcam(model, image_tensor, num_classes, output_size=(224, 224)):
    """Compute Grad-CAM for every (class, layer) combination.

    Returns dict: { class_idx: { 'layer2': cam, 'layer3': cam, 'layer4': cam } }
    """
    results = {}
    for cls_idx in range(num_classes):
        results[cls_idx] = {}
        for layer_name, layer_offset in LAYER_KEYS.items():
            target_layer = model.features[layer_offset]
            results[cls_idx][layer_name] = compute_gradcam(
                model, image_tensor, cls_idx,
                target_layer=target_layer, output_size=output_size)
    return results
