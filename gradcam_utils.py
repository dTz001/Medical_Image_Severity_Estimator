import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image

# Automatically detect GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def generate_gradcam(model, image_path, class_idx, target_layer_name="layer4"):
    """
    Returns a heatmap (RGB numpy array) superimposed on the original image (224x224).
    model: a PyTorch model (already loaded & in eval mode)
    image_path: path to image file
    class_idx: integer predicted class index
    target_layer_name: usually 'layer4' for ResNet
    """
    model.eval()
    model.to(device)  # ✅ move model to same device as input

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    img = Image.open(image_path).convert("RGB")
    input_tensor = transform(img).unsqueeze(0).to(device)  # ✅ move input to same device

    gradients = []
    activations = []

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach().cpu().numpy())

    def forward_hook(module, inp, out):
        activations.append(out.detach().cpu().numpy())

    # Register hooks on the target layer
    target_layer = dict([*model.named_modules()]).get(target_layer_name, None)
    if target_layer is None:
        raise ValueError(f"Layer {target_layer_name} not found in model.")

    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_backward_hook(backward_hook)

    # Forward + backward pass
    input_tensor.requires_grad_(True)
    output = model(input_tensor)
    model.zero_grad()
    loss = output[0, class_idx]
    loss.backward()

    # Remove hooks
    fh.remove()
    bh.remove()

    grad = gradients[0][0]  # C x H x W
    act = activations[0][0]  # C x H x W
    weights = np.mean(grad, axis=(1, 2))  # C
    cam = np.zeros(act.shape[1:], dtype=np.float32)  # H x W
    for i, w in enumerate(weights):
        cam += w * act[i, :, :]
    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (224, 224))
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    original = cv2.cvtColor(np.array(img.resize((224, 224))), cv2.COLOR_RGB2BGR)
    superimposed = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)
    return cv2.cvtColor(superimposed, cv2.COLOR_BGR2RGB)
