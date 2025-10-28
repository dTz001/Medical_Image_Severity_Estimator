import torch
from torchvision import transforms, models
from PIL import Image
import argparse, os
import matplotlib.pyplot as plt
from torchvision.models import ResNet50_Weights

MODEL_PATH = "models/severity_model.pth"

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.5,0.5,0.5], [0.5,0.5,0.5])
])

model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
model.fc = torch.nn.Linear(model.fc.in_features, 5)
if os.path.exists(MODEL_PATH):
    try:
        state_dict = torch.load(MODEL_PATH, map_location='cpu', weights_only=True)
        model.load_state_dict(state_dict)
    except TypeError:
        state_dict = torch.load(MODEL_PATH, map_location='cpu')
        model.load_state_dict(state_dict)
    except Exception as e:
        print('Error loading model:', e)

    print("✅ Model loaded.")
else:
    print("⚠️ No model weights found at models/severity_model.pth. Please train first.")

model.eval()

labels_map = {
    0: "Normal",
    1: "Mild Pneumonia",
    2: "Moderate Pneumonia",
    3: "High Pneumonia",
    4: "Severe Pneumonia"
}

def predict_image(path, show=False):
    if not os.path.exists(path):
        print("Image not found:", path)
        return None
    img = Image.open(path).convert("L")
    inp = transform(img).unsqueeze(0)
    with torch.no_grad():
        out = model(inp)
        _, pred = torch.max(out, 1)
    sev = int(pred.item())
    print(f"Predicted: {sev} -> {labels_map.get(sev,'Unknown')}")
    if show:
        plt.imshow(img, cmap="gray")
        plt.title(f"Predicted: {labels_map.get(sev)} (Level {sev})")
        plt.axis("off")
        plt.show()
    return sev

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--image', required=True, help='Path to image file')
    ap.add_argument('--show', action='store_true', help='Show image with prediction')
    args = ap.parse_args()
    predict_image(args.image, show=args.show)
