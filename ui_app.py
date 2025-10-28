import tkinter as tk
from tkinter import filedialog, messagebox, Label, Button
from PIL import Image, ImageTk
import torch, torch.nn as nn
from torchvision import models
from gradcam_utils import generate_gradcam
import os
import matplotlib.pyplot as plt
from torchvision.models import ResNet50_Weights

# -------------------------------
# CONFIGURATION
# -------------------------------
MODEL_PATH = "models/severity_model.pth"
CLASSES = {
    0: "Normal",
    1: "Mild Pneumonia",
    2: "Moderate Pneumonia",
    3: "High Pneumonia",
    4: "Severe Pneumonia"
}
IMG_SIZE = 224
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------
# MODEL SETUP
# -------------------------------
model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, 5)

if not os.path.exists(MODEL_PATH):
    print(f"⚠️ No model weights found at {MODEL_PATH}. Please train and save model first.")
else:
    try:
        state = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(state)
        print("✅ Model loaded successfully in UI.")
    except Exception as e:
        print("❌ Error loading model:", e)

model.to(device).eval()

# -------------------------------
# IMAGE PREPROCESSING
# -------------------------------
def preprocess_image_pil(img_pil):
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    return transform(img_pil).unsqueeze(0).to(device)

# -------------------------------
# TKINTER UI
# -------------------------------
root = tk.Tk()
root.title("Medical Image Severity Estimator - UI")
root.geometry("920x700")
root.configure(bg="#f7f7f7")

title = Label(root, text="Medical Image Severity Estimator", font=("Arial", 18, "bold"), bg="#f7f7f7")
title.pack(pady=10)

img_label = Label(root)
img_label.pack()

result_label = Label(root, text="", font=("Arial", 14), bg="#f7f7f7")
result_label.pack(pady=8)

# -------------------------------
# UPLOAD + PREDICT FUNCTION
# -------------------------------
def on_upload_and_predict():
    path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png")])
    if not path:
        return

    img = Image.open(path).convert("RGB")
    disp = img.resize((420, 420))
    tkimg = ImageTk.PhotoImage(disp)
    img_label.configure(image=tkimg)
    img_label.image = tkimg

    inp = preprocess_image_pil(img)

    with torch.no_grad():
        out = model(inp)
        probs = torch.nn.functional.softmax(out, dim=1)
        pred = int(torch.argmax(probs, dim=1).item())
        conf = float(probs[0, pred].item())

    result_label.config(text=f"Predicted: {CLASSES[pred]} (Level {pred})  Confidence: {conf:.2f}")

    # -------------------------------
    # GRAD-CAM VISUALIZATION
    # -------------------------------
    if os.path.exists(MODEL_PATH):
        try:
            heat = generate_gradcam(model, path, pred)
            plt.figure(figsize=(5, 5))
            plt.imshow(heat)
            plt.axis('off')
            plt.title(f"Grad-CAM: {CLASSES[pred]}")
            plt.show()
        except Exception as e:
            messagebox.showerror("Grad-CAM Error", f"Grad-CAM failed:\n{e}")

btn = Button(root, text="Upload Image & Predict", command=on_upload_and_predict,
             font=("Arial", 13), bg="#4CAF50", fg="white")
btn.pack(pady=12)

root.mainloop()
