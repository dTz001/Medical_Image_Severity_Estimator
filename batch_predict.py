import torch
from torchvision import transforms, models
from PIL import Image
import os, csv, argparse, random
from tqdm import tqdm
import matplotlib.pyplot as plt
from torchvision.models import ResNet50_Weights

MODEL_PATH = "models/severity_model.pth"
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
])
LABELS = {0:"Normal",1:"Mild Pneumonia",2:"Moderate Pneumonia",3:"High Pneumonia",4:"Severe Pneumonia"}
def load_model():
    model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Linear(model.fc.in_features, 5)
    if os.path.exists(MODEL_PATH):
        state = torch.load(MODEL_PATH, map_location='cpu')
        model.load_state_dict(state)
        print(" Model loaded.")
    else:
        print(" Model not found! Train first.")
        exit()
    model.eval()
    return model
def predict(model,imgpath):
    img = Image.open(imgpath).convert("L")
    img_t = transform(img).unsqueeze(0)
    with torch.no_grad():
        o = model(img_t); _,p = torch.max(o,1)
    return int(p.item())
def batch_predict(folder, outcsv="batch_results.csv", show=False):
    model = load_model()
    import glob
    files = glob.glob(os.path.join(folder,'**','*.jpg'), recursive=True)
    files += glob.glob(os.path.join(folder,'**','*.jpeg'), recursive=True)
    files += glob.glob(os.path.join(folder,'**','*.png'), recursive=True)
    if not files: print("❌ No images found."); return
    res=[]
    for f in tqdm(files,desc="Predicting"):
        path=os.path.join(folder,f); s=predict(model,path); res.append([f,s,LABELS[s]])
    with open(outcsv,"w",newline="") as fp:
        w=csv.writer(fp); w.writerow(["Filename","Severity_Level","Severity_Label"]); w.writerows(res)
    print(f" Saved {len(res)} results to {outcsv}")
    if show:
        for fname,sev,label in random.sample(res,min(5,len(res))):
            img=Image.open(os.path.join(folder,fname))
            plt.imshow(img,cmap="gray"); plt.title(f"{fname}\\nPredicted: {label} (Level {sev})"); plt.axis("off"); plt.show()
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--folder",required=True); ap.add_argument("--output",default="batch_results.csv"); ap.add_argument("--show",action="store_true"); a=ap.parse_args()
    batch_predict(a.folder,a.output,a.show)
