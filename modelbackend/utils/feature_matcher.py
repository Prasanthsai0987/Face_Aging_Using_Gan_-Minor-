import os
import torch
from PIL import Image
import torchvision.transforms as transforms
import torch.nn.functional as F
from torchvision import models
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Feature extractor (remove final classification layer)
resnet = models.resnet18(pretrained=True)
resnet = torch.nn.Sequential(*list(resnet.children())[:-1]).to(device)
resnet.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def extract_features(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        features = resnet(image).squeeze()
    return features

def find_best_match(input_img_path, target_dir):
    input_features = extract_features(input_img_path)

    max_sim = -1
    best_match_path = None

    for fname in tqdm(os.listdir(target_dir), desc="Searching best match"):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        target_path = os.path.join(target_dir, fname)
        try:
            target_features = extract_features(target_path)
            sim = F.cosine_similarity(input_features, target_features, dim=0).item()
            if sim > max_sim:
                max_sim = sim
                best_match_path = target_path
        except Exception as e:
            print(f"Skipping image {fname} due to error: {e}")
            continue

    return best_match_path
