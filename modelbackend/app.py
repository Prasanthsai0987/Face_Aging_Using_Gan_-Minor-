#responsible for feature extraction and matching

import os               
import pickle
import torch
from PIL import Image
import torchvision.transforms as transforms
import torch.nn.functional as F
from torchvision import models
from tqdm import tqdm
from utils.feature_matcher_enhanced import (
    load_or_generate_embeddings,
    find_best_match,
    extract_features
)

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

def process_dataset(dataset_path):
    features = []
    for fname in tqdm(os.listdir(dataset_path), desc=f"Processing {dataset_path}"):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        fpath = os.path.join(dataset_path, fname)
        try:
            img_features = extract_features(fpath)
            analysis = DeepFace.analyze(img_path=fpath, actions=['gender'], enforce_detection=False)
            gender = analysis[0]['gender']
            img_gender = 'Woman' if gender['Woman'] > gender['Man'] else 'Man'
            features.append((fpath, img_features, img_gender))
        except Exception as e:
            print(f"Skipping {fname} due to error: {e}")
    return features

def load_or_generate_embeddings(dataset_path, cache_name):
    EMBEDDING_PATH = f"saved_embeddings/{cache_name}.pkl"
    os.makedirs(os.path.dirname(EMBEDDING_PATH), exist_ok=True)
    
    if os.path.exists(EMBEDDING_PATH):
        print(f"[INFO] Loading cached embeddings from {EMBEDDING_PATH}")
        with open(EMBEDDING_PATH, "rb") as f:
            return pickle.load(f)
    else:
        print(f"[INFO] Generating and caching embeddings to {EMBEDDING_PATH}")
        embeddings = process_dataset(dataset_path)
        with open(EMBEDDING_PATH, "wb") as f:
            pickle.dump(embeddings, f)
        return embeddings

def find_best_match(input_features, embeddings, input_gender=None):
    best_score = float('inf')
    best_match_path = None

    for path, feat, gender in embeddings:
        if input_gender and gender and gender != input_gender:
            continue
        dist = torch.norm(input_features - feat).item()
        if dist < best_score:
            best_score = dist
            best_match_path = path

    return best_match_path
