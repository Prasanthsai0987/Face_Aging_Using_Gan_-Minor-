import torch
import torchvision.transforms as transforms
import torch.nn as nn
from PIL import Image
import os
from torchvision import models
from torchvision.datasets.folder import default_loader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], 
                         [0.229, 0.224, 0.225])
])

# Load ResNet18 as feature extractor
resnet = models.resnet18(pretrained=True)
resnet.fc = nn.Identity()  # Remove final classification layer
resnet = resnet.to(device)
resnet.eval()

def extract_features(image_path):
    image = default_loader(image_path)
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        features = resnet(image)
    return features.squeeze()

def find_best_match(input_img_path, dataset_dir):
    input_feat = extract_features(input_img_path)
    
    best_score = float('inf')
    best_match_path = None

    for filename in os.listdir(dataset_dir):
        path = os.path.join(dataset_dir, filename)
        if not path.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        try:
            feat = extract_features(path)
            dist = torch.norm(input_feat - feat).item()
            if dist < best_score:
                best_score = dist
                best_match_path = path
        except Exception as e:
            print(f"Error processing {path}: {e}")
            continue

    print(f"Best match from {dataset_dir}: {best_match_path}")  # Debugging line
    return best_match_path
