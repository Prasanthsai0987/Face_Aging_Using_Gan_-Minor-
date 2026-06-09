# Existing imports
from flask import Flask, render_template, request, redirect, url_for, jsonify, send_file
from torchvision.models import resnet18
import time
import torchvision.transforms as transforms
from PIL import Image
import glob
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import os
import uuid
import torch
from torchvision import transforms
from models.model import load_model  # Load your trained model
from config import image_size, device  # Configurations

app = Flask(__name__)

import os

# Set folders
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "uploads")
GENERATED_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "generated_images")
DATASET_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")  # Path to dataset folder

# Create folders if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(GENERATED_FOLDER, exist_ok=True)

# Load the trained model with device fallback
try:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model("models/generator.pth").to(device)
    model.eval()
    print(f"✅ Model loaded successfully on {device}")
except Exception as e:
    device = torch.device("cpu")
    model = load_model("models/generator.pth").to(device)
    model.eval()
    print(f"⚠️ CUDA not available, falling back to CPU: {str(e)}")

# Image transformations
transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Inverse normalization to display images correctly
unnormalize = transforms.Normalize((-1,), (2,))

# Load a pretrained model for feature extraction
feature_model = resnet18(weights='IMAGENET1K_V1')
feature_model.fc = torch.nn.Identity()  # Remove final classification layer
feature_model = feature_model.to(device)
feature_model.eval()

# Transform for feature extraction
feature_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def extract_features(image_path):
    image = Image.open(image_path).convert('RGB')
    image_tensor = feature_transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        features = feature_model(image_tensor)
    return features.cpu().numpy()

# Optimized feature caching with batch processing
def cache_dataset_features():
    dataset_features = {"young_female": [], "young_male": [], "old_female": [], "old_male": []}
    dataset_paths = {"young_female": [], "young_male": [], "old_female": [], "old_male": []}
    batch_size = 32  # Process 32 images at once
    start_time = time.time()

    for age_group in ["young", "old"]:
        for gender in ["female", "male"]:
            key = f"{age_group}_{gender}"
            age_gender_folder = os.path.join(DATASET_FOLDER, age_group, gender)
            images = glob.glob(os.path.join(age_gender_folder, "*.jpg"))
            total_images = len(images)
            processed = 0

            print(f"\n⚡ Processing {total_images} {key} images...")
            
            # Process in batches
            for i in range(0, total_images, batch_size):
                batch = images[i:i+batch_size]
                batch_tensors = []
                valid_paths = []

                # Load batch
                for img_path in batch:
                    try:
                        img = Image.open(img_path).convert('RGB')
                        img_tensor = feature_transform(img).unsqueeze(0).to(device)
                        batch_tensors.append(img_tensor)
                        valid_paths.append(img_path)
                    except Exception as e:
                        print(f"⚠️ Could not load {img_path}: {e}")

                # Process batch
                if batch_tensors:
                    with torch.no_grad():
                        batch_tensor = torch.cat(batch_tensors)
                        features = feature_model(batch_tensor).cpu().numpy()
                        dataset_features[key].extend(features)
                        dataset_paths[key].extend(valid_paths)

                # Update progress
                processed += len(batch)
                elapsed = time.time() - start_time
                remaining = (elapsed/processed) * (total_images-processed)
                print(f"🔄 {key}: {processed}/{total_images} ({processed/total_images:.1%}) | "
                      f"Elapsed: {elapsed:.1f}s | Remaining: {remaining:.1f}s", end='\r')

            # Convert to numpy arrays
            if dataset_features[key]:
                dataset_features[key] = np.vstack(dataset_features[key])
            else:
                dataset_features[key] = np.array([])
            print(f"\n✅ {key} features cached: {dataset_features[key].shape[0] if dataset_features[key].size else 0} images")

    return dataset_features, dataset_paths

# Cache features at startup
print("\n🔥 Precomputing dataset features...")
dataset_features, dataset_paths = cache_dataset_features()

@app.route("/generate", methods=["POST"])
def generate_image():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    try:
        age_input = request.form.get("age", "old").lower()
        gender_input = request.form.get("gender", "female").lower()
        if age_input not in ["young", "old"]:
            return jsonify({"error": "Invalid age value"}), 400
        if gender_input not in ["female", "male"]:
            return jsonify({"error": "Invalid gender value"}), 400

        key = f"{age_input}_{gender_input}"

        # Save uploaded image
        filename = f"{uuid.uuid4().hex}.png"
        input_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(input_path)

        # Extract features of the uploaded image
        input_feat = extract_features(input_path)

        # Get precomputed features and paths
        features = dataset_features.get(key, np.array([]))
        paths = dataset_paths.get(key, [])

        if features.size == 0 or len(paths) == 0:
            return jsonify({"error": f"No images found for {key} dataset"}), 500

        # Compute cosine similarity with vectorized numpy
        scores = cosine_similarity(input_feat, features)

        # Choose best match
        best_index = np.argmax(scores[0])
        best_match_path = paths[best_index]

        if best_match_path:
            return send_file(best_match_path)
        else:
            return jsonify({"error": "No valid images could be processed"}), 500

    except Exception as e:
        print(f"⚠️ Error: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route("/", methods=["GET", "POST"])
def index():
    generated_image = None

    if request.method == "POST":
        # Handle Image Upload
        if "image" not in request.files:
            return redirect(request.url)
        
        file = request.files["image"]
        if file.filename == "":
            return redirect(request.url)
        
        if file:
            filename = f"{uuid.uuid4().hex}.png"
            input_path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(input_path)

            # Generate Latent Vector (Noise)
            latent_dim = 100
            z = torch.randn(1, latent_dim, 1, 1).to(device)

            # Pass noise through the generator
            with torch.no_grad():
                output = model(z)

            # Convert Model Output to Image
            output = (output.squeeze(0).cpu() * 0.5 + 0.5).clamp(0, 1)
            output_image = transforms.ToPILImage()(output)

            # Save Output Image
            output_filename = f"aged_{filename}"
            output_path = os.path.join(GENERATED_FOLDER, output_filename)
            output_image.save(output_path)

            generated_image = output_filename

    return render_template("index.html", generated_image=generated_image)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
    