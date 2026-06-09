import json
import os

# Ensure the correct path to config.json
config_path = os.path.join(os.path.dirname(__file__), "config.json")

if not os.path.exists(config_path):
    raise FileNotFoundError(f"⚠️ config.json not found at {config_path}. Please ensure the file exists.")

# Load the config file
with open(config_path, "r") as file:
    config = json.load(file)

image_size = config.get("image_size", 256)  # Default value of 256
batch_size = config.get("batch_size", 32)  # Default value of 32
learning_rate = config.get("learning_rate", 0.001)  # Default value of 0.001
num_epochs = config.get("num_epochs", 10)  # Default value of 10
latent_dim = config.get("latent_dim", 100)  # Default value of 100
device = config.get("device", "cpu")  # Default value of "cpu"

# Dataset paths from config.json
DATASET_PATHS = config.get("dataset_paths", {
    "young": "dataset/young",
    "old": "dataset/old"
})





print(f"✅ Config loaded successfully: Image Size={image_size}, Batch Size={batch_size}, Learning Rate={learning_rate}")
