import logging
import torch
import matplotlib.pyplot as plt
import numpy as np
from torchvision import transforms
from models.model import Generator  # Import the Generator model

# ✅ Logging setup
logging.basicConfig(level=logging.INFO)

# ✅ Load Trained Generator Model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

generator = Generator().to(device)
MODEL_PATH = "../model/face_aging_gan.pth"

try:
    generator.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    generator.eval()  # Set model to evaluation mode
    logging.info("✅ Generator model loaded successfully!")
except Exception as e:
    logging.error(f"⚠️ Error loading generator model: {e}. Please check the model path.")
    raise FileNotFoundError("Generator model could not be loaded. Please check the model path.")

# ✅ Function to Generate Aged Faces
def generate_faces(num_images=5, latent_dim=100):
    """Generates synthetic aged faces using the trained Generator model."""
    noise = torch.randn(num_images, latent_dim, 1, 1).to(device)  # Batch generation
    with torch.no_grad():
        fake_images = generator(noise).cpu()  # Generate images and move to CPU

    # Normalize images to [0, 1]
    fake_images = (fake_images + 1) / 2  
    fake_images = fake_images.permute(0, 2, 3, 1).numpy()  # Convert to (B, H, W, C)
    
    return fake_images

# ✅ Generate and Display Aged Faces
num_faces = 5
generated_faces = generate_faces(num_faces)

plt.figure(figsize=(12, 4))  # Set figure size
for idx, face in enumerate(generated_faces):
    plt.subplot(1, num_faces, idx + 1)  # Arrange subplots
    if face is None or not isinstance(face, np.ndarray):
        logging.error("⚠️ Generated face is invalid.")
        raise ValueError("Generated face is invalid.")
    plt.imshow(np.clip(face, 0, 1))  # Clip values to valid range
    plt.axis("off")
    plt.title(f"Face {idx + 1}")

plt.show()
