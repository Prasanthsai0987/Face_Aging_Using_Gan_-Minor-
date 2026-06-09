import os
import torch
import torchvision.utils as vutils
from models.model import Generator
from config import device, latent_dim

# Load the trained generator model
generator = Generator().to(device)
generator.load_state_dict(torch.load("models/generator.pth"))
generator.eval()

# Generate images with specified age condition (0 for young, 1 for old)
def generate_images(num_images=16, output_dir="generated_images", age_condition=1):
    os.makedirs(output_dir, exist_ok=True)
    noise = torch.randn(num_images, latent_dim, 1, 1, device=device)
    age_labels = torch.full((num_images,), age_condition, dtype=torch.long, device=device)
    with torch.no_grad():
        fake_images = generator(noise, age_labels)
    vutils.save_image(fake_images, os.path.join(output_dir, "generated_images.png"), normalize=True)

# Generate and save images (change age_condition to 0 for young faces)
generate_images(age_condition=1)  # Generates old faces by default
print("Generated images saved successfully.")
