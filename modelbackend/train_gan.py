import logging
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image   
from torchvision.utils import save_image

from models.model import Generator, Discriminator
from config import image_size, batch_size, learning_rate, num_epochs, device, latent_dim

# ✅ Logging setup
logging.basicConfig(level=logging.INFO)
logging.info("✅ All libraries imported successfully!")

# ✅ Define image transformations
transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# ✅ Custom Dataset Class
class CustomImageDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        self.image_paths = [os.path.join(image_dir, img) for img in os.listdir(image_dir)
                            if img.endswith((".jpg", ".png", ".jpeg"))]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert("RGB")
            if self.transform:
                image = self.transform(image)
            # Return image and age label (0 for young, 1 for old)
            age_label = 0 if "kids" in img_path or "young" in img_path else 1
            return image, torch.tensor(age_label, dtype=torch.long)
        except Exception as e:
            logging.error(f"❌ Error loading image {img_path}: {e}")
            return None

# ✅ Load Datasets with Age Labels
def load_dataset(path, label):
    if not os.path.exists(path):
        logging.error(f"⚠️ Dataset folder not found: {path}")
        raise FileNotFoundError(f"Dataset folder not found: {path}")
    
    dataset = CustomImageDataset(image_dir=path, transform=transform)
    dataset.image_paths = [img for img in dataset.image_paths if img is not None]
    
    if len(dataset) == 0:
        logging.error(f"⚠️ No valid images found in {path}!")
        raise ValueError(f"No images found in {path}. Check dataset structure.")

    logging.info(f"✅ Loaded {len(dataset)} images from {path}")
    return dataset, label

base_dir = os.path.dirname(os.path.abspath(__file__))

kids_dataset, kids_label = load_dataset(os.path.join(base_dir, "dataset/kids"), 0)  # 0 for young
young_dataset, young_label = load_dataset(os.path.join(base_dir, "dataset/young"), 1)  # 1 for old
old_dataset, old_label = load_dataset(os.path.join(base_dir, "dataset/old"), 1)  # 1 for old

# Combine young and old datasets
combined_dataset = torch.utils.data.ConcatDataset([young_dataset, old_dataset])

# ✅ Create DataLoaders
kids_loader = DataLoader(kids_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
young_old_loader = DataLoader(combined_dataset, batch_size=batch_size, shuffle=True, drop_last=True)


# ✅ Initialize Models
generator = Generator().to(device)
discriminator = Discriminator().to(device)

# ✅ Define Optimizers & Loss Function
criterion = nn.BCELoss()
optimizer_g = optim.Adam(generator.parameters(), lr=learning_rate, betas=(0.5, 0.999))
optimizer_d = optim.Adam(discriminator.parameters(), lr=learning_rate, betas=(0.5, 0.999))

# ✅ Training Loop
for epoch in range(num_epochs):
    for batch_idx, (real_images, age_labels) in enumerate(kids_loader):
        if real_images is None:
            continue  # Skip corrupted images
        real_images = real_images.to(device)
        age_labels = age_labels.to(device)
        batch_size = real_images.size(0)

        # ✅ Train Discriminator
        optimizer_d.zero_grad()
        real_labels = torch.ones((batch_size, 1), device=device)
        fake_labels = torch.zeros((batch_size, 1), device=device)
        real_loss = criterion(discriminator(real_images, age_labels), real_labels)

        # Generate random age labels for fake images
        fake_age_labels = torch.randint(0, 2, (batch_size,), device=device)
        noise = torch.randn(batch_size, latent_dim, 1, 1, device=device)
        # Pass noise and labels directly to generator
        fake_images = generator(noise, fake_age_labels)
        fake_loss = criterion(discriminator(fake_images.detach(), fake_age_labels), fake_labels)

        d_loss = real_loss + fake_loss
        d_loss.backward()
        optimizer_d.step()

        # ✅ Train Generator
        optimizer_g.zero_grad()
        fake_output = discriminator(fake_images, fake_age_labels)
        g_loss = criterion(fake_output, real_labels)
        g_loss.backward()
        optimizer_g.step()

        if batch_idx % 10 == 0:
            logging.info(f"Epoch [{epoch+1}/{num_epochs}] | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}")

# ✅ Save trained models and generated images
os.makedirs("models", exist_ok=True)
torch.save(generator.state_dict(), "models/generator.pth")
torch.save(discriminator.state_dict(), "models/discriminator.pth")

# ✅ Save generated images for testing
os.makedirs("generated_images", exist_ok=True)
save_image(fake_images, f"generated_images/fake_image_epoch{epoch+1}.png")

logging.info("✅ Models saved successfully.")
logging.info("✅ Model training complete!")
