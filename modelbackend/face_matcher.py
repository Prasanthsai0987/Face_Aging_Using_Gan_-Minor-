import torch
from torchvision import transforms
from PIL import Image
import sys
import os
from models.model import Generator  # Ensure this imports your trained model

# Model & Config
MODEL_PATH = "models/generator.pth"  # Ensure model is trained and available
image_size = 128
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load trained model
generator = Generator().to(device)
generator.load_state_dict(torch.load(MODEL_PATH, map_location=device))
generator.eval()

# Image transformations
transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

def generate_aged_face(input_path, output_folder):
    """Process the input image and generate an aged version."""
    image = Image.open(input_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    # Check the shape of the input tensor
    print(f"Input tensor shape: {image.shape}")

    with torch.no_grad():
        output = generator(image)

    # Undo normalization
    unnormalize = transforms.Normalize((-1,), (2,))
    output = unnormalize(output.squeeze(0).cpu())
    output_image = transforms.ToPILImage()(output)

    # Save the generated image
    output_filename = "aged_" + os.path.basename(input_path)
    output_path = os.path.join(output_folder, output_filename)
    output_image.save(output_path)

    print(f"✅ Aged image saved at: {output_path}")

# Run when script is executed
if __name__ == "__main__":
    input_image = sys.argv[1]  # Get image path from command-line
    output_dir = sys.argv[2]  # Get output directory
    generate_aged_face(input_image, output_dir)
