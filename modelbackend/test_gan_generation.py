import requests
import os

# Server configuration
url = "http://localhost:8000/generate"
image_path = "dataset/kids/1_0_0_20161219140623097.jpg.jpg"
age = "young"

# Prepare and send request
with open(image_path, 'rb') as img_file:
    response = requests.post(
        url,
        files={'file': img_file},
        data={'age': age}
    )

# Handle response
if response.status_code == 200:
    print("Image generated successfully!")
    
    # Save the generated image
    output_path = "generated_image.jpg"
    with open(output_path, 'wb') as f:
        f.write(response.content)
    print(f"Image saved to: {os.path.abspath(output_path)}")
    
    # Verify image content
    print(f"Image size: {len(response.content)} bytes")
    print("First 16 bytes:", response.content[:16].hex())
else:
    print("Failed to generate image.")
    print("Status:", response.status_code)
    print("Response:", response.text)
