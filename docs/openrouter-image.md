OpenRouter supports comprehensive image capabilities through its multimodal API, including both image inputs for analysis and image generation from text prompts. You can send images to vision-capable models or generate new images using AI models with image output capabilities.
Image Inputs

You can send images to vision-capable models for analysis, description, OCR, and other tasks using the /api/v1/chat/completions endpoint . OpenRouter supports both direct URLs and base64-encoded data for images .
Supported Image Formats

OpenRouter supports the following image content types :

    image/png
    image/jpeg
    image/webp
    image/gif

Using Image URLs

For publicly accessible images, you can use direct URLs:

import requests
import json
url = "https://openrouter.ai/api/v1/chat/completions"
headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}
messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": "What's in this image?"
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": "https://example.com/image.jpg"
                }
            }
        ]
    }
]
payload = {
    "model": "google/gemini-3-flash-preview",
    "messages": messages
}
response = requests.post(url, headers=headers, json=payload)

Using Base64 Encoded Images

For local files or private images, use base64 encoding:

import base64
def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')
# Encode the image
base64_image = encode_image_to_base64("path/to/image.jpg")
data_url = f"data:image/jpeg;base64,{base64_image}"
# Use in request
messages = [
    {
        "role": "user", 
        "content": [
            {"type": "text", "text": "Analyze this image"},
            {"type": "image_url", "image_url": {"url": data_url}}
        ]
    }
]

Image Generation

OpenRouter supports image generation through models that have "image" in their output_modalities . These models can create images from text prompts when you specify the appropriate modalities in your request.
Finding Image Generation Models

You can discover image generation models in several ways :

Via API:

# List only image generation models
curl "https://openrouter.ai/api/v1/models?output_modalities=image"
# List models that support both text and image output  
curl "https://openrouter.ai/api/v1/models?output_modalities=text,image"

On the Models Page: Visit the Models page and filter by output modalities to find models with "image" capabilities .
Basic Image Generation

To generate images, use the modalities parameter with appropriate values based on the model's capabilities :

import requests
import json
url = "https://openrouter.ai/api/v1/chat/completions"
headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}
payload = {
    "model": "google/gemini-2.5-flash-image-preview",
    "messages": [
        {
            "role": "user",
            "content": "Generate a beautiful sunset over mountains"
        }
    ],
    "modalities": ["image", "text"]  # Use ["image"] for image-only models
}
response = requests.post(url, headers=headers, json=payload)
result = response.json()
# Access generated images
if result.get("choices"):
    message = result["choices"][0]["message"]
    if message.get("images"):
        for image in message["images"]:
            image_url = image["image_url"]["url"]  # Base64 data URL
            print(f"Generated image: {image_url[:50]}...")

Image Configuration Options

Some models support additional configuration through the image_config parameter :
Aspect Ratio

Set specific aspect ratios for generated images:

    1:1 → 1024×1024 (default)
    16:9 → 1344×768
    9:16 → 768×1344
    4:3 → 1184×864
    And many more standard ratios

Image Size

Control the resolution of generated images:

    1K → Standard resolution (default)
    2K → Higher resolution
    4K → Highest resolution

payload = {
    "model": "google/gemini-3-pro-image-preview",
    "messages": [{"role": "user", "content": "Create a landscape image"}],
    "modalities": ["image", "text"],
    "image_config": {
        "aspect_ratio": "16:9",
        "image_size": "4K"
    }
}

Response Format

Generated images are returned in the assistant message with an images field containing base64-encoded data URLs :

{
  "choices": [
    {
      "message": {
        "role": "assistant",
        "content": "I've generated an image for you.",
        "images": [
          {
            "type": "image_url",
            "image_url": {
              "url": "data:image/png;base64,iVBORw0KGgo..."
            }
          }
        ]
      }
    }
  ]
}

Best Practices

    Multiple Images: You can send multiple images in separate content array entries, with the number varying per provider and model
    Content Order: Send the text prompt first, then images for better parsing
    Model Selection: Choose models specifically designed for your use case (vision for analysis, image generation for creation)
    Error Handling: Always check for the images field in responses