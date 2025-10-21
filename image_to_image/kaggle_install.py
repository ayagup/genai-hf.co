"""
Kaggle Installation Script for Image-to-Image Pipeline
Copy and run this entire script in a Kaggle notebook cell
"""

# ============================================================================
# OPTION 1: FULL INSTALLATION (RECOMMENDED)
# ============================================================================

# Install all dependencies with xformers for best performance
!pip install torch>=2.0.0 torchvision>=0.15.0 diffusers>=0.25.0 transformers>=4.35.0 accelerate>=0.24.0 Pillow>=10.0.0 opencv-python>=4.8.0 'numpy<2.0.0' xformers>=0.0.22 safetensors>=0.4.0 tqdm>=4.66.0 --quiet --upgrade


# ============================================================================
# OPTION 2: MINIMAL INSTALLATION (FASTER)
# ============================================================================

# Install without xformers (faster, slightly less efficient)
# !pip install torch>=2.0.0 torchvision>=0.15.0 diffusers>=0.25.0 transformers>=4.35.0 accelerate>=0.24.0 Pillow>=10.0.0 opencv-python>=4.8.0 'numpy<2.0.0' safetensors>=0.4.0 tqdm>=4.66.0 --quiet --upgrade


# ============================================================================
# OPTION 3: WITH CONTROLNET EXTRAS
# ============================================================================

# Install with advanced ControlNet preprocessing tools
# !pip install torch>=2.0.0 torchvision>=0.15.0 diffusers>=0.25.0 transformers>=4.35.0 accelerate>=0.24.0 Pillow>=10.0.0 opencv-python>=4.8.0 'numpy<2.0.0' xformers>=0.0.22 safetensors>=0.4.0 tqdm>=4.66.0 controlnet-aux>=0.0.6 mediapipe>=0.10.0 timm>=0.9.0 --quiet --upgrade


# ============================================================================
# VERIFY INSTALLATION
# ============================================================================

import torch
import diffusers
import transformers

print("\n" + "="*60)
print("✅ INSTALLATION COMPLETE!")
print("="*60)
print(f"\n📊 Installed Versions:")
print(f"  • PyTorch: {torch.__version__}")
print(f"  • Diffusers: {diffusers.__version__}")
print(f"  • Transformers: {transformers.__version__}")
print(f"  • CUDA Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"  • GPU: {torch.cuda.get_device_name(0)}")
    print(f"  • VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

print("\n🎨 Ready to transform images!")
print("="*60 + "\n")


# ============================================================================
# QUICK TEST - STANDALONE IMAGE-TO-IMAGE
# ============================================================================

# Uncomment and run this to test immediately (no file uploads needed)
"""
from PIL import Image
from diffusers import StableDiffusionImg2ImgPipeline

# Setup
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Loading model on {device}...")

# Load pipeline
pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    safety_checker=None,
)
pipeline = pipeline.to(device)
pipeline.enable_attention_slicing()

try:
    pipeline.enable_xformers_memory_efficient_attention()
    print("✅ xformers enabled")
except:
    pass

# Load your image (replace with your image path)
image_path = "/kaggle/input/your-dataset/image.jpg"
image = Image.open(image_path).convert('RGB')

# Transform
print("🎨 Transforming image...")
result = pipeline(
    prompt="oil painting by Van Gogh, vibrant colors, starry night style",
    negative_prompt="blurry, low quality, distorted",
    image=image,
    strength=0.75,
    guidance_scale=7.5,
    num_inference_steps=50,
    generator=torch.Generator(device=device).manual_seed(42),
).images[0]

# Save
output_path = "/kaggle/working/transformed.png"
result.save(output_path)

print(f"✅ Done! Saved to {output_path}")

# Display
from IPython.display import display
display(result)
"""
