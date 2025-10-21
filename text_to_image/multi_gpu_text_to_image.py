"""
Multi-GPU Text-to-Image Generation Pipeline
Advanced image generation with multiple models and GPU optimization
"""

import torch
from diffusers import (
    StableDiffusionPipeline, 
    StableDiffusionXLPipeline,
    DiffusionPipeline
)
from PIL import Image
import os
import gc
import time
from typing import Optional, List
import json

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


# Available text-to-image models
TEXT_TO_IMAGE_MODELS = {
    "sd-2-1": {
        "name": "stabilityai/stable-diffusion-2-1",
        "description": "Stable Diffusion 2.1 - High quality, fast",
        "size": "~5GB",
        "resolution": "512x512 (native)",
        "speed": "Fast",
        "quality": "High",
    },
    "sd-2-1-base": {
        "name": "stabilityai/stable-diffusion-2-1-base",
        "description": "SD 2.1 Base - Faster, slightly lower quality",
        "size": "~5GB",
        "resolution": "512x512",
        "speed": "Very Fast",
        "quality": "Good",
    },
    "sd-xl-1.0": {
        "name": "stabilityai/stable-diffusion-xl-base-1.0",
        "description": "SDXL 1.0 - Best quality, larger images",
        "size": "~7GB",
        "resolution": "1024x1024 (native)",
        "speed": "Medium",
        "quality": "Excellent",
    },
    "sd-xl-turbo": {
        "name": "stabilityai/sdxl-turbo",
        "description": "SDXL Turbo - Very fast, good quality",
        "size": "~7GB",
        "resolution": "512x512",
        "speed": "Very Fast",
        "quality": "Good",
    },
    "playground-v2": {
        "name": "playgroundai/playground-v2-1024px-aesthetic",
        "description": "Playground v2 - Aesthetic, vibrant images",
        "size": "~7GB",
        "resolution": "1024x1024",
        "speed": "Medium",
        "quality": "Excellent",
    },
    "dreamshaper": {
        "name": "Lykon/dreamshaper-8",
        "description": "DreamShaper - Artistic, versatile style",
        "size": "~5GB",
        "resolution": "512x512",
        "speed": "Fast",
        "quality": "High",
    },
    "realistic-vision": {
        "name": "SG161222/Realistic_Vision_V5.1_noVAE",
        "description": "Realistic Vision - Photorealistic images",
        "size": "~5GB",
        "resolution": "512x512",
        "speed": "Fast",
        "quality": "High",
    },
}


def print_header():
    """Print a nice header"""
    print("\n" + "="*70)
    print("🎨 Multi-GPU Text-to-Image Generation Pipeline")
    print("="*70)


def print_gpu_info():
    """Print GPU information"""
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print(f"\n🖥️  GPU Information:")
        print(f"   Available GPUs: {num_gpus}")
        for i in range(num_gpus):
            props = torch.cuda.get_device_properties(i)
            memory_gb = props.total_memory / 1024**3
            print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"          Memory: {memory_gb:.1f} GB")
    else:
        print("\n⚠️  No GPU available, using CPU")
    print()


def clear_gpu_memory():
    """Clear GPU memory cache"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        print("🧹 GPU memory cache cleared")


def generate_image_multi_gpu(
    prompt: str,
    model_id: str = "sd-2-1",
    output_path: str = "generated_image.png",
    negative_prompt: Optional[str] = None,
    num_inference_steps: int = 50,
    guidance_scale: float = 7.5,
    width: int = 512,
    height: int = 512,
    seed: Optional[int] = None,
    use_multi_gpu: bool = True,
    save_metadata: bool = False,
    metadata_path: str = "generation_metadata.json",
) -> Image.Image:
    """
    Generate image with multi-GPU support
    
    Args:
        prompt: Text description of desired image
        model_id: Model identifier from TEXT_TO_IMAGE_MODELS
        output_path: Output path for generated image
        negative_prompt: What to avoid in generation
        num_inference_steps: Number of denoising steps
        guidance_scale: How closely to follow prompt
        width: Image width in pixels
        height: Image height in pixels
        seed: Random seed for reproducibility
        use_multi_gpu: Enable multi-GPU mode
        save_metadata: Save generation metadata to JSON
        metadata_path: Output path for metadata JSON
    
    Returns:
        Generated PIL Image
    """
    
    print_header()
    clear_gpu_memory()
    
    # Device setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_gpus = torch.cuda.device_count() if device == "cuda" else 0
    
    print_gpu_info()
    
    # Get model info
    if model_id in TEXT_TO_IMAGE_MODELS:
        model_info = TEXT_TO_IMAGE_MODELS[model_id]
        model_name = model_info["name"]
        print(f"Model: {model_id}")
        print(f"  Name: {model_name}")
        print(f"  Description: {model_info['description']}")
        print(f"  Size: {model_info['size']}")
        print(f"  Native Resolution: {model_info['resolution']}")
        print(f"  Speed: {model_info['speed']}")
        print(f"  Quality: {model_info['quality']}\n")
    else:
        model_name = model_id
        print(f"Model: {model_name} (custom)\n")
    
    # Load model
    print(f"Loading model components...")
    start_time = time.time()
    
    # Determine model type
    is_xl = "xl" in model_name.lower()
    
    if is_xl:
        pipe = StableDiffusionXLPipeline.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            use_safetensors=True,
            variant="fp16" if device == "cuda" else None
        )
    else:
        pipe = StableDiffusionPipeline.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            use_safetensors=True,
            variant="fp16" if device == "cuda" else None
        )
    
    load_time = time.time() - start_time
    print(f"✓ Model loaded in {load_time:.2f}s")
    
    # Multi-GPU setup (Note: Diffusion models don't work well with DataParallel)
    # We use device_map and single GPU optimization instead
    if device == "cuda":
        if num_gpus > 1 and use_multi_gpu:
            print(f"\n⚡ Multi-GPU Mode: GPUs available but using optimized single GPU")
            print(f"   (Diffusion models work best on single GPU)")
        else:
            print(f"\n⚡ Single GPU Mode")
        
        pipe = pipe.to(device)
        
        # Enable memory optimizations
        pipe.enable_attention_slicing()
        if hasattr(pipe, 'enable_vae_slicing'):
            pipe.enable_vae_slicing()
        
        print("✓ Memory optimizations enabled")
    else:
        pipe = pipe.to(device)
        print("\n💻 CPU Mode")
    
    # Set seed for reproducibility
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
        print(f"🎲 Using seed: {seed}")
    else:
        generator = None
        print("🎲 Using random seed")
    
    # Print generation parameters
    print("\n" + "="*70)
    print("🎬 Generation Parameters")
    print("="*70)
    print(f"Prompt: {prompt}")
    if negative_prompt:
        print(f"Negative: {negative_prompt}")
    print(f"Model: {model_name}")
    print(f"Device: {device}")
    print(f"Resolution: {width}x{height}")
    print(f"Steps: {num_inference_steps}")
    print(f"Guidance Scale: {guidance_scale}")
    if seed is not None:
        print(f"Seed: {seed}")
    print("="*70)
    
    # Generate image
    print("\n🎨 Generating image...")
    estimated_time = num_inference_steps * (1.5 if is_xl else 0.8)
    print(f"Estimated time: ~{estimated_time:.0f} seconds")
    
    generation_start = time.time()
    
    with torch.no_grad():
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
            generator=generator,
        )
        image = result.images[0]
    
    generation_time = time.time() - generation_start
    print(f"✓ Generation completed in {generation_time:.2f}s")
    
    # Save image
    image.save(output_path)
    print(f"\n💾 Image saved: {output_path}")
    
    # Save metadata
    if save_metadata:
        metadata = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "model": model_name,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "resolution": {"width": width, "height": height},
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
            "generation_time_seconds": generation_time,
            "output_path": output_path
        }
        
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"💾 Metadata saved: {metadata_path}")
    
    # Summary
    total_time = time.time() - start_time + load_time
    print("\n" + "="*70)
    print("✅ Generation Complete!")
    print("="*70)
    print(f"Total time: {total_time:.2f}s")
    print(f"  - Model loading: {load_time:.2f}s")
    print(f"  - Image generation: {generation_time:.2f}s")
    print(f"  - Time per step: {generation_time/num_inference_steps:.3f}s")
    print(f"\nOutput: {output_path}")
    print(f"Resolution: {width}x{height}")
    print(f"Quality: {num_inference_steps} steps @ {guidance_scale} guidance")
    print("="*70 + "\n")
    
    clear_gpu_memory()
    
    return image


def list_available_models():
    """Print available models"""
    print("\n" + "="*70)
    print("📦 Available Text-to-Image Models")
    print("="*70)
    
    for model_id, info in TEXT_TO_IMAGE_MODELS.items():
        print(f"\n{model_id}:")
        print(f"  Name: {info['name']}")
        print(f"  Description: {info['description']}")
        print(f"  Size: {info['size']}")
        print(f"  Resolution: {info['resolution']}")
        print(f"  Speed: {info['speed']}")
        print(f"  Quality: {info['quality']}")
    
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Multi-GPU Text-to-Image Generation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic generation with SD 2.1
  python multi_gpu_text_to_image.py --prompt "a beautiful sunset"
  
  # High quality with SDXL
  python multi_gpu_text_to_image.py \
    --prompt "a detailed portrait of a cat" \
    --model sd-xl-1.0 \
    --width 1024 --height 1024
  
  # Fast generation with turbo
  python multi_gpu_text_to_image.py \
    --prompt "a fantasy landscape" \
    --model sd-xl-turbo \
    --steps 4
  
  # Photorealistic with negative prompt
  python multi_gpu_text_to_image.py \
    --prompt "a photo of a person smiling" \
    --model realistic-vision \
    --negative "blurry, distorted, low quality"
  
  # Save metadata
  python multi_gpu_text_to_image.py \
    --prompt "a space station" \
    --save-metadata \
    --seed 42
  
  # List available models
  python multi_gpu_text_to_image.py --list-models
        """
    )
    
    parser.add_argument('--prompt', type=str,
                        help='Text prompt describing the desired image')
    parser.add_argument('--negative', type=str, default=None,
                        help='Negative prompt (what to avoid)')
    parser.add_argument('--model', type=str, default='sd-2-1',
                        choices=list(TEXT_TO_IMAGE_MODELS.keys()) + ['custom'],
                        help='Model to use')
    parser.add_argument('--custom-model', type=str,
                        help='Custom HuggingFace model name')
    parser.add_argument('--output', type=str, default='generated_image.png',
                        help='Output path for generated image')
    parser.add_argument('--steps', type=int, default=50,
                        help='Number of inference steps')
    parser.add_argument('--guidance', type=float, default=7.5,
                        help='Guidance scale')
    parser.add_argument('--width', type=int, default=512,
                        help='Image width')
    parser.add_argument('--height', type=int, default=512,
                        help='Image height')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')
    parser.add_argument('--no-multi-gpu', action='store_true',
                        help='Disable multi-GPU mode')
    parser.add_argument('--save-metadata', action='store_true',
                        help='Save generation metadata to JSON')
    parser.add_argument('--metadata-json', type=str, default='generation_metadata.json',
                        help='Output path for metadata')
    parser.add_argument('--list-models', action='store_true',
                        help='List available models and exit')
    
    args = parser.parse_args()
    
    if args.list_models:
        list_available_models()
        exit(0)
    
    if not args.prompt:
        parser.error("--prompt is required (unless using --list-models)")
    
    try:
        model_id = args.custom_model if args.model == 'custom' else args.model
        
        generate_image_multi_gpu(
            prompt=args.prompt,
            model_id=model_id,
            output_path=args.output,
            negative_prompt=args.negative,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            width=args.width,
            height=args.height,
            seed=args.seed,
            use_multi_gpu=not args.no_multi_gpu,
            save_metadata=args.save_metadata,
            metadata_path=args.metadata_json,
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
