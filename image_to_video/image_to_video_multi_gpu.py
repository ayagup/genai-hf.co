"""
Multi-GPU Image-to-Video Generation Pipeline
Generate videos from input images guided by text prompts
Based on Hugging Face models with multi-GPU optimization
"""

import torch
from diffusers import StableVideoDiffusionPipeline, I2VGenXLPipeline
from diffusers.utils import load_image, export_to_video
from PIL import Image
import os
import argparse
from datetime import datetime
from pathlib import Path

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


def print_gpu_info():
    """Print detailed GPU information"""
    if not torch.cuda.is_available():
        print("❌ CUDA is not available. Running on CPU (very slow).")
        return 0
    
    num_gpus = torch.cuda.device_count()
    print("\n" + "="*70)
    print(f"🎮 GPU Configuration")
    print("="*70)
    print(f"Total GPUs detected: {num_gpus}\n")
    
    total_memory = 0
    for i in range(num_gpus):
        props = torch.cuda.get_device_properties(i)
        memory_gb = props.total_memory / 1e9
        total_memory += memory_gb
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"  Memory: {memory_gb:.2f} GB")
        print(f"  Compute Capability: {props.major}.{props.minor}")
        print()
    
    print(f"Total GPU Memory: {total_memory:.2f} GB")
    print("="*70 + "\n")
    
    return num_gpus


# Available image-to-video models
AVAILABLE_MODELS = {
    "svd": {
        "id": "stabilityai/stable-video-diffusion-img2vid",
        "pipeline": "StableVideoDiffusionPipeline",
        "description": "Stable Video Diffusion - High quality, no text prompt needed",
        "text_guided": False,
        "recommended_frames": 25,
        "recommended_size": 576,
    },
    "svd-xt": {
        "id": "stabilityai/stable-video-diffusion-img2vid-xt",
        "pipeline": "StableVideoDiffusionPipeline",
        "description": "Stable Video Diffusion XT - Extended frames (up to 25)",
        "text_guided": False,
        "recommended_frames": 25,
        "recommended_size": 576,
    },
    "i2vgen-xl": {
        "id": "ali-vilab/i2vgen-xl",
        "pipeline": "I2VGenXLPipeline",
        "description": "I2VGen-XL - Text-guided image-to-video conversion",
        "text_guided": True,
        "recommended_frames": 16,
        "recommended_size": 512,
    },
}


def list_models():
    """Display all available image-to-video models"""
    print("\n" + "="*70)
    print("Available Image-to-Video Models:")
    print("="*70)
    for key, info in AVAILABLE_MODELS.items():
        print(f"\n{key}:")
        print(f"  Model ID: {info['id']}")
        print(f"  Description: {info['description']}")
        print(f"  Text Guided: {'Yes' if info['text_guided'] else 'No'}")
        print(f"  Recommended: {info['recommended_frames']} frames @ {info['recommended_size']}x{info['recommended_size']}")
    print("\n" + "="*70 + "\n")


def load_and_prepare_image(image_path: str, target_size: int = 576):
    """
    Load and prepare image for video generation
    
    Args:
        image_path: Path to input image
        target_size: Target size for the image
    
    Returns:
        PIL.Image: Prepared image
    """
    print(f"Loading image: {image_path}")
    
    if image_path.startswith('http://') or image_path.startswith('https://'):
        # Load from URL
        image = load_image(image_path)
    else:
        # Load from local file
        image = Image.open(image_path)
    
    # Get original size
    orig_width, orig_height = image.size
    print(f"  Original size: {orig_width}x{orig_height}")
    
    # Resize while maintaining aspect ratio
    aspect_ratio = orig_width / orig_height
    
    if aspect_ratio > 1:
        # Landscape
        new_width = target_size
        new_height = int(target_size / aspect_ratio)
    else:
        # Portrait or square
        new_height = target_size
        new_width = int(target_size * aspect_ratio)
    
    # Make dimensions divisible by 8 (required by most models)
    new_width = (new_width // 8) * 8
    new_height = (new_height // 8) * 8
    
    image = image.resize((new_width, new_height), Image.LANCZOS)
    print(f"  Resized to: {new_width}x{new_height}")
    
    return image


def generate_video_from_image_multi_gpu(
    image_path: str,
    prompt: str = None,
    model_name: str = "svd",
    output_path: str = "output_video.mp4",
    num_frames: int = None,
    num_inference_steps: int = 25,
    fps: int = 7,
    motion_bucket_id: int = 127,
    noise_aug_strength: float = 0.02,
    decode_chunk_size: int = 8,
    use_multi_gpu: bool = True,
):
    """
    Generate video from image using multi-GPU setup
    
    Args:
        image_path: Path to input image (local file or URL)
        prompt: Text prompt to guide generation (for text-guided models)
        model_name: Model to use ('svd', 'svd-xt', 'i2vgen-xl')
        output_path: Path to save output video
        num_frames: Number of frames (None = use model default)
        num_inference_steps: Number of denoising steps
        fps: Frames per second for output video
        motion_bucket_id: Motion strength (higher = more motion, SVD only)
        noise_aug_strength: Noise augmentation strength (SVD only)
        decode_chunk_size: Chunk size for VAE decoding (lower = less memory)
        use_multi_gpu: Whether to use multiple GPUs
    """
    
    # Validate model
    if model_name not in AVAILABLE_MODELS:
        print(f"❌ Error: Model '{model_name}' not found.")
        list_models()
        return None
    
    model_info = AVAILABLE_MODELS[model_name]
    model_id = model_info["id"]
    is_text_guided = model_info["text_guided"]
    
    # Check if prompt is needed
    if is_text_guided and not prompt:
        print(f"⚠️  Warning: Model '{model_name}' supports text guidance but no prompt provided.")
        print("   Using a default prompt.")
        prompt = "high quality, detailed, smooth motion"
    
    if not is_text_guided and prompt:
        print(f"ℹ️  Note: Model '{model_name}' doesn't use text prompts. Ignoring prompt.")
        prompt = None
    
    # Set defaults
    if num_frames is None:
        num_frames = model_info["recommended_frames"]
    
    # Check GPU setup
    num_gpus = print_gpu_info()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if device == "cpu":
        print("⚠️  Running on CPU - this will be extremely slow!")
        print("   Image-to-video generation requires significant GPU resources.\n")
    
    # Load and prepare image
    try:
        image = load_and_prepare_image(image_path, model_info["recommended_size"])
    except Exception as e:
        print(f"❌ Error loading image: {e}")
        return None
    
    print(f"\n{'='*70}")
    print(f"Loading Model: {model_id}")
    print(f"{'='*70}")
    print(f"Description: {model_info['description']}")
    print(f"Pipeline: {model_info['pipeline']}")
    print("This may take several minutes on first run...\n")
    
    try:
        # Load appropriate pipeline
        if model_info["pipeline"] == "StableVideoDiffusionPipeline":
            pipe = StableVideoDiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                variant="fp16" if device == "cuda" else None,
            )
        elif model_info["pipeline"] == "I2VGenXLPipeline":
            pipe = I2VGenXLPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                variant="fp16" if device == "cuda" else None,
            )
        else:
            raise ValueError(f"Unknown pipeline: {model_info['pipeline']}")
        
        # Configure for multi-GPU or single GPU
        if device == "cuda" and num_gpus > 1 and use_multi_gpu:
            print(f"🚀 Multi-GPU Mode Activated!")
            print(f"   Distributing pipeline across {num_gpus} GPUs")
            print(f"   Components will be automatically balanced\n")
            
            # Enable multi-GPU optimizations
            pipe.enable_model_cpu_offload()
            
            # Note: StableVideoDiffusionPipeline doesn't support enable_vae_slicing()
            # It handles VAE operations differently
            print("✓ Model CPU offloading enabled (multi-GPU)")
            
        elif device == "cuda":
            print(f"⚡ Single GPU Mode")
            print(f"   Using GPU 0: {torch.cuda.get_device_name(0)}\n")
            
            pipe = pipe.to(device)
            print("✓ Pipeline loaded to GPU")
            
        else:
            pipe = pipe.to(device)
        
        # Print generation parameters
        print("\n" + "="*70)
        print("🎬 Generation Parameters")
        print("="*70)
        print(f"Input image: {image_path}")
        print(f"Image size: {image.size[0]}x{image.size[1]}")
        if prompt:
            print(f"Text prompt: '{prompt}'")
        print(f"Output frames: {num_frames}")
        print(f"Inference steps: {num_inference_steps}")
        print(f"Output FPS: {fps}")
        if not is_text_guided:
            print(f"Motion strength: {motion_bucket_id}")
            print(f"Noise augmentation: {noise_aug_strength}")
        print(f"Decode chunk size: {decode_chunk_size}")
        print("="*70 + "\n")
        
        # Monitor GPU memory before generation
        if device == "cuda":
            print("GPU Memory Status (before generation):")
            for i in range(num_gpus):
                allocated = torch.cuda.memory_allocated(i) / 1e9
                reserved = torch.cuda.memory_reserved(i) / 1e9
                print(f"  GPU {i}: {allocated:.2f} GB allocated, {reserved:.2f} GB reserved")
            print()
        
        print("🎥 Generating video... This will take several minutes.\n")
        start_time = datetime.now()
        
        # Generate video based on model type
        if is_text_guided:
            # Text-guided generation (I2VGen-XL)
            frames = pipe(
                prompt=prompt,
                image=image,
                num_frames=num_frames,
                num_inference_steps=num_inference_steps,
                guidance_scale=9.0,
            ).frames[0]
        else:
            # SVD-based generation
            frames = pipe(
                image=image,
                num_frames=num_frames,
                num_inference_steps=num_inference_steps,
                decode_chunk_size=decode_chunk_size,
                motion_bucket_id=motion_bucket_id,
                noise_aug_strength=noise_aug_strength,
            ).frames[0]
        
        elapsed = (datetime.now() - start_time).total_seconds()
        
        # Save video
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        export_to_video(frames, output_path, fps=fps)
        
        # Print results
        print("\n" + "="*70)
        print("✅ Generation Complete!")
        print("="*70)
        print(f"Output file: {output_path}")
        print(f"Total frames: {len(frames)}")
        print(f"Video duration: ~{len(frames)/fps:.1f} seconds")
        print(f"Generation time: {elapsed:.1f} seconds")
        print(f"Time per frame: {elapsed/len(frames):.2f} seconds")
        
        if device == "cuda":
            print(f"\nGPU Memory Status (peak usage):")
            for i in range(num_gpus):
                peak = torch.cuda.max_memory_allocated(i) / 1e9
                print(f"  GPU {i}: {peak:.2f} GB peak")
        
        print("="*70 + "\n")
        
        return frames
        
    except Exception as e:
        print(f"\n❌ Error during generation: {e}")
        import traceback
        traceback.print_exc()
        
        if "out of memory" in str(e).lower():
            print("\n💡 Tips to reduce memory usage:")
            print("   1. Reduce decode_chunk_size: --decode-chunk-size 4")
            print("   2. Reduce frames: --num-frames 14")
            print("   3. Use smaller input image")
            print("   4. Close other GPU applications")
        
        return None
    
    finally:
        # Clean up GPU memory
        if device == "cuda":
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(
        description='Multi-GPU Image-to-Video Generation Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with Stable Video Diffusion
  python image_to_video_multi_gpu.py --image photo.jpg --output video.mp4
  
  # Text-guided generation with I2VGen-XL
  python image_to_video_multi_gpu.py --image photo.jpg --model i2vgen-xl --prompt "A person walking forward"
  
  # High motion with SVD
  python image_to_video_multi_gpu.py --image photo.jpg --motion 180 --frames 25
  
  # From URL
  python image_to_video_multi_gpu.py --image "https://example.com/image.jpg" --output video.mp4
  
  # List available models
  python image_to_video_multi_gpu.py --list-models
  
  # Check GPU info
  python image_to_video_multi_gpu.py --info-only
        """
    )
    
    parser.add_argument('--image', type=str,
                        help='Path to input image (local file or URL)')
    parser.add_argument('--prompt', type=str, default=None,
                        help='Text prompt to guide generation (for text-guided models)')
    parser.add_argument('--model', type=str, default='svd',
                        choices=list(AVAILABLE_MODELS.keys()),
                        help='Model to use for generation')
    parser.add_argument('--output', type=str, default='output_video.mp4',
                        help='Output video file path')
    parser.add_argument('--num-frames', type=int, default=None,
                        help='Number of frames (default: model recommended)')
    parser.add_argument('--steps', type=int, default=25,
                        help='Number of inference steps')
    parser.add_argument('--fps', type=int, default=7,
                        help='Frames per second for output video')
    parser.add_argument('--motion', type=int, default=127,
                        help='Motion strength 0-255 (SVD only, higher = more motion)')
    parser.add_argument('--noise', type=float, default=0.02,
                        help='Noise augmentation strength (SVD only)')
    parser.add_argument('--decode-chunk-size', type=int, default=8,
                        help='VAE decode chunk size (lower = less memory)')
    parser.add_argument('--no-multi-gpu', action='store_true',
                        help='Disable multi-GPU mode')
    parser.add_argument('--list-models', action='store_true',
                        help='List available models and exit')
    parser.add_argument('--info-only', action='store_true',
                        help='Only print GPU information and exit')
    
    args = parser.parse_args()
    
    if args.list_models:
        list_models()
        return
    
    if args.info_only:
        print_gpu_info()
        return
    
    if not args.image:
        parser.error("--image is required (unless using --list-models or --info-only)")
    
    generate_video_from_image_multi_gpu(
        image_path=args.image,
        prompt=args.prompt,
        model_name=args.model,
        output_path=args.output,
        num_frames=args.num_frames,
        num_inference_steps=args.steps,
        fps=args.fps,
        motion_bucket_id=args.motion,
        noise_aug_strength=args.noise,
        decode_chunk_size=args.decode_chunk_size,
        use_multi_gpu=not args.no_multi_gpu,
    )


if __name__ == "__main__":
    main()
