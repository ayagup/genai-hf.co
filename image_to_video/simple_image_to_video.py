"""
Simple Image-to-Video Example
Quick test for image-to-video generation
"""

import torch
from diffusers import StableVideoDiffusionPipeline
from diffusers.utils import load_image, export_to_video
from PIL import Image
import os
import gc

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Memory optimization
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def simple_image_to_video(
    image_path: str,
    output_path: str = "output_video.mp4",
    num_frames: int = 14,  # Reduced from 25 for memory efficiency
    motion_strength: int = 127,
):
    """
    Convert an image to video using Stable Video Diffusion
    
    Args:
        image_path: Path to input image (local file or URL)
        output_path: Path to save output video
        num_frames: Number of frames (14 or 25, must be exact - 14 recommended for T4 GPUs)
        motion_strength: Motion strength (0-255, higher = more motion)
    """
    
    # Clear GPU memory from any previous runs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        print("🧹 Cleared GPU memory cache\n")
    
    # Check GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_gpus = torch.cuda.device_count() if device == "cuda" else 0
    
    print(f"\n{'='*60}")
    print("Simple Image-to-Video Generation")
    print(f"{'='*60}")
    print(f"Device: {device}")
    if num_gpus > 0:
        print(f"GPUs: {num_gpus}")
        for i in range(num_gpus):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    print(f"{'='*60}\n")
    
    # Load image
    print(f"Loading image: {image_path}")
    if image_path.startswith('http://') or image_path.startswith('https://'):
        image = load_image(image_path)
    else:
        image = Image.open(image_path)
    
    # Resize to 576x576 (recommended for SVD)
    image = image.resize((576, 576), Image.LANCZOS)
    print(f"Image size: {image.size[0]}x{image.size[1]}")
    
    # Validate num_frames (SVD only supports 14 or 25)
    if num_frames not in [14, 25]:
        print(f"⚠️  Warning: num_frames must be 14 or 25. Using 14 (memory efficient)")
        num_frames = 14
    
    # Load model
    print(f"\nLoading Stable Video Diffusion model...")
    print("(This will download ~7GB on first run)\n")
    
    pipe = StableVideoDiffusionPipeline.from_pretrained(
        "stabilityai/stable-video-diffusion-img2vid",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        variant="fp16" if device == "cuda" else None,
    )
    
    # Optimize for GPU - ALWAYS use CPU offloading for memory efficiency
    if device == "cuda":
        print(f"🚀 Memory-optimized mode (CPU offloading)")
        if num_gpus > 1:
            print(f"   Distributing across {num_gpus} GPUs\n")
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(device)
    
    print("Generating video...")
    print(f"  Frames: {num_frames}")
    print(f"  Motion strength: {motion_strength}")
    print(f"  Decode chunk size: 2 (memory efficient)")
    print(f"  This will take 3-5 minutes...\n")
    
    # Generate with aggressive memory optimization
    frames = pipe(
        image=image,
        num_frames=num_frames,
        motion_bucket_id=motion_strength,
        decode_chunk_size=2,  # Reduced from 8 for lower memory usage
    ).frames[0]
    
    # Save
    export_to_video(frames, output_path, fps=7)
    
    print(f"\n✅ Success!")
    print(f"Video saved to: {output_path}")
    print(f"Frames: {len(frames)}")
    print(f"Duration: ~{len(frames)/7:.1f} seconds\n")
    
    return frames


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Simple Image-to-Video Generation')
    parser.add_argument('--image', type=str, required=True,
                        help='Path to input image')
    parser.add_argument('--output', type=str, default='output_video.mp4',
                        help='Output video path')
    parser.add_argument('--frames', type=int, default=14,
                        help='Number of frames (14 or 25, 14 recommended for T4 GPUs)')
    parser.add_argument('--motion', type=int, default=127,
                        help='Motion strength (0-255)')
    
    args = parser.parse_args()
    
    try:
        simple_image_to_video(
            image_path=args.image,
            output_path=args.output,
            num_frames=args.frames,
            motion_strength=args.motion,
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
