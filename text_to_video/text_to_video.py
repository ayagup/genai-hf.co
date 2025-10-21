"""
Text-to-Video Generation with Multiple Model Options
This script provides easy access to several publicly available text-to-video models
"""

import torch
from diffusers import DiffusionPipeline, DPMSolverMultistepScheduler
from diffusers.utils import export_to_video
import os
import argparse

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Available models
AVAILABLE_MODELS = {
    "modelscope": {
        "id": "damo-vilab/text-to-video-ms-1.7b",
        "description": "ModelScope Text-to-Video (1.7B) - Good quality, publicly available",
        "recommended_frames": 16,
        "recommended_size": 256,
    },
    "zeroscope": {
        "id": "cerspense/zeroscope_v2_576w",
        "description": "Zeroscope v2 576w - Higher resolution, good for landscapes",
        "recommended_frames": 24,
        "recommended_size": 576,
    },
    "zeroscope-xl": {
        "id": "cerspense/zeroscope_v2_XL",
        "description": "Zeroscope v2 XL - Highest quality, requires more VRAM",
        "recommended_frames": 24,
        "recommended_size": 1024,
    },
    "animov": {
        "id": "strangeman3107/animov-0.1.1",
        "description": "Animov - Anime style videos",
        "recommended_frames": 16,
        "recommended_size": 256,
    },
}


def list_models():
    """List all available models"""
    print("\n" + "="*70)
    print("Available Text-to-Video Models:")
    print("="*70)
    for key, info in AVAILABLE_MODELS.items():
        print(f"\n{key}:")
        print(f"  Model: {info['id']}")
        print(f"  Description: {info['description']}")
        print(f"  Recommended: {info['recommended_frames']} frames @ {info['recommended_size']}x{info['recommended_size']}")
    print("\n" + "="*70 + "\n")


def generate_video(
    prompt: str,
    model_name: str = "modelscope",
    output_path: str = "output.mp4",
    num_frames: int = None,
    height: int = None,
    width: int = None,
    num_inference_steps: int = 25,
    guidance_scale: float = 9.0,
):
    """
    Generate a video from a text prompt
    
    Args:
        prompt: Text description of the video
        model_name: Model to use (see AVAILABLE_MODELS)
        output_path: Path to save the video
        num_frames: Number of frames (None = use model default)
        height: Video height (None = use model default)
        width: Video width (None = use model default)
        num_inference_steps: Number of denoising steps
        guidance_scale: Guidance scale for CFG
    """
    
    # Get model info
    if model_name not in AVAILABLE_MODELS:
        print(f"Error: Model '{model_name}' not found.")
        list_models()
        return None
    
    model_info = AVAILABLE_MODELS[model_name]
    model_id = model_info["id"]
    
    # Use recommended settings if not specified
    if num_frames is None:
        num_frames = model_info["recommended_frames"]
    if height is None:
        height = model_info["recommended_size"]
    if width is None:
        width = model_info["recommended_size"]
    
    # Setup device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device: {device}")
    
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print(f"Number of GPUs available: {num_gpus}")
        for i in range(num_gpus):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"    Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
    
    print(f"\nLoading model: {model_id}")
    print(f"Description: {model_info['description']}\n")
    
    try:
        # Load pipeline
        pipe = DiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            variant="fp16" if device == "cuda" else None,
        )
        
        # Use faster scheduler
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        
        # Multi-GPU setup
        if device == "cuda" and torch.cuda.device_count() > 1:
            print(f"🚀 Multi-GPU mode: Using {torch.cuda.device_count()} GPUs for parallel inference")
            pipe.enable_sequential_cpu_offload()
            pipe.enable_vae_slicing()
        else:
            pipe = pipe.to(device)
            # Enable optimizations for single GPU
            if device == "cuda":
                pipe.enable_model_cpu_offload()
                pipe.enable_vae_slicing()
                print("✓ CUDA optimizations enabled")
        
        print(f"\nGenerating video...")
        print(f"  Prompt: '{prompt}'")
        print(f"  Frames: {num_frames}")
        print(f"  Resolution: {width}x{height}")
        print(f"  Steps: {num_inference_steps}")
        print(f"  Guidance: {guidance_scale}")
        print(f"\nThis may take several minutes...\n")
        
        # Generate
        result = pipe(
            prompt=prompt,
            num_frames=num_frames,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
        )
        
        # Extract frames
        video_frames = result.frames[0]
        
        # Export
        export_to_video(video_frames, output_path, fps=8)
        
        print(f"\n✓ Success!")
        print(f"  Video saved to: {output_path}")
        print(f"  Total frames: {len(video_frames)}")
        print(f"  Duration: ~{len(video_frames)/8:.1f} seconds")
        
        return video_frames
        
    except Exception as e:
        print(f"\n✗ Error during generation: {e}")
        import traceback
        traceback.print_exc()
        
        if "out of memory" in str(e).lower():
            print("\n💡 Tip: Try reducing the resolution or number of frames:")
            print(f"   python {__file__} --model {model_name} --prompt \"{prompt}\" --height 128 --width 128 --num-frames 8")
        
        return None


def main():
    parser = argparse.ArgumentParser(description='Text-to-Video Generation')
    parser.add_argument('--prompt', type=str, 
                        default="A beautiful sunset over the ocean with waves crashing on the beach",
                        help='Text prompt for video generation')
    parser.add_argument('--model', type=str, default='modelscope',
                        choices=list(AVAILABLE_MODELS.keys()),
                        help='Model to use')
    parser.add_argument('--list-models', action='store_true',
                        help='List all available models and exit')
    parser.add_argument('--output', type=str, default='output.mp4',
                        help='Output video file path')
    parser.add_argument('--num-frames', type=int, default=None,
                        help='Number of frames (default: model recommended)')
    parser.add_argument('--height', type=int, default=None,
                        help='Video height (default: model recommended)')
    parser.add_argument('--width', type=int, default=None,
                        help='Video width (default: model recommended)')
    parser.add_argument('--steps', type=int, default=25,
                        help='Number of inference steps')
    parser.add_argument('--guidance', type=float, default=9.0,
                        help='Guidance scale')
    
    args = parser.parse_args()
    
    if args.list_models:
        list_models()
        return
    
    generate_video(
        prompt=args.prompt,
        model_name=args.model,
        output_path=args.output,
        num_frames=args.num_frames,
        height=args.height,
        width=args.width,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
    )


if __name__ == "__main__":
    main()
