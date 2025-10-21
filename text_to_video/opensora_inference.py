"""
OpenSora Inference Script using Hugging Face Models
This script demonstrates how to use OpenSora for text-to-video generation
"""

import torch
from diffusers import DiffusionPipeline
from diffusers.utils import export_to_video
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description='OpenSora Text-to-Video Inference')
    parser.add_argument('--prompt', type=str, required=True,
                        help='Text prompt for video generation')
    parser.add_argument('--model', type=str, 
                        default='hpcai-tech/OpenSora',
                        help='Hugging Face model identifier')
    parser.add_argument('--num-frames', type=int, default=16,
                        help='Number of frames to generate')
    parser.add_argument('--height', type=int, default=256,
                        help='Video height in pixels')
    parser.add_argument('--width', type=int, default=256,
                        help='Video width in pixels')
    parser.add_argument('--num-inference-steps', type=int, default=50,
                        help='Number of denoising steps')
    parser.add_argument('--guidance-scale', type=float, default=7.5,
                        help='Guidance scale for classifier-free guidance')
    parser.add_argument('--output', type=str, default='output.mp4',
                        help='Output video file path')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu', 'mps'],
                        help='Device to run inference on')
    
    args = parser.parse_args()
    
    # Set random seed if provided
    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
    
    # Check device availability
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = 'cpu'
    else:
        device = args.device
    
    print(f"Using device: {device}")
    print(f"Loading model: {args.model}")
    
    # Load the OpenSora model
    try:
        pipe = DiffusionPipeline.from_pretrained(
            args.model,
            torch_dtype=torch.float16 if device == 'cuda' else torch.float32,
            variant="fp16" if device == 'cuda' else None,
        )
        pipe = pipe.to(device)
        
        # Enable memory optimizations if on CUDA
        if device == 'cuda':
            pipe.enable_model_cpu_offload()
            pipe.enable_vae_slicing()
            
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Trying alternative loading method...")
        # Alternative: try loading specific OpenSora models
        try:
            from diffusers import TextToVideoSDPipeline
            pipe = TextToVideoSDPipeline.from_pretrained(
                args.model,
                torch_dtype=torch.float16 if device == 'cuda' else torch.float32,
            )
            pipe = pipe.to(device)
        except Exception as e2:
            print(f"Alternative loading also failed: {e2}")
            return
    
    print(f"\nGenerating video with prompt: '{args.prompt}'")
    print(f"Parameters:")
    print(f"  - Frames: {args.num_frames}")
    print(f"  - Resolution: {args.width}x{args.height}")
    print(f"  - Inference steps: {args.num_inference_steps}")
    print(f"  - Guidance scale: {args.guidance_scale}")
    
    # Generate video
    try:
        video_frames = pipe(
            prompt=args.prompt,
            num_frames=args.num_frames,
            height=args.height,
            width=args.width,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
        ).frames[0]
        
        # Create output directory if it doesn't exist
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Export to video
        export_to_video(video_frames, args.output, fps=8)
        
        print(f"\n✓ Video successfully generated and saved to: {args.output}")
        print(f"  Total frames: {len(video_frames)}")
        
    except Exception as e:
        print(f"Error during video generation: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
