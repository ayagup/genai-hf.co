"""
Batch Image-to-Video Generation with Multi-GPU Support
Process multiple images to videos in batch mode
"""

import torch
from diffusers import StableVideoDiffusionPipeline, I2VGenXLPipeline
from diffusers.utils import load_image, export_to_video
from PIL import Image
import os
import json
from datetime import datetime
from pathlib import Path
import argparse


def load_and_prepare_image(image_path: str, target_size: int = 576):
    """Load and prepare image for video generation"""
    if image_path.startswith('http://') or image_path.startswith('https://'):
        image = load_image(image_path)
    else:
        image = Image.open(image_path)
    
    # Resize while maintaining aspect ratio
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    
    if aspect_ratio > 1:
        new_width = target_size
        new_height = int(target_size / aspect_ratio)
    else:
        new_height = target_size
        new_width = int(target_size * aspect_ratio)
    
    # Make dimensions divisible by 8
    new_width = (new_width // 8) * 8
    new_height = (new_height // 8) * 8
    
    image = image.resize((new_width, new_height), Image.LANCZOS)
    return image


def batch_generate_videos(
    image_paths: list,
    prompts: list = None,
    output_dir: str = "batch_outputs",
    model_id: str = "stabilityai/stable-video-diffusion-img2vid",
    num_frames: int = 25,
    num_inference_steps: int = 25,
    fps: int = 7,
    use_text_guidance: bool = False,
):
    """
    Generate videos from multiple images in batch
    
    Args:
        image_paths: List of paths to input images
        prompts: List of text prompts (for text-guided models, optional)
        output_dir: Directory to save output videos
        model_id: Hugging Face model identifier
        num_frames: Number of frames per video
        num_inference_steps: Number of denoising steps
        fps: Frames per second
        use_text_guidance: Whether to use text-guided model
    """
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Determine device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    
    print(f"\n{'='*70}")
    print(f"Batch Image-to-Video Generation")
    print(f"{'='*70}")
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPUs: {num_gpus}")
        for i in range(num_gpus):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    print(f"Total images: {len(image_paths)}")
    print(f"Output directory: {output_dir}")
    print(f"{'='*70}\n")
    
    # Load model once
    print(f"Loading model: {model_id}...")
    
    try:
        if use_text_guidance:
            pipe = I2VGenXLPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                variant="fp16" if device == "cuda" else None,
            )
        else:
            pipe = StableVideoDiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                variant="fp16" if device == "cuda" else None,
            )
        
        # Optimize for multi-GPU
        if device == "cuda" and num_gpus > 1:
            print(f"🚀 Using {num_gpus} GPUs for parallel processing\n")
            pipe.enable_model_cpu_offload()
            # Note: StableVideoDiffusionPipeline and I2VGenXLPipeline handle VAE differently
        elif device == "cuda":
            pipe = pipe.to(device)
        else:
            pipe = pipe.to(device)
        
        print("✓ Model loaded successfully\n")
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Track results
    results = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Process each image
    for idx, image_path in enumerate(image_paths):
        print(f"\n{'='*70}")
        print(f"Processing [{idx+1}/{len(image_paths)}]: {image_path}")
        print(f"{'='*70}")
        
        try:
            # Load and prepare image
            image = load_and_prepare_image(image_path, 576)
            print(f"Image size: {image.size[0]}x{image.size[1]}")
            
            # Get prompt if available
            prompt = prompts[idx] if prompts and idx < len(prompts) else None
            if prompt and use_text_guidance:
                print(f"Prompt: '{prompt}'")
            
            # Generate filename
            image_name = Path(image_path).stem
            output_file = output_path / f"video_{timestamp}_{idx:03d}_{image_name}.mp4"
            
            print(f"Generating video...")
            start_time = datetime.now()
            
            # Generate video
            if use_text_guidance and prompt:
                frames = pipe(
                    prompt=prompt,
                    image=image,
                    num_frames=num_frames,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=9.0,
                ).frames[0]
            else:
                frames = pipe(
                    image=image,
                    num_frames=num_frames,
                    num_inference_steps=num_inference_steps,
                    decode_chunk_size=8,
                ).frames[0]
            
            elapsed = (datetime.now() - start_time).total_seconds()
            
            # Export video
            export_to_video(frames, str(output_file), fps=fps)
            
            print(f"✓ Success!")
            print(f"  Output: {output_file}")
            print(f"  Frames: {len(frames)}")
            print(f"  Duration: {len(frames)/fps:.1f}s")
            print(f"  Time: {elapsed:.1f}s")
            
            results.append({
                "index": idx,
                "input_image": image_path,
                "prompt": prompt,
                "output_file": str(output_file),
                "num_frames": len(frames),
                "generation_time": elapsed,
                "status": "success"
            })
            
            # Clean up GPU memory
            if device == "cuda":
                torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"✗ Error: {e}")
            results.append({
                "index": idx,
                "input_image": image_path,
                "prompt": prompt,
                "output_file": None,
                "status": "failed",
                "error": str(e)
            })
            
            if device == "cuda":
                torch.cuda.empty_cache()
    
    # Save metadata
    metadata_file = output_path / f"metadata_{timestamp}.json"
    with open(metadata_file, 'w') as f:
        json.dump({
            "timestamp": timestamp,
            "model": model_id,
            "parameters": {
                "num_frames": num_frames,
                "num_inference_steps": num_inference_steps,
                "fps": fps,
                "use_text_guidance": use_text_guidance,
            },
            "results": results
        }, f, indent=2)
    
    # Print summary
    print(f"\n{'='*70}")
    print(f"Batch Generation Complete!")
    print(f"{'='*70}")
    print(f"Total images: {len(image_paths)}")
    print(f"Successful: {sum(1 for r in results if r['status'] == 'success')}")
    print(f"Failed: {sum(1 for r in results if r['status'] == 'failed')}")
    print(f"Total time: {sum(r.get('generation_time', 0) for r in results if r['status'] == 'success'):.1f}s")
    print(f"Metadata saved to: {metadata_file}")
    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(description='Batch Image-to-Video Generation')
    parser.add_argument('--images', nargs='+', required=True,
                        help='Paths to input images')
    parser.add_argument('--prompts', nargs='+', default=None,
                        help='Text prompts (one per image, for text-guided models)')
    parser.add_argument('--output-dir', type=str, default='batch_outputs',
                        help='Output directory for videos')
    parser.add_argument('--model', type=str, 
                        default='stabilityai/stable-video-diffusion-img2vid',
                        help='Model ID from Hugging Face')
    parser.add_argument('--frames', type=int, default=25,
                        help='Number of frames per video')
    parser.add_argument('--steps', type=int, default=25,
                        help='Number of inference steps')
    parser.add_argument('--fps', type=int, default=7,
                        help='Frames per second')
    parser.add_argument('--text-guided', action='store_true',
                        help='Use text-guided model (requires prompts)')
    
    args = parser.parse_args()
    
    batch_generate_videos(
        image_paths=args.images,
        prompts=args.prompts,
        output_dir=args.output_dir,
        model_id=args.model,
        num_frames=args.frames,
        num_inference_steps=args.steps,
        fps=args.fps,
        use_text_guidance=args.text_guided,
    )


if __name__ == "__main__":
    # Example usage when run directly
    if __name__ == "__main__":
        main()
