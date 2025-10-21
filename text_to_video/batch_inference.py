"""
Batch OpenSora Inference
Generate multiple videos from a list of prompts
"""

import torch
from diffusers import DiffusionPipeline
from diffusers.utils import export_to_video
from pathlib import Path
from datetime import datetime
import json


def batch_generate_videos(
    prompts: list,
    output_dir: str = "outputs",
    model_id: str = "hpcai-tech/OpenSora",
    num_frames: int = 16,
    height: int = 256,
    width: int = 256,
    num_inference_steps: int = 50,
    guidance_scale: float = 7.5,
):
    """
    Generate multiple videos from a list of prompts
    
    Args:
        prompts: List of text prompts
        output_dir: Directory to save output videos
        model_id: Hugging Face model identifier
        num_frames: Number of frames per video
        height: Video height in pixels
        width: Video width in pixels
        num_inference_steps: Number of denoising steps
        guidance_scale: Guidance scale for CFG
    """
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Determine device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load model once
    print(f"Loading model: {model_id}...")
    pipe = DiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    )
    pipe = pipe.to(device)
    
    # Enable optimizations
    if device == "cuda":
        pipe.enable_model_cpu_offload()
        pipe.enable_vae_slicing()
    
    # Track results
    results = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Generate videos for each prompt
    for idx, prompt in enumerate(prompts):
        print(f"\n[{idx+1}/{len(prompts)}] Generating video for: '{prompt}'")
        
        try:
            # Generate video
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
            
            # Save video
            output_file = output_path / f"video_{timestamp}_{idx:03d}.mp4"
            export_to_video(video_frames, str(output_file), fps=8)
            
            print(f"✓ Saved to: {output_file}")
            
            results.append({
                "index": idx,
                "prompt": prompt,
                "output_file": str(output_file),
                "num_frames": len(video_frames),
                "status": "success"
            })
            
        except Exception as e:
            print(f"✗ Error generating video: {e}")
            results.append({
                "index": idx,
                "prompt": prompt,
                "output_file": None,
                "status": "failed",
                "error": str(e)
            })
    
    # Save metadata
    metadata_file = output_path / f"metadata_{timestamp}.json"
    with open(metadata_file, 'w') as f:
        json.dump({
            "timestamp": timestamp,
            "model": model_id,
            "parameters": {
                "num_frames": num_frames,
                "height": height,
                "width": width,
                "num_inference_steps": num_inference_steps,
                "guidance_scale": guidance_scale,
            },
            "results": results
        }, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Batch generation complete!")
    print(f"Total prompts: {len(prompts)}")
    print(f"Successful: {sum(1 for r in results if r['status'] == 'success')}")
    print(f"Failed: {sum(1 for r in results if r['status'] == 'failed')}")
    print(f"Metadata saved to: {metadata_file}")
    print(f"{'='*60}")
    
    return results


if __name__ == "__main__":
    # Example prompts
    prompts = [
        "A golden retriever playing in the snow",
        "A colorful hot air balloon floating over mountains",
        "A steam train moving through a countryside landscape",
        "Cherry blossoms falling in a Japanese garden",
        "Northern lights dancing in the night sky",
    ]
    
    try:
        results = batch_generate_videos(
            prompts=prompts,
            output_dir="outputs",
            num_frames=16,
            height=256,
            width=256,
        )
    except Exception as e:
        print(f"Batch generation failed: {e}")
        import traceback
        traceback.print_exc()
