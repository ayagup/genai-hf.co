"""
Simple Text-to-Video Inference Example
A simplified version for quick testing with publicly available models
"""

import torch
from diffusers import DiffusionPipeline, DPMSolverMultistepScheduler
from diffusers.utils import export_to_video
import os

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


def generate_video(
    prompt: str,
    output_path: str = "output.mp4",
    model_id: str = "damo-vilab/text-to-video-ms-1.7b",
    num_frames: int = 16,
    height: int = 256,
    width: int = 256,
):
    """
    Generate a video from a text prompt using OpenSora
    
    Args:
        prompt: Text description of the video to generate
        output_path: Path to save the output video
        model_id: Hugging Face model identifier
        num_frames: Number of frames to generate
        height: Video height in pixels
        width: Video width in pixels
    """
    
    # Determine device and check for multiple GPUs
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print(f"Using device: {device}")
        print(f"Number of GPUs available: {num_gpus}")
        for i in range(num_gpus):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"    Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
    else:
        print(f"Using device: {device}")
    
    # Load model
    print(f"\nLoading model: {model_id}...")
    pipe = DiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        variant="fp16" if device == "cuda" else None,
    )
    
    # Use faster scheduler
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    
    # Multi-GPU setup
    if device == "cuda" and torch.cuda.device_count() > 1:
        print(f"\n🚀 Multi-GPU mode enabled: Using {torch.cuda.device_count()} GPUs")
        # Enable sequential CPU offload for better multi-GPU memory management
        pipe.enable_sequential_cpu_offload()
        pipe.enable_vae_slicing()
        # Note: DiffusionPipeline handles multi-GPU automatically via accelerate
    else:
        pipe = pipe.to(device)
        # Enable optimizations for single GPU
        if device == "cuda":
            pipe.enable_model_cpu_offload()
            pipe.enable_vae_slicing()
    
    # Generate video
    print(f"Generating video for prompt: '{prompt}'")
    result = pipe(
        prompt=prompt,
        num_frames=num_frames,
        height=height,
        width=width,
        num_inference_steps=50,
        guidance_scale=7.5,
    )
    
    # Extract frames
    video_frames = result.frames[0]
    
    # Export to video file
    export_to_video(video_frames, output_path, fps=8)
    print(f"Video saved to: {output_path}")
    
    return video_frames


if __name__ == "__main__":
    # Example usage
    prompt = "A beautiful sunset over the ocean with waves crashing on the beach"
    
    try:
        frames = generate_video(
            prompt=prompt,
            output_path="sunset_video.mp4",
            num_frames=16,
            height=256,
            width=256,
        )
        print(f"Successfully generated {len(frames)} frames!")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
