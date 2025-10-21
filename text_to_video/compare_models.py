"""
Quick comparison of different text-to-video models
Generate the same prompt with multiple models for comparison
"""

import torch
from diffusers import DiffusionPipeline, DPMSolverMultistepScheduler
from diffusers.utils import export_to_video
import os
from datetime import datetime

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Models to compare
MODELS_TO_TEST = [
    {
        "name": "ModelScope",
        "id": "damo-vilab/text-to-video-ms-1.7b",
        "frames": 16,
        "size": 256,
    },
    {
        "name": "Zeroscope-576w",
        "id": "cerspense/zeroscope_v2_576w",
        "frames": 16,
        "size": 320,  # Reduced for memory
    },
]


def test_model(prompt: str, model_info: dict, output_dir: str = "comparison"):
    """Test a single model"""
    
    model_name = model_info["name"]
    model_id = model_info["id"]
    
    print(f"\n{'='*70}")
    print(f"Testing: {model_name}")
    print(f"{'='*70}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    try:
        # Load model
        print(f"Loading {model_id}...")
        pipe = DiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            variant="fp16" if device == "cuda" else None,
        )
        
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        pipe = pipe.to(device)
        
        if device == "cuda":
            pipe.enable_model_cpu_offload()
            pipe.enable_vae_slicing()
        
        # Generate
        print(f"Generating video...")
        start_time = datetime.now()
        
        result = pipe(
            prompt=prompt,
            num_frames=model_info["frames"],
            height=model_info["size"],
            width=model_info["size"],
            num_inference_steps=25,
            guidance_scale=9.0,
        )
        
        elapsed = (datetime.now() - start_time).total_seconds()
        
        # Save
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{model_name.lower().replace(' ', '_')}.mp4")
        
        video_frames = result.frames[0]
        export_to_video(video_frames, output_path, fps=8)
        
        print(f"✓ Success!")
        print(f"  Time: {elapsed:.1f}s")
        print(f"  Output: {output_path}")
        print(f"  Frames: {len(video_frames)}")
        
        # Clean up
        del pipe
        if device == "cuda":
            torch.cuda.empty_cache()
        
        return True
        
    except Exception as e:
        print(f"✗ Failed: {e}")
        if device == "cuda":
            torch.cuda.empty_cache()
        return False


def main():
    prompt = "A golden retriever puppy playing in a sunny garden with flowers"
    
    print("\n" + "="*70)
    print("Model Comparison Test")
    print("="*70)
    print(f"Prompt: '{prompt}'")
    print(f"Output directory: comparison/")
    print("="*70)
    
    results = []
    for model_info in MODELS_TO_TEST:
        success = test_model(prompt, model_info)
        results.append((model_info["name"], success))
    
    # Summary
    print("\n" + "="*70)
    print("Summary")
    print("="*70)
    for model_name, success in results:
        status = "✓ Success" if success else "✗ Failed"
        print(f"{model_name}: {status}")
    
    print("\nCheck the 'comparison/' folder for generated videos!")


if __name__ == "__main__":
    main()
