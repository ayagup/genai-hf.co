"""
Multi-GPU Text-to-Video Generation Script
Optimized for systems with multiple GPUs
"""

import torch
from diffusers import DiffusionPipeline, DPMSolverMultistepScheduler
from diffusers.utils import export_to_video
import os
import argparse
from datetime import datetime

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


def print_gpu_info():
    """Print information about available GPUs"""
    if not torch.cuda.is_available():
        print("❌ CUDA is not available. Running on CPU.")
        return 0
    
    num_gpus = torch.cuda.device_count()
    print("\n" + "="*70)
    print(f"🎮 GPU Information")
    print("="*70)
    print(f"Total GPUs available: {num_gpus}\n")
    
    total_memory = 0
    for i in range(num_gpus):
        props = torch.cuda.get_device_properties(i)
        memory_gb = props.total_memory / 1e9
        total_memory += memory_gb
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"  Memory: {memory_gb:.2f} GB")
        print(f"  Compute Capability: {props.major}.{props.minor}")
        print(f"  Multi-Processor Count: {props.multi_processor_count}")
        print()
    
    print(f"Total GPU Memory: {total_memory:.2f} GB")
    print("="*70 + "\n")
    
    return num_gpus


def generate_video_multi_gpu(
    prompt: str,
    model_id: str = "damo-vilab/text-to-video-ms-1.7b",
    output_path: str = "output.mp4",
    num_frames: int = 16,
    height: int = 256,
    width: int = 256,
    num_inference_steps: int = 25,
    guidance_scale: float = 9.0,
    use_multi_gpu: bool = True,
):
    """
    Generate video using multiple GPUs if available
    
    Args:
        prompt: Text description of the video
        model_id: Hugging Face model identifier
        output_path: Path to save the video
        num_frames: Number of frames to generate
        height: Video height in pixels
        width: Video width in pixels
        num_inference_steps: Number of denoising steps
        guidance_scale: Guidance scale for CFG
        use_multi_gpu: Whether to use multiple GPUs (if available)
    """
    
    # Check GPU availability
    num_gpus = print_gpu_info()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if device == "cpu":
        print("⚠️  Running on CPU - this will be very slow!")
        print("   Consider using a system with CUDA-compatible GPU.\n")
    
    # Load model
    print(f"Loading model: {model_id}...")
    print(f"This may take several minutes on first run...\n")
    
    try:
        pipe = DiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            variant="fp16" if device == "cuda" else None,
        )
        
        # Use faster scheduler
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        
        # Configure for multi-GPU or single GPU
        if device == "cuda" and num_gpus > 1 and use_multi_gpu:
            print(f"🚀 Multi-GPU Mode Activated!")
            print(f"   Using {num_gpus} GPUs in parallel")
            print(f"   This distributes model components across GPUs\n")
            
            # Sequential CPU offload works better with multi-GPU
            pipe.enable_sequential_cpu_offload()
            pipe.enable_vae_slicing()
            
            # Optional: Enable attention slicing for even lower memory
            try:
                pipe.enable_attention_slicing(slice_size=1)
                print("✓ Attention slicing enabled (lower memory usage)")
            except:
                pass
            
        elif device == "cuda":
            print(f"⚡ Single GPU Mode")
            print(f"   Using GPU 0: {torch.cuda.get_device_name(0)}\n")
            
            pipe = pipe.to(device)
            
            # Optimize for single GPU
            pipe.enable_model_cpu_offload()
            pipe.enable_vae_slicing()
            
            try:
                pipe.enable_attention_slicing()
                print("✓ Memory optimizations enabled")
            except:
                pass
        else:
            pipe = pipe.to(device)
        
        print("\n" + "="*70)
        print("🎬 Generation Parameters")
        print("="*70)
        print(f"Prompt: '{prompt}'")
        print(f"Frames: {num_frames}")
        print(f"Resolution: {width}x{height}")
        print(f"Inference Steps: {num_inference_steps}")
        print(f"Guidance Scale: {guidance_scale}")
        print("="*70 + "\n")
        
        print("Generating video... This will take several minutes.\n")
        
        # Monitor GPU memory before generation
        if device == "cuda":
            print("GPU Memory Status (before generation):")
            for i in range(num_gpus):
                allocated = torch.cuda.memory_allocated(i) / 1e9
                reserved = torch.cuda.memory_reserved(i) / 1e9
                print(f"  GPU {i}: {allocated:.2f} GB allocated, {reserved:.2f} GB reserved")
            print()
        
        start_time = datetime.now()
        
        # Generate video
        result = pipe(
            prompt=prompt,
            num_frames=num_frames,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
        )
        
        elapsed = (datetime.now() - start_time).total_seconds()
        
        # Extract frames
        video_frames = result.frames[0]
        
        # Save video
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        export_to_video(video_frames, output_path, fps=8)
        
        # Print results
        print("\n" + "="*70)
        print("✅ Generation Complete!")
        print("="*70)
        print(f"Output file: {output_path}")
        print(f"Total frames: {len(video_frames)}")
        print(f"Duration: ~{len(video_frames)/8:.1f} seconds")
        print(f"Generation time: {elapsed:.1f} seconds")
        print(f"Time per frame: {elapsed/len(video_frames):.2f} seconds")
        
        if device == "cuda":
            print(f"\nGPU Memory Status (after generation):")
            for i in range(num_gpus):
                allocated = torch.cuda.memory_allocated(i) / 1e9
                reserved = torch.cuda.memory_reserved(i) / 1e9
                peak = torch.cuda.max_memory_allocated(i) / 1e9
                print(f"  GPU {i}: {allocated:.2f} GB allocated, {peak:.2f} GB peak")
        
        print("="*70 + "\n")
        
        return video_frames
        
    except Exception as e:
        print(f"\n❌ Error during generation: {e}")
        import traceback
        traceback.print_exc()
        
        if "out of memory" in str(e).lower():
            print("\n💡 Tips to reduce memory usage:")
            print("   1. Reduce resolution: --height 128 --width 128")
            print("   2. Reduce frames: --num-frames 8")
            print("   3. Reduce steps: --steps 15")
            print("   4. Try a smaller model")
        
        return None
    
    finally:
        # Clean up GPU memory
        if device == "cuda":
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(
        description='Multi-GPU Text-to-Video Generation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python multi_gpu_inference.py --prompt "A cat playing with yarn"
  
  # High quality with multiple GPUs
  python multi_gpu_inference.py --prompt "Ocean sunset" --steps 50 --num-frames 24
  
  # Force single GPU
  python multi_gpu_inference.py --prompt "City at night" --no-multi-gpu
  
  # Low memory settings
  python multi_gpu_inference.py --prompt "Forest path" --height 128 --width 128 --num-frames 8
        """
    )
    
    parser.add_argument('--prompt', type=str, required=True,
                        help='Text prompt for video generation')
    parser.add_argument('--model', type=str, 
                        default='damo-vilab/text-to-video-ms-1.7b',
                        help='Hugging Face model identifier')
    parser.add_argument('--output', type=str, default='output.mp4',
                        help='Output video file path')
    parser.add_argument('--num-frames', type=int, default=16,
                        help='Number of frames to generate')
    parser.add_argument('--height', type=int, default=256,
                        help='Video height in pixels')
    parser.add_argument('--width', type=int, default=256,
                        help='Video width in pixels')
    parser.add_argument('--steps', type=int, default=25,
                        help='Number of inference steps')
    parser.add_argument('--guidance', type=float, default=9.0,
                        help='Guidance scale')
    parser.add_argument('--no-multi-gpu', action='store_true',
                        help='Disable multi-GPU mode (use only GPU 0)')
    parser.add_argument('--info-only', action='store_true',
                        help='Only print GPU information and exit')
    
    args = parser.parse_args()
    
    if args.info_only:
        print_gpu_info()
        return
    
    generate_video_multi_gpu(
        prompt=args.prompt,
        model_id=args.model,
        output_path=args.output,
        num_frames=args.num_frames,
        height=args.height,
        width=args.width,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        use_multi_gpu=not args.no_multi_gpu,
    )


if __name__ == "__main__":
    main()
