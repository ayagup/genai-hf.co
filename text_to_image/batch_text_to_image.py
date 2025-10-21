"""
Batch Text-to-Image Generation Pipeline
Generate multiple images from text prompts
"""

import torch
from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline
from PIL import Image
import os
import gc
import time
import json
from typing import List, Optional, Dict
from pathlib import Path

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def clear_gpu_memory():
    """Clear GPU memory cache"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()


def batch_generate_images(
    prompts: List[str],
    model_name: str = "stabilityai/stable-diffusion-2-1",
    output_dir: str = "batch_generated",
    negative_prompt: Optional[str] = None,
    num_inference_steps: int = 50,
    guidance_scale: float = 7.5,
    width: int = 512,
    height: int = 512,
    seed_start: Optional[int] = None,
    save_json: bool = True,
) -> Dict:
    """
    Batch generate images from multiple prompts
    
    Args:
        prompts: List of text prompts
        model_name: HuggingFace model identifier
        output_dir: Output directory for generated images
        negative_prompt: What to avoid in all generations
        num_inference_steps: Number of denoising steps
        guidance_scale: How closely to follow prompt
        width: Image width in pixels
        height: Image height in pixels
        seed_start: Starting seed (increments for each image)
        save_json: Save generation metadata to JSON
    
    Returns:
        Dictionary with generation results for all prompts
    """
    
    print("\n" + "="*70)
    print("🎨 Batch Text-to-Image Generation Pipeline")
    print("="*70)
    
    clear_gpu_memory()
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n📁 Output directory: {output_dir}")
    
    # Device setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_gpus = torch.cuda.device_count() if device == "cuda" else 0
    
    if device == "cuda":
        print(f"🖥️  Using GPU: {torch.cuda.get_device_name(0)}")
        if num_gpus > 1:
            print(f"   Additional GPUs available: {num_gpus - 1}")
    else:
        print("💻 Using CPU (Warning: This will be VERY slow!)")
    
    # Load model
    print(f"\n🔧 Loading model: {model_name}")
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
    
    pipe = pipe.to(device)
    
    # Enable optimizations
    if device == "cuda":
        pipe.enable_attention_slicing()
        if hasattr(pipe, 'enable_vae_slicing'):
            pipe.enable_vae_slicing()
    
    load_time = time.time() - start_time
    print(f"✓ Model loaded in {load_time:.2f}s")
    
    # Process prompts
    print("\n" + "="*70)
    print("🎬 Generating Images")
    print("="*70)
    
    all_results = {
        "model": model_name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_prompts": len(prompts),
        "resolution": {"width": width, "height": height},
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "negative_prompt": negative_prompt,
        "images": []
    }
    
    total_generation_time = 0
    
    for idx, prompt in enumerate(prompts, 1):
        print(f"\n[{idx}/{len(prompts)}] Generating image for:")
        print(f"   Prompt: {prompt[:80]}{'...' if len(prompt) > 80 else ''}")
        
        try:
            # Set seed
            if seed_start is not None:
                seed = seed_start + idx - 1
                generator = torch.Generator(device=device).manual_seed(seed)
                print(f"   Seed: {seed}")
            else:
                generator = None
                seed = None
            
            # Generate image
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
            total_generation_time += generation_time
            
            print(f"   ✓ Generated in {generation_time:.2f}s")
            
            # Save image
            # Create safe filename from prompt
            safe_prompt = "".join(c if c.isalnum() or c in (' ', '-', '_') else '_' for c in prompt)
            safe_prompt = safe_prompt[:50]  # Limit length
            output_filename = f"image_{idx:03d}_{safe_prompt}.png"
            output_path = os.path.join(output_dir, output_filename)
            
            image.save(output_path)
            print(f"   💾 Saved: {output_filename}")
            
            # Store results
            all_results["images"].append({
                "index": idx,
                "prompt": prompt,
                "output_path": output_path,
                "generation_time": generation_time,
                "seed": seed,
                "resolution": {"width": width, "height": height}
            })
            
            # Clear cache periodically
            if idx % 3 == 0:
                clear_gpu_memory()
                
        except Exception as e:
            print(f"   ❌ Error: {e}")
            all_results["images"].append({
                "index": idx,
                "prompt": prompt,
                "error": str(e)
            })
    
    # Calculate statistics
    successful_images = [img for img in all_results["images"] if "error" not in img]
    failed_images = [img for img in all_results["images"] if "error" in img]
    
    all_results["summary"] = {
        "total_prompts": len(prompts),
        "successful": len(successful_images),
        "failed": len(failed_images),
        "total_generation_time": total_generation_time,
        "average_generation_time": total_generation_time / len(successful_images) if successful_images else 0,
    }
    
    # Print summary
    print("\n" + "="*70)
    print("📊 Batch Generation Summary")
    print("="*70)
    print(f"\nTotal prompts: {len(prompts)}")
    print(f"Successful: {len(successful_images)}")
    if failed_images:
        print(f"Failed: {len(failed_images)}")
    
    print(f"\nTotal generation time: {total_generation_time:.2f}s")
    print(f"Average per image: {total_generation_time / len(successful_images):.2f}s" if successful_images else "N/A")
    
    print(f"\nResolution: {width}x{height}")
    print(f"Quality: {num_inference_steps} steps @ {guidance_scale} guidance")
    
    # Save JSON
    if save_json:
        json_path = os.path.join(output_dir, "batch_results.json")
        with open(json_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\n💾 Results saved to: {json_path}")
    
    print("="*70 + "\n")
    
    clear_gpu_memory()
    
    return all_results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Batch Text-to-Image Generation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate from prompts file (one prompt per line)
  python batch_text_to_image.py --prompts-file prompts.txt
  
  # Generate from command-line prompts
  python batch_text_to_image.py --prompts "a cat" "a dog" "a bird"
  
  # Use different model
  python batch_text_to_image.py \
    --prompts-file prompts.txt \
    --model stabilityai/stable-diffusion-xl-base-1.0 \
    --width 1024 --height 1024
  
  # With reproducible seeds
  python batch_text_to_image.py \
    --prompts-file prompts.txt \
    --seed-start 42
        """
    )
    
    parser.add_argument('--prompts-file', type=str,
                        help='File containing prompts (one per line)')
    parser.add_argument('--prompts', nargs='+',
                        help='List of prompts')
    parser.add_argument('--negative', type=str, default=None,
                        help='Negative prompt for all generations')
    parser.add_argument('--model', type=str, default='stabilityai/stable-diffusion-2-1',
                        help='HuggingFace model name')
    parser.add_argument('--output-dir', type=str, default='batch_generated',
                        help='Output directory')
    parser.add_argument('--steps', type=int, default=50,
                        help='Number of inference steps')
    parser.add_argument('--guidance', type=float, default=7.5,
                        help='Guidance scale')
    parser.add_argument('--width', type=int, default=512,
                        help='Image width')
    parser.add_argument('--height', type=int, default=512,
                        help='Image height')
    parser.add_argument('--seed-start', type=int, default=None,
                        help='Starting seed (increments for each image)')
    parser.add_argument('--no-json', action='store_true',
                        help='Do not save JSON results')
    
    args = parser.parse_args()
    
    # Get prompts
    prompts = []
    
    if args.prompts_file:
        with open(args.prompts_file, 'r', encoding='utf-8') as f:
            prompts.extend([line.strip() for line in f if line.strip()])
    
    if args.prompts:
        prompts.extend(args.prompts)
    
    if not prompts:
        parser.error("No prompts specified. Use --prompts-file or --prompts")
    
    print(f"Found {len(prompts)} prompts to process")
    
    try:
        batch_generate_images(
            prompts=prompts,
            model_name=args.model,
            output_dir=args.output_dir,
            negative_prompt=args.negative,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            width=args.width,
            height=args.height,
            seed_start=args.seed_start,
            save_json=not args.no_json,
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
