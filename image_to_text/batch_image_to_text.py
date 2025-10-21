"""
Batch Image-to-Text (Captioning) Pipeline
Generate captions for multiple images
"""

import torch
from transformers import AutoProcessor, AutoModelForVision2Seq, BlipProcessor, BlipForConditionalGeneration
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

# Monkey patch to fix transformers chat_template 404 error
# Must be done at module level before any model loading
import transformers.utils.hub as hub_utils
_original_list_repo_templates = hub_utils.list_repo_templates

def _patched_list_repo_templates(*args, **kwargs):
    """Return empty list to avoid 404 errors on chat templates"""
    return []

# Apply the patch globally
hub_utils.list_repo_templates = _patched_list_repo_templates


def clear_gpu_memory():
    """Clear GPU memory cache"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()


def load_image(image_path: str, max_size: Optional[int] = None) -> Image.Image:
    """Load and optionally resize image"""
    if image_path.startswith('http://') or image_path.startswith('https://'):
        import requests
        from io import BytesIO
        response = requests.get(image_path)
        image = Image.open(BytesIO(response.content)).convert('RGB')
    else:
        image = Image.open(image_path).convert('RGB')
    
    # Resize if needed
    if max_size and max(image.size) > max_size:
        ratio = max_size / max(image.size)
        new_size = tuple(int(dim * ratio) for dim in image.size)
        image = image.resize(new_size, Image.LANCZOS)
    
    return image


def batch_generate_captions(
    image_paths: List[str],
    model_name: str = "Salesforce/blip-image-captioning-large",
    output_dir: str = "batch_captions",
    max_length: int = 50,
    num_beams: int = 5,
    max_image_size: Optional[int] = 1024,
    save_json: bool = True,
    use_multi_gpu: bool = True,
) -> Dict:
    """
    Batch generate captions for multiple images
    
    Args:
        image_paths: List of paths to input images
        model_name: HuggingFace model identifier
        output_dir: Output directory for caption files
        max_length: Maximum caption length
        num_beams: Number of beams for beam search
        max_image_size: Maximum image dimension
        save_json: Save results to JSON file
        use_multi_gpu: Enable multi-GPU mode
    
    Returns:
        Dictionary with caption results for all images
    """
    
    print("\n" + "="*70)
    print("📝 Batch Image-to-Text Captioning Pipeline")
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
        print("💻 Using CPU")
    
    # Load model
    print(f"\n🔧 Loading model: {model_name}")
    start_time = time.time()
    
    # Use BLIP models with their specific processor
    if "blip" in model_name.lower() and "blip2" not in model_name.lower():
        processor = BlipProcessor.from_pretrained(model_name)
        model = BlipForConditionalGeneration.from_pretrained(
            model_name,
            trust_remote_code=True
        )
    else:
        processor = AutoProcessor.from_pretrained(
            model_name,
            use_fast=True,
            trust_remote_code=True
        )
        model = AutoModelForVision2Seq.from_pretrained(
            model_name,
            trust_remote_code=True
        )
    
    # Multi-GPU setup
    if device == "cuda" and num_gpus > 1 and use_multi_gpu:
        print(f"🚀 Multi-GPU Mode: Using {num_gpus} GPUs")
        model = torch.nn.DataParallel(model)
    
    model = model.to(device)
    model.eval()
    
    load_time = time.time() - start_time
    print(f"✓ Model loaded in {load_time:.2f}s")
    
    # Process images
    print("\n" + "="*70)
    print("🎬 Generating Captions")
    print("="*70)
    
    all_results = {
        "model": model_name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_images": len(image_paths),
        "max_length": max_length,
        "num_beams": num_beams,
        "images": []
    }
    
    total_generation_time = 0
    total_words = 0
    
    for idx, image_path in enumerate(image_paths, 1):
        print(f"\n[{idx}/{len(image_paths)}] Processing: {os.path.basename(image_path)}")
        
        try:
            # Load image
            image = load_image(image_path, max_image_size)
            print(f"   Image size: {image.size[0]}x{image.size[1]}")
            
            # Prepare inputs
            inputs = processor(images=image, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Generate caption
            generation_start = time.time()
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_length=max_length,
                    num_beams=num_beams,
                )
            
            generation_time = time.time() - generation_start
            total_generation_time += generation_time
            
            # Decode caption
            caption = processor.decode(outputs[0], skip_special_tokens=True).strip()
            word_count = len(caption.split())
            total_words += word_count
            
            print(f"   ✓ Caption generated in {generation_time:.3f}s")
            print(f"   📝 \"{caption}\"")
            print(f"   ({word_count} words)")
            
            # Save caption to text file
            caption_filename = f"caption_{idx:03d}_{Path(image_path).stem}.txt"
            caption_path = os.path.join(output_dir, caption_filename)
            
            with open(caption_path, 'w', encoding='utf-8') as f:
                f.write(caption)
            
            # Store results
            all_results["images"].append({
                "index": idx,
                "input_path": image_path,
                "caption_file": caption_path,
                "caption": caption,
                "word_count": word_count,
                "image_size": list(image.size),
                "generation_time": generation_time
            })
            
            # Clear cache periodically
            if idx % 5 == 0:
                clear_gpu_memory()
                
        except Exception as e:
            print(f"   ❌ Error: {e}")
            all_results["images"].append({
                "index": idx,
                "input_path": image_path,
                "error": str(e)
            })
    
    # Calculate statistics
    successful_images = [img for img in all_results["images"] if "error" not in img]
    failed_images = [img for img in all_results["images"] if "error" in img]
    
    all_results["summary"] = {
        "total_images": len(image_paths),
        "successful": len(successful_images),
        "failed": len(failed_images),
        "total_generation_time": total_generation_time,
        "average_generation_time": total_generation_time / len(successful_images) if successful_images else 0,
        "total_words": total_words,
        "average_words_per_caption": total_words / len(successful_images) if successful_images else 0,
    }
    
    # Print summary
    print("\n" + "="*70)
    print("📊 Batch Captioning Summary")
    print("="*70)
    print(f"\nTotal images: {len(image_paths)}")
    print(f"Successful: {len(successful_images)}")
    if failed_images:
        print(f"Failed: {len(failed_images)}")
    
    print(f"\nTotal generation time: {total_generation_time:.2f}s")
    print(f"Average per image: {total_generation_time / len(successful_images):.3f}s" if successful_images else "N/A")
    
    print(f"\nTotal words generated: {total_words}")
    print(f"Average caption length: {total_words / len(successful_images):.1f} words" if successful_images else "N/A")
    
    # Show some example captions
    if successful_images:
        print(f"\nSample captions:")
        for img_result in successful_images[:3]:
            print(f"  - {os.path.basename(img_result['input_path'])}")
            print(f"    \"{img_result['caption']}\"")
    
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
        description='Batch Image-to-Text Captioning',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Caption all images in a directory
  python batch_image_to_text.py --input-dir ./images --output-dir ./captions
  
  # Caption specific images
  python batch_image_to_text.py --images img1.jpg img2.jpg img3.jpg
  
  # Use different model
  python batch_image_to_text.py --input-dir ./images --model Salesforce/blip-image-captioning-base
  
  # Longer captions
  python batch_image_to_text.py --input-dir ./images --max-length 100
        """
    )
    
    parser.add_argument('--input-dir', type=str,
                        help='Directory containing input images')
    parser.add_argument('--images', nargs='+',
                        help='List of image paths')
    parser.add_argument('--model', type=str, default='Salesforce/blip-image-captioning-large',
                        help='HuggingFace model name')
    parser.add_argument('--output-dir', type=str, default='batch_captions',
                        help='Output directory')
    parser.add_argument('--max-length', type=int, default=50,
                        help='Maximum caption length in tokens')
    parser.add_argument('--num-beams', type=int, default=5,
                        help='Number of beams for beam search')
    parser.add_argument('--max-size', type=int, default=1024,
                        help='Maximum image dimension')
    parser.add_argument('--no-json', action='store_true',
                        help='Do not save JSON results')
    parser.add_argument('--no-multi-gpu', action='store_true',
                        help='Disable multi-GPU mode')
    
    args = parser.parse_args()
    
    # Get image paths
    image_paths = []
    
    if args.input_dir:
        input_dir = args.input_dir
        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        for ext in extensions:
            image_paths.extend(Path(input_dir).glob(f'*{ext}'))
            image_paths.extend(Path(input_dir).glob(f'*{ext.upper()}'))
        image_paths = [str(p) for p in image_paths]
    
    if args.images:
        image_paths.extend(args.images)
    
    if not image_paths:
        parser.error("No images specified. Use --input-dir or --images")
    
    print(f"Found {len(image_paths)} images to process")
    
    try:
        batch_generate_captions(
            image_paths=image_paths,
            model_name=args.model,
            output_dir=args.output_dir,
            max_length=args.max_length,
            num_beams=args.num_beams,
            max_image_size=args.max_size if args.max_size > 0 else None,
            save_json=not args.no_json,
            use_multi_gpu=not args.no_multi_gpu,
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
