"""
Simple Image-to-Text (Image Captioning) Pipeline
Generate text captions from images using HuggingFace Transformers models
"""

import torch
from transformers import AutoProcessor, AutoModelForVision2Seq, BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import os
import gc
import time
from typing import Optional, List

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


def print_header():
    """Print a nice header"""
    print("\n" + "="*70)
    print("📝 Image-to-Text (Captioning) Pipeline")
    print("="*70)


def clear_gpu_memory():
    """Clear GPU memory cache"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        print("🧹 GPU memory cache cleared")


def load_image(image_path: str, max_size: Optional[int] = None) -> Image.Image:
    """Load and optionally resize image"""
    print(f"Loading image: {image_path}")
    
    if image_path.startswith('http://') or image_path.startswith('https://'):
        import requests
        from io import BytesIO
        response = requests.get(image_path)
        image = Image.open(BytesIO(response.content)).convert('RGB')
    else:
        image = Image.open(image_path).convert('RGB')
    
    original_size = image.size
    print(f"Original size: {original_size[0]}x{original_size[1]}")
    
    # Resize if needed
    if max_size and max(image.size) > max_size:
        ratio = max_size / max(image.size)
        new_size = tuple(int(dim * ratio) for dim in image.size)
        image = image.resize(new_size, Image.LANCZOS)
        print(f"Resized to: {new_size[0]}x{new_size[1]}")
    
    return image


def generate_caption(
    image_path: str,
    model_name: str = "Salesforce/blip-image-captioning-large",
    max_length: int = 50,
    num_beams: int = 5,
    max_image_size: Optional[int] = 1024,
    generate_multiple: bool = False,
    num_captions: int = 3,
) -> List[str]:
    """
    Generate text caption from image
    
    Args:
        image_path: Path to input image or URL
        model_name: HuggingFace model identifier
        max_length: Maximum caption length
        num_beams: Number of beams for beam search
        max_image_size: Maximum image dimension
        generate_multiple: Generate multiple captions
        num_captions: Number of captions to generate (if generate_multiple=True)
    
    Returns:
        List of generated captions
    """
    
    print_header()
    clear_gpu_memory()
    
    # Device setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"\n🖥️  Using GPU: {gpu_name}")
        print(f"   Memory: {gpu_memory:.1f} GB\n")
    else:
        print("\n💻 Using CPU\n")
    
    # Load image
    image = load_image(image_path, max_image_size)
    
    # Load model
    print(f"\nLoading model: {model_name}")
    start_time = time.time()
    
    # Use BLIP models with their specific processor
    if "blip" in model_name.lower():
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
    
    model = model.to(device)
    model.eval()
    
    load_time = time.time() - start_time
    print(f"✓ Model loaded in {load_time:.2f}s")
    
    # Print generation parameters
    print("\n" + "="*70)
    print("🎬 Caption Generation Parameters")
    print("="*70)
    print(f"Input image: {image_path}")
    print(f"Image size: {image.size[0]}x{image.size[1]}")
    print(f"Model: {model_name}")
    print(f"Device: {device}")
    print(f"Max caption length: {max_length} tokens")
    print(f"Beam search: {num_beams} beams")
    if generate_multiple:
        print(f"Number of captions: {num_captions}")
    print("="*70)
    
    # Prepare inputs
    print("\n📝 Generating caption(s)...")
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Generate caption(s)
    generation_start = time.time()
    
    with torch.no_grad():
        if generate_multiple:
            # Generate multiple captions with sampling
            outputs = model.generate(
                **inputs,
                max_length=max_length,
                num_beams=num_beams,
                num_return_sequences=num_captions,
                do_sample=True,
                top_k=50,
                top_p=0.95,
                temperature=0.7,
            )
        else:
            # Generate single best caption
            outputs = model.generate(
                **inputs,
                max_length=max_length,
                num_beams=num_beams,
            )
    
    generation_time = time.time() - generation_start
    print(f"✓ Generation completed in {generation_time:.3f}s")
    
    # Decode captions
    captions = processor.batch_decode(outputs, skip_special_tokens=True)
    
    # Clean up captions
    captions = [caption.strip() for caption in captions]
    
    # Print results
    print("\n" + "="*70)
    print("📋 Generated Caption(s)")
    print("="*70)
    
    if len(captions) == 1:
        print(f"\n{captions[0]}")
    else:
        for idx, caption in enumerate(captions, 1):
            print(f"\n{idx}. {caption}")
    
    print("\n" + "="*70)
    
    # Summary
    total_time = time.time() - start_time + load_time
    print("\n" + "="*70)
    print("✅ Captioning Complete!")
    print("="*70)
    print(f"Total time: {total_time:.2f}s")
    print(f"  - Model loading: {load_time:.2f}s")
    print(f"  - Caption generation: {generation_time:.3f}s")
    print(f"\nCaptions generated: {len(captions)}")
    if captions:
        print(f"Caption length: {len(captions[0].split())} words")
    print("="*70 + "\n")
    
    clear_gpu_memory()
    
    return captions


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Simple Image-to-Text Captioning',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic captioning
  python simple_image_to_text.py --image photo.jpg
  
  # Generate multiple captions
  python simple_image_to_text.py --image photo.jpg --multiple --num-captions 5
  
  # Use different model
  python simple_image_to_text.py --image photo.jpg --model Salesforce/blip-image-captioning-base
  
  # From URL
  python simple_image_to_text.py --image https://example.com/photo.jpg
  
  # Longer captions
  python simple_image_to_text.py --image photo.jpg --max-length 100
        """
    )
    
    parser.add_argument('--image', type=str, required=True,
                        help='Path to input image or URL')
    parser.add_argument('--model', type=str, 
                        default='Salesforce/blip-image-captioning-large',
                        help='HuggingFace model name')
    parser.add_argument('--max-length', type=int, default=50,
                        help='Maximum caption length in tokens')
    parser.add_argument('--num-beams', type=int, default=5,
                        help='Number of beams for beam search')
    parser.add_argument('--max-size', type=int, default=1024,
                        help='Maximum image dimension')
    parser.add_argument('--multiple', action='store_true',
                        help='Generate multiple captions')
    parser.add_argument('--num-captions', type=int, default=3,
                        help='Number of captions to generate (with --multiple)')
    
    args = parser.parse_args()
    
    try:
        captions = generate_caption(
            image_path=args.image,
            model_name=args.model,
            max_length=args.max_length,
            num_beams=args.num_beams,
            max_image_size=args.max_size if args.max_size > 0 else None,
            generate_multiple=args.multiple,
            num_captions=args.num_captions,
        )
        
        # Also print to stdout for easy scripting
        if len(captions) == 1:
            print(f"\nCaption: {captions[0]}")
        else:
            print(f"\nCaptions:")
            for idx, caption in enumerate(captions, 1):
                print(f"  {idx}. {caption}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
