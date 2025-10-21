"""
Multi-GPU Image-to-Text (Captioning) Pipeline
Advanced image captioning with multiple models and GPU optimization
"""

import torch
from transformers import (
    AutoProcessor, 
    AutoModelForVision2Seq,
    BlipProcessor, 
    BlipForConditionalGeneration,
    Blip2Processor,
    Blip2ForConditionalGeneration,
)
from PIL import Image
import os
import gc
import time
from typing import Optional, List, Dict
import json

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


# Available image captioning models
IMAGE_TO_TEXT_MODELS = {
    "blip-large": {
        "name": "Salesforce/blip-image-captioning-large",
        "description": "BLIP Large - High quality captions",
        "size": "~900MB",
        "speed": "Fast",
        "quality": "High",
    },
    "blip-base": {
        "name": "Salesforce/blip-image-captioning-base",
        "description": "BLIP Base - Fast and efficient",
        "size": "~450MB",
        "speed": "Very Fast",
        "quality": "Good",
    },
    "blip2-opt-2.7b": {
        "name": "Salesforce/blip2-opt-2.7b",
        "description": "BLIP-2 OPT 2.7B - Very detailed captions",
        "size": "~5GB",
        "speed": "Medium",
        "quality": "Excellent",
    },
    "blip2-flan-t5-xl": {
        "name": "Salesforce/blip2-flan-t5-xl",
        "description": "BLIP-2 Flan-T5-XL - Best quality captions",
        "size": "~6GB",
        "speed": "Medium",
        "quality": "Excellent",
    },
    "git-large": {
        "name": "microsoft/git-large-coco",
        "description": "GIT Large - COCO trained, detailed",
        "size": "~1.5GB",
        "speed": "Fast",
        "quality": "High",
    },
    "vit-gpt2": {
        "name": "nlpconnect/vit-gpt2-image-captioning",
        "description": "ViT-GPT2 - GPT-2 based captions",
        "size": "~600MB",
        "speed": "Very Fast",
        "quality": "Good",
    },
}


def print_header():
    """Print a nice header"""
    print("\n" + "="*70)
    print("📝 Multi-GPU Image-to-Text (Captioning) Pipeline")
    print("="*70)


def print_gpu_info():
    """Print GPU information"""
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print(f"\n🖥️  GPU Information:")
        print(f"   Available GPUs: {num_gpus}")
        for i in range(num_gpus):
            props = torch.cuda.get_device_properties(i)
            memory_gb = props.total_memory / 1024**3
            print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"          Memory: {memory_gb:.1f} GB")
    else:
        print("\n⚠️  No GPU available, using CPU")
    print()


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


def generate_caption_multi_gpu(
    image_path: str,
    model_id: str = "blip-large",
    max_length: int = 50,
    num_beams: int = 5,
    max_image_size: Optional[int] = 1024,
    generate_multiple: bool = False,
    num_captions: int = 3,
    use_multi_gpu: bool = True,
    save_results: bool = False,
    results_path: str = "caption_results.json",
) -> List[str]:
    """
    Generate caption with multi-GPU support
    
    Args:
        image_path: Path to input image or URL
        model_id: Model identifier from IMAGE_TO_TEXT_MODELS
        max_length: Maximum caption length
        num_beams: Number of beams for beam search
        max_image_size: Maximum image dimension
        generate_multiple: Generate multiple captions
        num_captions: Number of captions to generate
        use_multi_gpu: Enable multi-GPU mode
        save_results: Save results to JSON file
        results_path: Output path for JSON results
    
    Returns:
        List of generated captions
    """
    
    print_header()
    clear_gpu_memory()
    
    # Device setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_gpus = torch.cuda.device_count() if device == "cuda" else 0
    
    print_gpu_info()
    
    # Get model info
    if model_id in IMAGE_TO_TEXT_MODELS:
        model_info = IMAGE_TO_TEXT_MODELS[model_id]
        model_name = model_info["name"]
        print(f"Model: {model_id}")
        print(f"  Name: {model_name}")
        print(f"  Description: {model_info['description']}")
        print(f"  Size: {model_info['size']}")
        print(f"  Speed: {model_info['speed']}")
        print(f"  Quality: {model_info['quality']}\n")
    else:
        model_name = model_id
        print(f"Model: {model_name} (custom)\n")
    
    # Load image
    image = load_image(image_path, max_image_size)
    
    # Load model
    print(f"\nLoading model components...")
    start_time = time.time()
    
    # Load appropriate processor and model based on model type
    if "blip2" in model_name.lower():
        processor = Blip2Processor.from_pretrained(model_name)
        model = Blip2ForConditionalGeneration.from_pretrained(
            model_name,
            trust_remote_code=True
        )
    elif "blip" in model_name.lower():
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
    
    load_time = time.time() - start_time
    print(f"✓ Model loaded in {load_time:.2f}s")
    
    # Multi-GPU setup
    if device == "cuda" and num_gpus > 1 and use_multi_gpu:
        print(f"\n🚀 Multi-GPU Mode Activated!")
        print(f"   Distributing model across {num_gpus} GPUs")
        model = torch.nn.DataParallel(model)
        model = model.to(device)
        print("✓ Model distributed across GPUs")
    elif device == "cuda":
        print(f"\n⚡ Single GPU Mode")
        model = model.to(device)
        print(f"✓ Model loaded to GPU 0")
    else:
        model = model.to(device)
        print("\n💻 CPU Mode")
    
    model.eval()
    
    # Print generation parameters
    print("\n" + "="*70)
    print("🎬 Caption Generation Parameters")
    print("="*70)
    print(f"Input image: {image_path}")
    print(f"Image size: {image.size[0]}x{image.size[1]}")
    print(f"Model: {model_name}")
    print(f"Device: {device}")
    if num_gpus > 1 and use_multi_gpu:
        print(f"Multi-GPU: Enabled ({num_gpus} GPUs)")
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
            # Generate multiple diverse captions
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
    print("\n📊 Processing captions...")
    captions = processor.batch_decode(outputs, skip_special_tokens=True)
    
    # Clean up captions
    captions = [caption.strip() for caption in captions]
    
    # Print results
    print("\n" + "="*70)
    print("📋 Generated Caption(s)")
    print("="*70)
    
    if len(captions) == 1:
        print(f"\n{captions[0]}")
        word_count = len(captions[0].split())
        print(f"\nWord count: {word_count}")
    else:
        for idx, caption in enumerate(captions, 1):
            word_count = len(caption.split())
            print(f"\n{idx}. {caption}")
            print(f"   ({word_count} words)")
    
    print("\n" + "="*70)
    
    # Save JSON results
    if save_results:
        result_data = {
            "image_path": image_path,
            "model": model_name,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "generation_time_seconds": generation_time,
            "image_size": list(image.size),
            "max_length": max_length,
            "num_beams": num_beams,
            "captions": captions,
            "word_counts": [len(cap.split()) for cap in captions]
        }
        
        with open(results_path, 'w') as f:
            json.dump(result_data, f, indent=2)
        
        print(f"💾 Results saved to: {results_path}")
    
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
        avg_words = sum(len(cap.split()) for cap in captions) / len(captions)
        print(f"Average length: {avg_words:.1f} words")
    print("="*70 + "\n")
    
    clear_gpu_memory()
    
    return captions


def list_available_models():
    """Print available models"""
    print("\n" + "="*70)
    print("📦 Available Image-to-Text Models")
    print("="*70)
    
    for model_id, info in IMAGE_TO_TEXT_MODELS.items():
        print(f"\n{model_id}:")
        print(f"  Name: {info['name']}")
        print(f"  Description: {info['description']}")
        print(f"  Size: {info['size']}")
        print(f"  Speed: {info['speed']}")
        print(f"  Quality: {info['quality']}")
    
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Multi-GPU Image-to-Text Captioning',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic captioning with BLIP Large
  python multi_gpu_image_to_text.py --image photo.jpg
  
  # High quality with BLIP-2
  python multi_gpu_image_to_text.py --image photo.jpg --model blip2-opt-2.7b
  
  # Generate multiple diverse captions
  python multi_gpu_image_to_text.py --image photo.jpg --multiple --num-captions 5
  
  # Fast captioning with BLIP Base
  python multi_gpu_image_to_text.py --image photo.jpg --model blip-base
  
  # Save results to JSON
  python multi_gpu_image_to_text.py --image photo.jpg --save-results
  
  # List available models
  python multi_gpu_image_to_text.py --list-models
        """
    )
    
    parser.add_argument('--image', type=str,
                        help='Path to input image or URL')
    parser.add_argument('--model', type=str, default='blip-large',
                        choices=list(IMAGE_TO_TEXT_MODELS.keys()) + ['custom'],
                        help='Model to use')
    parser.add_argument('--custom-model', type=str,
                        help='Custom HuggingFace model name')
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
    parser.add_argument('--no-multi-gpu', action='store_true',
                        help='Disable multi-GPU mode')
    parser.add_argument('--save-results', action='store_true',
                        help='Save results to JSON file')
    parser.add_argument('--results-json', type=str, default='caption_results.json',
                        help='Output path for JSON results')
    parser.add_argument('--list-models', action='store_true',
                        help='List available models and exit')
    
    args = parser.parse_args()
    
    if args.list_models:
        list_available_models()
        exit(0)
    
    if not args.image:
        parser.error("--image is required (unless using --list-models)")
    
    try:
        model_id = args.custom_model if args.model == 'custom' else args.model
        
        captions = generate_caption_multi_gpu(
            image_path=args.image,
            model_id=model_id,
            max_length=args.max_length,
            num_beams=args.num_beams,
            max_image_size=args.max_size if args.max_size > 0 else None,
            generate_multiple=args.multiple,
            num_captions=args.num_captions,
            use_multi_gpu=not args.no_multi_gpu,
            save_results=args.save_results,
            results_path=args.results_json,
        )
        
        # Also print to stdout for easy scripting
        print("\n" + "="*70)
        if len(captions) == 1:
            print(f"Caption: {captions[0]}")
        else:
            print("Captions:")
            for idx, caption in enumerate(captions, 1):
                print(f"  {idx}. {caption}")
        print("="*70 + "\n")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
