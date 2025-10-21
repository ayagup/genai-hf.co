"""
Multi-GPU Image Classification Pipeline
Advanced image classification with multiple models and GPU optimization
"""

import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification, pipeline
from PIL import Image
import numpy as np
import os
import gc
import time
from typing import Optional, List, Dict, Tuple
import json

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


# Available classification models
CLASSIFICATION_MODELS = {
    "vit-base": {
        "name": "google/vit-base-patch16-224",
        "description": "Vision Transformer Base - ImageNet-21k",
        "size": "~330MB",
        "classes": "1000 ImageNet classes",
    },
    "vit-large": {
        "name": "google/vit-large-patch16-224",
        "description": "Vision Transformer Large - High accuracy",
        "size": "~1.2GB",
        "classes": "1000 ImageNet classes",
    },
    "resnet-50": {
        "name": "microsoft/resnet-50",
        "description": "ResNet-50 - Classic CNN",
        "size": "~100MB",
        "classes": "1000 ImageNet classes",
    },
    "convnext-base": {
        "name": "facebook/convnext-base-224-22k-1k",
        "description": "ConvNeXt Base - Modern CNN",
        "size": "~340MB",
        "classes": "1000 ImageNet classes",
    },
    "convnext-large": {
        "name": "facebook/convnext-large-224-22k-1k",
        "description": "ConvNeXt Large - Best accuracy",
        "size": "~760MB",
        "classes": "1000 ImageNet classes",
    },
    "swin-base": {
        "name": "microsoft/swin-base-patch4-window7-224-in22k",
        "description": "Swin Transformer Base",
        "size": "~350MB",
        "classes": "1000 ImageNet classes",
    },
    "efficientnet-b7": {
        "name": "google/efficientnet-b7",
        "description": "EfficientNet-B7 - Efficient and accurate",
        "size": "~260MB",
        "classes": "1000 ImageNet classes",
    },
}


def print_header():
    """Print a nice header"""
    print("\n" + "="*70)
    print("🎯 Multi-GPU Image Classification Pipeline")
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
        
        # Check memory usage
        for i in range(num_gpus):
            allocated = torch.cuda.memory_allocated(i) / 1024**3
            cached = torch.cuda.memory_reserved(i) / 1024**3
            if allocated > 0 or cached > 0:
                print(f"   GPU {i} Usage: {allocated:.2f} GB allocated, {cached:.2f} GB cached")
    else:
        print("\n⚠️  No GPU available, using CPU")
    print()


def clear_gpu_memory():
    """Clear GPU memory cache"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        print("🧹 GPU memory cache cleared")


def load_and_prepare_image(
    image_path: str,
    max_size: Optional[int] = None
) -> Image.Image:
    """
    Load and optionally resize image
    
    Args:
        image_path: Path to image or URL
        max_size: Maximum dimension (width or height)
    
    Returns:
        PIL Image
    """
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


def classify_image_multi_gpu(
    image_path: str,
    model_id: str = "vit-base",
    top_k: int = 5,
    use_multi_gpu: bool = True,
    save_results: bool = False,
    output_path: str = "classification_results.json",
) -> List[Tuple[str, float]]:
    """
    Classify image with multi-GPU support
    
    Args:
        image_path: Path to input image
        model_id: Model identifier from CLASSIFICATION_MODELS
        top_k: Number of top predictions
        use_multi_gpu: Enable multi-GPU mode
        save_results: Save results to JSON file
        output_path: Output path for results
    
    Returns:
        List of (label, score) tuples
    """
    
    print_header()
    
    # Clear memory
    clear_gpu_memory()
    
    # Device setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_gpus = torch.cuda.device_count() if device == "cuda" else 0
    
    print_gpu_info()
    
    # Get model info
    if model_id in CLASSIFICATION_MODELS:
        model_info = CLASSIFICATION_MODELS[model_id]
        model_name = model_info["name"]
        print(f"Model: {model_id}")
        print(f"  Name: {model_name}")
        print(f"  Description: {model_info['description']}")
        print(f"  Size: {model_info['size']}")
        print(f"  Classes: {model_info['classes']}\n")
    else:
        model_name = model_id
        print(f"Model: {model_name} (custom)\n")
    
    # Load image
    image = load_and_prepare_image(image_path)
    
    # Load model
    print(f"\nLoading model components...")
    start_time = time.time()
    
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForImageClassification.from_pretrained(model_name)
    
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
    
    # Prepare inputs
    print("\nPreparing inputs...")
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Print classification parameters
    print("\n" + "="*70)
    print("🎬 Classification Parameters")
    print("="*70)
    print(f"Input image: {image_path}")
    print(f"Image size: {image.size[0]}x{image.size[1]}")
    print(f"Model: {model_name}")
    print(f"Device: {device}")
    if num_gpus > 1 and use_multi_gpu:
        print(f"Multi-GPU: Enabled ({num_gpus} GPUs)")
    print(f"Top-K predictions: {top_k}")
    print("="*70)
    
    # Inference
    print("\n🔍 Classifying image...")
    inference_start = time.time()
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
    
    inference_time = time.time() - inference_start
    print(f"✓ Inference completed in {inference_time:.3f}s")
    
    # Get predictions
    print("\n📊 Processing predictions...")
    probabilities = torch.nn.functional.softmax(logits, dim=-1)
    top_probs, top_indices = torch.topk(probabilities, top_k)
    
    # Get labels
    top_probs = top_probs.cpu().numpy()[0]
    top_indices = top_indices.cpu().numpy()[0]
    
    # Get label mapping
    if hasattr(model, 'module'):
        id2label = model.module.config.id2label
    else:
        id2label = model.config.id2label
    
    results = []
    print("\n" + "="*70)
    print(f"🏆 Top {top_k} Predictions")
    print("="*70)
    
    for i, (idx, prob) in enumerate(zip(top_indices, top_probs), 1):
        label = id2label[int(idx)]
        score = float(prob)
        results.append((label, score))
        
        # Format display
        confidence = score * 100
        bar_length = int(confidence / 2)  # Scale to 50 chars max
        bar = "█" * bar_length + "░" * (50 - bar_length)
        
        print(f"\n{i}. {label}")
        print(f"   {bar}")
        print(f"   Confidence: {confidence:.2f}%")
    
    print("\n" + "="*70)
    
    # Save results if requested
    if save_results:
        result_data = {
            "image_path": image_path,
            "model": model_name,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "inference_time_seconds": inference_time,
            "predictions": [
                {
                    "rank": i,
                    "label": label,
                    "confidence": float(score),
                    "confidence_percent": f"{score * 100:.2f}%"
                }
                for i, (label, score) in enumerate(results, 1)
            ]
        }
        
        with open(output_path, 'w') as f:
            json.dump(result_data, f, indent=2)
        
        print(f"\n💾 Results saved to: {output_path}")
    
    # Summary
    total_time = time.time() - start_time + load_time
    print("\n" + "="*70)
    print("✅ Classification Complete!")
    print("="*70)
    print(f"Total time: {total_time:.2f}s")
    print(f"  - Model loading: {load_time:.2f}s")
    print(f"  - Inference: {inference_time:.3f}s")
    print(f"  - Post-processing: {total_time - load_time - inference_time:.2f}s")
    print(f"\nTop prediction: {results[0][0]} ({results[0][1]*100:.2f}%)")
    print("="*70 + "\n")
    
    # Clear memory
    clear_gpu_memory()
    
    return results


def list_available_models():
    """Print available models"""
    print("\n" + "="*70)
    print("📦 Available Image Classification Models")
    print("="*70)
    
    for model_id, info in CLASSIFICATION_MODELS.items():
        print(f"\n{model_id}:")
        print(f"  Name: {info['name']}")
        print(f"  Description: {info['description']}")
        print(f"  Size: {info['size']}")
        print(f"  Classes: {info['classes']}")
    
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Multi-GPU Image Classification',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with ViT-Base
  python multi_gpu_image_classification.py --image cat.jpg
  
  # Use ConvNeXt Large
  python multi_gpu_image_classification.py --image dog.jpg --model convnext-large
  
  # Show top 10 predictions
  python multi_gpu_image_classification.py --image photo.jpg --top-k 10
  
  # Save results to JSON
  python multi_gpu_image_classification.py --image photo.jpg --save-results
  
  # List available models
  python multi_gpu_image_classification.py --list-models
        """
    )
    
    parser.add_argument('--image', type=str,
                        help='Path to input image or URL')
    parser.add_argument('--model', type=str, default='vit-base',
                        choices=list(CLASSIFICATION_MODELS.keys()) + ['custom'],
                        help='Model to use')
    parser.add_argument('--custom-model', type=str,
                        help='Custom HuggingFace model name')
    parser.add_argument('--top-k', type=int, default=5,
                        help='Number of top predictions to show')
    parser.add_argument('--no-multi-gpu', action='store_true',
                        help='Disable multi-GPU mode')
    parser.add_argument('--save-results', action='store_true',
                        help='Save results to JSON file')
    parser.add_argument('--output', type=str, default='classification_results.json',
                        help='Output path for results JSON')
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
        
        classify_image_multi_gpu(
            image_path=args.image,
            model_id=model_id,
            top_k=args.top_k,
            use_multi_gpu=not args.no_multi_gpu,
            save_results=args.save_results,
            output_path=args.output,
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
