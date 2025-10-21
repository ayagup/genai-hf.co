"""
Multi-GPU Image Segmentation Pipeline
Advanced semantic segmentation with multiple models and GPU optimization
"""

import torch
from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation, SegformerImageProcessor, SegformerForSemanticSegmentation
from PIL import Image
import numpy as np
import os
import gc
import time
from typing import Optional, Dict
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import json

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


# Available segmentation models
SEGMENTATION_MODELS = {
    "segformer-b0-ade": {
        "name": "nvidia/segformer-b0-finetuned-ade-512-512",
        "description": "SegFormer B0 - Lightweight and fast",
        "size": "~15MB",
        "classes": "150 (ADE20K)",
        "speed": "Very Fast",
        "resolution": "512x512",
    },
    "segformer-b1-ade": {
        "name": "nvidia/segformer-b1-finetuned-ade-512-512",
        "description": "SegFormer B1 - Balanced",
        "size": "~50MB",
        "classes": "150 (ADE20K)",
        "speed": "Fast",
        "resolution": "512x512",
    },
    "segformer-b2-ade": {
        "name": "nvidia/segformer-b2-finetuned-ade-512-512",
        "description": "SegFormer B2 - Better accuracy",
        "size": "~110MB",
        "classes": "150 (ADE20K)",
        "speed": "Medium",
        "resolution": "512x512",
    },
    "segformer-b3-ade": {
        "name": "nvidia/segformer-b3-finetuned-ade-512-512",
        "description": "SegFormer B3 - High accuracy",
        "size": "~185MB",
        "classes": "150 (ADE20K)",
        "speed": "Medium",
        "resolution": "512x512",
    },
    "segformer-b5-ade": {
        "name": "nvidia/segformer-b5-finetuned-ade-640-640",
        "description": "SegFormer B5 - Best accuracy",
        "size": "~320MB",
        "classes": "150 (ADE20K)",
        "speed": "Slow",
        "resolution": "640x640",
    },
    "segformer-b0-city": {
        "name": "nvidia/segformer-b0-finetuned-cityscapes-1024-1024",
        "description": "SegFormer B0 - Cityscapes (urban scenes)",
        "size": "~15MB",
        "classes": "19 (Cityscapes)",
        "speed": "Very Fast",
        "resolution": "1024x1024",
    },
    "mask2former-ade": {
        "name": "facebook/mask2former-swin-base-ade-semantic",
        "description": "Mask2Former - Universal segmentation",
        "size": "~230MB",
        "classes": "150 (ADE20K)",
        "speed": "Medium",
        "resolution": "Various",
    },
}


def print_header():
    """Print a nice header"""
    print("\n" + "="*70)
    print("🎨 Multi-GPU Image Segmentation Pipeline")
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


def create_segmentation_visualization(
    image: Image.Image,
    segmentation_map: np.ndarray,
    id2label: dict,
    output_path: str,
    alpha: float = 0.6
):
    """Create visualization of segmentation results"""
    
    # Create figure with subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Segmentation map
    axes[1].imshow(segmentation_map, cmap='tab20')
    axes[1].set_title('Segmentation Map', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    # Overlay
    axes[2].imshow(image)
    axes[2].imshow(segmentation_map, cmap='tab20', alpha=alpha)
    axes[2].set_title('Overlay', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    
    # Create legend for unique classes
    unique_labels = np.unique(segmentation_map)
    colors = plt.cm.tab20(np.linspace(0, 1, 20))
    
    patches = []
    for label_id in unique_labels[:20]:  # Limit to 20 classes in legend
        if label_id in id2label:
            label_name = id2label[label_id]
            color = colors[label_id % 20]
            patches.append(mpatches.Patch(color=color, label=label_name))
    
    # Add legend
    if patches:
        fig.legend(handles=patches, loc='center', bbox_to_anchor=(0.5, -0.05),
                  ncol=min(len(patches), 5), fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=150)
    plt.close()
    
    print(f"✓ Segmentation visualization saved: {output_path}")


def segment_image_multi_gpu(
    image_path: str,
    model_id: str = "segformer-b0-ade",
    output_path: str = "segmented_image.png",
    max_image_size: Optional[int] = 1024,
    overlay_alpha: float = 0.6,
    use_multi_gpu: bool = True,
    save_results: bool = False,
    results_path: str = "segmentation_results.json",
) -> tuple:
    """
    Segment image with multi-GPU support
    
    Args:
        image_path: Path to input image or URL
        model_id: Model identifier from SEGMENTATION_MODELS
        output_path: Output path for visualization
        max_image_size: Maximum image dimension
        overlay_alpha: Transparency for overlay (0-1)
        use_multi_gpu: Enable multi-GPU mode
        save_results: Save results to JSON file
        results_path: Output path for JSON results
    
    Returns:
        Tuple of (segmentation_map, class_counts, id2label)
    """
    
    print_header()
    clear_gpu_memory()
    
    # Device setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_gpus = torch.cuda.device_count() if device == "cuda" else 0
    
    print_gpu_info()
    
    # Get model info
    if model_id in SEGMENTATION_MODELS:
        model_info = SEGMENTATION_MODELS[model_id]
        model_name = model_info["name"]
        print(f"Model: {model_id}")
        print(f"  Name: {model_name}")
        print(f"  Description: {model_info['description']}")
        print(f"  Size: {model_info['size']}")
        print(f"  Classes: {model_info['classes']}")
        print(f"  Speed: {model_info['speed']}")
        print(f"  Resolution: {model_info['resolution']}\n")
    else:
        model_name = model_id
        print(f"Model: {model_name} (custom)\n")
    
    # Load image
    image = load_image(image_path, max_image_size)
    
    # Load model
    print(f"\nLoading model components...")
    start_time = time.time()
    
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForSemanticSegmentation.from_pretrained(model_name)
    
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
    
    # Get label mapping
    if hasattr(model, 'module'):
        id2label = model.module.config.id2label
    else:
        id2label = model.config.id2label
    
    num_classes = len(id2label)
    
    # Print segmentation parameters
    print("\n" + "="*70)
    print("🎬 Segmentation Parameters")
    print("="*70)
    print(f"Input image: {image_path}")
    print(f"Image size: {image.size[0]}x{image.size[1]}")
    print(f"Model: {model_name}")
    print(f"Device: {device}")
    if num_gpus > 1 and use_multi_gpu:
        print(f"Multi-GPU: Enabled ({num_gpus} GPUs)")
    print(f"Number of classes: {num_classes}")
    print("="*70)
    
    # Prepare inputs
    print("\n🎨 Segmenting image...")
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Inference
    inference_start = time.time()
    with torch.no_grad():
        outputs = model(**inputs)
    
    inference_time = time.time() - inference_start
    print(f"✓ Inference completed in {inference_time:.3f}s")
    
    # Post-process
    print("\n📊 Processing segmentation map...")
    
    # Get logits and convert to segmentation map
    logits = outputs.logits
    
    # Resize to original image size
    upsampled_logits = torch.nn.functional.interpolate(
        logits,
        size=image.size[::-1],  # (height, width)
        mode='bilinear',
        align_corners=False
    )
    
    # Get predictions
    segmentation_map = upsampled_logits.argmax(dim=1)[0].cpu().numpy()
    
    # Count classes
    unique_labels, counts = np.unique(segmentation_map, return_counts=True)
    class_counts = {}
    total_pixels = segmentation_map.size
    
    for label_id, count in zip(unique_labels, counts):
        if label_id in id2label:
            class_name = id2label[label_id]
            percentage = (count / total_pixels) * 100
            class_counts[class_name] = {
                'pixels': int(count),
                'percentage': float(percentage)
            }
    
    # Print results
    print("\n" + "="*70)
    print("🏆 Segmentation Results")
    print("="*70)
    print(f"\nTotal classes detected: {len(unique_labels)}")
    print(f"Image resolution: {image.size[0]}x{image.size[1]} ({total_pixels:,} pixels)")
    print("\nClass breakdown (top 20):")
    
    # Sort by percentage
    sorted_classes = sorted(class_counts.items(), key=lambda x: x[1]['percentage'], reverse=True)
    
    for class_name, stats in sorted_classes[:20]:
        print(f"  {class_name:25s}: {stats['percentage']:5.2f}% ({stats['pixels']:,} pixels)")
    
    if len(sorted_classes) > 20:
        print(f"  ... and {len(sorted_classes) - 20} more classes")
    
    print("\n" + "="*70)
    
    # Create visualization
    print("\n🎨 Creating visualization...")
    create_segmentation_visualization(
        image, segmentation_map, id2label, output_path, overlay_alpha
    )
    
    # Save JSON results
    if save_results:
        result_data = {
            "image_path": image_path,
            "model": model_name,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "inference_time_seconds": inference_time,
            "image_size": list(image.size),
            "total_pixels": int(total_pixels),
            "total_classes": len(unique_labels),
            "class_counts": class_counts
        }
        
        with open(results_path, 'w') as f:
            json.dump(result_data, f, indent=2)
        
        print(f"💾 Results saved to: {results_path}")
    
    # Summary
    total_time = time.time() - start_time + load_time
    print("\n" + "="*70)
    print("✅ Segmentation Complete!")
    print("="*70)
    print(f"Total time: {total_time:.2f}s")
    print(f"  - Model loading: {load_time:.2f}s")
    print(f"  - Inference: {inference_time:.3f}s")
    print(f"  - Post-processing: {total_time - load_time - inference_time:.2f}s")
    print(f"\nOutput saved: {output_path}")
    print(f"Classes found: {len(unique_labels)}")
    print("="*70 + "\n")
    
    clear_gpu_memory()
    
    return segmentation_map, class_counts, id2label


def list_available_models():
    """Print available models"""
    print("\n" + "="*70)
    print("📦 Available Segmentation Models")
    print("="*70)
    
    for model_id, info in SEGMENTATION_MODELS.items():
        print(f"\n{model_id}:")
        print(f"  Name: {info['name']}")
        print(f"  Description: {info['description']}")
        print(f"  Size: {info['size']}")
        print(f"  Classes: {info['classes']}")
        print(f"  Speed: {info['speed']}")
        print(f"  Resolution: {info['resolution']}")
    
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Multi-GPU Image Segmentation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with SegFormer B0
  python multi_gpu_image_segmentation.py --image photo.jpg
  
  # Use SegFormer B2 (better accuracy)
  python multi_gpu_image_segmentation.py --image photo.jpg --model segformer-b2-ade
  
  # Urban scene segmentation with Cityscapes
  python multi_gpu_image_segmentation.py --image street.jpg --model segformer-b0-city
  
  # Save results to JSON
  python multi_gpu_image_segmentation.py --image photo.jpg --save-results
  
  # List available models
  python multi_gpu_image_segmentation.py --list-models
        """
    )
    
    parser.add_argument('--image', type=str,
                        help='Path to input image or URL')
    parser.add_argument('--model', type=str, default='segformer-b0-ade',
                        choices=list(SEGMENTATION_MODELS.keys()) + ['custom'],
                        help='Model to use')
    parser.add_argument('--custom-model', type=str,
                        help='Custom HuggingFace model name')
    parser.add_argument('--output', type=str, default='segmented_image.png',
                        help='Output path for visualization')
    parser.add_argument('--max-size', type=int, default=1024,
                        help='Maximum image dimension')
    parser.add_argument('--alpha', type=float, default=0.6,
                        help='Overlay transparency (0-1)')
    parser.add_argument('--no-multi-gpu', action='store_true',
                        help='Disable multi-GPU mode')
    parser.add_argument('--save-results', action='store_true',
                        help='Save results to JSON file')
    parser.add_argument('--results-json', type=str, default='segmentation_results.json',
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
        
        segment_image_multi_gpu(
            image_path=args.image,
            model_id=model_id,
            output_path=args.output,
            max_image_size=args.max_size if args.max_size > 0 else None,
            overlay_alpha=args.alpha,
            use_multi_gpu=not args.no_multi_gpu,
            save_results=args.save_results,
            results_path=args.results_json,
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
