"""
Simple Image Segmentation Pipeline
Segment images using HuggingFace Transformers models
"""

import torch
from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation
from PIL import Image
import numpy as np
import os
import gc
import time
from typing import Optional
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def print_header():
    """Print a nice header"""
    print("\n" + "="*70)
    print("🎨 Image Segmentation Pipeline")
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
    for label_id in unique_labels:
        if label_id in id2label:
            label_name = id2label[label_id]
            color = colors[label_id % 20]
            patches.append(mpatches.Patch(color=color, label=label_name))
    
    # Add legend
    if patches:
        fig.legend(handles=patches, loc='center', bbox_to_anchor=(0.5, -0.05),
                  ncol=min(len(patches), 5), fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=150)
    plt.close()
    
    print(f"✓ Segmentation visualization saved: {output_path}")


def segment_image(
    image_path: str,
    model_name: str = "nvidia/segformer-b0-finetuned-ade-512-512",
    output_path: str = "segmented_image.png",
    max_image_size: Optional[int] = 1024,
    overlay_alpha: float = 0.6,
) -> tuple:
    """
    Segment image using semantic segmentation model
    
    Args:
        image_path: Path to input image or URL
        model_name: HuggingFace model identifier
        output_path: Output path for visualization
        max_image_size: Maximum image dimension
        overlay_alpha: Transparency for overlay (0-1)
    
    Returns:
        Tuple of (segmentation_map, class_counts, id2label)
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
    
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForSemanticSegmentation.from_pretrained(model_name)
    model = model.to(device)
    model.eval()
    
    load_time = time.time() - start_time
    print(f"✓ Model loaded in {load_time:.2f}s")
    
    # Get label mapping
    id2label = model.config.id2label
    num_classes = len(id2label)
    print(f"✓ Model supports {num_classes} classes")
    
    # Print segmentation parameters
    print("\n" + "="*70)
    print("🎬 Segmentation Parameters")
    print("="*70)
    print(f"Input image: {image_path}")
    print(f"Image size: {image.size[0]}x{image.size[1]}")
    print(f"Model: {model_name}")
    print(f"Device: {device}")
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
                'percentage': percentage
            }
    
    # Print results
    print("\n" + "="*70)
    print("🏆 Segmentation Results")
    print("="*70)
    print(f"\nTotal classes detected: {len(unique_labels)}")
    print(f"Image resolution: {image.size[0]}x{image.size[1]} ({total_pixels:,} pixels)")
    print("\nClass breakdown:")
    
    # Sort by percentage
    sorted_classes = sorted(class_counts.items(), key=lambda x: x[1]['percentage'], reverse=True)
    
    for class_name, stats in sorted_classes:
        print(f"  {class_name:20s}: {stats['percentage']:5.2f}% ({stats['pixels']:,} pixels)")
    
    print("\n" + "="*70)
    
    # Create visualization
    print("\n🎨 Creating visualization...")
    create_segmentation_visualization(
        image, segmentation_map, id2label, output_path, overlay_alpha
    )
    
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


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Simple Image Segmentation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic segmentation with SegFormer
  python simple_image_segmentation.py --image photo.jpg
  
  # Use different model
  python simple_image_segmentation.py --image photo.jpg --model nvidia/segformer-b2-finetuned-ade-512-512
  
  # Segment from URL
  python simple_image_segmentation.py --image https://example.com/photo.jpg
  
  # Adjust overlay transparency
  python simple_image_segmentation.py --image photo.jpg --alpha 0.4
        """
    )
    
    parser.add_argument('--image', type=str, required=True,
                        help='Path to input image or URL')
    parser.add_argument('--model', type=str, 
                        default='nvidia/segformer-b0-finetuned-ade-512-512',
                        help='HuggingFace model name')
    parser.add_argument('--output', type=str, default='segmented_image.png',
                        help='Output path for visualization')
    parser.add_argument('--max-size', type=int, default=1024,
                        help='Maximum image dimension')
    parser.add_argument('--alpha', type=float, default=0.6,
                        help='Overlay transparency (0-1)')
    
    args = parser.parse_args()
    
    try:
        segment_image(
            image_path=args.image,
            model_name=args.model,
            output_path=args.output,
            max_image_size=args.max_size if args.max_size > 0 else None,
            overlay_alpha=args.alpha,
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
