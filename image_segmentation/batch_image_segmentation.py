"""
Batch Image Segmentation Pipeline
Process multiple images with semantic segmentation
"""

import torch
from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation
from PIL import Image
import numpy as np
import os
import gc
import time
import json
from typing import List, Optional, Dict
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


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


def create_segmentation_visualization(
    image: Image.Image,
    segmentation_map: np.ndarray,
    id2label: dict,
    output_path: str,
    alpha: float = 0.6
):
    """Create visualization of segmentation results"""
    
    # Create figure with subplots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # Segmentation map
    axes[1].imshow(segmentation_map, cmap='tab20')
    axes[1].set_title('Segmentation', fontsize=12, fontweight='bold')
    axes[1].axis('off')
    
    # Overlay
    axes[2].imshow(image)
    axes[2].imshow(segmentation_map, cmap='tab20', alpha=alpha)
    axes[2].set_title('Overlay', fontsize=12, fontweight='bold')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=120)
    plt.close()


def batch_segment_images(
    image_paths: List[str],
    model_name: str = "nvidia/segformer-b0-finetuned-ade-512-512",
    output_dir: str = "batch_segmentations",
    max_image_size: Optional[int] = 1024,
    overlay_alpha: float = 0.6,
    save_json: bool = True,
    use_multi_gpu: bool = True,
) -> Dict:
    """
    Batch process multiple images for segmentation
    
    Args:
        image_paths: List of paths to input images
        model_name: HuggingFace model identifier
        output_dir: Output directory for segmented images
        max_image_size: Maximum image dimension
        overlay_alpha: Transparency for overlay (0-1)
        save_json: Save results to JSON file
        use_multi_gpu: Enable multi-GPU mode
    
    Returns:
        Dictionary with segmentation results for all images
    """
    
    print("\n" + "="*70)
    print("🎨 Batch Image Segmentation Pipeline")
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
    
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForSemanticSegmentation.from_pretrained(model_name)
    
    # Multi-GPU setup
    if device == "cuda" and num_gpus > 1 and use_multi_gpu:
        print(f"🚀 Multi-GPU Mode: Using {num_gpus} GPUs")
        model = torch.nn.DataParallel(model)
    
    model = model.to(device)
    model.eval()
    
    load_time = time.time() - start_time
    print(f"✓ Model loaded in {load_time:.2f}s")
    
    # Get label mapping
    if hasattr(model, 'module'):
        id2label = model.module.config.id2label
    else:
        id2label = model.config.id2label
    
    num_classes = len(id2label)
    print(f"✓ Model supports {num_classes} classes")
    
    # Process images
    print("\n" + "="*70)
    print("🎬 Processing Images")
    print("="*70)
    
    all_results = {
        "model": model_name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_images": len(image_paths),
        "num_classes": num_classes,
        "images": []
    }
    
    total_inference_time = 0
    all_class_counts = {}
    
    for idx, image_path in enumerate(image_paths, 1):
        print(f"\n[{idx}/{len(image_paths)}] Processing: {os.path.basename(image_path)}")
        
        try:
            # Load image
            image = load_image(image_path, max_image_size)
            print(f"   Image size: {image.size[0]}x{image.size[1]}")
            
            # Prepare inputs
            inputs = processor(images=image, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Inference
            inference_start = time.time()
            with torch.no_grad():
                outputs = model(**inputs)
            
            inference_time = time.time() - inference_start
            total_inference_time += inference_time
            
            # Post-process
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
            total_pixels = segmentation_map.size
            
            class_counts = {}
            for label_id, count in zip(unique_labels, counts):
                if label_id in id2label:
                    class_name = id2label[label_id]
                    percentage = (count / total_pixels) * 100
                    class_counts[class_name] = {
                        'pixels': int(count),
                        'percentage': float(percentage)
                    }
                    
                    # Update global counts
                    all_class_counts[class_name] = all_class_counts.get(class_name, 0) + 1
            
            print(f"   ✓ Segmented in {inference_time:.3f}s")
            print(f"     Classes: {len(unique_labels)}")
            
            # Top 3 classes by percentage
            sorted_classes = sorted(class_counts.items(), key=lambda x: x[1]['percentage'], reverse=True)
            top_classes = [f"{name}({stats['percentage']:.1f}%)" for name, stats in sorted_classes[:3]]
            print(f"     Top: {', '.join(top_classes)}")
            
            # Save visualization
            output_filename = f"segmented_{idx:03d}_{Path(image_path).stem}.png"
            output_path = os.path.join(output_dir, output_filename)
            
            create_segmentation_visualization(
                image, segmentation_map, id2label, output_path, overlay_alpha
            )
            
            # Store results
            all_results["images"].append({
                "index": idx,
                "input_path": image_path,
                "output_path": output_path,
                "image_size": list(image.size),
                "inference_time": inference_time,
                "total_classes": len(unique_labels),
                "total_pixels": int(total_pixels),
                "class_counts": class_counts
            })
            
            # Clear cache periodically
            if idx % 5 == 0:
                clear_gpu_memory()
                
        except Exception as e:
            print(f"   ❌ Error processing {image_path}: {e}")
            all_results["images"].append({
                "index": idx,
                "input_path": image_path,
                "error": str(e)
            })
    
    # Calculate statistics
    successful_images = [img for img in all_results["images"] if "error" not in img]
    failed_images = [img for img in all_results["images"] if "error" in img]
    
    # Average classes per image
    avg_classes = sum(img["total_classes"] for img in successful_images) / len(successful_images) if successful_images else 0
    
    all_results["summary"] = {
        "total_images": len(image_paths),
        "successful": len(successful_images),
        "failed": len(failed_images),
        "total_inference_time": total_inference_time,
        "average_inference_time": total_inference_time / len(successful_images) if successful_images else 0,
        "average_classes_per_image": avg_classes,
        "all_classes_found": dict(sorted(all_class_counts.items(), key=lambda x: x[1], reverse=True))
    }
    
    # Print summary
    print("\n" + "="*70)
    print("📊 Batch Processing Summary")
    print("="*70)
    print(f"\nTotal images: {len(image_paths)}")
    print(f"Successful: {len(successful_images)}")
    if failed_images:
        print(f"Failed: {len(failed_images)}")
    
    print(f"\nAverage classes per image: {avg_classes:.1f}")
    print(f"Total unique classes found: {len(all_class_counts)}")
    
    print(f"\nTotal inference time: {total_inference_time:.2f}s")
    print(f"Average per image: {total_inference_time / len(successful_images):.3f}s" if successful_images else "N/A")
    
    if all_class_counts:
        print(f"\nMost common classes across all images:")
        sorted_global = sorted(all_class_counts.items(), key=lambda x: x[1], reverse=True)
        for class_name, count in sorted_global[:15]:
            print(f"  {class_name:25s}: {count} images")
    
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
        description='Batch Image Segmentation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all images in a directory
  python batch_image_segmentation.py --input-dir ./images --output-dir ./segmentations
  
  # Process specific images
  python batch_image_segmentation.py --images img1.jpg img2.jpg img3.jpg
  
  # Use different model
  python batch_image_segmentation.py --input-dir ./images --model nvidia/segformer-b2-finetuned-ade-512-512
  
  # Adjust overlay transparency
  python batch_image_segmentation.py --input-dir ./images --alpha 0.4
        """
    )
    
    parser.add_argument('--input-dir', type=str,
                        help='Directory containing input images')
    parser.add_argument('--images', nargs='+',
                        help='List of image paths')
    parser.add_argument('--model', type=str, default='nvidia/segformer-b0-finetuned-ade-512-512',
                        help='HuggingFace model name')
    parser.add_argument('--output-dir', type=str, default='batch_segmentations',
                        help='Output directory')
    parser.add_argument('--max-size', type=int, default=1024,
                        help='Maximum image dimension')
    parser.add_argument('--alpha', type=float, default=0.6,
                        help='Overlay transparency (0-1)')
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
        batch_segment_images(
            image_paths=image_paths,
            model_name=args.model,
            output_dir=args.output_dir,
            max_image_size=args.max_size if args.max_size > 0 else None,
            overlay_alpha=args.alpha,
            save_json=not args.no_json,
            use_multi_gpu=not args.no_multi_gpu,
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
