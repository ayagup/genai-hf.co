"""
Batch Object Detection Pipeline
Process multiple images with object detection
"""

import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection
from PIL import Image, ImageDraw, ImageFont
import os
import gc
import time
import json
from typing import List, Dict, Optional
from pathlib import Path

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


def draw_boxes(image: Image.Image, detections: List[Dict]) -> Image.Image:
    """Draw bounding boxes on image"""
    
    image_copy = image.copy()
    draw = ImageDraw.Draw(image_copy)
    
    # Try to load a font
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        except:
            font = ImageFont.load_default()
    
    # Color palette
    colors = [
        "#FF0000", "#00FF00", "#0000FF", "#FFFF00", "#FF00FF", "#00FFFF",
        "#FFA500", "#800080", "#008000", "#FFC0CB", "#A52A2A", "#DEB887"
    ]
    
    for idx, detection in enumerate(detections):
        box = detection["box"]
        label = detection["label"]
        confidence = detection["confidence"]
        
        color = colors[idx % len(colors)]
        
        # Draw rectangle
        draw.rectangle(box, outline=color, width=3)
        
        # Prepare label
        label_text = f"{label} {confidence*100:.0f}%"
        
        # Get text size
        try:
            text_bbox = draw.textbbox((box[0], box[1] - 25), label_text, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
        except AttributeError:
            text_width, text_height = draw.textsize(label_text, font=font)
        
        # Draw label background
        draw.rectangle(
            [box[0], box[1] - text_height - 4, box[0] + text_width + 4, box[1]],
            fill=color
        )
        
        # Draw text
        draw.text((box[0] + 2, box[1] - text_height - 2), label_text, fill="white", font=font)
    
    return image_copy


def batch_detect_objects(
    image_paths: List[str],
    model_name: str = "facebook/detr-resnet-50",
    output_dir: str = "batch_detections",
    confidence_threshold: float = 0.7,
    max_image_size: Optional[int] = 1280,
    save_json: bool = True,
    use_multi_gpu: bool = True,
) -> Dict:
    """
    Batch process multiple images for object detection
    
    Args:
        image_paths: List of paths to input images
        model_name: HuggingFace model identifier
        output_dir: Output directory for annotated images
        confidence_threshold: Minimum confidence for detections
        max_image_size: Maximum image dimension
        save_json: Save results to JSON file
        use_multi_gpu: Enable multi-GPU mode
    
    Returns:
        Dictionary with detection results for all images
    """
    
    print("\n" + "="*70)
    print("🎯 Batch Object Detection Pipeline")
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
    model = AutoModelForObjectDetection.from_pretrained(model_name)
    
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
    
    # Process images
    print("\n" + "="*70)
    print("🎬 Processing Images")
    print("="*70)
    
    all_results = {
        "model": model_name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_images": len(image_paths),
        "confidence_threshold": confidence_threshold,
        "images": []
    }
    
    total_detections = 0
    total_inference_time = 0
    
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
            target_sizes = torch.tensor([image.size[::-1]])  # (height, width)
            results = processor.post_process_object_detection(
                outputs,
                target_sizes=target_sizes,
                threshold=confidence_threshold
            )[0]
            
            # Format detections
            detections = []
            for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
                box_list = [round(i, 2) for i in box.tolist()]
                label_name = id2label[label.item()]
                confidence = score.item()
                
                detections.append({
                    "label": label_name,
                    "confidence": confidence,
                    "box": box_list
                })
            
            total_detections += len(detections)
            
            # Count classes
            label_counts = {}
            for det in detections:
                label = det["label"]
                label_counts[label] = label_counts.get(label, 0) + 1
            
            print(f"   ✓ Detected {len(detections)} objects in {inference_time:.3f}s")
            if detections:
                print(f"     Classes: {', '.join(f'{k}({v})' for k, v in label_counts.items())}")
            
            # Save annotated image
            output_filename = f"detected_{idx:03d}_{Path(image_path).stem}.jpg"
            output_path = os.path.join(output_dir, output_filename)
            
            if detections:
                annotated_image = draw_boxes(image, detections)
                annotated_image.save(output_path)
            else:
                image.save(output_path)
            
            # Store results
            all_results["images"].append({
                "index": idx,
                "input_path": image_path,
                "output_path": output_path,
                "image_size": list(image.size),
                "inference_time": inference_time,
                "total_detections": len(detections),
                "class_counts": label_counts,
                "detections": detections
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
    
    all_results["summary"] = {
        "total_images": len(image_paths),
        "successful": len(successful_images),
        "failed": len(failed_images),
        "total_detections": total_detections,
        "average_detections_per_image": total_detections / len(successful_images) if successful_images else 0,
        "total_inference_time": total_inference_time,
        "average_inference_time": total_inference_time / len(successful_images) if successful_images else 0,
    }
    
    # Count all classes
    all_class_counts = {}
    for img_result in successful_images:
        for label, count in img_result.get("class_counts", {}).items():
            all_class_counts[label] = all_class_counts.get(label, 0) + count
    
    all_results["summary"]["all_class_counts"] = all_class_counts
    
    # Print summary
    print("\n" + "="*70)
    print("📊 Batch Processing Summary")
    print("="*70)
    print(f"\nTotal images: {len(image_paths)}")
    print(f"Successful: {len(successful_images)}")
    if failed_images:
        print(f"Failed: {len(failed_images)}")
    print(f"\nTotal objects detected: {total_detections}")
    print(f"Average per image: {total_detections / len(successful_images):.1f}" if successful_images else "N/A")
    
    print(f"\nTotal inference time: {total_inference_time:.2f}s")
    print(f"Average per image: {total_inference_time / len(successful_images):.3f}s" if successful_images else "N/A")
    
    if all_class_counts:
        print(f"\nAll detected classes:")
        for label, count in sorted(all_class_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"  {label}: {count}")
    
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
        description='Batch Object Detection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all images in a directory
  python batch_object_detection.py --input-dir ./images --output-dir ./detections
  
  # Process specific images
  python batch_object_detection.py --images img1.jpg img2.jpg img3.jpg
  
  # Use different model
  python batch_object_detection.py --input-dir ./images --model facebook/detr-resnet-101
  
  # Lower threshold
  python batch_object_detection.py --input-dir ./images --threshold 0.5
        """
    )
    
    parser.add_argument('--input-dir', type=str,
                        help='Directory containing input images')
    parser.add_argument('--images', nargs='+',
                        help='List of image paths')
    parser.add_argument('--model', type=str, default='facebook/detr-resnet-50',
                        help='HuggingFace model name')
    parser.add_argument('--output-dir', type=str, default='batch_detections',
                        help='Output directory')
    parser.add_argument('--threshold', type=float, default=0.7,
                        help='Confidence threshold')
    parser.add_argument('--max-size', type=int, default=1280,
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
        batch_detect_objects(
            image_paths=image_paths,
            model_name=args.model,
            output_dir=args.output_dir,
            confidence_threshold=args.threshold,
            max_image_size=args.max_size if args.max_size > 0 else None,
            save_json=not args.no_json,
            use_multi_gpu=not args.no_multi_gpu,
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
