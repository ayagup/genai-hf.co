"""
Multi-GPU Object Detection Pipeline
Advanced object detection with multiple models and GPU optimization
"""

import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import os
import gc
import time
from typing import Optional, List, Dict, Tuple
import json

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


# Available object detection models
DETECTION_MODELS = {
    "detr-resnet-50": {
        "name": "facebook/detr-resnet-50",
        "description": "DETR with ResNet-50 backbone",
        "size": "~160MB",
        "classes": "91 COCO classes",
        "speed": "Fast",
    },
    "detr-resnet-101": {
        "name": "facebook/detr-resnet-101",
        "description": "DETR with ResNet-101 - Better accuracy",
        "size": "~230MB",
        "classes": "91 COCO classes",
        "speed": "Medium",
    },
    "deformable-detr": {
        "name": "SenseTime/deformable-detr",
        "description": "Deformable DETR - Fast and accurate",
        "size": "~160MB",
        "classes": "91 COCO classes",
        "speed": "Fast",
    },
    "yolos-small": {
        "name": "hustvl/yolos-small",
        "description": "YOLO-style transformer - Fast",
        "size": "~90MB",
        "classes": "91 COCO classes",
        "speed": "Very Fast",
    },
    "yolos-base": {
        "name": "hustvl/yolos-base",
        "description": "YOLO-style transformer - Balanced",
        "size": "~330MB",
        "classes": "91 COCO classes",
        "speed": "Fast",
    },
    "conditional-detr": {
        "name": "microsoft/conditional-detr-resnet-50",
        "description": "Conditional DETR - Improved convergence",
        "size": "~165MB",
        "classes": "91 COCO classes",
        "speed": "Fast",
    },
}


def print_header():
    """Print a nice header"""
    print("\n" + "="*70)
    print("🎯 Multi-GPU Object Detection Pipeline")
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


def load_and_prepare_image(
    image_path: str,
    max_size: Optional[int] = None
) -> Image.Image:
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


def draw_boxes(
    image: Image.Image,
    detections: List[Dict],
    output_path: str
):
    """Draw bounding boxes on image"""
    
    draw = ImageDraw.Draw(image)
    
    # Try to load a font
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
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
    
    image.save(output_path)
    print(f"✓ Annotated image saved: {output_path}")


def detect_objects_multi_gpu(
    image_path: str,
    model_id: str = "detr-resnet-50",
    output_path: str = "detected_objects.jpg",
    confidence_threshold: float = 0.7,
    max_image_size: Optional[int] = 1280,
    use_multi_gpu: bool = True,
    save_results: bool = False,
    results_path: str = "detection_results.json",
) -> List[Dict]:
    """
    Detect objects with multi-GPU support
    
    Args:
        image_path: Path to input image
        model_id: Model identifier from DETECTION_MODELS
        output_path: Output path for annotated image
        confidence_threshold: Minimum confidence for detections
        max_image_size: Maximum image dimension
        use_multi_gpu: Enable multi-GPU mode
        save_results: Save results to JSON file
        results_path: Output path for JSON results
    
    Returns:
        List of detected objects with boxes and confidences
    """
    
    print_header()
    clear_gpu_memory()
    
    # Device setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_gpus = torch.cuda.device_count() if device == "cuda" else 0
    
    print_gpu_info()
    
    # Get model info
    if model_id in DETECTION_MODELS:
        model_info = DETECTION_MODELS[model_id]
        model_name = model_info["name"]
        print(f"Model: {model_id}")
        print(f"  Name: {model_name}")
        print(f"  Description: {model_info['description']}")
        print(f"  Size: {model_info['size']}")
        print(f"  Classes: {model_info['classes']}")
        print(f"  Speed: {model_info['speed']}\n")
    else:
        model_name = model_id
        print(f"Model: {model_name} (custom)\n")
    
    # Load image
    image = load_and_prepare_image(image_path, max_image_size)
    
    # Load model
    print(f"\nLoading model components...")
    start_time = time.time()
    
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForObjectDetection.from_pretrained(model_name)
    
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
    
    # Print detection parameters
    print("\n" + "="*70)
    print("🎬 Detection Parameters")
    print("="*70)
    print(f"Input image: {image_path}")
    print(f"Image size: {image.size[0]}x{image.size[1]}")
    print(f"Model: {model_name}")
    print(f"Device: {device}")
    if num_gpus > 1 and use_multi_gpu:
        print(f"Multi-GPU: Enabled ({num_gpus} GPUs)")
    print(f"Confidence threshold: {confidence_threshold}")
    print("="*70)
    
    # Prepare inputs
    print("\n🔍 Detecting objects...")
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Inference
    inference_start = time.time()
    with torch.no_grad():
        outputs = model(**inputs)
    
    inference_time = time.time() - inference_start
    print(f"✓ Inference completed in {inference_time:.3f}s")
    
    # Post-process
    print("\n📊 Processing detections...")
    target_sizes = torch.tensor([image.size[::-1]])  # (height, width)
    results = processor.post_process_object_detection(
        outputs,
        target_sizes=target_sizes,
        threshold=confidence_threshold
    )[0]
    
    # Get label mapping
    if hasattr(model, 'module'):
        id2label = model.module.config.id2label
    else:
        id2label = model.config.id2label
    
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
    
    # Print results
    print("\n" + "="*70)
    print(f"🏆 Detected Objects (confidence > {confidence_threshold})")
    print("="*70)
    
    if not detections:
        print("\n⚠️  No objects detected at this confidence threshold")
        print(f"   Try lowering --threshold (current: {confidence_threshold})")
    else:
        # Group by label
        label_counts = {}
        for det in detections:
            label = det["label"]
            label_counts[label] = label_counts.get(label, 0) + 1
        
        print(f"\nTotal objects: {len(detections)}")
        print(f"Unique classes: {len(label_counts)}")
        print("\nBreakdown:")
        for label, count in sorted(label_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"  {label}: {count}")
        
        print("\nDetailed detections:")
        for idx, det in enumerate(detections, 1):
            print(f"\n{idx}. {det['label']}")
            print(f"   Confidence: {det['confidence']*100:.1f}%")
            print(f"   Box: {det['box']}")
    
    print("\n" + "="*70)
    
    # Draw and save
    if detections:
        print("\n🎨 Drawing bounding boxes...")
        image_copy = image.copy()
        draw_boxes(image_copy, detections, output_path)
    else:
        # Save original if no detections
        image.save(output_path)
        print(f"\n💾 Original image saved: {output_path}")
    
    # Save JSON results
    if save_results:
        result_data = {
            "image_path": image_path,
            "model": model_name,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "inference_time_seconds": inference_time,
            "confidence_threshold": confidence_threshold,
            "total_detections": len(detections),
            "detections": detections
        }
        
        with open(results_path, 'w') as f:
            json.dump(result_data, f, indent=2)
        
        print(f"💾 Results saved to: {results_path}")
    
    # Summary
    total_time = time.time() - start_time + load_time
    print("\n" + "="*70)
    print("✅ Detection Complete!")
    print("="*70)
    print(f"Total time: {total_time:.2f}s")
    print(f"  - Model loading: {load_time:.2f}s")
    print(f"  - Inference: {inference_time:.3f}s")
    print(f"  - Post-processing: {total_time - load_time - inference_time:.2f}s")
    if detections:
        print(f"\nObjects found: {len(detections)}")
        print(f"Output image: {output_path}")
    print("="*70 + "\n")
    
    clear_gpu_memory()
    
    return detections


def list_available_models():
    """Print available models"""
    print("\n" + "="*70)
    print("📦 Available Object Detection Models")
    print("="*70)
    
    for model_id, info in DETECTION_MODELS.items():
        print(f"\n{model_id}:")
        print(f"  Name: {info['name']}")
        print(f"  Description: {info['description']}")
        print(f"  Size: {info['size']}")
        print(f"  Classes: {info['classes']}")
        print(f"  Speed: {info['speed']}")
    
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Multi-GPU Object Detection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with DETR-ResNet-50
  python multi_gpu_object_detection.py --image street.jpg
  
  # Use YOLOS-Small (fastest)
  python multi_gpu_object_detection.py --image photo.jpg --model yolos-small
  
  # Lower threshold to find more objects
  python multi_gpu_object_detection.py --image photo.jpg --threshold 0.5
  
  # Save results to JSON
  python multi_gpu_object_detection.py --image photo.jpg --save-results
  
  # List available models
  python multi_gpu_object_detection.py --list-models
        """
    )
    
    parser.add_argument('--image', type=str,
                        help='Path to input image or URL')
    parser.add_argument('--model', type=str, default='detr-resnet-50',
                        choices=list(DETECTION_MODELS.keys()) + ['custom'],
                        help='Model to use')
    parser.add_argument('--custom-model', type=str,
                        help='Custom HuggingFace model name')
    parser.add_argument('--output', type=str, default='detected_objects.jpg',
                        help='Output path for annotated image')
    parser.add_argument('--threshold', type=float, default=0.7,
                        help='Confidence threshold (0.0-1.0)')
    parser.add_argument('--max-size', type=int, default=1280,
                        help='Maximum image dimension')
    parser.add_argument('--no-multi-gpu', action='store_true',
                        help='Disable multi-GPU mode')
    parser.add_argument('--save-results', action='store_true',
                        help='Save results to JSON file')
    parser.add_argument('--results-json', type=str, default='detection_results.json',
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
        
        detect_objects_multi_gpu(
            image_path=args.image,
            model_id=model_id,
            output_path=args.output,
            confidence_threshold=args.threshold,
            max_image_size=args.max_size if args.max_size > 0 else None,
            use_multi_gpu=not args.no_multi_gpu,
            save_results=args.save_results,
            results_path=args.results_json,
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
