"""
Simple Object Detection Example
Quick test for object detection using Hugging Face models
"""

import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection
from PIL import Image, ImageDraw, ImageFont
import os
import gc

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Memory optimization
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def simple_object_detection(
    image_path: str,
    output_path: str = "detected_objects.jpg",
    model_name: str = "facebook/detr-resnet-50",
    confidence_threshold: float = 0.7,
):
    """
    Detect objects in an image
    
    Args:
        image_path: Path to input image (local file or URL)
        output_path: Path to save annotated image
        model_name: HuggingFace model name
        confidence_threshold: Minimum confidence for detections
    
    Returns:
        List of detected objects with bounding boxes
    """
    
    # Clear GPU memory from any previous runs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        print("🧹 Cleared GPU memory cache\n")
    
    # Check GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_gpus = torch.cuda.device_count() if device == "cuda" else 0
    
    print(f"\n{'='*60}")
    print("Simple Object Detection")
    print(f"{'='*60}")
    print(f"Device: {device}")
    if num_gpus > 0:
        print(f"GPUs: {num_gpus}")
        for i in range(num_gpus):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    print(f"{'='*60}\n")
    
    # Load image
    print(f"Loading image: {image_path}")
    if image_path.startswith('http://') or image_path.startswith('https://'):
        # Load from URL
        import requests
        from io import BytesIO
        response = requests.get(image_path)
        image = Image.open(BytesIO(response.content)).convert('RGB')
    else:
        image = Image.open(image_path).convert('RGB')
    
    print(f"Image size: {image.size[0]}x{image.size[1]}")
    
    # Load model and processor
    print(f"\nLoading model: {model_name}")
    print("(This will download the model on first run)\n")
    
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForObjectDetection.from_pretrained(model_name)
    
    # Move to GPU with memory optimization
    if device == "cuda":
        if num_gpus > 1:
            print(f"🚀 Multi-GPU mode: distributing across {num_gpus} GPUs")
            model = torch.nn.DataParallel(model)
            model = model.to(device)
        else:
            print(f"⚡ Single GPU mode")
            model = model.to(device)
    else:
        model = model.to(device)
    
    model.eval()
    
    print("Detecting objects...")
    
    # Prepare inputs
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Inference
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Post-process
    target_sizes = torch.tensor([image.size[::-1]])  # (height, width)
    results = processor.post_process_object_detection(
        outputs, 
        target_sizes=target_sizes, 
        threshold=confidence_threshold
    )[0]
    
    # Get detections
    detections = []
    print(f"\n{'='*60}")
    print(f"Detected Objects (confidence > {confidence_threshold}):")
    print(f"{'='*60}")
    
    # Get model config for labels
    if hasattr(model, 'module'):
        id2label = model.module.config.id2label
    else:
        id2label = model.config.id2label
    
    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        box = [round(i, 2) for i in box.tolist()]
        label_name = id2label[label.item()]
        confidence = score.item()
        
        detections.append({
            "label": label_name,
            "confidence": confidence,
            "box": box
        })
        
        print(f"\n{label_name}")
        print(f"  Confidence: {confidence*100:.1f}%")
        print(f"  Box: [{box[0]:.0f}, {box[1]:.0f}, {box[2]:.0f}, {box[3]:.0f}]")
    
    print(f"\n{'='*60}")
    print(f"Total objects detected: {len(detections)}")
    print(f"{'='*60}\n")
    
    # Draw bounding boxes
    draw = ImageDraw.Draw(image)
    
    # Try to load a font, fall back to default if not available
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()
    
    # Color palette for boxes
    colors = [
        "#FF0000", "#00FF00", "#0000FF", "#FFFF00", "#FF00FF", "#00FFFF",
        "#FFA500", "#800080", "#008000", "#FFC0CB"
    ]
    
    for idx, detection in enumerate(detections):
        box = detection["box"]
        label = detection["label"]
        confidence = detection["confidence"]
        
        # Select color
        color = colors[idx % len(colors)]
        
        # Draw rectangle
        draw.rectangle(box, outline=color, width=3)
        
        # Draw label background
        label_text = f"{label} {confidence*100:.0f}%"
        
        # Get text bbox (different for newer Pillow versions)
        try:
            text_bbox = draw.textbbox((box[0], box[1] - 25), label_text, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
        except AttributeError:
            # Older Pillow version
            text_width, text_height = draw.textsize(label_text, font=font)
        
        # Draw background rectangle for text
        draw.rectangle(
            [box[0], box[1] - text_height - 4, box[0] + text_width + 4, box[1]],
            fill=color
        )
        
        # Draw text
        draw.text((box[0] + 2, box[1] - text_height - 2), label_text, fill="white", font=font)
    
    # Save
    image.save(output_path)
    
    print(f"✅ Success!")
    print(f"Annotated image saved to: {output_path}\n")
    
    return detections


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Simple Object Detection')
    parser.add_argument('--image', type=str, required=True,
                        help='Path to input image or URL')
    parser.add_argument('--output', type=str, default='detected_objects.jpg',
                        help='Output path for annotated image')
    parser.add_argument('--model', type=str, default='facebook/detr-resnet-50',
                        help='Model name (see README for options)')
    parser.add_argument('--threshold', type=float, default=0.7,
                        help='Confidence threshold (0.0-1.0)')
    
    args = parser.parse_args()
    
    try:
        simple_object_detection(
            image_path=args.image,
            output_path=args.output,
            model_name=args.model,
            confidence_threshold=args.threshold,
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
