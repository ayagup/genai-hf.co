"""
Simple Image Classification Example
Quick test for image classification using Hugging Face models
"""

import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import os
import gc

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Memory optimization
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def simple_image_classification(
    image_path: str,
    model_name: str = "google/vit-base-patch16-224",
    top_k: int = 5,
):
    """
    Classify an image using pre-trained models
    
    Args:
        image_path: Path to input image (local file or URL)
        model_name: HuggingFace model name
        top_k: Number of top predictions to return
    
    Returns:
        List of (label, score) tuples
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
    print("Simple Image Classification")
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
    model = AutoModelForImageClassification.from_pretrained(model_name)
    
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
    
    print("Classifying image...")
    
    # Prepare inputs
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Inference
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
    
    # Get predictions
    probabilities = torch.nn.functional.softmax(logits, dim=-1)
    top_probs, top_indices = torch.topk(probabilities, top_k)
    
    # Get labels
    top_probs = top_probs.cpu().numpy()[0]
    top_indices = top_indices.cpu().numpy()[0]
    
    results = []
    print(f"\n{'='*60}")
    print(f"Top {top_k} Predictions:")
    print(f"{'='*60}")
    
    for i, (idx, prob) in enumerate(zip(top_indices, top_probs), 1):
        label = model.module.config.id2label[idx] if hasattr(model, 'module') else model.config.id2label[idx]
        results.append((label, prob))
        
        # Format probability as percentage
        confidence = prob * 100
        bar_length = int(confidence / 2)  # Scale to 50 chars max
        bar = "█" * bar_length + "░" * (50 - bar_length)
        
        print(f"{i}. {label}")
        print(f"   {bar} {confidence:.2f}%\n")
    
    print(f"{'='*60}\n")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Simple Image Classification')
    parser.add_argument('--image', type=str, required=True,
                        help='Path to input image or URL')
    parser.add_argument('--model', type=str, default='google/vit-base-patch16-224',
                        help='Model name (see README for options)')
    parser.add_argument('--top-k', type=int, default=5,
                        help='Number of top predictions to show')
    
    args = parser.parse_args()
    
    try:
        simple_image_classification(
            image_path=args.image,
            model_name=args.model,
            top_k=args.top_k,
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
