"""
Batch Image Classification
Process multiple images efficiently with multi-GPU support
"""

import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import os
import gc
import time
from pathlib import Path
from typing import List, Optional, Dict
import json

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def batch_image_classification(
    input_dir: str,
    output_file: str = "batch_results.json",
    model_name: str = "google/vit-base-patch16-224",
    top_k: int = 3,
    extensions: List[str] = ['.jpg', '.jpeg', '.png', '.bmp', '.webp'],
):
    """
    Classify multiple images in a directory
    
    Args:
        input_dir: Directory containing input images
        output_file: JSON file to save all results
        model_name: HuggingFace model name
        top_k: Number of top predictions per image
        extensions: Image file extensions to process
    """
    
    # Clear GPU memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
    
    # Setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_gpus = torch.cuda.device_count() if device == "cuda" else 0
    
    print("\n" + "="*70)
    print("🎯 Batch Image Classification")
    print("="*70)
    print(f"Device: {device}")
    if num_gpus > 0:
        print(f"GPUs: {num_gpus}")
        for i in range(num_gpus):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    print("="*70 + "\n")
    
    # Find images
    input_path = Path(input_dir)
    image_files = []
    for ext in extensions:
        image_files.extend(input_path.glob(f"*{ext}"))
        image_files.extend(input_path.glob(f"*{ext.upper()}"))
    
    image_files = sorted(set(image_files))
    
    if not image_files:
        print(f"❌ No images found in {input_dir}")
        print(f"   Looking for extensions: {', '.join(extensions)}")
        return
    
    print(f"📁 Found {len(image_files)} images")
    print(f"   Input directory: {input_dir}")
    print(f"   Output file: {output_file}\n")
    
    # Load model
    print(f"Loading model: {model_name}")
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForImageClassification.from_pretrained(model_name)
    
    # Multi-GPU setup
    if device == "cuda" and num_gpus > 1:
        print(f"🚀 Using {num_gpus} GPUs for parallel processing\n")
        model = torch.nn.DataParallel(model)
        model = model.to(device)
    elif device == "cuda":
        model = model.to(device)
    else:
        model = model.to(device)
    
    model.eval()
    
    # Get label mapping
    if hasattr(model, 'module'):
        id2label = model.module.config.id2label
    else:
        id2label = model.config.id2label
    
    print("✓ Model loaded successfully\n")
    
    # Process images
    print("Processing images...")
    print("="*70)
    
    total_start = time.time()
    all_results = []
    successful = 0
    failed = 0
    
    for idx, image_file in enumerate(image_files, 1):
        try:
            print(f"\n[{idx}/{len(image_files)}] {image_file.name}")
            
            # Load image
            image = Image.open(image_file).convert('RGB')
            print(f"  Size: {image.size}")
            
            # Prepare inputs
            inputs = processor(images=image, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Inference
            start_time = time.time()
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
            
            inference_time = time.time() - start_time
            
            # Get predictions
            probabilities = torch.nn.functional.softmax(logits, dim=-1)
            top_probs, top_indices = torch.topk(probabilities, top_k)
            
            top_probs = top_probs.cpu().numpy()[0]
            top_indices = top_indices.cpu().numpy()[0]
            
            # Format results
            predictions = []
            for i, (idx_pred, prob) in enumerate(zip(top_indices, top_probs), 1):
                label = id2label[int(idx_pred)]
                predictions.append({
                    "rank": i,
                    "label": label,
                    "confidence": float(prob),
                    "confidence_percent": f"{prob * 100:.2f}%"
                })
            
            result = {
                "file": str(image_file),
                "filename": image_file.name,
                "size": list(image.size),
                "inference_time": inference_time,
                "predictions": predictions
            }
            
            all_results.append(result)
            
            print(f"  ✓ Top prediction: {predictions[0]['label']} ({predictions[0]['confidence_percent']})")
            print(f"  Time: {inference_time:.3f}s")
            
            successful += 1
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
            failed += 1
            all_results.append({
                "file": str(image_file),
                "filename": image_file.name,
                "error": str(e)
            })
            continue
    
    total_time = time.time() - total_start
    
    # Save results
    output_data = {
        "summary": {
            "total_images": len(image_files),
            "successful": successful,
            "failed": failed,
            "total_time_seconds": total_time,
            "average_time_per_image": total_time / len(image_files),
            "model": model_name,
            "top_k": top_k,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        },
        "results": all_results
    }
    
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    # Summary
    print("\n" + "="*70)
    print("✅ Batch Processing Complete!")
    print("="*70)
    print(f"Total images: {len(image_files)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Total time: {total_time:.2f}s")
    print(f"Average time per image: {total_time/len(image_files):.3f}s")
    print(f"Results saved to: {output_file}")
    print("="*70 + "\n")
    
    # Clear memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Batch Image Classification')
    parser.add_argument('--input-dir', type=str, required=True,
                        help='Directory containing input images')
    parser.add_argument('--output', type=str, default='batch_results.json',
                        help='Output JSON file for results')
    parser.add_argument('--model', type=str, default='google/vit-base-patch16-224',
                        help='HuggingFace model name')
    parser.add_argument('--top-k', type=int, default=3,
                        help='Number of top predictions per image')
    
    args = parser.parse_args()
    
    try:
        batch_image_classification(
            input_dir=args.input_dir,
            output_file=args.output,
            model_name=args.model,
            top_k=args.top_k,
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
