"""
Batch Depth Estimation
Process multiple images efficiently with multi-GPU support
"""

import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from PIL import Image
import numpy as np
import os
import gc
import time
from pathlib import Path
from typing import List, Optional
import matplotlib.cm as cm

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def batch_depth_estimation(
    input_dir: str,
    output_dir: str = "depth_outputs",
    model_name: str = "Intel/dpt-large",
    colormap: str = "viridis",
    max_size: Optional[int] = 1024,
    extensions: List[str] = ['.jpg', '.jpeg', '.png', '.bmp', '.webp'],
):
    """
    Process multiple images for depth estimation
    
    Args:
        input_dir: Directory containing input images
        output_dir: Directory to save depth maps
        model_name: HuggingFace model name
        colormap: Matplotlib colormap
        max_size: Maximum image dimension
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
    print("🎯 Batch Depth Estimation")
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
    print(f"   Output directory: {output_dir}\n")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load model
    print(f"Loading model: {model_name}")
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForDepthEstimation.from_pretrained(model_name)
    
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
    
    print("✓ Model loaded successfully\n")
    
    # Process images
    print("Processing images...")
    print("="*70)
    
    total_start = time.time()
    successful = 0
    failed = 0
    
    for idx, image_file in enumerate(image_files, 1):
        try:
            print(f"\n[{idx}/{len(image_files)}] {image_file.name}")
            
            # Load image
            image = Image.open(image_file).convert('RGB')
            original_size = image.size
            
            # Resize if needed
            if max_size and max(image.size) > max_size:
                ratio = max_size / max(image.size)
                new_size = tuple(int(dim * ratio) for dim in image.size)
                image = image.resize(new_size, Image.LANCZOS)
                print(f"  Resized: {original_size} -> {image.size}")
            else:
                print(f"  Size: {image.size}")
            
            # Prepare inputs
            inputs = processor(images=image, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Inference
            start_time = time.time()
            with torch.no_grad():
                outputs = model(**inputs)
                predicted_depth = outputs.predicted_depth
            
            inference_time = time.time() - start_time
            
            # Post-process
            prediction = predicted_depth.squeeze().cpu().numpy()
            
            # Normalize
            depth_min = prediction.min()
            depth_max = prediction.max()
            normalized_depth = (prediction - depth_min) / (depth_max - depth_min)
            
            # Apply colormap
            cmap = cm.get_cmap(colormap)
            colored_depth = cmap(normalized_depth)
            colored_depth = (colored_depth[:, :, :3] * 255).astype(np.uint8)
            
            # Create image
            depth_image = Image.fromarray(colored_depth)
            depth_image = depth_image.resize(original_size, Image.LANCZOS)
            
            # Save
            output_file = output_path / f"{image_file.stem}_depth{image_file.suffix}"
            depth_image.save(output_file)
            
            print(f"  ✓ Completed in {inference_time:.2f}s")
            print(f"  Saved: {output_file.name}")
            
            successful += 1
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
            failed += 1
            continue
    
    total_time = time.time() - total_start
    
    # Summary
    print("\n" + "="*70)
    print("✅ Batch Processing Complete!")
    print("="*70)
    print(f"Total images: {len(image_files)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Total time: {total_time:.2f}s")
    print(f"Average time per image: {total_time/len(image_files):.2f}s")
    print(f"Output directory: {output_dir}")
    print("="*70 + "\n")
    
    # Clear memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Batch Depth Estimation')
    parser.add_argument('--input-dir', type=str, required=True,
                        help='Directory containing input images')
    parser.add_argument('--output-dir', type=str, default='depth_outputs',
                        help='Output directory for depth maps')
    parser.add_argument('--model', type=str, default='Intel/dpt-large',
                        help='HuggingFace model name')
    parser.add_argument('--colormap', type=str, default='viridis',
                        help='Matplotlib colormap')
    parser.add_argument('--max-size', type=int, default=1024,
                        help='Maximum image dimension (0 = no resize)')
    
    args = parser.parse_args()
    
    try:
        batch_depth_estimation(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            model_name=args.model,
            colormap=args.colormap,
            max_size=args.max_size if args.max_size > 0 else None,
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
