"""
Compare Multiple Depth Estimation Models
Generate depth maps from different models for comparison
"""

import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from PIL import Image
import numpy as np
import os
import gc
import time
from typing import List, Dict
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


COMPARISON_MODELS = {
    "DPT-Large": "Intel/dpt-large",
    "Depth-Anything-V2-Large": "depth-anything/Depth-Anything-V2-Large-hf",
    "Depth-Anything-V2-Base": "depth-anything/Depth-Anything-V2-Base-hf",
    "GLPN-KITTI": "vinvino02/glpn-kitti",
}


def compare_depth_models(
    image_path: str,
    output_path: str = "depth_comparison.png",
    models: Dict[str, str] = COMPARISON_MODELS,
    colormap: str = "viridis",
):
    """
    Compare multiple depth estimation models
    
    Args:
        image_path: Path to input image
        output_path: Path to save comparison image
        models: Dictionary of model_name: model_id
        colormap: Matplotlib colormap
    """
    
    # Clear GPU memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_gpus = torch.cuda.device_count() if device == "cuda" else 0
    
    print("\n" + "="*70)
    print("🔬 Depth Model Comparison")
    print("="*70)
    print(f"Device: {device}")
    if num_gpus > 0:
        print(f"GPUs: {num_gpus}")
    print(f"Models to compare: {len(models)}")
    print("="*70 + "\n")
    
    # Load image
    print(f"Loading image: {image_path}")
    image = Image.open(image_path).convert('RGB')
    print(f"Image size: {image.size[0]}x{image.size[1]}\n")
    
    # Resize for consistency
    max_size = 512
    if max(image.size) > max_size:
        ratio = max_size / max(image.size)
        new_size = tuple(int(dim * ratio) for dim in image.size)
        image = image.resize(new_size, Image.LANCZOS)
        print(f"Resized to: {image.size[0]}x{image.size[1]}\n")
    
    # Process each model
    results = {}
    timings = {}
    
    for model_name, model_id in models.items():
        print(f"Processing with {model_name}...")
        print(f"  Model: {model_id}")
        
        try:
            # Load model
            start_time = time.time()
            processor = AutoImageProcessor.from_pretrained(model_id)
            model = AutoModelForDepthEstimation.from_pretrained(model_id)
            
            if device == "cuda" and num_gpus > 1:
                model = torch.nn.DataParallel(model)
            
            model = model.to(device)
            model.eval()
            
            load_time = time.time() - start_time
            print(f"  Loaded in {load_time:.2f}s")
            
            # Prepare inputs
            inputs = processor(images=image, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Inference
            inference_start = time.time()
            with torch.no_grad():
                outputs = model(**inputs)
                predicted_depth = outputs.predicted_depth
            
            inference_time = time.time() - inference_start
            timings[model_name] = inference_time
            
            print(f"  Inference: {inference_time:.2f}s")
            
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
            
            depth_image = Image.fromarray(colored_depth)
            depth_image = depth_image.resize(image.size, Image.LANCZOS)
            
            results[model_name] = depth_image
            
            print(f"  ✓ Complete\n")
            
            # Clear memory
            del model, processor, inputs, outputs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            
        except Exception as e:
            print(f"  ❌ Error: {e}\n")
            continue
    
    if not results:
        print("❌ No models processed successfully")
        return
    
    # Create comparison grid
    print("Creating comparison image...")
    
    num_models = len(results)
    cols = min(3, num_models)
    rows = (num_models + cols) // cols
    
    fig, axes = plt.subplots(rows + 1, cols, figsize=(cols * 5, (rows + 1) * 5))
    
    # Flatten axes for easier indexing
    if rows + 1 == 1:
        axes = axes.reshape(1, -1)
    if cols == 1:
        axes = axes.reshape(-1, 1)
    
    # Show original image in first row
    for col in range(cols):
        if col == 0:
            axes[0, col].imshow(image)
            axes[0, col].set_title("Original Image", fontsize=14, fontweight='bold')
        axes[0, col].axis('off')
    
    # Show depth maps
    for idx, (model_name, depth_image) in enumerate(results.items()):
        row = (idx // cols) + 1
        col = idx % cols
        
        axes[row, col].imshow(depth_image)
        title = f"{model_name}\n({timings[model_name]:.2f}s)"
        axes[row, col].set_title(title, fontsize=12)
        axes[row, col].axis('off')
    
    # Hide empty subplots
    for idx in range(num_models, rows * cols):
        row = (idx // cols) + 1
        col = idx % cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Comparison saved: {output_path}")
    
    # Print summary
    print("\n" + "="*70)
    print("📊 Comparison Summary")
    print("="*70)
    print(f"Image: {image_path}")
    print(f"Models tested: {len(results)}")
    print(f"\nInference times:")
    
    # Sort by time
    sorted_timings = sorted(timings.items(), key=lambda x: x[1])
    for model_name, time_taken in sorted_timings:
        print(f"  {model_name}: {time_taken:.2f}s")
    
    fastest = sorted_timings[0]
    print(f"\n🏆 Fastest: {fastest[0]} ({fastest[1]:.2f}s)")
    print(f"Output: {output_path}")
    print("="*70 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Compare Depth Estimation Models')
    parser.add_argument('--image', type=str, required=True,
                        help='Path to input image')
    parser.add_argument('--output', type=str, default='depth_comparison.png',
                        help='Output comparison image path')
    parser.add_argument('--colormap', type=str, default='viridis',
                        help='Matplotlib colormap')
    
    args = parser.parse_args()
    
    try:
        compare_depth_models(
            image_path=args.image,
            output_path=args.output,
            colormap=args.colormap,
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
