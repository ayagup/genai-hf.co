"""
Multi-GPU Depth Estimation Pipeline
Advanced depth estimation with multiple models and GPU optimization
"""

import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation, pipeline
from PIL import Image
import numpy as np
import os
import gc
import time
from typing import Optional, Tuple, Dict
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


# Available depth estimation models
DEPTH_MODELS = {
    "dpt-large": {
        "name": "Intel/dpt-large",
        "description": "DPT-Large (384x384) - High quality, slower",
        "size": "~1.3GB",
    },
    "dpt-hybrid": {
        "name": "Intel/dpt-hybrid-midas",
        "description": "DPT-Hybrid-MiDaS (384x384) - Balanced",
        "size": "~470MB",
    },
    "depth-anything-large": {
        "name": "depth-anything/Depth-Anything-V2-Large-hf",
        "description": "Depth Anything V2 Large - State of the art",
        "size": "~1.4GB",
    },
    "depth-anything-base": {
        "name": "depth-anything/Depth-Anything-V2-Base-hf",
        "description": "Depth Anything V2 Base - Fast and accurate",
        "size": "~390MB",
    },
    "depth-anything-small": {
        "name": "depth-anything/Depth-Anything-V2-Small-hf",
        "description": "Depth Anything V2 Small - Fastest",
        "size": "~98MB",
    },
    "glpn-kitti": {
        "name": "vinvino02/glpn-kitti",
        "description": "GLPN trained on KITTI - Outdoor scenes",
        "size": "~440MB",
    },
    "glpn-nyu": {
        "name": "vinvino02/glpn-nyu",
        "description": "GLPN trained on NYU - Indoor scenes",
        "size": "~440MB",
    },
}


def print_header():
    """Print a nice header"""
    print("\n" + "="*70)
    print("🎯 Multi-GPU Depth Estimation Pipeline")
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
        
        # Check memory usage
        for i in range(num_gpus):
            allocated = torch.cuda.memory_allocated(i) / 1024**3
            cached = torch.cuda.memory_reserved(i) / 1024**3
            if allocated > 0 or cached > 0:
                print(f"   GPU {i} Usage: {allocated:.2f} GB allocated, {cached:.2f} GB cached")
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
    """
    Load and optionally resize image
    
    Args:
        image_path: Path to image or URL
        max_size: Maximum dimension (width or height)
    
    Returns:
        PIL Image
    """
    print(f"Loading image: {image_path}")
    
    if image_path.startswith('http://') or image_path.startswith('https://'):
        # Load from URL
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


def estimate_depth_multi_gpu(
    image_path: str,
    model_id: str = "dpt-large",
    output_path: str = "depth_output.png",
    colormap: str = "viridis",
    max_image_size: Optional[int] = 1024,
    use_multi_gpu: bool = True,
    save_raw: bool = False,
) -> Tuple[np.ndarray, Image.Image]:
    """
    Estimate depth with multi-GPU support
    
    Args:
        image_path: Path to input image
        model_id: Model identifier from DEPTH_MODELS
        output_path: Output path for depth map
        colormap: Matplotlib colormap name
        max_image_size: Maximum image dimension (None = no resize)
        use_multi_gpu: Enable multi-GPU mode
        save_raw: Save raw depth values as .npy file
    
    Returns:
        Tuple of (depth_array, depth_image)
    """
    
    print_header()
    
    # Clear memory
    clear_gpu_memory()
    
    # Device setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_gpus = torch.cuda.device_count() if device == "cuda" else 0
    
    print_gpu_info()
    
    # Get model info
    if model_id in DEPTH_MODELS:
        model_info = DEPTH_MODELS[model_id]
        model_name = model_info["name"]
        print(f"Model: {model_id}")
        print(f"  Name: {model_name}")
        print(f"  Description: {model_info['description']}")
        print(f"  Size: {model_info['size']}\n")
    else:
        model_name = model_id
        print(f"Model: {model_name} (custom)\n")
    
    # Load image
    image = load_and_prepare_image(image_path, max_image_size)
    
    # Load model
    print(f"\nLoading model components...")
    start_time = time.time()
    
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForDepthEstimation.from_pretrained(model_name)
    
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
    
    # Prepare inputs
    print("\nPreparing inputs...")
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Print generation parameters
    print("\n" + "="*70)
    print("🎬 Estimation Parameters")
    print("="*70)
    print(f"Input image: {image_path}")
    print(f"Image size: {image.size[0]}x{image.size[1]}")
    print(f"Model: {model_name}")
    print(f"Device: {device}")
    if num_gpus > 1 and use_multi_gpu:
        print(f"Multi-GPU: Enabled ({num_gpus} GPUs)")
    print(f"Colormap: {colormap}")
    print("="*70)
    
    # Inference
    print("\n🔍 Estimating depth...")
    inference_start = time.time()
    
    with torch.no_grad():
        outputs = model(**inputs)
        predicted_depth = outputs.predicted_depth
    
    inference_time = time.time() - inference_start
    print(f"✓ Inference completed in {inference_time:.2f}s")
    
    # Post-processing
    print("\n📊 Post-processing...")
    prediction = predicted_depth.squeeze().cpu().numpy()
    
    # Get depth statistics
    depth_min = prediction.min()
    depth_max = prediction.max()
    depth_mean = prediction.mean()
    depth_std = prediction.std()
    
    print(f"   Depth statistics:")
    print(f"   - Min: {depth_min:.4f}")
    print(f"   - Max: {depth_max:.4f}")
    print(f"   - Mean: {depth_mean:.4f}")
    print(f"   - Std: {depth_std:.4f}")
    
    # Normalize to 0-1
    normalized_depth = (prediction - depth_min) / (depth_max - depth_min)
    
    # Apply colormap
    cmap = cm.get_cmap(colormap)
    colored_depth = cmap(normalized_depth)
    colored_depth = (colored_depth[:, :, :3] * 255).astype(np.uint8)
    
    # Create image
    depth_image = Image.fromarray(colored_depth)
    
    # Resize to match input
    depth_image = depth_image.resize(image.size, Image.LANCZOS)
    
    # Save outputs
    print(f"\n💾 Saving outputs...")
    depth_image.save(output_path)
    print(f"✓ Depth map saved: {output_path}")
    
    if save_raw:
        raw_path = output_path.rsplit('.', 1)[0] + '_raw.npy'
        np.save(raw_path, prediction)
        print(f"✓ Raw depth saved: {raw_path}")
    
    # Create side-by-side comparison
    comparison_path = output_path.rsplit('.', 1)[0] + '_comparison.png'
    create_comparison(image, depth_image, comparison_path)
    print(f"✓ Comparison saved: {comparison_path}")
    
    # Summary
    total_time = time.time() - start_time + load_time
    print("\n" + "="*70)
    print("✅ Depth Estimation Complete!")
    print("="*70)
    print(f"Total time: {total_time:.2f}s")
    print(f"  - Model loading: {load_time:.2f}s")
    print(f"  - Inference: {inference_time:.2f}s")
    print(f"  - Post-processing: {total_time - load_time - inference_time:.2f}s")
    print(f"\nOutputs:")
    print(f"  - Depth map: {output_path}")
    print(f"  - Comparison: {comparison_path}")
    if save_raw:
        print(f"  - Raw depth: {raw_path}")
    print("="*70 + "\n")
    
    # Clear memory
    clear_gpu_memory()
    
    return normalized_depth, depth_image


def create_comparison(
    original: Image.Image,
    depth: Image.Image,
    output_path: str
):
    """Create side-by-side comparison image"""
    
    # Ensure same size
    if original.size != depth.size:
        depth = depth.resize(original.size, Image.LANCZOS)
    
    # Create comparison
    width, height = original.size
    comparison = Image.new('RGB', (width * 2, height))
    comparison.paste(original, (0, 0))
    comparison.paste(depth, (width, 0))
    
    comparison.save(output_path)


def list_available_models():
    """Print available models"""
    print("\n" + "="*70)
    print("📦 Available Depth Estimation Models")
    print("="*70)
    
    for model_id, info in DEPTH_MODELS.items():
        print(f"\n{model_id}:")
        print(f"  Name: {info['name']}")
        print(f"  Description: {info['description']}")
        print(f"  Size: {info['size']}")
    
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Multi-GPU Depth Estimation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with DPT-Large
  python multi_gpu_depth_estimation.py --image input.jpg
  
  # Use Depth Anything V2 Large
  python multi_gpu_depth_estimation.py --image input.jpg --model depth-anything-large
  
  # Disable multi-GPU
  python multi_gpu_depth_estimation.py --image input.jpg --no-multi-gpu
  
  # Save raw depth values
  python multi_gpu_depth_estimation.py --image input.jpg --save-raw
  
  # List available models
  python multi_gpu_depth_estimation.py --list-models
        """
    )
    
    parser.add_argument('--image', type=str,
                        help='Path to input image')
    parser.add_argument('--output', type=str, default='depth_output.png',
                        help='Output depth map path')
    parser.add_argument('--model', type=str, default='dpt-large',
                        choices=list(DEPTH_MODELS.keys()) + ['custom'],
                        help='Model to use')
    parser.add_argument('--custom-model', type=str,
                        help='Custom HuggingFace model name')
    parser.add_argument('--colormap', type=str, default='viridis',
                        choices=['viridis', 'plasma', 'inferno', 'magma', 'turbo', 'jet'],
                        help='Colormap for depth visualization')
    parser.add_argument('--max-size', type=int, default=1024,
                        help='Maximum image dimension (None = no resize)')
    parser.add_argument('--no-multi-gpu', action='store_true',
                        help='Disable multi-GPU mode')
    parser.add_argument('--save-raw', action='store_true',
                        help='Save raw depth values as .npy file')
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
        
        estimate_depth_multi_gpu(
            image_path=args.image,
            model_id=model_id,
            output_path=args.output,
            colormap=args.colormap,
            max_image_size=args.max_size if args.max_size > 0 else None,
            use_multi_gpu=not args.no_multi_gpu,
            save_raw=args.save_raw,
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
