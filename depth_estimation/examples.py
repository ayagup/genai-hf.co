"""
Jupyter/Colab Example Script
Copy and paste these examples into Jupyter notebooks or Google Colab
"""

# ============================================================================
# SETUP
# ============================================================================

# Install dependencies (run once)
# !pip install -q torch transformers accelerate pillow matplotlib "numpy<2.0.0"

# Import the functions
import sys
sys.path.append('.')  # Add current directory to path

# ============================================================================
# EXAMPLE 1: SIMPLE DEPTH ESTIMATION
# ============================================================================

def example_1_simple():
    """
    Simplest usage - just estimate depth from an image
    """
    print("="*70)
    print("EXAMPLE 1: Simple Depth Estimation")
    print("="*70)
    
    from simple_depth_estimation import simple_depth_estimation
    
    # Just provide an image path
    simple_depth_estimation(
        image_path="input.jpg",  # Change to your image path
        output_path="depth_output.png"
    )
    
    print("\n✅ Check 'depth_output.png' for results!")


# ============================================================================
# EXAMPLE 2: MULTI-GPU WITH BEST MODEL
# ============================================================================

def example_2_high_quality():
    """
    Use the best model with multi-GPU support
    """
    print("="*70)
    print("EXAMPLE 2: High-Quality Depth with Multi-GPU")
    print("="*70)
    
    from multi_gpu_depth_estimation import estimate_depth_multi_gpu
    
    # Use Depth Anything V2 Large (state-of-the-art)
    depth_array, depth_image = estimate_depth_multi_gpu(
        image_path="input.jpg",
        model_id="depth-anything-large",
        output_path="high_quality_depth.png",
        colormap="plasma",  # Try: viridis, plasma, inferno, magma, turbo
        use_multi_gpu=True,
        save_raw=True  # Also save raw depth values
    )
    
    print("\n✅ Outputs created:")
    print("   - high_quality_depth.png (colorized depth)")
    print("   - high_quality_depth_comparison.png (side-by-side)")
    print("   - high_quality_depth_raw.npy (raw depth array)")


# ============================================================================
# EXAMPLE 3: FAST DEPTH ESTIMATION
# ============================================================================

def example_3_fast():
    """
    Fastest depth estimation with small model
    """
    print("="*70)
    print("EXAMPLE 3: Fast Depth Estimation")
    print("="*70)
    
    from simple_depth_estimation import simple_depth_estimation
    
    # Use smallest/fastest model
    simple_depth_estimation(
        image_path="input.jpg",
        output_path="fast_depth.png",
        model_name="depth-anything/Depth-Anything-V2-Small-hf",
        colormap="viridis"
    )
    
    print("\n✅ Fast depth map created: fast_depth.png")


# ============================================================================
# EXAMPLE 4: BATCH PROCESSING
# ============================================================================

def example_4_batch():
    """
    Process multiple images at once
    """
    print("="*70)
    print("EXAMPLE 4: Batch Processing")
    print("="*70)
    
    from batch_depth_estimation import batch_depth_estimation
    
    # Process all images in a directory
    batch_depth_estimation(
        input_dir="./images",  # Directory with your images
        output_dir="./depth_results",
        model_name="Intel/dpt-large",
        colormap="viridis",
        max_size=1024
    )
    
    print("\n✅ All images processed! Check './depth_results' folder")


# ============================================================================
# EXAMPLE 5: COMPARE MODELS
# ============================================================================

def example_5_compare():
    """
    Compare multiple models side-by-side
    """
    print("="*70)
    print("EXAMPLE 5: Model Comparison")
    print("="*70)
    
    from compare_models import compare_depth_models
    
    # Compare different models
    compare_depth_models(
        image_path="input.jpg",
        output_path="model_comparison.png",
        colormap="viridis"
    )
    
    print("\n✅ Comparison created: model_comparison.png")
    print("   Shows depth maps from 4 different models")


# ============================================================================
# EXAMPLE 6: CUSTOM SETTINGS
# ============================================================================

def example_6_custom():
    """
    Custom settings for specific use cases
    """
    print("="*70)
    print("EXAMPLE 6: Custom Settings")
    print("="*70)
    
    from multi_gpu_depth_estimation import estimate_depth_multi_gpu
    import torch
    
    # Clear GPU memory first
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        import gc
        gc.collect()
    
    # Custom settings
    depth_array, depth_image = estimate_depth_multi_gpu(
        image_path="input.jpg",
        model_id="depth-anything-base",  # Balanced model
        output_path="custom_depth.png",
        colormap="plasma",
        max_image_size=512,  # Smaller size for speed
        use_multi_gpu=True,
        save_raw=False
    )
    
    print("\n✅ Custom depth map created!")


# ============================================================================
# EXAMPLE 7: WORKING WITH RAW DEPTH
# ============================================================================

def example_7_raw_depth():
    """
    Get raw depth values for further processing
    """
    print("="*70)
    print("EXAMPLE 7: Working with Raw Depth")
    print("="*70)
    
    from multi_gpu_depth_estimation import estimate_depth_multi_gpu
    import numpy as np
    
    # Generate depth with raw output
    depth_array, _ = estimate_depth_multi_gpu(
        image_path="input.jpg",
        output_path="depth.png",
        save_raw=True
    )
    
    # Work with raw depth values
    print("\nDepth Statistics:")
    print(f"  Shape: {depth_array.shape}")
    print(f"  Min depth: {depth_array.min():.4f}")
    print(f"  Max depth: {depth_array.max():.4f}")
    print(f"  Mean depth: {depth_array.mean():.4f}")
    print(f"  Std depth: {depth_array.std():.4f}")
    
    # Can also load from saved file
    raw_depth = np.load("depth_raw.npy")
    print(f"\n✅ Raw depth array available for processing")


# ============================================================================
# EXAMPLE 8: MEMORY-EFFICIENT MODE
# ============================================================================

def example_8_memory_efficient():
    """
    Optimize for limited GPU memory
    """
    print("="*70)
    print("EXAMPLE 8: Memory-Efficient Mode")
    print("="*70)
    
    from multi_gpu_depth_estimation import estimate_depth_multi_gpu
    import torch
    import gc
    
    # Clear memory first
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        print("🧹 GPU memory cleared\n")
    
    # Use memory-efficient settings
    depth_array, depth_image = estimate_depth_multi_gpu(
        image_path="input.jpg",
        model_id="depth-anything-small",  # Smallest model (98MB)
        output_path="efficient_depth.png",
        max_image_size=512,  # Limit image size
        use_multi_gpu=True,  # Distribute across GPUs
        save_raw=False  # Don't save extra files
    )
    
    print("\n✅ Memory-efficient depth estimation complete!")


# ============================================================================
# EXAMPLE 9: URL IMAGE
# ============================================================================

def example_9_url_image():
    """
    Process image from URL
    """
    print("="*70)
    print("EXAMPLE 9: Process Image from URL")
    print("="*70)
    
    from simple_depth_estimation import simple_depth_estimation
    
    # Can use image URLs directly
    simple_depth_estimation(
        image_path="https://example.com/image.jpg",  # Your image URL
        output_path="url_depth.png"
    )
    
    print("\n✅ Depth map from URL created!")


# ============================================================================
# EXAMPLE 10: CHECK INSTALLATION
# ============================================================================

def example_10_test():
    """
    Test if everything is installed correctly
    """
    print("="*70)
    print("EXAMPLE 10: Test Installation")
    print("="*70)
    
    import torch
    
    # Check PyTorch
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    
    # Check other packages
    try:
        import transformers
        print(f"Transformers version: {transformers.__version__}")
        
        import PIL
        print(f"Pillow version: {PIL.__version__}")
        
        import numpy
        print(f"NumPy version: {numpy.__version__}")
        
        import matplotlib
        print(f"Matplotlib version: {matplotlib.__version__}")
        
        print("\n✅ All packages installed correctly!")
        
    except ImportError as e:
        print(f"\n❌ Missing package: {e}")
        print("Run: !pip install -q torch transformers accelerate pillow matplotlib \"numpy<2.0.0\"")


# ============================================================================
# INTERACTIVE MENU
# ============================================================================

def run_examples():
    """
    Interactive menu to run examples
    """
    print("\n" + "="*70)
    print("📸 DEPTH ESTIMATION EXAMPLES")
    print("="*70)
    print("\nAvailable examples:")
    print("  1. Simple depth estimation")
    print("  2. High-quality with multi-GPU")
    print("  3. Fast depth estimation")
    print("  4. Batch processing")
    print("  5. Compare models")
    print("  6. Custom settings")
    print("  7. Working with raw depth")
    print("  8. Memory-efficient mode")
    print("  9. Process URL image")
    print(" 10. Test installation")
    print("  0. Run all examples")
    
    choice = input("\nEnter example number (or 'q' to quit): ").strip()
    
    if choice == 'q':
        return
    elif choice == '1':
        example_1_simple()
    elif choice == '2':
        example_2_high_quality()
    elif choice == '3':
        example_3_fast()
    elif choice == '4':
        example_4_batch()
    elif choice == '5':
        example_5_compare()
    elif choice == '6':
        example_6_custom()
    elif choice == '7':
        example_7_raw_depth()
    elif choice == '8':
        example_8_memory_efficient()
    elif choice == '9':
        example_9_url_image()
    elif choice == '10':
        example_10_test()
    elif choice == '0':
        print("\n🚀 Running all examples...\n")
        for i, func in enumerate([
            example_1_simple, example_2_high_quality, example_3_fast,
            example_4_batch, example_5_compare, example_6_custom,
            example_7_raw_depth, example_8_memory_efficient,
            example_9_url_image, example_10_test
        ], 1):
            try:
                func()
                print("\n" + "-"*70 + "\n")
            except Exception as e:
                print(f"\n❌ Example {i} failed: {e}\n")
    else:
        print("Invalid choice!")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    # For Jupyter/Colab: Just run the example you want
    # For script: Run interactive menu
    
    import sys
    
    if 'ipykernel' in sys.modules or 'google.colab' in sys.modules:
        # Running in Jupyter/Colab
        print("="*70)
        print("📸 Depth Estimation Examples")
        print("="*70)
        print("\nRunning in Jupyter/Colab mode")
        print("Call any example function directly:")
        print("  - example_1_simple()")
        print("  - example_2_high_quality()")
        print("  - example_3_fast()")
        print("  - etc.")
        print("\nOr run: example_10_test() to test installation")
        print("="*70)
    else:
        # Running as script
        run_examples()
