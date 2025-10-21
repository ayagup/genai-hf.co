"""
Example Scripts for Image-to-Image Transformations
Demonstrates various use cases and techniques.
"""

# ============================================================================
# BASIC EXAMPLES
# ============================================================================

def example_1_basic_style_transfer():
    """Basic style transfer transformation."""
    print("\n" + "="*60)
    print("Example 1: Basic Style Transfer")
    print("="*60)
    
    from simple_image_to_image import transform_image
    
    # Transform photo to Van Gogh style
    transform_image(
        image_path="input.jpg",
        prompt="oil painting by Vincent van Gogh, starry night style, swirling brushstrokes, vibrant colors, impressionist masterpiece",
        negative_prompt="blurry, low quality, distorted, photograph, realistic",
        model_name='sd-img2img',
        strength=0.75,
        guidance_scale=7.5,
        num_inference_steps=50,
        num_images=1,
        seed=42,
        output_dir="./output/style_transfer/",
    )


def example_2_photo_enhancement():
    """Subtle photo enhancement."""
    print("\n" + "="*60)
    print("Example 2: Photo Enhancement")
    print("="*60)
    
    from multi_gpu_image_to_image import transform_image
    
    # Enhance photo quality without dramatic changes
    transform_image(
        image_path="photo.jpg",
        prompt="professional photography, perfect lighting, sharp details, 8k uhd, award winning photograph",
        negative_prompt="blurry, low quality, noisy, amateur, overexposed, underexposed",
        model_name='dreamlike-art',
        strength=0.35,  # Low strength for subtle enhancement
        guidance_scale=7.5,
        num_inference_steps=50,
        seed=42,
        output_dir="./output/enhanced/",
    )


def example_3_instructpix2pix():
    """Natural language image editing."""
    print("\n" + "="*60)
    print("Example 3: InstructPix2Pix - Natural Language Editing")
    print("="*60)
    
    from multi_gpu_image_to_image import transform_image
    
    # Edit with natural language instructions
    instructions = [
        "make it winter with snow everywhere",
        "turn into a watercolor painting",
        "add a beautiful sunset in the background",
        "make it look like a vintage photograph from the 1970s",
    ]
    
    for i, instruction in enumerate(instructions):
        print(f"\n  Instruction {i+1}: {instruction}")
        transform_image(
            image_path="scene.jpg",
            prompt=instruction,
            model_name='instruct-pix2pix',
            guidance_scale=7.5,
            num_inference_steps=50,
            seed=42,
            output_dir=f"./output/instruct/{i+1}/",
        )


# ============================================================================
# CONTROLNET EXAMPLES
# ============================================================================

def example_4_edge_guided():
    """Edge-guided generation with ControlNet."""
    print("\n" + "="*60)
    print("Example 4: Edge-Guided Generation (ControlNet Canny)")
    print("="*60)
    
    from controlnet_image_to_image import controlnet_transform
    
    # Preserve edges while changing style
    controlnet_transform(
        image_path="building.jpg",
        prompt="futuristic sci-fi architecture, cyberpunk city, neon lights, blade runner style, highly detailed",
        controlnet_type='canny',
        negative_prompt="blurry, low quality",
        controlnet_conditioning_scale=1.0,
        guidance_scale=7.5,
        num_inference_steps=50,
        num_images=2,
        seed=42,
        output_dir="./output/controlnet_canny/",
    )


def example_5_depth_guided():
    """Depth-guided generation."""
    print("\n" + "="*60)
    print("Example 5: Depth-Guided Generation")
    print("="*60)
    
    from controlnet_image_to_image import controlnet_transform
    
    # Preserve spatial structure
    controlnet_transform(
        image_path="room.jpg",
        prompt="luxury modern interior design, minimalist, natural lighting, architectural photography",
        controlnet_type='depth',
        controlnet_conditioning_scale=0.8,
        guidance_scale=7.5,
        num_inference_steps=50,
        seed=42,
        output_dir="./output/controlnet_depth/",
    )


def example_6_sketch_to_image():
    """Convert sketch to detailed image."""
    print("\n" + "="*60)
    print("Example 6: Sketch to Image")
    print("="*60)
    
    from controlnet_image_to_image import controlnet_transform
    
    # Turn hand-drawn sketch into detailed art
    controlnet_transform(
        image_path="sketch.jpg",
        prompt="professional concept art, fantasy character, detailed armor, magical effects, trending on artstation",
        controlnet_type='scribble',
        controlnet_conditioning_scale=1.5,
        guidance_scale=8.0,
        num_inference_steps=75,
        seed=42,
        output_dir="./output/sketch_to_image/",
    )


def example_7_pose_preservation():
    """Preserve human pose while changing appearance."""
    print("\n" + "="*60)
    print("Example 7: Pose-Preserving Transformation")
    print("="*60)
    
    from controlnet_image_to_image import controlnet_transform
    
    # Change appearance while keeping pose
    controlnet_transform(
        image_path="person.jpg",
        prompt="superhero character, dynamic pose, comic book style, detailed costume, dramatic lighting",
        controlnet_type='openpose',
        controlnet_conditioning_scale=1.2,
        guidance_scale=7.5,
        num_inference_steps=50,
        seed=42,
        output_dir="./output/pose_preservation/",
    )


# ============================================================================
# BATCH PROCESSING EXAMPLES
# ============================================================================

def example_8_batch_processing():
    """Process multiple images at once."""
    print("\n" + "="*60)
    print("Example 8: Batch Processing")
    print("="*60)
    
    from batch_image_to_image import batch_transform
    
    # Transform all images in a directory
    results = batch_transform(
        input_dir="./input_photos/",
        output_dir="./output_batch/",
        prompt="professional digital art, concept art style, vibrant colors, highly detailed",
        negative_prompt="blurry, low quality, distorted",
        model_name='openjourney',
        strength=0.7,
        guidance_scale=7.5,
        num_inference_steps=50,
        seed=42,
        save_metadata=True,
    )
    
    print(f"\n✅ Processed {len(results)} images")


def example_9_multiple_variations():
    """Generate multiple variations with different prompts."""
    print("\n" + "="*60)
    print("Example 9: Multiple Style Variations")
    print("="*60)
    
    from batch_image_to_image import BatchImageProcessor
    
    processor = BatchImageProcessor(model_name='sd-v1-5')
    
    # Test different styles on the same images
    style_prompts = [
        "oil painting by Van Gogh, impressionist style",
        "watercolor painting, soft pastel colors",
        "anime illustration, studio ghibli style",
        "digital art, cyberpunk aesthetic, neon colors",
        "pencil sketch, detailed shading, artistic",
        "3D render, unreal engine, photorealistic",
    ]
    
    results = processor.process_with_variations(
        input_dir="./input_photos/",
        output_dir="./output_style_variations/",
        prompts=style_prompts,
        strength=0.75,
        guidance_scale=7.5,
        num_inference_steps=50,
        seed=42,
    )
    
    print(f"\n✅ Generated {len(style_prompts)} variations for each image")


def example_10_parameter_tuning():
    """Find optimal parameters for a specific image."""
    print("\n" + "="*60)
    print("Example 10: Parameter Tuning / Grid Search")
    print("="*60)
    
    from batch_image_to_image import parameter_sweep
    
    # Test different strength and guidance combinations
    results = parameter_sweep(
        image_path="test_image.jpg",
        prompt="professional photography, cinematic lighting, dramatic mood",
        output_dir="./output_param_sweep/",
        strength_values=[0.3, 0.5, 0.7, 0.9],
        guidance_values=[5.0, 7.5, 10.0, 12.0],
        num_inference_steps=50,
        seed=42,
    )
    
    print(f"\n✅ Tested {len(results)} parameter combinations")
    print("📊 Check comparison_grid.png to find the best settings!")


# ============================================================================
# ADVANCED EXAMPLES
# ============================================================================

def example_11_seasonal_transformation():
    """Transform scene to different seasons."""
    print("\n" + "="*60)
    print("Example 11: Seasonal Transformations")
    print("="*60)
    
    from simple_image_to_image import transform_image
    
    seasons = {
        'spring': "beautiful spring scene, blooming flowers, fresh green leaves, warm sunlight",
        'summer': "vibrant summer day, bright sunshine, lush greenery, clear blue sky",
        'autumn': "autumn colors, golden leaves, warm orange tones, fall atmosphere",
        'winter': "winter wonderland, snow covered landscape, cold atmosphere, icy"
    }
    
    for season, prompt in seasons.items():
        print(f"\n  Transforming to {season}...")
        transform_image(
            image_path="landscape.jpg",
            prompt=prompt,
            negative_prompt="blurry, low quality",
            strength=0.65,
            guidance_scale=7.5,
            num_inference_steps=50,
            seed=42,
            output_dir=f"./output/seasons/{season}/",
        )


def example_12_time_of_day():
    """Change lighting and time of day."""
    print("\n" + "="*60)
    print("Example 12: Time of Day Transformations")
    print("="*60)
    
    from simple_image_to_image import transform_image
    
    times = {
        'dawn': "early morning dawn, soft pink sky, gentle first light, peaceful",
        'noon': "bright midday sun, strong overhead lighting, clear visibility, vibrant",
        'sunset': "golden hour sunset, warm orange light, dramatic sky, beautiful",
        'night': "nighttime scene, moonlight, stars, dark atmosphere, ambient lighting"
    }
    
    for time, prompt in times.items():
        print(f"\n  Transforming to {time}...")
        transform_image(
            image_path="city.jpg",
            prompt=prompt,
            strength=0.5,
            guidance_scale=7.5,
            num_inference_steps=50,
            seed=42,
            output_dir=f"./output/time_of_day/{time}/",
        )


def example_13_artistic_styles():
    """Apply various famous art styles."""
    print("\n" + "="*60)
    print("Example 13: Famous Art Styles")
    print("="*60)
    
    from simple_image_to_image import transform_image
    
    art_styles = {
        'van_gogh': "oil painting by Vincent van Gogh, post-impressionist, swirling brushstrokes, vibrant colors",
        'picasso': "cubist painting by Pablo Picasso, geometric shapes, abstract, modernist",
        'monet': "impressionist painting by Claude Monet, soft brushwork, natural light, water lilies",
        'dali': "surrealist painting by Salvador Dali, dreamlike, melting forms, bizarre",
        'hokusai': "Japanese ukiyo-e woodblock print by Hokusai, the great wave style",
        'banksy': "street art by Banksy, stencil graffiti, political, urban",
    }
    
    for artist, prompt in art_styles.items():
        print(f"\n  Applying {artist} style...")
        transform_image(
            image_path="portrait.jpg",
            prompt=prompt,
            negative_prompt="photograph, realistic, modern",
            strength=0.8,
            guidance_scale=8.0,
            num_inference_steps=50,
            seed=42,
            output_dir=f"./output/art_styles/{artist}/",
        )


def example_14_quality_comparison():
    """Compare different quality settings."""
    print("\n" + "="*60)
    print("Example 14: Quality vs Speed Comparison")
    print("="*60)
    
    from simple_image_to_image import ImageToImagePipeline
    import time
    
    pipeline = ImageToImagePipeline(model_name='sd-img2img')
    
    quality_settings = [
        {'steps': 25, 'name': 'Fast'},
        {'steps': 50, 'name': 'Balanced'},
        {'steps': 75, 'name': 'High Quality'},
        {'steps': 100, 'name': 'Maximum Quality'},
    ]
    
    prompt = "professional digital art, highly detailed"
    
    for setting in quality_settings:
        print(f"\n  Testing {setting['name']} ({setting['steps']} steps)...")
        
        start_time = time.time()
        
        images = pipeline.transform(
            image="test.jpg",
            prompt=prompt,
            num_inference_steps=setting['steps'],
            seed=42,
        )
        
        elapsed = time.time() - start_time
        
        # Save
        images[0].save(f"./output/quality_comparison/{setting['name'].lower().replace(' ', '_')}.png")
        
        print(f"     ⏱️  Time: {elapsed:.2f}s")


def example_15_chained_transformations():
    """Apply multiple transformations in sequence."""
    print("\n" + "="*60)
    print("Example 15: Chained Transformations")
    print("="*60)
    
    from simple_image_to_image import ImageToImagePipeline
    
    pipeline = ImageToImagePipeline(model_name='sd-img2img')
    
    # Start with original image
    current_image = "input.jpg"
    
    # Chain of transformations
    transformations = [
        {
            'prompt': "enhance colors and lighting, vibrant, professional",
            'strength': 0.3,
            'name': 'step1_enhance'
        },
        {
            'prompt': "add artistic painterly effects, impressionist style",
            'strength': 0.5,
            'name': 'step2_artistic'
        },
        {
            'prompt': "dramatic lighting, cinematic mood, atmospheric",
            'strength': 0.4,
            'name': 'step3_dramatic'
        },
    ]
    
    for i, trans in enumerate(transformations, 1):
        print(f"\n  Step {i}: {trans['prompt']}")
        
        images = pipeline.transform(
            image=current_image,
            prompt=trans['prompt'],
            strength=trans['strength'],
            guidance_scale=7.5,
            num_inference_steps=50,
            seed=42,
        )
        
        # Save intermediate result
        output_path = f"./output/chained/{trans['name']}.png"
        images[0].save(output_path)
        
        # Use output as input for next step
        current_image = output_path
    
    print("\n✅ Chained transformation complete!")


# ============================================================================
# MAIN RUNNER
# ============================================================================

def run_all_examples():
    """Run all examples."""
    examples = [
        example_1_basic_style_transfer,
        example_2_photo_enhancement,
        example_3_instructpix2pix,
        example_4_edge_guided,
        example_5_depth_guided,
        example_6_sketch_to_image,
        example_7_pose_preservation,
        example_8_batch_processing,
        example_9_multiple_variations,
        example_10_parameter_tuning,
        example_11_seasonal_transformation,
        example_12_time_of_day,
        example_13_artistic_styles,
        example_14_quality_comparison,
        example_15_chained_transformations,
    ]
    
    print("\n" + "="*60)
    print("RUNNING ALL EXAMPLES")
    print("="*60)
    
    for i, example in enumerate(examples, 1):
        try:
            print(f"\n\n{'='*60}")
            print(f"EXAMPLE {i}/{len(examples)}")
            print(f"{'='*60}")
            example()
        except Exception as e:
            print(f"\n❌ Example {i} failed: {e}")
            continue
    
    print("\n\n" + "="*60)
    print("ALL EXAMPLES COMPLETED!")
    print("="*60)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Run specific example
        example_num = int(sys.argv[1])
        example_func = globals()[f'example_{example_num}']
        example_func()
    else:
        # Show menu
        print("\n" + "="*60)
        print("IMAGE-TO-IMAGE TRANSFORMATION EXAMPLES")
        print("="*60)
        print("\nBasic Examples:")
        print("  1. Basic Style Transfer")
        print("  2. Photo Enhancement")
        print("  3. InstructPix2Pix - Natural Language Editing")
        print("\nControlNet Examples:")
        print("  4. Edge-Guided Generation")
        print("  5. Depth-Guided Generation")
        print("  6. Sketch to Image")
        print("  7. Pose Preservation")
        print("\nBatch Processing:")
        print("  8. Batch Processing")
        print("  9. Multiple Variations")
        print("  10. Parameter Tuning")
        print("\nAdvanced Examples:")
        print("  11. Seasonal Transformation")
        print("  12. Time of Day")
        print("  13. Artistic Styles")
        print("  14. Quality Comparison")
        print("  15. Chained Transformations")
        print("\nUsage:")
        print("  python examples.py <number>  - Run specific example")
        print("  python examples.py all       - Run all examples")
        print("="*60)
