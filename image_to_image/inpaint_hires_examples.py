"""
Inpainting and High-Resolution Examples
Demonstrates inpaint+, inpaint-, and high-resolution (SDXL) generation.
"""

import numpy as np
from PIL import Image, ImageDraw
from pathlib import Path


# ============================================================================
# INPAINTING EXAMPLES
# ============================================================================

def create_simple_mask(image_path, mask_type='center_square'):
    """
    Create a simple mask for demonstration.
    
    Args:
        image_path: Path to input image
        mask_type: 'center_square', 'circle', 'left_half', 'right_half'
    
    Returns:
        PIL Image mask (white = inpaint area, black = keep area)
    """
    img = Image.open(image_path)
    mask = Image.new('L', img.size, 0)  # Black background
    draw = ImageDraw.Draw(mask)
    
    w, h = img.size
    
    if mask_type == 'center_square':
        # White square in center (25% of image)
        margin_x, margin_y = w // 4, h // 4
        draw.rectangle(
            [margin_x, margin_y, w - margin_x, h - margin_y],
            fill=255
        )
    
    elif mask_type == 'circle':
        # White circle in center
        center_x, center_y = w // 2, h // 2
        radius = min(w, h) // 3
        draw.ellipse(
            [center_x - radius, center_y - radius,
             center_x + radius, center_y + radius],
            fill=255
        )
    
    elif mask_type == 'left_half':
        # White left half
        draw.rectangle([0, 0, w // 2, h], fill=255)
    
    elif mask_type == 'right_half':
        # White right half
        draw.rectangle([w // 2, 0, w, h], fill=255)
    
    elif mask_type == 'top_half':
        # White top half
        draw.rectangle([0, 0, w, h // 2], fill=255)
    
    elif mask_type == 'bottom_half':
        # White bottom half
        draw.rectangle([0, h // 2, w, h], fill=255)
    
    return mask


def example_1_inpaint_plus():
    """
    Inpaint+ Mode: Modify masked area, keep everything else.
    White area in mask = area to modify
    Black area in mask = area to keep unchanged
    """
    print("\n" + "="*60)
    print("Example 1: Inpaint+ Mode (Modify Masked Area)")
    print("="*60)
    
    from simple_image_to_image import ImageToImagePipeline
    
    # Create mask (white center square will be modified)
    image_path = "input.jpg"
    mask = create_simple_mask(image_path, mask_type='center_square')
    mask.save("./output/mask_center.png")
    print("📁 Created mask: ./output/mask_center.png")
    
    # Load inpainting pipeline
    pipeline = ImageToImagePipeline(model_name='sd-inpaint')
    
    # Inpaint: Replace center with flowers
    print("\n🎨 Example: Add flowers to center...")
    result = pipeline.transform(
        image=image_path,
        mask_image=mask,
        prompt="beautiful bouquet of colorful flowers, detailed, vibrant",
        negative_prompt="blurry, low quality, distorted",
        strength=0.99,  # High strength for inpainting
        guidance_scale=7.5,
        num_inference_steps=50,
        invert_mask=False,  # inpaint+ mode
        seed=42,
    )
    
    result[0].save("./output/inpaint_plus_flowers.png")
    print("💾 Saved: ./output/inpaint_plus_flowers.png")


def example_2_inpaint_minus():
    """
    Inpaint- Mode: Keep masked area, modify everything else.
    White area in mask = area to keep unchanged
    Black area in mask = area to modify
    (Inverted from inpaint+)
    """
    print("\n" + "="*60)
    print("Example 2: Inpaint- Mode (Keep Masked Area)")
    print("="*60)
    
    from simple_image_to_image import ImageToImagePipeline
    
    # Create mask (white center will be KEPT, surroundings modified)
    image_path = "portrait.jpg"
    mask = create_simple_mask(image_path, mask_type='circle')
    mask.save("./output/mask_circle.png")
    print("📁 Created mask: ./output/mask_circle.png")
    
    # Load inpainting pipeline
    pipeline = ImageToImagePipeline(model_name='sd-inpaint')
    
    # Inpaint-: Keep face, change background
    print("\n🎨 Example: Keep face, change background...")
    result = pipeline.transform(
        image=image_path,
        mask_image=mask,
        prompt="beautiful fantasy background, magical forest, ethereal lighting",
        negative_prompt="blurry, low quality",
        strength=0.99,
        guidance_scale=7.5,
        num_inference_steps=50,
        invert_mask=True,  # inpaint- mode (inverted)
        seed=42,
    )
    
    result[0].save("./output/inpaint_minus_background.png")
    print("💾 Saved: ./output/inpaint_minus_background.png")


def example_3_object_removal():
    """Remove unwanted objects using inpainting."""
    print("\n" + "="*60)
    print("Example 3: Object Removal with Inpainting")
    print("="*60)
    
    from simple_image_to_image import ImageToImagePipeline
    
    # You would typically create a mask by:
    # 1. Using an image editor (Paint, Photoshop, GIMP)
    # 2. Using a segmentation tool
    # 3. Manual selection
    
    # For this example, we'll create a mask
    image_path = "photo_with_object.jpg"
    mask = create_simple_mask(image_path, mask_type='center_square')
    
    # Load inpainting pipeline
    pipeline = ImageToImagePipeline(model_name='sd-inpaint')
    
    # Remove object by inpainting with surrounding context
    print("\n🎨 Removing object...")
    result = pipeline.transform(
        image=image_path,
        mask_image=mask,
        prompt="clean empty space, natural background continuation, seamless",
        negative_prompt="object, person, artifact, blurry",
        strength=0.99,
        guidance_scale=7.5,
        num_inference_steps=75,  # Higher for better blending
        invert_mask=False,  # inpaint+ (modify white area)
        seed=42,
    )
    
    result[0].save("./output/object_removed.png")
    print("💾 Saved: ./output/object_removed.png")


def example_4_face_swap():
    """Replace faces using inpainting with inverted mask."""
    print("\n" + "="*60)
    print("Example 4: Face Replacement")
    print("="*60)
    
    from simple_image_to_image import ImageToImagePipeline
    
    # Create face mask (circle around face)
    image_path = "person.jpg"
    mask = create_simple_mask(image_path, mask_type='circle')
    
    pipeline = ImageToImagePipeline(model_name='sd-inpaint')
    
    # Replace face while keeping background
    print("\n🎨 Transforming face...")
    result = pipeline.transform(
        image=image_path,
        mask_image=mask,
        prompt="beautiful anime character face, detailed, expressive eyes, colorful hair",
        negative_prompt="realistic, photograph, blurry",
        strength=0.95,
        guidance_scale=8.0,
        num_inference_steps=50,
        invert_mask=False,  # Modify the face area
        seed=42,
    )
    
    result[0].save("./output/face_replaced.png")
    print("💾 Saved: ./output/face_replaced.png")


def example_5_selective_style():
    """Apply style to specific regions."""
    print("\n" + "="*60)
    print("Example 5: Selective Style Transfer")
    print("="*60)
    
    from simple_image_to_image import ImageToImagePipeline
    
    # Mask the area to stylize
    image_path = "landscape.jpg"
    mask = create_simple_mask(image_path, mask_type='top_half')  # Sky area
    
    pipeline = ImageToImagePipeline(model_name='sd-inpaint')
    
    # Apply Van Gogh style to sky only
    print("\n🎨 Stylizing sky area...")
    result = pipeline.transform(
        image=image_path,
        mask_image=mask,
        prompt="Van Gogh starry night sky, swirling clouds, vibrant stars, impressionist",
        negative_prompt="realistic, photograph, modern",
        strength=0.85,
        guidance_scale=7.5,
        num_inference_steps=50,
        invert_mask=False,
        seed=42,
    )
    
    result[0].save("./output/selective_style_sky.png")
    print("💾 Saved: ./output/selective_style_sky.png")


# ============================================================================
# HIGH RESOLUTION (SDXL) EXAMPLES
# ============================================================================

def example_6_hires_upscale():
    """
    High-resolution transformation using SDXL.
    SDXL works natively at 1024x1024 and higher resolutions.
    """
    print("\n" + "="*60)
    print("Example 6: High-Resolution with SDXL Base")
    print("="*60)
    
    from simple_image_to_image import ImageToImagePipeline
    
    # Load SDXL for high-res generation
    pipeline = ImageToImagePipeline(model_name='sdxl-base')
    
    # Transform with high resolution
    print("\n🎨 Generating high-resolution output...")
    result = pipeline.transform(
        image="input_1024.jpg",  # SDXL works best with 1024x1024
        prompt="masterpiece, best quality, highly detailed, professional photography, 8k uhd, sharp focus",
        negative_prompt="low quality, blurry, distorted, deformed, ugly, bad anatomy",
        strength=0.65,
        guidance_scale=7.5,
        num_inference_steps=50,
        seed=42,
    )
    
    result[0].save("./output/hires_sdxl.png")
    print("💾 Saved: ./output/hires_sdxl.png")
    print(f"📏 Output size: {result[0].size}")


def example_7_sdxl_refiner():
    """
    Use SDXL Refiner for detail enhancement.
    The refiner adds fine details to images.
    """
    print("\n" + "="*60)
    print("Example 7: SDXL Refiner for Detail Enhancement")
    print("="*60)
    
    from simple_image_to_image import ImageToImagePipeline
    
    # Load SDXL Refiner
    pipeline = ImageToImagePipeline(model_name='sdxl-refiner')
    
    # Enhance details
    print("\n🎨 Enhancing details with refiner...")
    result = pipeline.transform(
        image="base_output.jpg",  # Output from SDXL base or other model
        prompt="highly detailed, sharp, professional quality, masterpiece",
        negative_prompt="blurry, soft, low quality",
        strength=0.3,  # Low strength to just add details
        guidance_scale=7.5,
        num_inference_steps=30,  # Fewer steps for refiner
        seed=42,
    )
    
    result[0].save("./output/refined_details.png")
    print("💾 Saved: ./output/refined_details.png")


def example_8_sdxl_full_workflow():
    """
    Complete SDXL workflow: Base → Refiner for best quality.
    """
    print("\n" + "="*60)
    print("Example 8: Full SDXL Workflow (Base + Refiner)")
    print("="*60)
    
    from simple_image_to_image import ImageToImagePipeline
    
    input_image = "input_photo.jpg"
    prompt = "professional portrait photography, studio lighting, detailed, high quality, 8k"
    negative_prompt = "blurry, low quality, distorted, amateur"
    
    # Step 1: SDXL Base
    print("\n📸 Step 1: Processing with SDXL Base...")
    base_pipeline = ImageToImagePipeline(model_name='sdxl-base')
    
    base_result = base_pipeline.transform(
        image=input_image,
        prompt=prompt,
        negative_prompt=negative_prompt,
        strength=0.7,
        guidance_scale=7.5,
        num_inference_steps=50,
        seed=42,
    )
    
    # Save intermediate result
    base_output = "./output/sdxl_base_output.png"
    base_result[0].save(base_output)
    print(f"💾 Base output saved: {base_output}")
    
    # Step 2: SDXL Refiner
    print("\n✨ Step 2: Refining with SDXL Refiner...")
    refiner_pipeline = ImageToImagePipeline(model_name='sdxl-refiner')
    
    refined_result = refiner_pipeline.transform(
        image=base_output,
        prompt=prompt,
        negative_prompt=negative_prompt,
        strength=0.25,  # Low strength for refinement
        guidance_scale=7.5,
        num_inference_steps=30,
        seed=42,
    )
    
    # Save final result
    refined_result[0].save("./output/sdxl_full_workflow.png")
    print("💾 Final refined output: ./output/sdxl_full_workflow.png")
    print("\n✅ Full SDXL workflow complete!")


def example_9_hires_comparison():
    """Compare SD 1.5 vs SDXL quality."""
    print("\n" + "="*60)
    print("Example 9: Quality Comparison (SD 1.5 vs SDXL)")
    print("="*60)
    
    from simple_image_to_image import ImageToImagePipeline
    
    input_image = "test_image.jpg"
    prompt = "beautiful landscape, mountains, lake, professional photography"
    
    # SD 1.5 (Standard resolution)
    print("\n📸 Generating with SD 1.5...")
    sd15_pipeline = ImageToImagePipeline(model_name='sd-img2img')
    sd15_result = sd15_pipeline.transform(
        image=input_image,
        prompt=prompt,
        strength=0.7,
        num_inference_steps=50,
        seed=42,
    )
    sd15_result[0].save("./output/comparison_sd15.png")
    print(f"💾 SD 1.5 output: {sd15_result[0].size}")
    
    # SDXL (High resolution)
    print("\n📸 Generating with SDXL...")
    sdxl_pipeline = ImageToImagePipeline(model_name='sdxl-base')
    sdxl_result = sdxl_pipeline.transform(
        image=input_image,
        prompt=prompt,
        strength=0.7,
        num_inference_steps=50,
        seed=42,
    )
    sdxl_result[0].save("./output/comparison_sdxl.png")
    print(f"💾 SDXL output: {sdxl_result[0].size}")
    
    print("\n📊 Compare the outputs to see quality difference!")


# ============================================================================
# COMBINED EXAMPLES
# ============================================================================

def example_10_inpaint_hires():
    """Combine inpainting with high-resolution."""
    print("\n" + "="*60)
    print("Example 10: High-Res Inpainting with SDXL")
    print("="*60)
    
    # Note: As of now, SDXL inpainting requires special setup
    # This example shows the concept
    
    from simple_image_to_image import ImageToImagePipeline
    
    # For high-res inpainting, you would:
    # 1. Upscale image to 1024x1024+
    # 2. Use SD 2 inpainting (supports higher res than SD 1.5)
    # 3. Then optionally refine with SDXL
    
    image_path = "hires_input.jpg"
    mask = create_simple_mask(image_path, mask_type='center_square')
    
    # SD 2 Inpainting (better for high-res)
    print("\n🎨 High-res inpainting...")
    pipeline = ImageToImagePipeline(model_name='sd-2-inpaint')
    
    result = pipeline.transform(
        image=image_path,
        mask_image=mask,
        prompt="beautiful garden with flowers, detailed, vibrant, high quality",
        negative_prompt="blurry, low quality",
        strength=0.99,
        guidance_scale=7.5,
        num_inference_steps=50,
        seed=42,
    )
    
    result[0].save("./output/hires_inpaint.png")
    print("💾 Saved: ./output/hires_inpaint.png")


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def create_custom_mask_interactive():
    """
    Helper to create custom masks interactively.
    You can use image editors like:
    - Paint.NET
    - GIMP
    - Photoshop
    - Krita
    
    Or programmatically with PIL/OpenCV.
    """
    print("\n" + "="*60)
    print("Creating Custom Masks")
    print("="*60)
    
    print("""
    To create custom masks:
    
    1. Image Editor Method:
       - Open your image in an image editor
       - Create new layer
       - Paint white on areas to modify (inpaint+)
       - Paint black on areas to keep unchanged
       - Save as PNG
    
    2. Programmatic Method (this example):
    """)
    
    # Example: Create gradient mask
    from PIL import Image
    import numpy as np
    
    # Load image
    img = Image.open("input.jpg")
    w, h = img.size
    
    # Create gradient mask (left to right)
    gradient = np.linspace(0, 255, w, dtype=np.uint8)
    mask_array = np.tile(gradient, (h, 1))
    mask = Image.fromarray(mask_array, mode='L')
    
    mask.save("./output/gradient_mask.png")
    print("💾 Created gradient mask: ./output/gradient_mask.png")
    
    # Create feathered circular mask
    mask = Image.new('L', (w, h), 0)
    from PIL import ImageDraw, ImageFilter
    draw = ImageDraw.Draw(mask)
    
    center_x, center_y = w // 2, h // 2
    radius = min(w, h) // 3
    draw.ellipse(
        [center_x - radius, center_y - radius,
         center_x + radius, center_y + radius],
        fill=255
    )
    
    # Feather edges
    mask = mask.filter(ImageFilter.GaussianBlur(radius=20))
    mask.save("./output/feathered_mask.png")
    print("💾 Created feathered mask: ./output/feathered_mask.png")


# ============================================================================
# MAIN RUNNER
# ============================================================================

if __name__ == "__main__":
    import sys
    
    examples = {
        1: ("Inpaint+ (Modify Masked Area)", example_1_inpaint_plus),
        2: ("Inpaint- (Keep Masked Area)", example_2_inpaint_minus),
        3: ("Object Removal", example_3_object_removal),
        4: ("Face Replacement", example_4_face_swap),
        5: ("Selective Style Transfer", example_5_selective_style),
        6: ("High-Res with SDXL", example_6_hires_upscale),
        7: ("SDXL Refiner", example_7_sdxl_refiner),
        8: ("Full SDXL Workflow", example_8_sdxl_full_workflow),
        9: ("SD 1.5 vs SDXL Comparison", example_9_hires_comparison),
        10: ("High-Res Inpainting", example_10_inpaint_hires),
    }
    
    if len(sys.argv) > 1:
        # Run specific example
        try:
            num = int(sys.argv[1])
            if num in examples:
                examples[num][1]()
            else:
                print(f"Example {num} not found")
        except ValueError:
            print("Invalid example number")
    else:
        # Show menu
        print("\n" + "="*60)
        print("INPAINTING AND HIGH-RES EXAMPLES")
        print("="*60)
        
        print("\n🎭 Inpainting Examples:")
        for num in range(1, 6):
            print(f"  {num}. {examples[num][0]}")
        
        print("\n🖼️  High-Resolution Examples:")
        for num in range(6, 11):
            print(f"  {num}. {examples[num][0]}")
        
        print("\nUsage:")
        print("  python inpaint_hires_examples.py <number>")
        print("  python inpaint_hires_examples.py all")
        print("="*60)
