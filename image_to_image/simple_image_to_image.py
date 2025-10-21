"""
Simple Image-to-Image Pipeline
Transforms images using various HuggingFace models for tasks like:
- Style transfer
- Image enhancement
- Super resolution
- Image-to-image translation
- Artistic filters
"""

import torch
from PIL import Image
from pathlib import Path
from typing import Union, Optional, List
import warnings
import os
warnings.filterwarnings('ignore')

# Configure HuggingFace Hub for better reliability
os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'  # Use faster transfer
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '300'  # 5 minute timeout


class ImageToImagePipeline:
    """
    Simple image-to-image transformation pipeline supporting multiple models.
    """
    
    SUPPORTED_MODELS = {
        # Stable Diffusion Image-to-Image
        'sd-img2img': 'runwayml/stable-diffusion-v1-5',
        'sd-2-img2img': 'stabilityai/stable-diffusion-2-1',
        
        # Inpainting Models
        'sd-inpaint': 'runwayml/stable-diffusion-inpainting',
        'sd-2-inpaint': 'stabilityai/stable-diffusion-2-inpainting',
        
        # High Resolution Models
        'sdxl-base': 'stabilityai/stable-diffusion-xl-base-1.0',
        'sdxl-refiner': 'stabilityai/stable-diffusion-xl-refiner-1.0',
        
        # ControlNet Models
        'controlnet-canny': 'lllyasviel/sd-controlnet-canny',
        'controlnet-depth': 'lllyasviel/sd-controlnet-depth',
        'controlnet-hed': 'lllyasviel/sd-controlnet-hed',
        'controlnet-mlsd': 'lllyasviel/sd-controlnet-mlsd',
        'controlnet-normal': 'lllyasviel/sd-controlnet-normal',
        'controlnet-openpose': 'lllyasviel/sd-controlnet-openpose',
        'controlnet-scribble': 'lllyasviel/sd-controlnet-scribble',
        'controlnet-seg': 'lllyasviel/sd-controlnet-seg',
        
        # InstantID
        'instantid': 'InstantX/InstantID',
        
        # Pix2Pix
        'instruct-pix2pix': 'timbrooks/instruct-pix2pix',
        
        # Super Resolution
        'swinir': 'caidas/swin2SR-classical-sr-x2-64',
        
        # Style Transfer
        'cycle-gan': 'Norod78/cyclegan-monet2photo',
    }
    
    def __init__(
        self,
        model_name: str = 'sd-img2img',
        device: Optional[str] = None,
        torch_dtype: torch.dtype = torch.float16,
        enable_attention_slicing: bool = True,
        enable_cpu_offload: bool = False
    ):
        """
        Initialize the image-to-image pipeline.
        
        Args:
            model_name: Model identifier from SUPPORTED_MODELS
            device: Device to use ('cuda', 'cpu', or None for auto-detect)
            torch_dtype: Data type for model weights
            enable_attention_slicing: Enable memory-efficient attention
            enable_cpu_offload: Enable model CPU offload for lower VRAM usage
        """
        self.model_name = model_name
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.torch_dtype = torch_dtype if self.device == 'cuda' else torch.float32
        
        print(f"🚀 Initializing Image-to-Image Pipeline")
        print(f"📦 Model: {model_name}")
        print(f"💻 Device: {self.device}")
        print(f"🔢 Dtype: {self.torch_dtype}")
        
        # Load appropriate pipeline
        self.pipeline = self._load_pipeline(
            model_name,
            enable_attention_slicing,
            enable_cpu_offload
        )
        
        print("✅ Pipeline loaded successfully!\n")
    
    def _load_pipeline(self, model_name: str, attention_slicing: bool, cpu_offload: bool):
        """Load the appropriate pipeline based on model type."""
        from diffusers import (
            StableDiffusionImg2ImgPipeline,
            StableDiffusionInpaintPipeline,
            StableDiffusionXLImg2ImgPipeline,
            StableDiffusionControlNetPipeline,
            StableDiffusionInstructPix2PixPipeline,
            ControlNetModel,
        )
        import time
        
        if model_name not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"Unknown model: {model_name}. "
                f"Supported: {list(self.SUPPORTED_MODELS.keys())}"
            )
        
        model_id = self.SUPPORTED_MODELS[model_name]
        
        # Retry logic for model download
        max_retries = 3
        retry_delay = 10  # seconds
        
        # Stable Diffusion Img2Img
        if model_name in ['sd-img2img', 'sd-2-img2img']:
            for attempt in range(max_retries):
                try:
                    print(f"📥 Downloading model (attempt {attempt + 1}/{max_retries})...")
                    pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(
                        model_id,
                        torch_dtype=self.torch_dtype,
                        safety_checker=None,
                        resume_download=True,
                        local_files_only=False,
                    )
                    break
                except Exception as e:
                    if attempt < max_retries - 1:
                        print(f"⚠️  Download failed: {e}")
                        print(f"🔄 Retrying in {retry_delay} seconds...")
                        time.sleep(retry_delay)
                        retry_delay *= 2  # Exponential backoff
                    else:
                        raise Exception(f"Failed to download model after {max_retries} attempts: {e}")
        
        # Inpainting Models
        elif model_name in ['sd-inpaint', 'sd-2-inpaint']:
            for attempt in range(max_retries):
                try:
                    print(f"📥 Downloading inpainting model (attempt {attempt + 1}/{max_retries})...")
                    pipeline = StableDiffusionInpaintPipeline.from_pretrained(
                        model_id,
                        torch_dtype=self.torch_dtype,
                        safety_checker=None,
                        resume_download=True,
                        local_files_only=False,
                    )
                    break
                except Exception as e:
                    if attempt < max_retries - 1:
                        print(f"⚠️  Download failed: {e}")
                        print(f"🔄 Retrying in {retry_delay} seconds...")
                        time.sleep(retry_delay)
                        retry_delay *= 2
                    else:
                        raise Exception(f"Failed to download model after {max_retries} attempts: {e}")
        
        # SDXL High Resolution Models
        elif model_name in ['sdxl-base', 'sdxl-refiner']:
            for attempt in range(max_retries):
                try:
                    print(f"📥 Downloading SDXL model (attempt {attempt + 1}/{max_retries})...")
                    pipeline = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                        model_id,
                        torch_dtype=self.torch_dtype,
                        use_safetensors=True,
                        variant="fp16" if self.torch_dtype == torch.float16 else None,
                        resume_download=True,
                        local_files_only=False,
                    )
                    break
                except Exception as e:
                    if attempt < max_retries - 1:
                        print(f"⚠️  Download failed: {e}")
                        print(f"🔄 Retrying in {retry_delay} seconds...")
                        time.sleep(retry_delay)
                        retry_delay *= 2
                    else:
                        raise Exception(f"Failed to download model after {max_retries} attempts: {e}")
        
        # ControlNet Models
        elif model_name.startswith('controlnet-'):
            controlnet = ControlNetModel.from_pretrained(
                model_id,
                torch_dtype=self.torch_dtype
            )
            pipeline = StableDiffusionControlNetPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                controlnet=controlnet,
                torch_dtype=self.torch_dtype,
                safety_checker=None,
            )
        
        # InstructPix2Pix
        elif model_name == 'instruct-pix2pix':
            pipeline = StableDiffusionInstructPix2PixPipeline.from_pretrained(
                model_id,
                torch_dtype=self.torch_dtype,
                safety_checker=None,
            )
        
        else:
            # Default to img2img pipeline
            pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(
                model_id,
                torch_dtype=self.torch_dtype,
                safety_checker=None,
            )
        
        pipeline = pipeline.to(self.device)
        
        # Memory optimizations
        if attention_slicing:
            pipeline.enable_attention_slicing()
        
        if cpu_offload and self.device == 'cuda':
            pipeline.enable_model_cpu_offload()
        
        return pipeline
    
    def transform(
        self,
        image: Union[str, Path, Image.Image],
        prompt: str,
        negative_prompt: Optional[str] = None,
        strength: float = 0.75,
        guidance_scale: float = 7.5,
        num_inference_steps: int = 50,
        num_images: int = 1,
        seed: Optional[int] = None,
        mask_image: Optional[Union[str, Path, Image.Image]] = None,
        invert_mask: bool = False,
    ) -> List[Image.Image]:
        """
        Transform an image based on a text prompt.
        
        Args:
            image: Input image (path or PIL Image)
            prompt: Text description of desired transformation
            negative_prompt: What to avoid in the output
            strength: How much to transform (0.0-1.0, higher = more change)
            guidance_scale: How closely to follow prompt (1.0-20.0)
            num_inference_steps: Number of denoising steps (higher = better quality)
            num_images: Number of variations to generate
            seed: Random seed for reproducibility
            mask_image: Mask for inpainting (white = inpaint, black = keep). Required for inpaint models
            invert_mask: If True, inverts the mask (black = inpaint, white = keep)
            
        Returns:
            List of transformed PIL Images
        """
        # Load image
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert('RGB')
        
        # Load mask if provided (for inpainting)
        if mask_image is not None:
            if isinstance(mask_image, (str, Path)):
                mask_image = Image.open(mask_image).convert('L')  # Grayscale
            else:
                mask_image = mask_image.convert('L')
            
            # Ensure mask is same size as image
            if mask_image.size != image.size:
                mask_image = mask_image.resize(image.size, Image.LANCZOS)
            
            # Invert mask if requested (inpaint- mode)
            if invert_mask:
                import numpy as np
                mask_array = np.array(mask_image)
                mask_array = 255 - mask_array
                mask_image = Image.fromarray(mask_array)
        
        # Set seed for reproducibility
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        else:
            generator = None
        
        print(f"🎨 Transforming image...")
        print(f"📝 Prompt: {prompt}")
        print(f"💪 Strength: {strength}")
        print(f"🎯 Guidance: {guidance_scale}")
        if mask_image is not None:
            print(f"🎭 Mask: {'Inverted' if invert_mask else 'Normal'} (inpaint{'- ' if invert_mask else '+ '}mode)")
        
        # Generate
        with torch.inference_mode():
            # Inpainting models
            if self.model_name in ['sd-inpaint', 'sd-2-inpaint']:
                if mask_image is None:
                    raise ValueError("Inpainting models require a mask_image parameter")
                
                output = self.pipeline(
                    prompt=prompt,
                    image=image,
                    mask_image=mask_image,
                    negative_prompt=negative_prompt,
                    strength=strength,
                    guidance_scale=guidance_scale,
                    num_inference_steps=num_inference_steps,
                    num_images_per_prompt=num_images,
                    generator=generator,
                )
            
            # InstructPix2Pix
            elif self.model_name == 'instruct-pix2pix':
                # InstructPix2Pix has different parameters
                output = self.pipeline(
                    prompt=prompt,
                    image=image,
                    num_inference_steps=num_inference_steps,
                    image_guidance_scale=guidance_scale,
                    guidance_scale=guidance_scale,
                    num_images_per_prompt=num_images,
                    generator=generator,
                )
            # SDXL High Resolution Models
            elif self.model_name in ['sdxl-base', 'sdxl-refiner']:
                # SDXL uses different parameter names
                output = self.pipeline(
                    prompt=prompt,
                    image=image,
                    negative_prompt=negative_prompt,
                    strength=strength,
                    guidance_scale=guidance_scale,
                    num_inference_steps=num_inference_steps,
                    num_images_per_prompt=num_images,
                    generator=generator,
                    denoising_end=0.8 if self.model_name == 'sdxl-base' else None,  # For refiner workflow
                )
            
            else:
                # Standard img2img pipeline
                output = self.pipeline(
                    prompt=prompt,
                    image=image,
                    negative_prompt=negative_prompt,
                    strength=strength,
                    guidance_scale=guidance_scale,
                    num_inference_steps=num_inference_steps,
                    num_images_per_prompt=num_images,
                    generator=generator,
                )
        
        print(f"✅ Generated {len(output.images)} image(s)\n")
        return output.images


def transform_image(
    image_path: Union[str, Path],
    prompt: str,
    output_dir: Union[str, Path] = "./output",
    model_name: str = 'sd-img2img',
    negative_prompt: Optional[str] = None,
    strength: float = 0.75,
    guidance_scale: float = 7.5,
    num_inference_steps: int = 50,
    num_images: int = 1,
    seed: Optional[int] = None,
) -> List[str]:
    """
    Simple function to transform an image and save results.
    
    Args:
        image_path: Path to input image
        prompt: Text description of desired transformation
        output_dir: Directory to save outputs
        model_name: Model to use (see SUPPORTED_MODELS)
        negative_prompt: What to avoid
        strength: Transformation strength (0.0-1.0)
        guidance_scale: Prompt adherence (1.0-20.0)
        num_inference_steps: Quality vs speed tradeoff
        num_images: Number of variations
        seed: Random seed
        
    Returns:
        List of output image paths
    """
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize pipeline
    pipeline = ImageToImagePipeline(model_name=model_name)
    
    # Transform image
    images = pipeline.transform(
        image=image_path,
        prompt=prompt,
        negative_prompt=negative_prompt,
        strength=strength,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        num_images=num_images,
        seed=seed,
    )
    
    # Save results
    output_paths = []
    input_name = Path(image_path).stem
    
    for i, img in enumerate(images):
        if num_images == 1:
            output_path = output_dir / f"{input_name}_transformed.png"
        else:
            output_path = output_dir / f"{input_name}_transformed_{i+1}.png"
        
        img.save(output_path)
        output_paths.append(str(output_path))
        print(f"💾 Saved: {output_path}")
    
    return output_paths


# Example usage
if __name__ == "__main__":
    # Example 1: Basic style transformation
    print("=" * 60)
    print("Example 1: Style Transformation")
    print("=" * 60)
    
    transform_image(
        image_path="input_image.jpg",
        prompt="transform into a beautiful oil painting in the style of Van Gogh, vibrant colors, impressionist",
        negative_prompt="blurry, low quality, distorted",
        model_name='sd-img2img',
        strength=0.75,
        guidance_scale=7.5,
        num_inference_steps=50,
        seed=42,
    )
    
    print("\n" + "=" * 60)
    print("Example 2: Image Enhancement")
    print("=" * 60)
    
    # Example 2: Enhance photo quality
    transform_image(
        image_path="input_image.jpg",
        prompt="professional high quality photograph, sharp details, perfect lighting, 8k uhd",
        negative_prompt="blurry, low quality, noisy, artifacts",
        strength=0.3,  # Lower strength for subtle changes
        guidance_scale=7.5,
        num_inference_steps=50,
        seed=42,
    )
    
    print("\n" + "=" * 60)
    print("Example 3: Artistic Transformation")
    print("=" * 60)
    
    # Example 3: Turn into anime style
    transform_image(
        image_path="input_image.jpg",
        prompt="anime style illustration, studio ghibli, vibrant colors, detailed",
        negative_prompt="realistic, photograph, blurry",
        strength=0.85,  # Higher strength for dramatic change
        guidance_scale=8.0,
        num_inference_steps=50,
        num_images=3,  # Generate 3 variations
        seed=42,
    )
    
    print("\n" + "=" * 60)
    print("Example 4: Using InstructPix2Pix")
    print("=" * 60)
    
    # Example 4: Use natural language instructions
    transform_image(
        image_path="input_image.jpg",
        prompt="make it winter with snow everywhere",
        model_name='instruct-pix2pix',
        guidance_scale=7.5,
        num_inference_steps=50,
        seed=42,
    )
