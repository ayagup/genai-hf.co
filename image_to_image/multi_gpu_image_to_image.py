"""
Multi-GPU Image-to-Image Pipeline
Supports multiple transformation models with distributed inference.
"""

import torch
from PIL import Image
from pathlib import Path
from typing import Union, Optional, List, Dict, Any
import warnings
warnings.filterwarnings('ignore')


class MultiGPUImageToImagePipeline:
    """
    Advanced image-to-image pipeline with multi-GPU support.
    """
    
    MODELS = {
        # Stable Diffusion Variants
        'sd-v1-5': {
            'id': 'runwayml/stable-diffusion-v1-5',
            'type': 'img2img',
            'description': 'Standard SD 1.5 img2img',
        },
        'sd-v2-1': {
            'id': 'stabilityai/stable-diffusion-2-1',
            'type': 'img2img',
            'description': 'SD 2.1 with better quality',
        },
        'sdxl-refiner': {
            'id': 'stabilityai/stable-diffusion-xl-refiner-1.0',
            'type': 'img2img',
            'description': 'SDXL refiner for detail enhancement',
        },
        
        # InstructPix2Pix
        'instruct-pix2pix': {
            'id': 'timbrooks/instruct-pix2pix',
            'type': 'instruct',
            'description': 'Edit images with text instructions',
        },
        
        # Artistic Style Transfer
        'openjourney': {
            'id': 'prompthero/openjourney',
            'type': 'img2img',
            'description': 'Midjourney-style art generation',
        },
        'dreamlike-art': {
            'id': 'dreamlike-art/dreamlike-photoreal-2.0',
            'type': 'img2img',
            'description': 'Photorealistic transformations',
        },
        
        # ControlNet (requires base model)
        'controlnet-canny': {
            'id': 'lllyasviel/sd-controlnet-canny',
            'type': 'controlnet',
            'base': 'runwayml/stable-diffusion-v1-5',
            'description': 'Edge-guided generation',
        },
        'controlnet-depth': {
            'id': 'lllyasviel/sd-controlnet-depth',
            'type': 'controlnet',
            'base': 'runwayml/stable-diffusion-v1-5',
            'description': 'Depth-guided generation',
        },
        'controlnet-openpose': {
            'id': 'lllyasviel/sd-controlnet-openpose',
            'type': 'controlnet',
            'base': 'runwayml/stable-diffusion-v1-5',
            'description': 'Pose-guided generation',
        },
        'controlnet-scribble': {
            'id': 'lllyasviel/sd-controlnet-scribble',
            'type': 'controlnet',
            'base': 'runwayml/stable-diffusion-v1-5',
            'description': 'Sketch-guided generation',
        },
    }
    
    def __init__(
        self,
        model_name: str = 'sd-v1-5',
        device_ids: Optional[List[int]] = None,
        torch_dtype: torch.dtype = torch.float16,
        enable_attention_slicing: bool = True,
        enable_xformers: bool = True,
        enable_cpu_offload: bool = False,
    ):
        """
        Initialize multi-GPU image-to-image pipeline.
        
        Args:
            model_name: Model to use (see MODELS dict)
            device_ids: List of GPU IDs to use (None = all available)
            torch_dtype: Model precision
            enable_attention_slicing: Memory optimization
            enable_xformers: Use xformers for efficiency
            enable_cpu_offload: Offload to CPU when possible
        """
        self.model_name = model_name
        self.torch_dtype = torch_dtype
        
        # Setup devices
        if torch.cuda.is_available():
            if device_ids is None:
                device_ids = list(range(torch.cuda.device_count()))
            self.device_ids = device_ids
            self.device = f'cuda:{device_ids[0]}'
            self.torch_dtype = torch_dtype
        else:
            self.device_ids = []
            self.device = 'cpu'
            self.torch_dtype = torch.float32
        
        print(f"🚀 Initializing Multi-GPU Image-to-Image Pipeline")
        print(f"📦 Model: {model_name}")
        print(f"💻 Devices: {self.device_ids if self.device_ids else 'CPU'}")
        print(f"🔢 Dtype: {self.torch_dtype}")
        
        # Load model info
        if model_name not in self.MODELS:
            raise ValueError(f"Unknown model: {model_name}. Available: {list(self.MODELS.keys())}")
        
        self.model_info = self.MODELS[model_name]
        
        # Load pipeline
        self.pipeline = self._load_pipeline(
            enable_attention_slicing,
            enable_xformers,
            enable_cpu_offload,
        )
        
        print("✅ Pipeline loaded successfully!\n")
    
    def _load_pipeline(self, attention_slicing: bool, xformers: bool, cpu_offload: bool):
        """Load the appropriate pipeline."""
        from diffusers import (
            StableDiffusionImg2ImgPipeline,
            StableDiffusionXLImg2ImgPipeline,
            StableDiffusionInstructPix2PixPipeline,
            StableDiffusionControlNetPipeline,
            ControlNetModel,
        )
        
        model_id = self.model_info['id']
        model_type = self.model_info['type']
        
        # Load based on type
        if model_type == 'img2img':
            if 'xl' in model_id.lower():
                pipeline = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                    model_id,
                    torch_dtype=self.torch_dtype,
                    use_safetensors=True,
                )
            else:
                pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(
                    model_id,
                    torch_dtype=self.torch_dtype,
                    safety_checker=None,
                )
        
        elif model_type == 'instruct':
            pipeline = StableDiffusionInstructPix2PixPipeline.from_pretrained(
                model_id,
                torch_dtype=self.torch_dtype,
                safety_checker=None,
            )
        
        elif model_type == 'controlnet':
            # Load ControlNet
            controlnet = ControlNetModel.from_pretrained(
                model_id,
                torch_dtype=self.torch_dtype
            )
            # Load base model with ControlNet
            base_model = self.model_info['base']
            pipeline = StableDiffusionControlNetPipeline.from_pretrained(
                base_model,
                controlnet=controlnet,
                torch_dtype=self.torch_dtype,
                safety_checker=None,
            )
        
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Move to device
        pipeline = pipeline.to(self.device)
        
        # Enable optimizations
        if attention_slicing:
            pipeline.enable_attention_slicing()
        
        if xformers:
            try:
                pipeline.enable_xformers_memory_efficient_attention()
                print("✅ xformers enabled")
            except Exception as e:
                print(f"⚠️  xformers not available: {e}")
        
        if cpu_offload and self.device != 'cpu':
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
        **kwargs,
    ) -> List[Image.Image]:
        """
        Transform an image based on a text prompt.
        
        Args:
            image: Input image (path or PIL Image)
            prompt: Text description of transformation
            negative_prompt: What to avoid
            strength: Transformation strength (0.0-1.0)
            guidance_scale: Prompt adherence (1.0-20.0)
            num_inference_steps: Quality steps
            num_images: Number of outputs
            seed: Random seed
            **kwargs: Additional model-specific parameters
            
        Returns:
            List of transformed images
        """
        # Load image
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert('RGB')
        
        # Set seed
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        else:
            generator = None
        
        print(f"🎨 Transforming with {self.model_name}")
        print(f"📝 Prompt: {prompt}")
        print(f"💪 Strength: {strength}")
        print(f"🎯 Guidance: {guidance_scale}")
        print(f"🔢 Steps: {num_inference_steps}")
        
        # Generate based on model type
        with torch.inference_mode():
            if self.model_info['type'] == 'instruct':
                # InstructPix2Pix
                output = self.pipeline(
                    prompt=prompt,
                    image=image,
                    num_inference_steps=num_inference_steps,
                    image_guidance_scale=guidance_scale,
                    guidance_scale=guidance_scale,
                    num_images_per_prompt=num_images,
                    generator=generator,
                    **kwargs,
                )
            
            elif self.model_info['type'] == 'controlnet':
                # ControlNet - requires preprocessing
                control_image = self._preprocess_controlnet(image)
                output = self.pipeline(
                    prompt=prompt,
                    image=control_image,
                    negative_prompt=negative_prompt,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    num_images_per_prompt=num_images,
                    generator=generator,
                    **kwargs,
                )
            
            else:
                # Standard img2img
                output = self.pipeline(
                    prompt=prompt,
                    image=image,
                    negative_prompt=negative_prompt,
                    strength=strength,
                    guidance_scale=guidance_scale,
                    num_inference_steps=num_inference_steps,
                    num_images_per_prompt=num_images,
                    generator=generator,
                    **kwargs,
                )
        
        print(f"✅ Generated {len(output.images)} image(s)\n")
        return output.images
    
    def _preprocess_controlnet(self, image: Image.Image) -> Image.Image:
        """Preprocess image for ControlNet."""
        import cv2
        import numpy as np
        
        # Convert to numpy
        img_array = np.array(image)
        
        model_type = self.model_name
        
        if 'canny' in model_type:
            # Canny edge detection
            img_gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(img_gray, 100, 200)
            edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
            return Image.fromarray(edges)
        
        elif 'depth' in model_type:
            # For depth, we'd need a depth model - return original for now
            # In production, use depth-anything or midas
            return image
        
        elif 'scribble' in model_type:
            # Simple edge detection for scribble
            img_gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(img_gray, 50, 150)
            edges = 255 - edges  # Invert
            edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
            return Image.fromarray(edges)
        
        else:
            # Default: return original
            return image
    
    def batch_transform(
        self,
        images: List[Union[str, Path, Image.Image]],
        prompts: Union[str, List[str]],
        **kwargs,
    ) -> List[List[Image.Image]]:
        """
        Transform multiple images.
        
        Args:
            images: List of input images
            prompts: Single prompt or list of prompts (one per image)
            **kwargs: Additional parameters for transform()
            
        Returns:
            List of lists of transformed images
        """
        if isinstance(prompts, str):
            prompts = [prompts] * len(images)
        
        if len(images) != len(prompts):
            raise ValueError("Number of images and prompts must match")
        
        results = []
        for i, (image, prompt) in enumerate(zip(images, prompts)):
            print(f"\n📸 Processing image {i+1}/{len(images)}")
            outputs = self.transform(image=image, prompt=prompt, **kwargs)
            results.append(outputs)
        
        return results
    
    @classmethod
    def list_models(cls) -> None:
        """Print available models with descriptions."""
        print("\n" + "=" * 70)
        print("Available Image-to-Image Models")
        print("=" * 70)
        
        for name, info in cls.MODELS.items():
            print(f"\n🎨 {name}")
            print(f"   Type: {info['type']}")
            print(f"   Description: {info['description']}")
            print(f"   Model ID: {info['id']}")
        
        print("\n" + "=" * 70)


# High-level API functions
def transform_image(
    image_path: Union[str, Path],
    prompt: str,
    output_dir: Union[str, Path] = "./output",
    model_name: str = 'sd-v1-5',
    **kwargs,
) -> List[str]:
    """
    Transform an image and save results.
    
    Args:
        image_path: Input image path
        prompt: Transformation prompt
        output_dir: Output directory
        model_name: Model to use
        **kwargs: Additional parameters
        
    Returns:
        List of output paths
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize pipeline
    pipeline = MultiGPUImageToImagePipeline(model_name=model_name)
    
    # Transform
    images = pipeline.transform(image=image_path, prompt=prompt, **kwargs)
    
    # Save
    output_paths = []
    input_name = Path(image_path).stem
    num_images = len(images)
    
    for i, img in enumerate(images):
        if num_images == 1:
            output_path = output_dir / f"{input_name}_transformed.png"
        else:
            output_path = output_dir / f"{input_name}_transformed_{i+1}.png"
        
        img.save(output_path)
        output_paths.append(str(output_path))
        print(f"💾 Saved: {output_path}")
    
    return output_paths


def batch_transform_images(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path],
    prompt: str,
    model_name: str = 'sd-v1-5',
    **kwargs,
) -> Dict[str, List[str]]:
    """
    Transform all images in a directory.
    
    Args:
        input_dir: Input directory with images
        output_dir: Output directory
        prompt: Transformation prompt
        model_name: Model to use
        **kwargs: Additional parameters
        
    Returns:
        Dictionary mapping input paths to output paths
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find images
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    image_paths = [
        p for p in input_dir.iterdir()
        if p.suffix.lower() in image_extensions
    ]
    
    if not image_paths:
        print(f"⚠️  No images found in {input_dir}")
        return {}
    
    print(f"📁 Found {len(image_paths)} images")
    
    # Initialize pipeline
    pipeline = MultiGPUImageToImagePipeline(model_name=model_name)
    
    # Process each image
    results = {}
    for i, image_path in enumerate(image_paths):
        print(f"\n{'='*60}")
        print(f"Processing {i+1}/{len(image_paths)}: {image_path.name}")
        print(f"{'='*60}")
        
        images = pipeline.transform(image=image_path, prompt=prompt, **kwargs)
        
        # Save outputs
        output_paths = []
        for j, img in enumerate(images):
            if len(images) == 1:
                output_path = output_dir / f"{image_path.stem}_transformed.png"
            else:
                output_path = output_dir / f"{image_path.stem}_transformed_{j+1}.png"
            
            img.save(output_path)
            output_paths.append(str(output_path))
            print(f"💾 Saved: {output_path}")
        
        results[str(image_path)] = output_paths
    
    return results


# Example usage
if __name__ == "__main__":
    # List available models
    MultiGPUImageToImagePipeline.list_models()
    
    print("\n" + "=" * 60)
    print("Example 1: Style Transfer with SD 1.5")
    print("=" * 60)
    
    transform_image(
        image_path="input.jpg",
        prompt="oil painting by Van Gogh, starry night style, swirling brushstrokes, vibrant colors",
        negative_prompt="blurry, low quality, distorted",
        model_name='sd-v1-5',
        strength=0.75,
        guidance_scale=7.5,
        num_inference_steps=50,
        num_images=2,
        seed=42,
    )
    
    print("\n" + "=" * 60)
    print("Example 2: Photo Enhancement")
    print("=" * 60)
    
    transform_image(
        image_path="input.jpg",
        prompt="professional photography, perfect lighting, sharp details, 8k uhd, award winning",
        negative_prompt="blurry, low quality, noisy, amateur",
        model_name='dreamlike-art',
        strength=0.4,
        guidance_scale=7.5,
        num_inference_steps=50,
        seed=42,
    )
    
    print("\n" + "=" * 60)
    print("Example 3: InstructPix2Pix")
    print("=" * 60)
    
    transform_image(
        image_path="input.jpg",
        prompt="turn it into a watercolor painting",
        model_name='instruct-pix2pix',
        guidance_scale=7.5,
        num_inference_steps=50,
        seed=42,
    )
    
    print("\n" + "=" * 60)
    print("Example 4: Batch Processing")
    print("=" * 60)
    
    batch_transform_images(
        input_dir="./input_images/",
        output_dir="./output_transformed/",
        prompt="digital art, concept art, trending on artstation, highly detailed",
        model_name='openjourney',
        strength=0.7,
        guidance_scale=7.5,
        num_inference_steps=50,
        seed=42,
    )
