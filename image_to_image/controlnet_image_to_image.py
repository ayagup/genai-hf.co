"""
Advanced Image-to-Image with ControlNet Support
Provides fine-grained control over image generation using various conditioning methods.
"""

import torch
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Union, Optional, List, Tuple
import warnings
warnings.filterwarnings('ignore')


class ControlNetImagePipeline:
    """
    Advanced image-to-image with ControlNet for precise control.
    """
    
    CONTROLNET_MODELS = {
        'canny': {
            'id': 'lllyasviel/sd-controlnet-canny',
            'description': 'Edge detection - preserves outlines',
            'processor': 'canny',
        },
        'depth': {
            'id': 'lllyasviel/sd-controlnet-depth',
            'description': 'Depth map - preserves spatial structure',
            'processor': 'depth',
        },
        'normal': {
            'id': 'lllyasviel/sd-controlnet-normal',
            'description': 'Normal map - preserves surface orientation',
            'processor': 'normal',
        },
        'hed': {
            'id': 'lllyasviel/sd-controlnet-hed',
            'description': 'Soft edge detection',
            'processor': 'hed',
        },
        'mlsd': {
            'id': 'lllyasviel/sd-controlnet-mlsd',
            'description': 'Line segment detection - architectural',
            'processor': 'mlsd',
        },
        'openpose': {
            'id': 'lllyasviel/sd-controlnet-openpose',
            'description': 'Human pose detection',
            'processor': 'openpose',
        },
        'scribble': {
            'id': 'lllyasviel/sd-controlnet-scribble',
            'description': 'Sketch/scribble guidance',
            'processor': 'scribble',
        },
        'seg': {
            'id': 'lllyasviel/sd-controlnet-seg',
            'description': 'Semantic segmentation',
            'processor': 'seg',
        },
    }
    
    def __init__(
        self,
        controlnet_type: str = 'canny',
        base_model: str = "runwayml/stable-diffusion-v1-5",
        device: Optional[str] = None,
        torch_dtype: torch.dtype = torch.float16,
    ):
        """
        Initialize ControlNet pipeline.
        
        Args:
            controlnet_type: Type of ControlNet (see CONTROLNET_MODELS)
            base_model: Base Stable Diffusion model
            device: Device to use
            torch_dtype: Model precision
        """
        self.controlnet_type = controlnet_type
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.torch_dtype = torch_dtype if self.device == 'cuda' else torch.float32
        
        if controlnet_type not in self.CONTROLNET_MODELS:
            raise ValueError(
                f"Unknown ControlNet type: {controlnet_type}. "
                f"Available: {list(self.CONTROLNET_MODELS.keys())}"
            )
        
        self.model_info = self.CONTROLNET_MODELS[controlnet_type]
        
        print(f"🚀 Initializing ControlNet Pipeline")
        print(f"🎮 ControlNet: {controlnet_type}")
        print(f"📦 Base Model: {base_model}")
        print(f"💻 Device: {self.device}")
        
        # Load pipeline
        self.pipeline = self._load_pipeline(base_model)
        
        # Load processor if needed
        self.processor = self._load_processor()
        
        print("✅ Pipeline ready!\n")
    
    def _load_pipeline(self, base_model: str):
        """Load ControlNet pipeline."""
        from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
        
        controlnet_id = self.model_info['id']
        
        # Load ControlNet
        controlnet = ControlNetModel.from_pretrained(
            controlnet_id,
            torch_dtype=self.torch_dtype
        )
        
        # Load pipeline with ControlNet
        pipeline = StableDiffusionControlNetPipeline.from_pretrained(
            base_model,
            controlnet=controlnet,
            torch_dtype=self.torch_dtype,
            safety_checker=None,
        )
        
        pipeline = pipeline.to(self.device)
        pipeline.enable_attention_slicing()
        
        try:
            pipeline.enable_xformers_memory_efficient_attention()
        except:
            pass
        
        return pipeline
    
    def _load_processor(self):
        """Load image processor for ControlNet."""
        processor_type = self.model_info['processor']
        
        if processor_type in ['canny', 'scribble', 'mlsd']:
            # OpenCV-based processors
            return None
        
        elif processor_type == 'depth':
            # Load depth estimation model
            try:
                from transformers import pipeline
                return pipeline("depth-estimation", model="Intel/dpt-large")
            except:
                print("⚠️  Depth model not available, using simple method")
                return None
        
        elif processor_type == 'openpose':
            # Would need controlnet_aux library
            try:
                from controlnet_aux import OpenposeDetector
                return OpenposeDetector.from_pretrained("lllyasviel/ControlNet")
            except:
                print("⚠️  OpenPose not available")
                return None
        
        elif processor_type == 'hed':
            try:
                from controlnet_aux import HEDdetector
                return HEDdetector.from_pretrained("lllyasviel/ControlNet")
            except:
                print("⚠️  HED detector not available")
                return None
        
        return None
    
    def preprocess_image(
        self,
        image: Union[str, Path, Image.Image],
        detect_resolution: int = 512,
        return_pil: bool = True,
    ) -> Union[Image.Image, np.ndarray]:
        """
        Preprocess image for ControlNet.
        
        Args:
            image: Input image
            detect_resolution: Resolution for detection
            return_pil: Return PIL Image instead of numpy array
            
        Returns:
            Processed control image
        """
        # Load image
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert('RGB')
        
        # Resize if needed
        w, h = image.size
        if max(w, h) > detect_resolution:
            scale = detect_resolution / max(w, h)
            image = image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        
        img_array = np.array(image)
        
        processor_type = self.model_info['processor']
        
        # Apply appropriate processing
        if processor_type == 'canny':
            control = self._canny_edge(img_array)
        
        elif processor_type == 'scribble':
            control = self._scribble_edge(img_array)
        
        elif processor_type == 'mlsd':
            control = self._mlsd_lines(img_array)
        
        elif processor_type == 'depth':
            control = self._depth_map(image)
        
        elif processor_type == 'openpose':
            if self.processor:
                control = self.processor(image)
                control = np.array(control)
            else:
                control = img_array  # Fallback
        
        elif processor_type == 'hed':
            if self.processor:
                control = self.processor(image)
                control = np.array(control)
            else:
                control = self._canny_edge(img_array)  # Fallback
        
        else:
            control = img_array
        
        if return_pil:
            return Image.fromarray(control)
        return control
    
    def _canny_edge(self, img_array: np.ndarray, low: int = 100, high: int = 200) -> np.ndarray:
        """Apply Canny edge detection."""
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, low, high)
        edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
        return edges
    
    def _scribble_edge(self, img_array: np.ndarray) -> np.ndarray:
        """Create scribble-style edges."""
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edges = 255 - edges  # Invert
        edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
        return edges
    
    def _mlsd_lines(self, img_array: np.ndarray) -> np.ndarray:
        """Detect straight lines (simplified MLSD)."""
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        # Detect lines
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80, minLineLength=30, maxLineGap=10)
        
        # Draw lines
        line_image = np.zeros_like(img_array)
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                cv2.line(line_image, (x1, y1), (x2, y2), (255, 255, 255), 2)
        
        return line_image
    
    def _depth_map(self, image: Image.Image) -> np.ndarray:
        """Generate depth map."""
        if self.processor:
            # Use transformer depth model
            depth = self.processor(image)['depth']
            depth = np.array(depth)
            # Normalize
            depth = (depth - depth.min()) / (depth.max() - depth.min()) * 255
            depth = depth.astype(np.uint8)
            depth = cv2.cvtColor(depth, cv2.COLOR_GRAY2RGB)
            return depth
        else:
            # Simple gradient-based depth
            img_array = np.array(image)
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            depth = cv2.GaussianBlur(gray, (9, 9), 0)
            depth = cv2.cvtColor(depth, cv2.COLOR_GRAY2RGB)
            return depth
    
    def generate(
        self,
        image: Union[str, Path, Image.Image],
        prompt: str,
        negative_prompt: Optional[str] = None,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        controlnet_conditioning_scale: float = 1.0,
        num_images: int = 1,
        seed: Optional[int] = None,
        preprocess: bool = True,
    ) -> Tuple[List[Image.Image], Image.Image]:
        """
        Generate images with ControlNet guidance.
        
        Args:
            image: Input image
            prompt: Text prompt
            negative_prompt: Negative prompt
            num_inference_steps: Number of steps
            guidance_scale: CFG scale
            controlnet_conditioning_scale: ControlNet influence (0.0-2.0)
            num_images: Number of outputs
            seed: Random seed
            preprocess: Whether to preprocess image
            
        Returns:
            Tuple of (generated images, control image)
        """
        # Preprocess control image
        if preprocess:
            print(f"🔍 Preprocessing with {self.controlnet_type}...")
            control_image = self.preprocess_image(image)
        else:
            if isinstance(image, (str, Path)):
                control_image = Image.open(image).convert('RGB')
            else:
                control_image = image
        
        # Set seed
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        else:
            generator = None
        
        print(f"🎨 Generating with ControlNet...")
        print(f"📝 Prompt: {prompt}")
        print(f"🎮 ControlNet Scale: {controlnet_conditioning_scale}")
        
        # Generate
        with torch.inference_mode():
            output = self.pipeline(
                prompt=prompt,
                image=control_image,
                negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                controlnet_conditioning_scale=controlnet_conditioning_scale,
                num_images_per_prompt=num_images,
                generator=generator,
            )
        
        print(f"✅ Generated {len(output.images)} image(s)\n")
        return output.images, control_image


def controlnet_transform(
    image_path: Union[str, Path],
    prompt: str,
    controlnet_type: str = 'canny',
    output_dir: Union[str, Path] = "./output",
    save_control_image: bool = True,
    **kwargs,
) -> List[str]:
    """
    Transform image using ControlNet.
    
    Args:
        image_path: Input image
        prompt: Text prompt
        controlnet_type: ControlNet type
        output_dir: Output directory
        save_control_image: Save the control image
        **kwargs: Additional parameters
        
    Returns:
        List of output paths
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize
    pipeline = ControlNetImagePipeline(controlnet_type=controlnet_type)
    
    # Generate
    images, control_image = pipeline.generate(image=image_path, prompt=prompt, **kwargs)
    
    # Save results
    output_paths = []
    input_name = Path(image_path).stem
    
    # Save control image
    if save_control_image:
        control_path = output_dir / f"{input_name}_control_{controlnet_type}.png"
        control_image.save(control_path)
        print(f"💾 Saved control: {control_path}")
    
    # Save generated images
    for i, img in enumerate(images):
        if len(images) == 1:
            output_path = output_dir / f"{input_name}_{controlnet_type}.png"
        else:
            output_path = output_dir / f"{input_name}_{controlnet_type}_{i+1}.png"
        
        img.save(output_path)
        output_paths.append(str(output_path))
        print(f"💾 Saved: {output_path}")
    
    return output_paths


# Example usage
if __name__ == "__main__":
    print("=" * 60)
    print("Example 1: Canny Edge Control")
    print("=" * 60)
    
    controlnet_transform(
        image_path="input.jpg",
        prompt="beautiful landscape painting, watercolor style, vibrant colors",
        controlnet_type='canny',
        negative_prompt="blurry, low quality",
        num_inference_steps=50,
        guidance_scale=7.5,
        controlnet_conditioning_scale=1.0,
        num_images=2,
        seed=42,
    )
    
    print("\n" + "=" * 60)
    print("Example 2: Depth-Guided Generation")
    print("=" * 60)
    
    controlnet_transform(
        image_path="input.jpg",
        prompt="futuristic city, cyberpunk style, neon lights",
        controlnet_type='depth',
        guidance_scale=7.5,
        controlnet_conditioning_scale=0.8,
        seed=42,
    )
    
    print("\n" + "=" * 60)
    print("Example 3: Scribble to Art")
    print("=" * 60)
    
    controlnet_transform(
        image_path="sketch.jpg",
        prompt="professional digital illustration, detailed, concept art",
        controlnet_type='scribble',
        guidance_scale=7.5,
        controlnet_conditioning_scale=1.2,
        seed=42,
    )
