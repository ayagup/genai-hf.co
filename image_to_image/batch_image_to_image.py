"""
Batch Image-to-Image Processing
Process multiple images efficiently with various transformations.
"""

import torch
from PIL import Image
from pathlib import Path
from typing import Union, Optional, List, Dict, Callable
from concurrent.futures import ThreadPoolExecutor
import json
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


class BatchImageProcessor:
    """
    Efficient batch processing for image-to-image transformations.
    """
    
    def __init__(
        self,
        model_name: str = 'sd-v1-5',
        device: Optional[str] = None,
        torch_dtype: torch.dtype = torch.float16,
    ):
        """
        Initialize batch processor.
        
        Args:
            model_name: Model to use
            device: Device to use
            torch_dtype: Model precision
        """
        from multi_gpu_image_to_image import MultiGPUImageToImagePipeline
        
        self.pipeline = MultiGPUImageToImagePipeline(
            model_name=model_name,
            torch_dtype=torch_dtype,
        )
        
        self.model_name = model_name
        self.device = self.pipeline.device
        
        print(f"✅ Batch processor ready with {model_name}\n")
    
    def process_directory(
        self,
        input_dir: Union[str, Path],
        output_dir: Union[str, Path],
        prompt: Union[str, List[str], Dict[str, str]],
        negative_prompt: Optional[str] = None,
        strength: float = 0.75,
        guidance_scale: float = 7.5,
        num_inference_steps: int = 50,
        num_images_per_input: int = 1,
        seed: Optional[int] = None,
        save_metadata: bool = True,
    ) -> Dict[str, List[str]]:
        """
        Process all images in a directory.
        
        Args:
            input_dir: Input directory
            output_dir: Output directory
            prompt: Single prompt, list of prompts, or dict mapping filenames to prompts
            negative_prompt: Negative prompt
            strength: Transformation strength
            guidance_scale: Prompt adherence
            num_inference_steps: Quality steps
            num_images_per_input: Variations per input
            seed: Random seed
            save_metadata: Save processing metadata
            
        Returns:
            Dictionary mapping input paths to output paths
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Find all images
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        image_paths = sorted([
            p for p in input_dir.iterdir()
            if p.suffix.lower() in image_extensions
        ])
        
        if not image_paths:
            print(f"⚠️  No images found in {input_dir}")
            return {}
        
        print(f"📁 Found {len(image_paths)} images")
        
        # Setup prompts
        if isinstance(prompt, str):
            # Single prompt for all images
            prompts = {p.name: prompt for p in image_paths}
        elif isinstance(prompt, list):
            # List of prompts
            if len(prompt) != len(image_paths):
                raise ValueError("Number of prompts must match number of images")
            prompts = {p.name: prompt[i] for i, p in enumerate(image_paths)}
        elif isinstance(prompt, dict):
            # Dict mapping filenames to prompts
            prompts = prompt
        else:
            raise ValueError("prompt must be str, list, or dict")
        
        # Process images
        results = {}
        metadata = []
        
        for image_path in tqdm(image_paths, desc="Processing images"):
            try:
                # Get prompt for this image
                image_prompt = prompts.get(image_path.name, prompt if isinstance(prompt, str) else "")
                
                # Generate
                images = self.pipeline.transform(
                    image=image_path,
                    prompt=image_prompt,
                    negative_prompt=negative_prompt,
                    strength=strength,
                    guidance_scale=guidance_scale,
                    num_inference_steps=num_inference_steps,
                    num_images=num_images_per_input,
                    seed=seed,
                )
                
                # Save outputs
                output_paths = []
                for i, img in enumerate(images):
                    if num_images_per_input == 1:
                        output_path = output_dir / f"{image_path.stem}_transformed.png"
                    else:
                        output_path = output_dir / f"{image_path.stem}_transformed_{i+1}.png"
                    
                    img.save(output_path)
                    output_paths.append(str(output_path))
                
                results[str(image_path)] = output_paths
                
                # Store metadata
                if save_metadata:
                    metadata.append({
                        'input': str(image_path),
                        'outputs': output_paths,
                        'prompt': image_prompt,
                        'negative_prompt': negative_prompt,
                        'strength': strength,
                        'guidance_scale': guidance_scale,
                        'num_inference_steps': num_inference_steps,
                        'seed': seed,
                        'model': self.model_name,
                    })
            
            except Exception as e:
                print(f"❌ Error processing {image_path.name}: {e}")
                continue
        
        # Save metadata
        if save_metadata and metadata:
            metadata_path = output_dir / 'batch_metadata.json'
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            print(f"\n💾 Saved metadata: {metadata_path}")
        
        print(f"\n✅ Processed {len(results)}/{len(image_paths)} images")
        return results
    
    def process_with_variations(
        self,
        input_dir: Union[str, Path],
        output_dir: Union[str, Path],
        prompts: List[str],
        **kwargs,
    ) -> Dict[str, Dict[str, List[str]]]:
        """
        Process each image with multiple prompt variations.
        
        Args:
            input_dir: Input directory
            output_dir: Output directory
            prompts: List of prompts to try on each image
            **kwargs: Additional parameters
            
        Returns:
            Nested dict: {input_path: {prompt: [output_paths]}}
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Find images
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        image_paths = sorted([
            p for p in input_dir.iterdir()
            if p.suffix.lower() in image_extensions
        ])
        
        if not image_paths:
            print(f"⚠️  No images found in {input_dir}")
            return {}
        
        print(f"📁 Found {len(image_paths)} images")
        print(f"🎨 Testing {len(prompts)} prompt variations")
        
        results = {}
        
        # Process each image with each prompt
        total = len(image_paths) * len(prompts)
        with tqdm(total=total, desc="Processing variations") as pbar:
            for image_path in image_paths:
                image_results = {}
                
                for prompt_idx, prompt in enumerate(prompts):
                    # Create subdirectory for this prompt
                    prompt_dir = output_dir / f"variation_{prompt_idx+1}"
                    prompt_dir.mkdir(exist_ok=True)
                    
                    try:
                        # Generate
                        images = self.pipeline.transform(
                            image=image_path,
                            prompt=prompt,
                            **kwargs,
                        )
                        
                        # Save
                        output_paths = []
                        for i, img in enumerate(images):
                            output_path = prompt_dir / f"{image_path.stem}.png"
                            img.save(output_path)
                            output_paths.append(str(output_path))
                        
                        image_results[prompt] = output_paths
                    
                    except Exception as e:
                        print(f"❌ Error: {e}")
                    
                    pbar.update(1)
                
                results[str(image_path)] = image_results
        
        print(f"\n✅ Completed {len(results)} images with {len(prompts)} variations each")
        return results
    
    def process_with_params_grid(
        self,
        image_path: Union[str, Path],
        prompt: str,
        output_dir: Union[str, Path],
        strength_values: List[float] = [0.3, 0.5, 0.7, 0.9],
        guidance_values: List[float] = [5.0, 7.5, 10.0],
        **kwargs,
    ) -> Dict[str, List[str]]:
        """
        Process single image with parameter grid search.
        
        Args:
            image_path: Input image
            prompt: Text prompt
            output_dir: Output directory
            strength_values: List of strength values to try
            guidance_values: List of guidance values to try
            **kwargs: Additional parameters
            
        Returns:
            Dictionary mapping parameters to output paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        image_path = Path(image_path)
        
        print(f"🔬 Parameter grid search")
        print(f"   Strength values: {strength_values}")
        print(f"   Guidance values: {guidance_values}")
        
        results = {}
        total = len(strength_values) * len(guidance_values)
        
        with tqdm(total=total, desc="Grid search") as pbar:
            for strength in strength_values:
                for guidance in guidance_values:
                    param_key = f"strength_{strength}_guidance_{guidance}"
                    
                    try:
                        # Generate
                        images = self.pipeline.transform(
                            image=image_path,
                            prompt=prompt,
                            strength=strength,
                            guidance_scale=guidance,
                            **kwargs,
                        )
                        
                        # Save
                        output_paths = []
                        for i, img in enumerate(images):
                            output_path = output_dir / f"{param_key}.png"
                            img.save(output_path)
                            output_paths.append(str(output_path))
                        
                        results[param_key] = output_paths
                    
                    except Exception as e:
                        print(f"❌ Error with {param_key}: {e}")
                    
                    pbar.update(1)
        
        # Save comparison grid
        self._create_comparison_grid(
            results,
            output_dir / "comparison_grid.png",
            strength_values,
            guidance_values,
        )
        
        print(f"\n✅ Completed {len(results)} parameter combinations")
        return results
    
    def _create_comparison_grid(
        self,
        results: Dict[str, List[str]],
        output_path: Path,
        strength_values: List[float],
        guidance_values: List[float],
    ):
        """Create visual comparison grid."""
        try:
            from PIL import Image, ImageDraw, ImageFont
            
            # Load images
            images_dict = {}
            for key, paths in results.items():
                if paths:
                    images_dict[key] = Image.open(paths[0])
            
            if not images_dict:
                return
            
            # Get image size
            img_width, img_height = next(iter(images_dict.values())).size
            
            # Create grid
            cols = len(guidance_values)
            rows = len(strength_values)
            
            label_height = 30
            grid_width = cols * img_width
            grid_height = rows * img_height + label_height
            
            grid = Image.new('RGB', (grid_width, grid_height), 'white')
            draw = ImageDraw.Draw(grid)
            
            # Place images
            for i, strength in enumerate(strength_values):
                for j, guidance in enumerate(guidance_values):
                    key = f"strength_{strength}_guidance_{guidance}"
                    if key in images_dict:
                        img = images_dict[key]
                        x = j * img_width
                        y = i * img_height + label_height
                        grid.paste(img, (x, y))
                        
                        # Label
                        text = f"S:{strength} G:{guidance}"
                        draw.text((x + 5, y + 5), text, fill='white')
            
            grid.save(output_path)
            print(f"💾 Saved comparison grid: {output_path}")
        
        except Exception as e:
            print(f"⚠️  Could not create comparison grid: {e}")


# Convenience functions
def batch_transform(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path],
    prompt: str,
    model_name: str = 'sd-v1-5',
    **kwargs,
) -> Dict[str, List[str]]:
    """
    Batch transform all images in a directory.
    
    Args:
        input_dir: Input directory
        output_dir: Output directory
        prompt: Transformation prompt
        model_name: Model to use
        **kwargs: Additional parameters
        
    Returns:
        Dictionary mapping inputs to outputs
    """
    processor = BatchImageProcessor(model_name=model_name)
    return processor.process_directory(
        input_dir=input_dir,
        output_dir=output_dir,
        prompt=prompt,
        **kwargs,
    )


def parameter_sweep(
    image_path: Union[str, Path],
    prompt: str,
    output_dir: Union[str, Path] = "./param_sweep",
    **kwargs,
) -> Dict[str, List[str]]:
    """
    Find optimal parameters for an image.
    
    Args:
        image_path: Input image
        prompt: Text prompt
        output_dir: Output directory
        **kwargs: Additional parameters
        
    Returns:
        Dictionary of results
    """
    processor = BatchImageProcessor()
    return processor.process_with_params_grid(
        image_path=image_path,
        prompt=prompt,
        output_dir=output_dir,
        **kwargs,
    )


# Example usage
if __name__ == "__main__":
    print("=" * 60)
    print("Example 1: Batch Transform Directory")
    print("=" * 60)
    
    batch_transform(
        input_dir="./input_images/",
        output_dir="./output_batch/",
        prompt="professional digital art, highly detailed, vibrant colors",
        model_name='sd-v1-5',
        strength=0.7,
        guidance_scale=7.5,
        num_inference_steps=50,
        num_images_per_input=1,
        seed=42,
    )
    
    print("\n" + "=" * 60)
    print("Example 2: Multiple Prompt Variations")
    print("=" * 60)
    
    processor = BatchImageProcessor(model_name='sd-v1-5')
    
    prompts = [
        "oil painting by Van Gogh, vibrant colors",
        "watercolor painting, soft colors",
        "digital art, cyberpunk style, neon",
        "anime style illustration, studio ghibli",
    ]
    
    processor.process_with_variations(
        input_dir="./input_images/",
        output_dir="./output_variations/",
        prompts=prompts,
        strength=0.75,
        guidance_scale=7.5,
        seed=42,
    )
    
    print("\n" + "=" * 60)
    print("Example 3: Parameter Grid Search")
    print("=" * 60)
    
    parameter_sweep(
        image_path="test_image.jpg",
        prompt="professional photography, cinematic lighting",
        output_dir="./param_sweep/",
        strength_values=[0.3, 0.5, 0.7],
        guidance_values=[5.0, 7.5, 10.0],
        num_inference_steps=50,
        seed=42,
    )
