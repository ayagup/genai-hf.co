# Image Segmentation Pipeline

Multi-GPU semantic segmentation inference pipeline based on HuggingFace Transformers models. Segment images into semantic regions with SegFormer, Mask2Former, and other state-of-the-art models.

## Features

- 🎨 Multiple pre-configured segmentation models (SegFormer, Mask2Former)
- 🚀 Multi-GPU support with automatic distribution
- 📦 Batch processing for multiple images
- 🖼️ Beautiful visualization with original, mask, and overlay views
- 💾 JSON export of segmentation statistics
- 🔧 Support for 150 classes (ADE20K) and 19 classes (Cityscapes)
- 🌐 URL and local file support
- 📊 Detailed pixel-level statistics

## Available Models

### ADE20K Dataset (150 Classes - Indoor/Outdoor Scenes)

| Model | Description | Size | Speed | Use Case |
|-------|-------------|------|-------|----------|
| `segformer-b0-ade` | SegFormer B0 | ~15MB | Very Fast | Real-time segmentation (default) |
| `segformer-b1-ade` | SegFormer B1 | ~50MB | Fast | Balanced performance |
| `segformer-b2-ade` | SegFormer B2 | ~110MB | Medium | Better accuracy |
| `segformer-b3-ade` | SegFormer B3 | ~185MB | Medium | High accuracy |
| `segformer-b5-ade` | SegFormer B5 | ~320MB | Slow | Best accuracy |
| `mask2former-ade` | Mask2Former | ~230MB | Medium | Universal segmentation |

### Cityscapes Dataset (19 Classes - Urban Scenes)

| Model | Description | Size | Speed | Use Case |
|-------|-------------|------|-------|----------|
| `segformer-b0-city` | SegFormer B0 | ~15MB | Very Fast | Urban street scenes |

**ADE20K Classes (150 total)**: wall, building, sky, floor, tree, ceiling, road, bed, windowpane, grass, cabinet, sidewalk, person, earth, door, table, mountain, plant, curtain, chair, car, water, painting, sofa, shelf, house, sea, mirror, rug, field, armchair, seat, fence, desk, rock, wardrobe, lamp, bathtub, railing, cushion, base, box, column, signboard, chest of drawers, counter, sand, sink, skyscraper, fireplace, refrigerator, grandstand, path, stairs, runway, case, pool table, pillow, screen door, stairway, river, bridge, bookcase, blind, coffee table, toilet, flower, book, hill, bench, countertop, stove, palm, kitchen island, computer, swivel chair, boat, bar, arcade machine, hovel, bus, towel, light, truck, tower, chandelier, awning, streetlight, booth, television receiver, airplane, dirt track, apparel, pole, land, bannister, escalator, ottoman, bottle, buffet, poster, stage, van, ship, fountain, conveyer belt, canopy, washer, plaything, swimming pool, stool, barrel, basket, waterfall, tent, bag, minibike, cradle, oven, ball, food, step, tank, trade name, microwave, pot, animal, bicycle, lake, dishwasher, screen, blanket, sculpture, hood, sconce, vase, traffic light, tray, ashcan, fan, pier, crt screen, plate, monitor, bulletin board, shower, radiator, glass, clock, flag, and more.

**Cityscapes Classes (19)**: road, sidewalk, building, wall, fence, pole, traffic light, traffic sign, vegetation, terrain, sky, person, rider, car, truck, bus, train, motorcycle, bicycle.

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

**Requirements:**
- Python 3.8+
- PyTorch >= 2.0.0
- Transformers >= 4.35.0
- Matplotlib >= 3.7.0
- CUDA-capable GPU (optional, but recommended)

## Quick Start

### 1. Simple Segmentation (Easiest)

Segment a single image:

```bash
python simple_image_segmentation.py --image photo.jpg
```

Output: `segmented_image.png` with 3-panel visualization

### 2. Multi-GPU Segmentation (Best Performance)

Use all available GPUs:

```bash
python multi_gpu_image_segmentation.py --image photo.jpg --model segformer-b2-ade
```

### 3. Batch Processing (Multiple Images)

Process all images in a directory:

```bash
python batch_image_segmentation.py --input-dir ./images --output-dir ./segmentations
```

## Usage Examples

### Basic Segmentation

```bash
# Segment with default settings (SegFormer B0)
python simple_image_segmentation.py --image room.jpg

# Use better model for higher accuracy
python multi_gpu_image_segmentation.py --image photo.jpg --model segformer-b2-ade

# Segment urban street scene with Cityscapes
python multi_gpu_image_segmentation.py --image street.jpg --model segformer-b0-city

# Segment from URL
python simple_image_segmentation.py --image https://example.com/photo.jpg
```

### Advanced Options

```bash
# Save segmentation results to JSON
python multi_gpu_image_segmentation.py \
  --image photo.jpg \
  --save-results \
  --results-json results.json

# Adjust overlay transparency
python simple_image_segmentation.py \
  --image photo.jpg \
  --alpha 0.4 \
  --output segmented.png

# Use custom HuggingFace model
python multi_gpu_image_segmentation.py \
  --image photo.jpg \
  --model custom \
  --custom-model username/custom-segmentation-model

# Limit image size for memory constraints
python simple_image_segmentation.py \
  --image large_photo.jpg \
  --max-size 512
```

### Batch Processing

```bash
# Process all images in a directory
python batch_image_segmentation.py --input-dir ./photos

# Process specific images
python batch_image_segmentation.py --images img1.jpg img2.jpg img3.jpg

# Use different model for batch
python batch_image_segmentation.py \
  --input-dir ./images \
  --model nvidia/segformer-b3-finetuned-ade-512-512 \
  --output-dir ./results

# Adjust transparency for all outputs
python batch_image_segmentation.py \
  --input-dir ./images \
  --alpha 0.5
```

### List Available Models

```bash
python multi_gpu_image_segmentation.py --list-models
```

## Python API

### Simple Segmentation

```python
from simple_image_segmentation import segment_image

# Segment an image
seg_map, class_counts, id2label = segment_image(
    image_path="photo.jpg",
    model_name="nvidia/segformer-b0-finetuned-ade-512-512",
    output_path="segmented.png",
    overlay_alpha=0.6
)

# Print class statistics
for class_name, stats in class_counts.items():
    print(f"{class_name}: {stats['percentage']:.2f}%")
```

### Multi-GPU Segmentation

```python
from multi_gpu_image_segmentation import segment_image_multi_gpu

# Segment with specific model
seg_map, class_counts, id2label = segment_image_multi_gpu(
    image_path="photo.jpg",
    model_id="segformer-b2-ade",  # Better accuracy
    output_path="segmented.png",
    use_multi_gpu=True,
    save_results=True
)

# Access segmentation map
print(f"Segmentation shape: {seg_map.shape}")
print(f"Unique classes: {len(class_counts)}")
```

### Batch Processing

```python
from batch_image_segmentation import batch_segment_images

# Process multiple images
image_paths = ["img1.jpg", "img2.jpg", "img3.jpg"]

results = batch_segment_images(
    image_paths=image_paths,
    model_name="nvidia/segformer-b1-finetuned-ade-512-512",
    output_dir="segmentations",
    save_json=True
)

# Access results
print(f"Successful: {results['summary']['successful']}")
print(f"Average classes: {results['summary']['average_classes_per_image']:.1f}")
print(f"Common classes: {results['summary']['all_classes_found']}")
```

## Output Format

### Visualization

Each output image contains 3 panels:
1. **Original Image** - Input image
2. **Segmentation Map** - Color-coded semantic regions
3. **Overlay** - Original image with transparent segmentation overlay

### JSON Results

```json
{
  "image_path": "photo.jpg",
  "model": "nvidia/segformer-b0-finetuned-ade-512-512",
  "timestamp": "2024-01-15 10:30:00",
  "inference_time_seconds": 0.156,
  "image_size": [1024, 768],
  "total_pixels": 786432,
  "total_classes": 15,
  "class_counts": {
    "wall": {
      "pixels": 245000,
      "percentage": 31.15
    },
    "floor": {
      "pixels": 180000,
      "percentage": 22.89
    },
    "ceiling": {
      "pixels": 120000,
      "percentage": 15.26
    }
  }
}
```

## Model Selection Guide

### Choose SegFormer B0 if:
- Speed is critical
- Real-time or near-real-time processing needed
- Working with limited GPU memory
- Processing many images in batch
- **Default choice for most use cases**

### Choose SegFormer B2 if:
- Need better accuracy than B0
- Have moderate GPU memory (8GB+)
- Balanced speed and accuracy required
- Processing important images

### Choose SegFormer B5 if:
- Maximum accuracy is needed
- Processing time is not critical
- Have powerful GPU (16GB+ VRAM)
- Research or high-quality applications

### Choose Cityscapes Model if:
- Segmenting urban street scenes
- Need specific classes: roads, sidewalks, vehicles, pedestrians
- Working with autonomous driving data
- 19 classes are sufficient

### Choose Mask2Former if:
- Need universal segmentation capabilities
- Want panoptic segmentation support
- Working with complex scenes
- Need both instance and semantic segmentation

## Command-Line Options

### simple_image_segmentation.py

```
--image PATH          Input image path or URL (required)
--model NAME          Model name (default: nvidia/segformer-b0-finetuned-ade-512-512)
--output PATH         Output path (default: segmented_image.png)
--max-size INT        Max image dimension (default: 1024)
--alpha FLOAT         Overlay transparency 0-1 (default: 0.6)
```

### multi_gpu_image_segmentation.py

```
--image PATH          Input image path or URL (required)
--model NAME          Model identifier (default: segformer-b0-ade)
--custom-model NAME   Custom HuggingFace model
--output PATH         Output path (default: segmented_image.png)
--max-size INT        Max image dimension (default: 1024)
--alpha FLOAT         Overlay transparency (default: 0.6)
--no-multi-gpu        Disable multi-GPU mode
--save-results        Save results to JSON
--results-json PATH   JSON output path
--list-models         List available models
```

### batch_image_segmentation.py

```
--input-dir DIR       Input directory with images
--images PATH [...]   List of image paths
--model NAME          Model name (default: nvidia/segformer-b0-finetuned-ade-512-512)
--output-dir DIR      Output directory (default: batch_segmentations)
--max-size INT        Max image dimension (default: 1024)
--alpha FLOAT         Overlay transparency (default: 0.6)
--no-json            Don't save JSON results
--no-multi-gpu       Disable multi-GPU mode
```

## Performance Tips

### Memory Optimization

1. **Reduce image size**:
```bash
python simple_image_segmentation.py --image photo.jpg --max-size 512
```

2. **Use smaller models**:
```bash
python multi_gpu_image_segmentation.py --image photo.jpg --model segformer-b0-ade
```

3. **Process images one at a time** if memory is tight

### Speed Optimization

1. **Use SegFormer B0 for fastest results**:
```bash
python multi_gpu_image_segmentation.py --image photo.jpg --model segformer-b0-ade
```

2. **Enable multi-GPU for batch processing**:
```bash
python batch_image_segmentation.py --input-dir ./images  # Multi-GPU by default
```

3. **Process multiple images in batch**:
```bash
# Much faster than running simple script multiple times
python batch_image_segmentation.py --images *.jpg
```

### Quality Optimization

1. **Use larger models for better segmentation**:
```bash
python multi_gpu_image_segmentation.py --image photo.jpg --model segformer-b5-ade
```

2. **Keep original image size** (don't use --max-size)

3. **Use appropriate dataset model**:
   - ADE20K models for general scenes
   - Cityscapes models for urban streets

## Troubleshooting

### Out of Memory Error

**Problem**: CUDA out of memory
**Solutions**:
1. Reduce image size: `--max-size 512`
2. Use smaller model: `--model segformer-b0-ade`
3. Process one image at a time
4. Disable multi-GPU: `--no-multi-gpu`
5. Clear GPU memory: restart Python kernel

### Poor Segmentation Quality

**Problem**: Segmentation results are not accurate
**Solutions**:
1. Use larger model: `--model segformer-b2-ade` or `segformer-b5-ade`
2. Ensure image is clear and well-lit
3. Use appropriate dataset:
   - ADE20K for indoor/outdoor scenes
   - Cityscapes for urban streets
4. Try different model: Mask2Former for complex scenes

### Slow Processing

**Problem**: Segmentation takes too long
**Solutions**:
1. Use faster model: `--model segformer-b0-ade`
2. Reduce image size: `--max-size 640`
3. Enable multi-GPU: remove `--no-multi-gpu`
4. Use batch processing for multiple images

### Import Errors

**Problem**: `ModuleNotFoundError`
**Solutions**:
```bash
# Reinstall dependencies
pip install -r requirements.txt --upgrade

# Verify installations
python -c "import torch; print(torch.__version__)"
python -c "import transformers; print(transformers.__version__)"
python -c "import matplotlib; print(matplotlib.__version__)"
```

### Visualization Issues

**Problem**: Output images look wrong or unclear
**Solutions**:
1. Adjust overlay transparency: `--alpha 0.4` or `--alpha 0.8`
2. Check if matplotlib is installed correctly
3. Try different image format for output
4. Verify image loaded correctly (check console output)

## GPU Requirements

### Minimum

- 4GB VRAM
- CUDA 11.0+
- Model: segformer-b0-ade
- Max image size: 512px

### Recommended

- 8GB+ VRAM
- CUDA 11.8+
- Model: segformer-b1-ade or segformer-b2-ade
- Max image size: 1024px

### Optimal

- 16GB+ VRAM (or multiple GPUs)
- CUDA 12.0+
- Model: segformer-b5-ade or mask2former-ade
- Max image size: 1920px

## Use Cases

### Indoor Scene Analysis

```bash
python multi_gpu_image_segmentation.py \
  --image living_room.jpg \
  --model segformer-b2-ade
```

Expected classes: wall, floor, ceiling, furniture, windows, doors, paintings, etc.

### Outdoor Scene Analysis

```bash
python simple_image_segmentation.py \
  --image landscape.jpg \
  --model segformer-b2-ade
```

Expected classes: sky, trees, grass, mountains, water, buildings, roads, etc.

### Urban Street Analysis

```bash
python multi_gpu_image_segmentation.py \
  --image street.jpg \
  --model segformer-b0-city
```

Expected classes: road, sidewalk, buildings, cars, pedestrians, traffic signs, etc.

### Batch Scene Analysis

```bash
python batch_image_segmentation.py \
  --input-dir ./vacation_photos \
  --output-dir ./segmented_photos \
  --model segformer-b1-ade
```

Analyze all photos to find common elements and scene composition.

## Comparison with Other Tasks

| Task | Output | Use Case |
|------|--------|----------|
| **Image Segmentation** | Pixel-level semantic regions | Scene understanding, image editing |
| Object Detection | Bounding boxes | Count objects, locate objects |
| Image Classification | Single label | Categorize entire image |
| Depth Estimation | Depth map | 3D understanding, AR/VR |

## Dataset Information

### ADE20K Dataset

- **Classes**: 150 semantic categories
- **Scenes**: Indoor and outdoor environments
- **Use Cases**: General scene understanding
- **Coverage**: Comprehensive daily life objects and scenes
- **Examples**: Furniture, architectural elements, natural elements, vehicles

### Cityscapes Dataset

- **Classes**: 19 semantic categories
- **Scenes**: Urban street scenes
- **Use Cases**: Autonomous driving, urban analysis
- **Coverage**: Roads, vehicles, pedestrians, infrastructure
- **Examples**: Road, sidewalk, car, person, building, vegetation

## Performance Benchmarks

Approximate inference times on NVIDIA T4 GPU (1024x768 image):

| Model | Time | Quality | Memory |
|-------|------|---------|--------|
| SegFormer B0 | ~0.15s | Good | ~2GB |
| SegFormer B1 | ~0.22s | Better | ~3GB |
| SegFormer B2 | ~0.35s | High | ~4GB |
| SegFormer B3 | ~0.50s | Higher | ~5GB |
| SegFormer B5 | ~0.80s | Best | ~7GB |
| Mask2Former | ~0.45s | High | ~6GB |

## License

This pipeline uses models and code from:
- HuggingFace Transformers (Apache 2.0)
- PyTorch (BSD)
- SegFormer (NVIDIA, Apache 2.0)
- Mask2Former (Meta, Apache 2.0)

## Citation

If you use SegFormer models:
```bibtex
@inproceedings{xie2021segformer,
  title={SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers},
  author={Xie, Enze and Wang, Wenhai and Yu, Zhiding and Anandkumar, Anima and Alvarez, Jose M and Luo, Ping},
  booktitle={Neural Information Processing Systems (NeurIPS)},
  year={2021}
}
```

If you use Mask2Former models:
```bibtex
@inproceedings{cheng2022masked,
  title={Masked-attention Mask Transformer for Universal Image Segmentation},
  author={Cheng, Bowen and Misra, Ishan and Schwing, Alexander G and Kirillov, Alexander and Girdhar, Rohit},
  booktitle={CVPR},
  year={2022}
}
```

## Support

For issues or questions:
- Check TROUBLESHOOTING section above
- Review HuggingFace model cards
- Check PyTorch and Transformers documentation
- Verify CUDA compatibility

## Next Steps

After image segmentation, you might want to:
1. **Instance Segmentation**: Separate individual object instances
2. **Panoptic Segmentation**: Combine semantic and instance segmentation
3. **Image Editing**: Use masks for selective editing
4. **Scene Understanding**: Analyze scene composition and layout
5. **3D Reconstruction**: Combine with depth estimation for 3D understanding

---

**Ready to segment images?** Start with the Quick Start section above! 🎨
