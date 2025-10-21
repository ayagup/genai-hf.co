# Object Detection Pipeline

Multi-GPU object detection inference pipeline based on HuggingFace Transformers models. Detect and localize objects in images with DETR, YOLOS, and other state-of-the-art models.

## Features

- 🎯 Multiple pre-configured detection models (DETR, YOLOS, Conditional DETR)
- 🚀 Multi-GPU support with automatic distribution
- 📦 Batch processing for multiple images
- 🎨 Automatic bounding box visualization
- 💾 JSON export of detection results
- 🔧 Customizable confidence thresholds
- 📊 COCO dataset (91 classes) support
- 🌐 URL and local file support

## Available Models

| Model | Description | Size | Speed | Use Case |
|-------|-------------|------|-------|----------|
| `detr-resnet-50` | DETR with ResNet-50 | ~160MB | Fast | General purpose (default) |
| `detr-resnet-101` | DETR with ResNet-101 | ~230MB | Medium | Better accuracy |
| `deformable-detr` | Deformable DETR | ~160MB | Fast | Fast + accurate |
| `yolos-small` | YOLO-style transformer | ~90MB | Very Fast | Real-time detection |
| `yolos-base` | YOLO-style transformer | ~330MB | Fast | Balanced performance |
| `conditional-detr` | Conditional DETR | ~165MB | Fast | Improved convergence |

All models detect objects from 91 COCO classes including: person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic light, stop sign, cat, dog, horse, elephant, bear, zebra, giraffe, backpack, umbrella, handbag, tie, suitcase, frisbee, skis, sports ball, baseball bat, skateboard, tennis racket, bottle, wine glass, cup, fork, knife, spoon, bowl, banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake, chair, couch, potted plant, bed, dining table, toilet, tv, laptop, mouse, remote, keyboard, cell phone, microwave, oven, toaster, sink, refrigerator, book, clock, vase, scissors, teddy bear, hair drier, toothbrush, and more.

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

**Requirements:**
- Python 3.8+
- PyTorch >= 2.0.0
- Transformers >= 4.35.0
- CUDA-capable GPU (optional, but recommended)

## Quick Start

### 1. Simple Detection (Easiest)

Detect objects in a single image:

```bash
python simple_object_detection.py --image photo.jpg
```

Output: `detected_objects.jpg` with bounding boxes

### 2. Multi-GPU Detection (Best Performance)

Use all available GPUs:

```bash
python multi_gpu_object_detection.py --image photo.jpg --model detr-resnet-50
```

### 3. Batch Processing (Multiple Images)

Process all images in a directory:

```bash
python batch_object_detection.py --input-dir ./images --output-dir ./detections
```

## Usage Examples

### Basic Detection

```bash
# Detect with default settings (DETR-ResNet-50, threshold 0.7)
python simple_object_detection.py --image street.jpg

# Use faster YOLOS model
python multi_gpu_object_detection.py --image photo.jpg --model yolos-small

# Lower threshold to find more objects
python simple_object_detection.py --image photo.jpg --threshold 0.5

# Detect from URL
python simple_object_detection.py --image https://example.com/photo.jpg
```

### Advanced Options

```bash
# Save detection results to JSON
python multi_gpu_object_detection.py \
  --image photo.jpg \
  --save-results \
  --results-json results.json

# Custom output path and image size limit
python simple_object_detection.py \
  --image large_photo.jpg \
  --output annotated.jpg \
  --max-size 1920

# Use custom HuggingFace model
python multi_gpu_object_detection.py \
  --image photo.jpg \
  --model custom \
  --custom-model username/custom-detector
```

### Batch Processing

```bash
# Process all images in a directory
python batch_object_detection.py --input-dir ./photos

# Process specific images
python batch_object_detection.py --images img1.jpg img2.jpg img3.jpg

# Use different model for batch
python batch_object_detection.py \
  --input-dir ./images \
  --model facebook/detr-resnet-101 \
  --threshold 0.6 \
  --output-dir ./results
```

### List Available Models

```bash
python multi_gpu_object_detection.py --list-models
```

## Python API

### Simple Detection

```python
from simple_object_detection import detect_objects

# Detect objects
detections = detect_objects(
    image_path="photo.jpg",
    output_path="detected.jpg",
    confidence_threshold=0.7
)

# Print results
for det in detections:
    print(f"{det['label']}: {det['confidence']*100:.1f}%")
    print(f"Box: {det['box']}")
```

### Multi-GPU Detection

```python
from multi_gpu_object_detection import detect_objects_multi_gpu

# Detect with specific model
detections = detect_objects_multi_gpu(
    image_path="photo.jpg",
    model_id="yolos-small",  # Fast YOLO-style detector
    output_path="detected.jpg",
    confidence_threshold=0.7,
    use_multi_gpu=True,
    save_results=True
)

# Results are automatically saved with bounding boxes
```

### Batch Processing

```python
from batch_object_detection import batch_detect_objects

# Process multiple images
image_paths = ["img1.jpg", "img2.jpg", "img3.jpg"]

results = batch_detect_objects(
    image_paths=image_paths,
    model_name="facebook/detr-resnet-50",
    output_dir="detections",
    confidence_threshold=0.7,
    save_json=True
)

# Access results
print(f"Total objects: {results['summary']['total_detections']}")
print(f"Classes found: {results['summary']['all_class_counts']}")
```

## Output Format

### Annotated Images

Images are saved with:
- Color-coded bounding boxes
- Class labels with confidence scores
- Automatic font sizing
- High-quality visualization

### JSON Results

```json
{
  "image_path": "photo.jpg",
  "model": "facebook/detr-resnet-50",
  "timestamp": "2024-01-15 10:30:00",
  "inference_time_seconds": 0.234,
  "confidence_threshold": 0.7,
  "total_detections": 5,
  "detections": [
    {
      "label": "person",
      "confidence": 0.987,
      "box": [120.5, 50.2, 350.8, 480.3]
    },
    {
      "label": "dog",
      "confidence": 0.923,
      "box": [400.1, 200.5, 550.3, 420.7]
    }
  ]
}
```

Box format: `[x_min, y_min, x_max, y_max]` in pixels

## Model Selection Guide

### Choose DETR-ResNet-50 if:
- You want balanced speed and accuracy
- Processing general photos
- Default choice for most use cases

### Choose YOLOS-Small if:
- Speed is critical
- Real-time processing needed
- Lower GPU memory available

### Choose DETR-ResNet-101 if:
- Accuracy is more important than speed
- Processing complex scenes
- Have powerful GPU

### Choose Deformable-DETR if:
- Want both speed and accuracy
- Processing high-resolution images
- Need efficient detection

## Command-Line Options

### simple_object_detection.py

```
--image PATH          Input image path or URL (required)
--output PATH         Output path (default: detected_objects.jpg)
--threshold FLOAT     Confidence threshold 0-1 (default: 0.7)
--max-size INT        Max image dimension (default: 1280)
```

### multi_gpu_object_detection.py

```
--image PATH          Input image path or URL (required)
--model NAME          Model name (default: detr-resnet-50)
--custom-model NAME   Custom HuggingFace model
--output PATH         Output path (default: detected_objects.jpg)
--threshold FLOAT     Confidence threshold (default: 0.7)
--max-size INT        Max image dimension (default: 1280)
--no-multi-gpu        Disable multi-GPU mode
--save-results        Save results to JSON
--results-json PATH   JSON output path
--list-models         List available models
```

### batch_object_detection.py

```
--input-dir DIR       Input directory with images
--images PATH [...]   List of image paths
--model NAME          Model name (default: facebook/detr-resnet-50)
--output-dir DIR      Output directory (default: batch_detections)
--threshold FLOAT     Confidence threshold (default: 0.7)
--max-size INT        Max image dimension (default: 1280)
--no-json            Don't save JSON results
--no-multi-gpu       Disable multi-GPU mode
```

## Performance Tips

### Memory Optimization

1. **Reduce image size**:
```bash
python simple_object_detection.py --image photo.jpg --max-size 800
```

2. **Lower confidence threshold only when needed**:
```bash
python simple_object_detection.py --image photo.jpg --threshold 0.5
```

3. **Use smaller models**:
```bash
python multi_gpu_object_detection.py --image photo.jpg --model yolos-small
```

### Speed Optimization

1. **Use YOLOS for fastest detection**:
```bash
python multi_gpu_object_detection.py --image photo.jpg --model yolos-small
```

2. **Enable multi-GPU for batch processing**:
```bash
python batch_object_detection.py --input-dir ./images  # Multi-GPU by default
```

3. **Process multiple images in batch**:
```bash
# Faster than running simple script multiple times
python batch_object_detection.py --images *.jpg
```

## Troubleshooting

### Out of Memory Error

**Problem**: CUDA out of memory
**Solutions**:
1. Reduce image size: `--max-size 640`
2. Use smaller model: `--model yolos-small`
3. Process one image at a time
4. Clear GPU memory: restart Python kernel

### No Objects Detected

**Problem**: No detections at threshold 0.7
**Solutions**:
1. Lower threshold: `--threshold 0.5`
2. Check image quality and size
3. Try different model: `--model detr-resnet-101`
4. Verify objects are from COCO classes

### Slow Processing

**Problem**: Detection takes too long
**Solutions**:
1. Use faster model: `--model yolos-small`
2. Reduce image size: `--max-size 800`
3. Enable multi-GPU: remove `--no-multi-gpu`
4. Use batch processing for multiple images

### Import Errors

**Problem**: `ModuleNotFoundError`
**Solutions**:
```bash
# Reinstall dependencies
pip install -r requirements.txt --upgrade

# Verify PyTorch installation
python -c "import torch; print(torch.__version__)"
```

## GPU Requirements

### Minimum

- 4GB VRAM
- CUDA 11.0+
- Model: yolos-small
- Max image size: 640px

### Recommended

- 8GB+ VRAM
- CUDA 11.8+
- Model: detr-resnet-50
- Max image size: 1280px

### Optimal

- 16GB+ VRAM (or multiple GPUs)
- CUDA 12.0+
- Model: detr-resnet-101
- Max image size: 1920px

## COCO Classes Reference

The models detect 91 object classes from the COCO dataset:

**People & Animals**: person, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe

**Vehicles**: bicycle, car, motorcycle, airplane, bus, train, truck, boat

**Outdoor**: traffic light, fire hydrant, stop sign, parking meter, bench

**Sports**: frisbee, skis, snowboard, sports ball, kite, baseball bat, baseball glove, skateboard, surfboard, tennis racket

**Kitchen**: bottle, wine glass, cup, fork, knife, spoon, bowl

**Food**: banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake

**Furniture**: chair, couch, potted plant, bed, dining table, toilet

**Electronics**: tv, laptop, mouse, remote, keyboard, cell phone

**Appliances**: microwave, oven, toaster, sink, refrigerator

**Accessories**: backpack, umbrella, handbag, tie, suitcase

**Indoor**: book, clock, vase, scissors, teddy bear, hair drier, toothbrush

For the complete list, see: https://cocodataset.org/#explore

## Examples

### Street Scene Detection

```bash
python simple_object_detection.py \
  --image street.jpg \
  --threshold 0.7 \
  --output street_detected.jpg
```

Expected detections: person, car, bicycle, traffic light, stop sign, etc.

### Wildlife Detection

```bash
python multi_gpu_object_detection.py \
  --image wildlife.jpg \
  --model detr-resnet-101 \
  --threshold 0.6
```

Expected detections: elephant, zebra, giraffe, etc.

### Indoor Scene Detection

```bash
python simple_object_detection.py \
  --image living_room.jpg \
  --threshold 0.5
```

Expected detections: person, couch, tv, laptop, book, etc.

### Batch Processing Photos

```bash
python batch_object_detection.py \
  --input-dir ./vacation_photos \
  --output-dir ./detected_photos \
  --threshold 0.7 \
  --model yolos-base
```

## License

This pipeline uses models and code from:
- HuggingFace Transformers (Apache 2.0)
- PyTorch (BSD)
- DETR (Apache 2.0)
- YOLOS (Apache 2.0)

## Citation

If you use DETR models:
```bibtex
@inproceedings{carion2020end,
  title={End-to-end object detection with transformers},
  author={Carion, Nicolas and Massa, Francisco and Synnaeve, Gabriel and Usunier, Nicolas and Kirillov, Alexander and Zagoruyko, Sergey},
  booktitle={European conference on computer vision},
  pages={213--229},
  year={2020}
}
```

If you use YOLOS models:
```bibtex
@article{fang2021you,
  title={You only look at one sequence: Rethinking transformer in vision through object detection},
  author={Fang, Yuxin and Liao, Bencheng and Wang, Xinggang and Fang, Jiemin and Qi, Jiyang and Wu, Rui and Niu, Jianwei and Liu, Wenyu},
  journal={Advances in Neural Information Processing Systems},
  volume={34},
  year={2021}
}
```

## Support

For issues or questions:
- Check TROUBLESHOOTING section above
- Review HuggingFace model cards
- Check PyTorch documentation
- Verify CUDA compatibility

## Next Steps

After object detection, you might want to:
1. **Object Tracking**: Track detected objects across video frames
2. **Instance Segmentation**: Get pixel-level object masks
3. **Pose Estimation**: Detect human keypoints
4. **Image Captioning**: Generate descriptions of detected scenes
5. **Visual Question Answering**: Ask questions about detected objects

---

**Ready to detect objects?** Start with the Quick Start section above! 🎯
