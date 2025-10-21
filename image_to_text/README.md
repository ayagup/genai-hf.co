# Image-to-Text (Image Captioning) Pipeline

Multi-GPU image captioning pipeline based on HuggingFace Transformers models. Generate natural language descriptions of images using BLIP, BLIP-2, GIT, and other state-of-the-art vision-language models.

## Features

- 📝 Multiple pre-configured captioning models (BLIP, BLIP-2, GIT, ViT-GPT2)
- 🚀 Multi-GPU support with automatic distribution
- 📦 Batch processing for multiple images
- 🎯 Generate single or multiple diverse captions
- 💾 JSON and text file export
- 🔧 Customizable caption length and beam search
- 🌐 URL and local file support
- 📊 Detailed generation statistics

## Available Models

| Model | Description | Size | Speed | Quality | Use Case |
|-------|-------------|------|-------|---------|----------|
| `blip-large` | BLIP Large | ~900MB | Fast | High | General purpose (default) |
| `blip-base` | BLIP Base | ~450MB | Very Fast | Good | Fast captioning |
| `blip2-opt-2.7b` | BLIP-2 OPT 2.7B | ~5GB | Medium | Excellent | Detailed descriptions |
| `blip2-flan-t5-xl` | BLIP-2 Flan-T5-XL | ~6GB | Medium | Excellent | Best quality |
| `git-large` | GIT Large COCO | ~1.5GB | Fast | High | COCO-style captions |
| `vit-gpt2` | ViT-GPT2 | ~600MB | Very Fast | Good | GPT-2 based captions |

### Model Comparison

**BLIP Large**: Best all-around model for general use. Fast and produces high-quality natural captions.

**BLIP Base**: Fastest option with good quality. Perfect for real-time or high-volume captioning.

**BLIP-2 OPT 2.7B**: Uses large language model (OPT) for very detailed and natural captions. Best for when quality matters.

**BLIP-2 Flan-T5-XL**: Highest quality captions with excellent understanding. Best overall but slower.

**GIT Large**: Trained on COCO dataset, produces concise and accurate captions similar to human annotations.

**ViT-GPT2**: Fast GPT-2 based model. Good for creative or varied descriptions.

## Installation

### For Kaggle/Jupyter Users 🎯

**Important:** There are two compatibility issues to fix:

1. ✅ Chat template error (already fixed in scripts)
2. ❌ httpx version conflict (needs manual fix)

**Quick Setup:**

```python
# Run this in a Kaggle cell:
!pip install 'httpx<0.28.0' --quiet
```

**Then RESTART your kernel** and use the scripts normally!

📖 **Full guide:** See [`KAGGLE_SETUP.md`](KAGGLE_SETUP.md) for complete instructions

---

### For Local/Script Users

```bash
# Install dependencies
pip install -r requirements.txt
```

**Requirements:**
- Python 3.8+
- PyTorch >= 2.0.0
- CUDA 11.0+ (for GPU support)
- Transformers >= 4.35.0
- CUDA-capable GPU (recommended, 4GB+ VRAM)

## Quick Start

### 1. Simple Captioning (Easiest)

Generate a caption for an image:

```bash
python simple_image_to_text.py --image photo.jpg
```

Output: Caption printed to console

### 2. Multi-GPU Captioning (Best Quality)

Use advanced models:

```bash
python multi_gpu_image_to_text.py --image photo.jpg --model blip2-opt-2.7b
```

### 3. Batch Processing (Multiple Images)

Caption all images in a directory:

```bash
python batch_image_to_text.py --input-dir ./images --output-dir ./captions
```

## Usage Examples

### Basic Captioning

```bash
# Simple caption with default model
python simple_image_to_text.py --image photo.jpg

# Fast captioning with BLIP Base
python multi_gpu_image_to_text.py --image photo.jpg --model blip-base

# High quality with BLIP-2
python multi_gpu_image_to_text.py --image photo.jpg --model blip2-opt-2.7b

# From URL
python simple_image_to_text.py --image https://example.com/photo.jpg
```

### Multiple Captions

```bash
# Generate 3 diverse captions
python simple_image_to_text.py --image photo.jpg --multiple --num-captions 3

# Generate 5 captions with BLIP-2
python multi_gpu_image_to_text.py \
  --image photo.jpg \
  --model blip2-opt-2.7b \
  --multiple \
  --num-captions 5
```

### Advanced Options

```bash
# Longer captions (up to 100 tokens)
python simple_image_to_text.py --image photo.jpg --max-length 100

# More beam search (better quality, slower)
python simple_image_to_text.py --image photo.jpg --num-beams 10

# Save results to JSON
python multi_gpu_image_to_text.py \
  --image photo.jpg \
  --save-results \
  --results-json caption.json

# Limit image size for memory
python simple_image_to_text.py --image large_photo.jpg --max-size 512
```

### Batch Processing

```bash
# Caption all images in directory
python batch_image_to_text.py --input-dir ./photos

# Caption specific images
python batch_image_to_text.py --images img1.jpg img2.jpg img3.jpg

# Use different model for batch
python batch_image_to_text.py \
  --input-dir ./images \
  --model Salesforce/blip2-opt-2.7b

# Longer captions for all
python batch_image_to_text.py \
  --input-dir ./images \
  --max-length 75
```

### List Available Models

```bash
python multi_gpu_image_to_text.py --list-models
```

## Python API

### Simple Captioning

```python
from simple_image_to_text import generate_caption

# Generate a caption
captions = generate_caption(
    image_path="photo.jpg",
    model_name="Salesforce/blip-image-captioning-large",
    max_length=50,
    num_beams=5
)

print(f"Caption: {captions[0]}")
```

### Multi-GPU Captioning

```python
from multi_gpu_image_to_text import generate_caption_multi_gpu

# Generate with BLIP-2
captions = generate_caption_multi_gpu(
    image_path="photo.jpg",
    model_id="blip2-opt-2.7b",
    max_length=75,
    num_beams=5,
    generate_multiple=True,
    num_captions=3,
    save_results=True
)

# Print all captions
for i, caption in enumerate(captions, 1):
    print(f"{i}. {caption}")
```

### Batch Captioning

```python
from batch_image_to_text import batch_generate_captions

# Caption multiple images
image_paths = ["img1.jpg", "img2.jpg", "img3.jpg"]

results = batch_generate_captions(
    image_paths=image_paths,
    model_name="Salesforce/blip-image-captioning-large",
    output_dir="captions",
    max_length=50
)

# Access results
print(f"Successful: {results['summary']['successful']}")
print(f"Average length: {results['summary']['average_words_per_caption']:.1f} words")
```

## Output Format

### Console Output

```
Caption: a woman wearing a red dress standing in front of a mountain
```

### Text Files (Batch)

Each image gets a corresponding text file:
- `caption_001_photo.txt`
- `caption_002_landscape.txt`
- etc.

### JSON Results

```json
{
  "image_path": "photo.jpg",
  "model": "Salesforce/blip-image-captioning-large",
  "timestamp": "2024-01-15 10:30:00",
  "generation_time_seconds": 0.234,
  "image_size": [1024, 768],
  "max_length": 50,
  "num_beams": 5,
  "captions": [
    "a beautiful sunset over mountains with orange and pink sky"
  ],
  "word_counts": [10]
}
```

## Model Selection Guide

### Choose BLIP Large if:
- You want balanced speed and quality
- General purpose image captioning
- Need natural, accurate descriptions
- **Default choice for most use cases**

### Choose BLIP Base if:
- Speed is critical
- Processing large batches
- Resource constraints (low VRAM)
- Real-time captioning needed

### Choose BLIP-2 OPT 2.7B if:
- Need very detailed captions
- Quality is more important than speed
- Have 8GB+ VRAM
- Want conversational descriptions

### Choose BLIP-2 Flan-T5-XL if:
- Want the absolute best quality
- Need highly accurate descriptions
- Have 12GB+ VRAM
- Research or production applications

### Choose GIT Large if:
- Need COCO-style captions
- Want concise descriptions
- Balanced speed and quality
- Compatibility with COCO annotations

### Choose ViT-GPT2 if:
- Want creative descriptions
- Need fast processing
- Low memory footprint
- GPT-2 style language

## Command-Line Options

### simple_image_to_text.py

```
--image PATH          Input image path or URL (required)
--model NAME          Model name (default: Salesforce/blip-image-captioning-large)
--max-length INT      Max caption length in tokens (default: 50)
--num-beams INT       Beam search beams (default: 5)
--max-size INT        Max image dimension (default: 1024)
--multiple            Generate multiple captions
--num-captions INT    Number of captions (default: 3)
```

### multi_gpu_image_to_text.py

```
--image PATH          Input image path or URL (required)
--model NAME          Model identifier (default: blip-large)
--custom-model NAME   Custom HuggingFace model
--max-length INT      Max caption length (default: 50)
--num-beams INT       Beam search beams (default: 5)
--max-size INT        Max image dimension (default: 1024)
--multiple            Generate multiple captions
--num-captions INT    Number of captions (default: 3)
--no-multi-gpu        Disable multi-GPU mode
--save-results        Save results to JSON
--results-json PATH   JSON output path
--list-models         List available models
```

### batch_image_to_text.py

```
--input-dir DIR       Input directory with images
--images PATH [...]   List of image paths
--model NAME          Model name (default: Salesforce/blip-image-captioning-large)
--output-dir DIR      Output directory (default: batch_captions)
--max-length INT      Max caption length (default: 50)
--num-beams INT       Beam search beams (default: 5)
--max-size INT        Max image dimension (default: 1024)
--no-json            Don't save JSON results
--no-multi-gpu       Disable multi-GPU mode
```

## Performance Tips

### Memory Optimization

1. **Use smaller models**:
```bash
python multi_gpu_image_to_text.py --image photo.jpg --model blip-base
```

2. **Reduce image size**:
```bash
python simple_image_to_text.py --image photo.jpg --max-size 512
```

3. **Reduce max caption length**:
```bash
python simple_image_to_text.py --image photo.jpg --max-length 30
```

### Speed Optimization

1. **Use BLIP Base for fastest results**:
```bash
python multi_gpu_image_to_text.py --image photo.jpg --model blip-base
```

2. **Reduce beam search**:
```bash
python simple_image_to_text.py --image photo.jpg --num-beams 3
```

3. **Enable multi-GPU for batch**:
```bash
python batch_image_to_text.py --input-dir ./images  # Multi-GPU by default
```

### Quality Optimization

1. **Use BLIP-2 for best quality**:
```bash
python multi_gpu_image_to_text.py --image photo.jpg --model blip2-flan-t5-xl
```

2. **Increase beam search**:
```bash
python simple_image_to_text.py --image photo.jpg --num-beams 10
```

3. **Increase max length for detailed captions**:
```bash
python simple_image_to_text.py --image photo.jpg --max-length 100
```

## Troubleshooting

### Out of Memory Error

**Problem**: CUDA out of memory
**Solutions**:
1. Use smaller model: `--model blip-base`
2. Reduce image size: `--max-size 512`
3. Reduce max length: `--max-length 30`
4. Disable multi-GPU: `--no-multi-gpu`
5. Restart Python kernel

### Poor Caption Quality

**Problem**: Captions don't match image or are too generic
**Solutions**:
1. Use better model: `--model blip2-opt-2.7b` or `--model blip2-flan-t5-xl`
2. Increase beam search: `--num-beams 10`
3. Increase max length: `--max-length 75`
4. Generate multiple captions: `--multiple --num-captions 5`
5. Ensure image is clear and well-lit

### Slow Processing

**Problem**: Captioning takes too long
**Solutions**:
1. Use faster model: `--model blip-base` or `--model vit-gpt2`
2. Reduce beam search: `--num-beams 3`
3. Reduce image size: `--max-size 640`
4. Reduce max length: `--max-length 30`

### Model Download Issues

**Problem**: Model fails to download
**Solutions**:
```bash
# Pre-download model
python -c "from transformers import BlipProcessor, BlipForConditionalGeneration; BlipForConditionalGeneration.from_pretrained('Salesforce/blip-image-captioning-large')"

# Check internet connection
# Check HuggingFace Hub status
# Try different model
```

### Processor Warnings

**Problem**: `Using a slow image processor as use_fast is unset...`
**Solution**: This warning is harmless and can be ignored.

**Problem**: `404 Client Error... additional_chat_templates does not exist`
**Solution**: This is a known issue with transformers v4.47+ trying to check for chat templates in BLIP models. The scripts include a global monkey patch at the module level that replaces the `list_repo_templates` function:

```python
# At the top of each script, after imports
import transformers.utils.hub as hub_utils
_original_list_repo_templates = hub_utils.list_repo_templates

def _patched_list_repo_templates(*args, **kwargs):
    """Return empty list to avoid 404 errors on chat templates"""
    return []

# Apply the patch globally
hub_utils.list_repo_templates = _patched_list_repo_templates
```

This workaround is safe and doesn't affect model functionality - it simply prevents the library from looking for chat templates that don't exist in BLIP models. The patch is applied once at import time and remains active for the entire script execution.

### Import Errors

**Problem**: `ModuleNotFoundError`
**Solutions**:
```bash
# Reinstall dependencies
pip install -r requirements.txt --upgrade

# Verify installations
python -c "import torch; print(torch.__version__)"
python -c "import transformers; print(transformers.__version__)"
```

## GPU Requirements

### Minimum

- 4GB VRAM (e.g., GTX 1050 Ti, RTX 2060)
- CUDA 11.0+
- Model: blip-base, vit-gpt2
- Max length: 30-50 tokens

### Recommended

- 6GB+ VRAM (e.g., RTX 2060, RTX 3060)
- CUDA 11.8+
- Model: blip-large, git-large
- Max length: 50-75 tokens

### Optimal

- 12GB+ VRAM (e.g., RTX 3080, RTX 4070)
- CUDA 12.0+
- Model: blip2-opt-2.7b, blip2-flan-t5-xl
- Max length: 75-100 tokens

### CPU Captioning

CPU captioning is possible but slow (10-20x slower than GPU):
- Use smaller models (blip-base, vit-gpt2)
- Reduce max length (30-40 tokens)
- Reduce beam search (3 beams)
- Expect 5-30 seconds per image

## Caption Examples

### Nature/Landscape

**Input**: Mountain landscape photo

**BLIP Large**: 
- "a beautiful mountain landscape with snow-covered peaks and a clear blue sky"

**BLIP-2 OPT 2.7B**:
- "a breathtaking view of snow-capped mountains under a clear blue sky with wispy white clouds"

### People/Portraits

**Input**: Person portrait

**BLIP Large**:
- "a woman wearing a red dress standing in front of a white background"

**BLIP-2 Flan-T5-XL**:
- "a young woman with long brown hair wearing a red dress and smiling at the camera"

### Animals

**Input**: Cat photo

**BLIP Large**:
- "a cat sitting on a couch looking at the camera"

**GIT Large**:
- "a cat is sitting on a couch"

### Urban Scenes

**Input**: City street

**BLIP Large**:
- "a busy city street with cars and buildings in the background"

**BLIP-2 OPT 2.7B**:
- "a bustling city street scene with modern skyscrapers, moving vehicles, and pedestrians walking on the sidewalk"

## Parameters Explained

### max_length (20-100)
- **20-30**: Short, concise captions
- **40-50**: Standard length (recommended)
- **75-100**: Detailed descriptions
- Longer = more detail but slower

### num_beams (1-10)
- **1**: Greedy decoding, fastest
- **3-5**: Good balance (recommended)
- **8-10**: Best quality but slower
- More beams = better quality but slower

### num_captions (1-10)
- **1**: Single best caption
- **3-5**: Multiple diverse options
- **10+**: Many variations
- More captions = longer processing

## Use Cases

### Photo Organization

```bash
python batch_image_to_text.py \
  --input-dir ~/Pictures \
  --output-dir ~/Pictures/captions \
  --model blip-large
```

Automatically caption your photo library for better search and organization.

### Accessibility

```bash
python simple_image_to_text.py \
  --image website_image.jpg \
  --model blip2-opt-2.7b \
  --max-length 75
```

Generate alt text for web images to improve accessibility.

### Content Moderation

```bash
python batch_image_to_text.py \
  --input-dir uploads/ \
  --model blip-base  # Fast processing
```

Quickly generate captions to understand user-uploaded content.

### Social Media

```bash
python simple_image_to_text.py \
  --image post.jpg \
  --multiple \
  --num-captions 5
```

Generate multiple caption options for social media posts.

### Research & Analysis

```bash
python batch_image_to_text.py \
  --input-dir dataset/ \
  --model blip2-flan-t5-xl  # Best quality
  --max-length 100
```

Generate detailed descriptions for image datasets.

## Comparison with Other Tasks

| Task | Input | Output | Use Case |
|------|-------|--------|----------|
| **Image-to-Text** | Image | Text caption | Describe what's in image |
| Text-to-Image | Text | Image | Generate image from description |
| Image Classification | Image | Label | Categorize image |
| Object Detection | Image | Bounding boxes + labels | Locate objects |
| Image Segmentation | Image | Pixel masks | Separate regions |

## Performance Benchmarks

Approximate captioning times on NVIDIA RTX 3060 (12GB):

| Model | Time | Caption Length | Quality |
|-------|------|----------------|---------|
| BLIP Base | ~0.15s | 8-12 words | Good |
| BLIP Large | ~0.25s | 10-15 words | High |
| BLIP-2 OPT 2.7B | ~0.8s | 15-25 words | Excellent |
| BLIP-2 Flan-T5-XL | ~1.2s | 15-30 words | Excellent |
| GIT Large | ~0.3s | 8-12 words | High |
| ViT-GPT2 | ~0.2s | 10-15 words | Good |

## License

This pipeline uses models and code from:
- HuggingFace Transformers (Apache 2.0)
- PyTorch (BSD)
- BLIP (BSD-3-Clause)
- BLIP-2 (BSD-3-Clause)
- GIT (MIT)

**Important**: Check individual model licenses on HuggingFace for specific usage terms.

## Citation

If you use BLIP models:
```bibtex
@inproceedings{li2022blip,
  title={BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation},
  author={Li, Junnan and Li, Dongxu and Xiong, Caiming and Hoi, Steven},
  booktitle={ICML},
  year={2022}
}
```

If you use BLIP-2 models:
```bibtex
@article{li2023blip2,
  title={BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models},
  author={Li, Junnan and Li, Dongxu and Savarese, Silvio and Hoi, Steven},
  journal={arXiv preprint arXiv:2301.12597},
  year={2023}
}
```

If you use GIT models:
```bibtex
@inproceedings{wang2022git,
  title={GIT: A Generative Image-to-text Transformer for Vision and Language},
  author={Wang, Jianfeng and Yang, Zhengyuan and Hu, Xiaowei and Li, Linjie and Lin, Kevin and Gan, Zhe and Liu, Zicheng and Liu, Ce and Wang, Lijuan},
  booktitle={TMLR},
  year={2022}
}
```

## Support

For issues or questions:
- Check TROUBLESHOOTING section above
- Review HuggingFace model cards
- Check Transformers documentation: https://huggingface.co/docs/transformers
- Verify CUDA and PyTorch compatibility

## Next Steps

After image captioning, you might want to:
1. **Visual Question Answering (VQA)**: Ask questions about images
2. **Image-Text Retrieval**: Find images matching text queries
3. **Dense Captioning**: Generate captions for regions in images
4. **Video Captioning**: Caption video content
5. **Multi-Modal Search**: Search images using text descriptions

---

**Ready to caption images?** Start with the Quick Start section above! 📝
