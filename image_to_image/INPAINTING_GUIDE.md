# 🎭 Inpainting Guide (Inpaint+ and Inpaint-)

## What is Inpainting?

Inpainting allows you to **selectively modify parts of an image** while keeping other parts unchanged. This is done using a **mask** - a black and white image that tells the AI which areas to modify.

---

## 🎨 Two Modes: Inpaint+ and Inpaint-

### **Inpaint+ Mode** (Standard Inpainting)
- **White areas in mask** = Areas to MODIFY
- **Black areas in mask** = Areas to KEEP unchanged
- Use this when you want to change specific objects/regions

### **Inpaint- Mode** (Inverted Inpainting)
- **White areas in mask** = Areas to KEEP unchanged  
- **Black areas in mask** = Areas to MODIFY
- Use this when you want to preserve an object and change everything else

---

## 🚀 Quick Examples

### Example 1: Inpaint+ (Modify Center)

```python
from simple_image_to_image import ImageToImagePipeline
from PIL import Image, ImageDraw

# Create mask: white center square
img = Image.open("photo.jpg")
mask = Image.new('L', img.size, 0)  # Black background
draw = ImageDraw.Draw(mask)
w, h = img.size
draw.rectangle([w//4, h//4, 3*w//4, 3*h//4], fill=255)  # White center
mask.save("mask.png")

# Use inpainting
pipeline = ImageToImagePipeline(model_name='sd-inpaint')

result = pipeline.transform(
    image="photo.jpg",
    mask_image="mask.png",
    prompt="beautiful bouquet of flowers",
    invert_mask=False,  # inpaint+ mode
    strength=0.99,
    seed=42,
)

result[0].save("flowers_added.png")
```

**Result**: Center is replaced with flowers, surroundings stay the same.

### Example 2: Inpaint- (Keep Center)

```python
from simple_image_to_image import ImageToImagePipeline
from PIL import Image, ImageDraw

# Same mask: white center circle
img = Image.open("portrait.jpg")
mask = Image.new('L', img.size, 0)
draw = ImageDraw.Draw(mask)
w, h = img.size
center = (w//2, h//2)
radius = min(w, h) // 3
draw.ellipse([center[0]-radius, center[1]-radius,
              center[0]+radius, center[1]+radius], fill=255)
mask.save("mask_face.png")

# Use inverted inpainting
pipeline = ImageToImagePipeline(model_name='sd-inpaint')

result = pipeline.transform(
    image="portrait.jpg",
    mask_image="mask_face.png",
    prompt="fantasy forest background, magical, ethereal",
    invert_mask=True,  # inpaint- mode (INVERTED!)
    strength=0.99,
    seed=42,
)

result[0].save("background_changed.png")
```

**Result**: Face stays the same, background becomes fantasy forest.

---

## 🎯 Common Use Cases

### 1. **Object Removal** (Inpaint+)
```python
# Paint white on the object you want to remove
result = pipeline.transform(
    image="photo.jpg",
    mask_image="object_mask.png",
    prompt="empty space, natural background, seamless",
    invert_mask=False,  # Modify white area
    strength=0.99,
)
```

### 2. **Background Change** (Inpaint-)
```python
# Paint white on the subject to keep
result = pipeline.transform(
    image="portrait.jpg",
    mask_image="subject_mask.png",
    prompt="beautiful sunset beach scene",
    invert_mask=True,  # Keep white area
    strength=0.99,
)
```

### 3. **Face Replacement** (Inpaint+)
```python
# Paint white circle on face
result = pipeline.transform(
    image="person.jpg",
    mask_image="face_mask.png",
    prompt="anime character face, detailed, expressive",
    invert_mask=False,  # Replace face
    strength=0.95,
)
```

### 4. **Selective Style Transfer** (Inpaint+)
```python
# Paint white on area to stylize (e.g., sky)
result = pipeline.transform(
    image="landscape.jpg",
    mask_image="sky_mask.png",
    prompt="Van Gogh starry night sky, impressionist",
    invert_mask=False,  # Stylize sky only
    strength=0.85,
)
```

### 5. **Add Objects** (Inpaint+)
```python
# Paint white where you want to add something
result = pipeline.transform(
    image="room.jpg",
    mask_image="table_area_mask.png",
    prompt="beautiful flower vase on table, realistic",
    invert_mask=False,  # Add object
    strength=0.99,
)
```

---

## 🖌️ Creating Masks

### Method 1: Image Editor (Easiest)
1. Open your image in Paint, GIMP, Photoshop, etc.
2. Create a new layer
3. Paint WHITE on areas to modify
4. Paint BLACK on areas to keep
5. Save as PNG

### Method 2: Python (Programmatic)
```python
from PIL import Image, ImageDraw

# Load image
img = Image.open("photo.jpg")
w, h = img.size

# Create black mask
mask = Image.new('L', (w, h), 0)
draw = ImageDraw.Draw(mask)

# Draw white shapes
draw.rectangle([100, 100, 400, 400], fill=255)  # Square
draw.ellipse([500, 500, 700, 700], fill=255)    # Circle

# Save
mask.save("my_mask.png")
```

### Method 3: Use Segmentation Tool
```python
# Use a segmentation model to auto-create masks
from transformers import pipeline

segmenter = pipeline("image-segmentation")
segments = segmenter("photo.jpg")

# Extract mask for specific object (e.g., "person")
person_mask = [s['mask'] for s in segments if s['label'] == 'person'][0]
person_mask.save("person_mask.png")
```

---

## 💡 Tips for Best Results

### Mask Quality
- **Feather edges**: Use Gaussian blur for smoother transitions
  ```python
  from PIL import ImageFilter
  mask = mask.filter(ImageFilter.GaussianBlur(radius=10))
  ```
- **High contrast**: Pure white (255) and pure black (0) work best
- **Accurate boundaries**: Trace object edges carefully

### Prompt Writing
- **For removal**: "empty space, natural continuation, seamless"
- **For replacement**: Be specific about what you want
- **For backgrounds**: Describe the scene in detail
- **Always use negative prompts**: "blurry, low quality, artifacts"

### Parameters
- **Strength**: Use 0.99 for inpainting (need high strength)
- **Steps**: 50-75 for good quality
- **Guidance**: 7.5-9.0 works well
- **Seed**: Use same seed for consistency

---

## 📊 Inpaint+ vs Inpaint- Comparison

| Feature | Inpaint+ | Inpaint- |
|---------|----------|----------|
| **White in mask** | Modify this area | Keep this area |
| **Black in mask** | Keep this area | Modify this area |
| **Use when** | Changing specific objects | Preserving subject, changing surroundings |
| **Examples** | Add flowers, remove object | Change background, change clothing |
| **Typical prompt** | What to add/replace | What surrounding should be |

---

## 🔧 Advanced Techniques

### Feathered Masks (Smooth Blending)
```python
from PIL import ImageFilter

# Create hard-edge mask
mask = create_mask()

# Feather the edges
mask = mask.filter(ImageFilter.GaussianBlur(radius=20))

# Use for seamless blending
result = pipeline.transform(
    image="photo.jpg",
    mask_image=mask,
    prompt="your prompt",
    strength=0.99,
)
```

### Gradient Masks (Gradual Transition)
```python
import numpy as np
from PIL import Image

# Create gradient mask (left to right)
w, h = 1024, 1024
gradient = np.linspace(0, 255, w, dtype=np.uint8)
mask_array = np.tile(gradient, (h, 1))
mask = Image.fromarray(mask_array, mode='L')

# Gradually transition from original to modified
result = pipeline.transform(
    image="photo.jpg",
    mask_image=mask,
    prompt="sunset colors, warm tones",
    strength=0.85,
)
```

### Multi-Object Masks
```python
# Create mask with multiple regions
mask = Image.new('L', img.size, 0)
draw = ImageDraw.Draw(mask)

# Paint multiple white areas
draw.rectangle([100, 100, 300, 300], fill=255)  # Object 1
draw.ellipse([500, 500, 700, 700], fill=255)    # Object 2
draw.polygon([(800, 200), (900, 400), (850, 500)], fill=255)  # Object 3

# All white areas will be modified
```

---

## 🆘 Troubleshooting

### "Mask required for inpainting models"
```python
# You must provide mask_image for sd-inpaint models
result = pipeline.transform(
    image="photo.jpg",
    mask_image="mask.png",  # ← Required!
    prompt="your prompt",
)
```

### Mask not working / wrong area changed
```python
# Check your mask:
mask = Image.open("mask.png")
mask.show()  # View it

# Ensure: white=modify, black=keep (for inpaint+)
# If backwards, use invert_mask=True
```

### Rough/jagged edges
```python
# Feather the mask
from PIL import ImageFilter
mask = mask.filter(ImageFilter.GaussianBlur(radius=15))
```

### Not blending well with original
```python
# Use stronger feathering
mask = mask.filter(ImageFilter.GaussianBlur(radius=30))

# Increase inference steps
num_inference_steps=75

# Better prompt
prompt = "seamless, natural, matching style and lighting"
```

---

## 📚 Complete Example Script

```python
"""Complete inpainting workflow"""

from simple_image_to_image import ImageToImagePipeline
from PIL import Image, ImageDraw, ImageFilter

# 1. Load image
image_path = "portrait.jpg"
img = Image.open(image_path)
w, h = img.size

# 2. Create mask (white face circle)
mask = Image.new('L', (w, h), 0)
draw = ImageDraw.Draw(mask)
center_x, center_y = w // 2, h // 2
radius = min(w, h) // 3
draw.ellipse(
    [center_x - radius, center_y - radius,
     center_x + radius, center_y + radius],
    fill=255
)

# 3. Feather edges for smooth blending
mask = mask.filter(ImageFilter.GaussianBlur(radius=15))
mask.save("face_mask_feathered.png")

# 4. Load inpainting pipeline
pipeline = ImageToImagePipeline(model_name='sd-inpaint')

# 5. Inpaint- mode: Keep face, change background
result = pipeline.transform(
    image=image_path,
    mask_image=mask,
    prompt="beautiful fantasy forest background, magical lighting, bokeh, professional",
    negative_prompt="blurry, low quality, distorted, ugly",
    strength=0.99,
    guidance_scale=7.5,
    num_inference_steps=75,
    invert_mask=True,  # Keep white area (face)
    seed=42,
)

# 6. Save result
result[0].save("portrait_new_background.png")
print("✅ Done!")
```

---

## 🎓 Learn More

- See [inpaint_hires_examples.py](inpaint_hires_examples.py) for 10 detailed examples
- Check [README.md](README.md) for full documentation
- Run: `python inpaint_hires_examples.py` to see all examples

---

**Happy Inpainting! 🎨✨**
