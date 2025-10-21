# 🎬 Image-to-Video Quick Start

## 🚀 Fastest Way to Animate Your Image

### Step 1: Check Your Setup
```powershell
python image_to_video_multi_gpu.py --info-only
```

### Step 2: Generate Your First Video
```powershell
python simple_image_to_video.py --image your_photo.jpg
```

Done! Check `output_video.mp4` 🎉

---

## 📝 Common Commands

### Basic Usage
```powershell
# Animate a photo
python simple_image_to_video.py --image photo.jpg --output video.mp4
```

### More Motion
```powershell
python simple_image_to_video.py --image photo.jpg --motion 180
```

### Subtle Motion
```powershell
python simple_image_to_video.py --image photo.jpg --motion 80
```

### Longer Video
```powershell
python simple_image_to_video.py --image photo.jpg --frames 25
```

---

## 🎯 Advanced: Text-Guided Generation

### With Specific Actions
```powershell
python image_to_video_multi_gpu.py --image person.jpg --model i2vgen-xl --prompt "person waving hand"
```

### Camera Movements
```powershell
python image_to_video_multi_gpu.py --image landscape.jpg --model i2vgen-xl --prompt "camera panning slowly right"
```

---

## 📊 Motion Strength Guide

| Value | Effect | Example |
|-------|--------|---------|
| 50 | Very subtle | Breathing, blinking |
| 100 | Gentle | Slight head turn |
| 127 | **Default** | Natural movement |
| 150 | Moderate | Walking, gestures |
| 200 | Strong | Running, dancing |

---

## 🎨 Model Comparison

### Stable Video Diffusion (Default)
- ✅ No prompt needed
- ✅ Natural animations
- ✅ Fast (3-5 min)
- 💾 6-8GB VRAM

**Use for:** Portraits, landscapes, general animation

### I2VGen-XL (Text-Guided)
- ✅ Control with text
- ✅ Specific actions
- ⏱️ Slower (5-7 min)
- 💾 10-12GB VRAM

**Use for:** Directed animations, specific movements

---

## 📁 Batch Processing

### Multiple Images
```powershell
python batch_image_to_video.py --images photo1.jpg photo2.jpg photo3.jpg
```

### With Prompts
```powershell
python batch_image_to_video.py --images img1.jpg img2.jpg --prompts "dancing" "jumping" --text-guided --model ali-vilab/i2vgen-xl
```

---

## 💡 Pro Tips

### 1. Best Input Images
- ✅ High resolution (1024x1024+)
- ✅ Good lighting
- ✅ Centered subject
- ✅ Clear, sharp focus

### 2. Memory Saving
```powershell
# For systems with limited VRAM
python image_to_video_multi_gpu.py --image photo.jpg --decode-chunk-size 4 --num-frames 14
```

### 3. Quality vs Speed
```powershell
# Fast (2-3 min)
python simple_image_to_video.py --image photo.jpg --frames 14

# Best quality (5-7 min)
python image_to_video_multi_gpu.py --image photo.jpg --frames 25 --steps 40
```

---

## 🐛 Quick Fixes

### Out of Memory?
```powershell
python image_to_video_multi_gpu.py --image photo.jpg --decode-chunk-size 4 --num-frames 14
```

### Animation Too Fast?
```powershell
python simple_image_to_video.py --image photo.jpg --motion 80
```

### Animation Too Slow?
```powershell
python simple_image_to_video.py --image photo.jpg --motion 180
```

### Model Download Slow?
Be patient! First download is ~7GB and takes 10-15 minutes. It's cached for future use.

---

## 📚 Full Documentation

For complete details, see:
- **IMAGE_TO_VIDEO_GUIDE.md** - Complete guide
- **README.md** - General documentation
- **TROUBLESHOOTING.md** - Problem solutions

---

## 🎓 Example Workflow

```powershell
# 1. Check your GPUs
python image_to_video_multi_gpu.py --info-only

# 2. Test with simple example
python simple_image_to_video.py --image test.jpg

# 3. Adjust motion if needed
python simple_image_to_video.py --image test.jpg --motion 150

# 4. Try text guidance
python image_to_video_multi_gpu.py --image test.jpg --model i2vgen-xl --prompt "person smiling"

# 5. Batch process your images
python batch_image_to_video.py --images *.jpg --output-dir my_videos
```

**Happy animating!** 🎬✨
