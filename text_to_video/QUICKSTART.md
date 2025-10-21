# Quick Start Guide

## 🚀 Fastest Way to Generate Your First Video

### Step 1: Run the Simple Script
```powershell
python simple_inference.py
```

This will generate `sunset_video.mp4` with a default beach sunset scene.

---

## 🎬 Generate Your Own Video

### Option A: Edit simple_inference.py

Open `simple_inference.py` and change line 73:
```python
prompt = "Your custom prompt here"
```

Then run:
```powershell
python simple_inference.py
```

### Option B: Use the CLI Tool

```powershell
python text_to_video.py --prompt "A cat playing with a ball of yarn"
```

---

## 📊 Available Models Comparison

| Model | Resolution | Quality | Speed | VRAM | Best For |
|-------|-----------|---------|-------|------|----------|
| **ModelScope** | 256x256 | Good | Fast | ~6GB | Quick tests, learning |
| **Zeroscope 576w** | 576x576 | Better | Medium | ~8GB | General use, landscapes |
| **Zeroscope XL** | 1024x1024 | Best | Slow | ~12GB+ | Final productions |
| **Animov** | 256x256 | Good | Fast | ~6GB | Anime style content |

---

## 💡 Example Prompts

### Nature & Landscapes
```
"A beautiful mountain lake at sunrise with mist rising from the water"
"Ocean waves crashing on a rocky beach during golden hour"
"A forest path with sunlight filtering through the trees"
"Northern lights dancing in the night sky over snowy mountains"
```

### Animals
```
"A golden retriever puppy playing in a sunny garden"
"A colorful butterfly landing on a flower"
"A majestic eagle soaring through clouds"
"Koi fish swimming gracefully in a pond"
```

### Urban & Architecture
```
"A bustling city street at night with neon lights"
"A modern glass building reflecting clouds"
"A vintage train station with steam locomotives"
"A cozy coffee shop with warm lighting"
```

### Space & Fantasy
```
"A spaceship flying through a colorful nebula"
"Planets orbiting in a star system"
"A magical forest with glowing mushrooms"
"A dragon flying over medieval castle"
```

### Anime (use with --model animov)
```
"An anime character running through cherry blossoms"
"A magical girl transformation sequence"
"A samurai walking through a bamboo forest"
"An anime-style city street in the rain at night"
```

---

## ⚡ Quick Commands

### Generate with default settings
```powershell
python text_to_video.py --prompt "Your prompt"
```

### Higher quality (Zeroscope)
```powershell
python text_to_video.py --model zeroscope --prompt "Your prompt"
```

### Faster generation (fewer steps)
```powershell
python text_to_video.py --prompt "Your prompt" --steps 15
```

### Longer video (more frames)
```powershell
python text_to_video.py --prompt "Your prompt" --num-frames 32
```

### Lower memory usage
```powershell
python text_to_video.py --prompt "Your prompt" --height 128 --width 128 --num-frames 8
```

---

## 🔧 Troubleshooting Quick Fixes

### Out of Memory Error
```powershell
# Reduce resolution and frames
python text_to_video.py --prompt "Your prompt" --height 128 --width 128 --num-frames 8
```

### NumPy Error
```powershell
python -m pip uninstall numpy -y
python -m pip install "numpy<2.0.0"
```

### Model Download Slow
Just wait - first download takes 5-15 minutes depending on your internet speed. The model will be cached for future use.

### Check if Everything Works
```powershell
python test_installation.py
```

---

## 📁 Output Files

Videos are saved as MP4 files:
- Default: `output.mp4`
- Custom: use `--output myname.mp4`
- Comparison mode: saved in `comparison/` folder

---

## 🎯 Recommended Settings by Use Case

### Quick Test (Low VRAM)
```powershell
python text_to_video.py --prompt "Your prompt" --height 128 --width 128 --num-frames 8 --steps 15
```

### Balanced (Recommended)
```powershell
python text_to_video.py --prompt "Your prompt"
# Uses default: 256x256, 16 frames, 25 steps
```

### High Quality
```powershell
python text_to_video.py --model zeroscope --prompt "Your prompt" --steps 50
```

### Maximum Quality (Requires powerful GPU)
```powershell
python text_to_video.py --model zeroscope-xl --prompt "Your prompt" --steps 50
```

---

## ❓ Common Questions

**Q: How long does generation take?**
A: 2-10 minutes depending on settings and GPU. ModelScope at 256x256 takes ~2-3 minutes on a modern GPU.

**Q: Can I run without GPU?**
A: Yes, but it will be very slow (30+ minutes). Add `--device cpu` to any command.

**Q: Where are models downloaded?**
A: To your HuggingFace cache: `~/.cache/huggingface/` (Linux/Mac) or `C:\Users\YourName\.cache\huggingface\` (Windows)

**Q: How much disk space needed?**
A: Each model is 2-6GB. ModelScope is ~3.4GB.

**Q: Can I generate multiple videos?**
A: Yes! Use `batch_inference.py` or run commands multiple times with different prompts.

---

## 🎓 Next Steps

1. ✅ Generate your first video with the simple script
2. ✅ Try different prompts with `text_to_video.py`
3. ✅ Compare models with `compare_models.py`
4. ✅ Experiment with different settings (frames, resolution, steps)
5. ✅ Share your creations!

Need help? Check `TROUBLESHOOTING.md` for detailed solutions.
