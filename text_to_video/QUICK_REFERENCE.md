# 🎬 Quick Reference Card

## 🚀 One-Line Commands

### Check Setup
```powershell
python test_installation.py
```

### Check GPUs
```powershell
python multi_gpu_inference.py --info-only
```

### Generate Video (Simple)
```powershell
python simple_inference.py
```

### Generate Video (Custom Prompt)
```powershell
python text_to_video.py --prompt "Your prompt here"
```

### Multi-GPU Generation
```powershell
python multi_gpu_inference.py --prompt "Your prompt"
```

### High Quality
```powershell
python text_to_video.py --model zeroscope --prompt "Your prompt" --steps 50
```

### Low Memory
```powershell
python text_to_video.py --prompt "Your prompt" --height 128 --width 128 --num-frames 8
```

### Anime Style
```powershell
python text_to_video.py --model animov --prompt "Your prompt"
```

### Compare Models
```powershell
python compare_models.py
```

## 🔧 Quick Fixes

### Fix NumPy Error
```powershell
python -m pip uninstall numpy -y; python -m pip install "numpy<2.0.0"
```

### Check GPU Memory
```powershell
nvidia-smi
```

### Clear GPU Cache
```python
import torch
torch.cuda.empty_cache()
```

## 📊 Model Quick Reference

| Model Name | Command Flag | Best For |
|------------|-------------|----------|
| ModelScope | (default) | Quick tests, learning |
| Zeroscope | `--model zeroscope` | General use, better quality |
| Zeroscope XL | `--model zeroscope-xl` | Max quality, needs 12GB+ |
| Animov | `--model animov` | Anime style videos |

## 🎯 Common Parameters

| Parameter | Flag | Default | Range |
|-----------|------|---------|-------|
| Prompt | `--prompt` | Required | Any text |
| Frames | `--num-frames` | 16 | 8-48 |
| Height | `--height` | 256 | 128-1024 |
| Width | `--width` | 256 | 128-1024 |
| Steps | `--steps` | 25 | 15-100 |
| Guidance | `--guidance` | 9.0 | 5.0-15.0 |
| Output | `--output` | output.mp4 | Any .mp4 |

## 💡 Quick Tips

### Start Small
```powershell
# Test first
python text_to_video.py --prompt "test" --height 128 --width 128 --num-frames 8
```

### Then Scale Up
```powershell
# Full quality
python text_to_video.py --prompt "final" --height 512 --width 512 --num-frames 24 --steps 50
```

### Save Memory
- Lower resolution: `--height 128 --width 128`
- Fewer frames: `--num-frames 8`
- Fewer steps: `--steps 15`
- Use ModelScope model (smallest)

### Better Quality
- Higher resolution: `--height 512 --width 512`
- More frames: `--num-frames 32`
- More steps: `--steps 50`
- Use Zeroscope model

## 🎮 Multi-GPU Cheat Sheet

### Auto Multi-GPU (Easiest)
```powershell
python multi_gpu_inference.py --prompt "Your prompt"
```

### Force Single GPU
```powershell
python multi_gpu_inference.py --prompt "Your prompt" --no-multi-gpu
```

### High-Res Multi-GPU
```powershell
python multi_gpu_inference.py --prompt "Your prompt" --height 1024 --width 1024 --num-frames 32 --steps 50
```

## 📝 Example Prompts

### Good Prompts
- ✅ "A golden retriever playing in a sunny garden with flowers"
- ✅ "Ocean waves crashing on a beach at sunset with seagulls"
- ✅ "A spaceship flying through a colorful nebula with stars"

### Less Effective
- ❌ "Dog" (too short)
- ❌ "Something cool" (too vague)
- ❌ "A detailed, photorealistic..." (too many adjectives)

### Tips for Better Prompts
- Be specific but concise
- Include action/movement
- Mention setting/environment
- Add time of day/lighting
- 10-20 words is ideal

## 🐛 Error Quick Fixes

| Error | Fix |
|-------|-----|
| NumPy version | `pip install "numpy<2.0.0"` |
| CUDA OOM | Reduce resolution/frames |
| Model not found | Use ModelScope or Zeroscope |
| Slow generation | Use multi-GPU script |
| Import error | `pip install -r requirements.txt` |

## 📚 Documentation Map

| Need | Read |
|------|------|
| Quick start | `QUICKSTART.md` |
| Multi-GPU | `MULTI_GPU_GUIDE.md` |
| Problems | `TROUBLESHOOTING.md` |
| Full docs | `README.md` |
| Overview | `SUMMARY.md` |
| This! | `QUICK_REFERENCE.md` |

## ⏱️ Typical Generation Times

| Resolution | Frames | GPU | Time |
|-----------|--------|-----|------|
| 128x128 | 8 | Single | 30s |
| 256x256 | 16 | Single | 2-3 min |
| 512x512 | 24 | Single | 8-10 min |
| 256x256 | 16 | Dual | 1.5 min |
| 512x512 | 24 | Dual | 5 min |
| 1024x1024 | 32 | Quad | 15 min |

## 🎓 Learning Sequence

1. ✅ `python test_installation.py`
2. ✅ `python simple_inference.py`
3. ✅ `python text_to_video.py --prompt "test"`
4. ✅ `python multi_gpu_inference.py --info-only`
5. ✅ `python multi_gpu_inference.py --prompt "test"`
6. ✅ Experiment with parameters
7. ✅ Try different models
8. ✅ Create your masterpiece!

---

**Print this and keep it handy!** 📄
