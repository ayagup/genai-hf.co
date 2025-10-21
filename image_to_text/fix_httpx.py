"""
Complete Fix for vit-gpt2 on Kaggle
Run this ENTIRE cell in Kaggle, then restart kernel
"""

# The solution: Update both httpx AND huggingface-hub to compatible versions
print("Installing compatible versions...")

# Install the right combination
!pip install 'httpx>=0.27.0,<0.28.0' 'huggingface-hub>=0.30.0' --quiet --upgrade

print("\n✅ Installation complete!")
print("\n" + "="*70)
print("⚠️  CRITICAL: You MUST restart your kernel now!")
print("="*70)
print("\nAfter restarting, your vit-gpt2 model should work.")
print("\nIf this still doesn't work, the issue is Kaggle-specific.")
print("In that case, please use BLIP model instead:")
print("  model_name='Salesforce/blip-image-captioning-large'")
print("="*70)

