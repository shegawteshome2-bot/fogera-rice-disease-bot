# Fogera and Woreta Rice Disease Detector Bot

Debre Tabor University — ITec4121 Artificial Intelligence (Group Project).
Telegram bot that classifies rice leaf images into Bacterial Leaf Blight, Brown Spot, Healthy Rice Leaf, and Rice Blast using MobileNetV2 transfer learning, with Amharic text and voice advice (`edge-tts`).

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Download `rice_mobilenetv2.h5` from Google Drive and place it in the project folder (or set `MODEL_PATH`).
3. Set `BOT_TOKEN` in your environment variables (never commit a real token).
4. Run: `python bot.py`
