import os
import io
import asyncio
import threading
from collections import Counter
from http.server import HTTPServer, BaseHTTPRequestHandler
import numpy as np
from PIL import Image
import telebot
from telebot import types
import edge_tts
import tensorflow as tf


class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"OK")

    def log_message(self, format, *args):
        pass


port = int(os.environ.get("PORT", 10000))
threading.Thread(
    target=lambda: HTTPServer(("0.0.0.0", port), HealthHandler).serve_forever(),
    daemon=True,
).start()
print(f"Health server listening on port {port}", flush=True)

BOT_TOKEN = os.environ["BOT_TOKEN"].strip()
model_path = os.environ.get("MODEL_PATH", "rice_mobilenetv2.h5")
print(f"Loading model from {model_path}...", flush=True)
model = tf.keras.models.load_model(model_path)
bot = telebot.TeleBot(BOT_TOKEN)

user_history = {}

class_labels = {
    0: "ባክቴሪያል ሊፍ ብላይት (Bacterial Leaf Blight)",
    1: "ብራውን ስፖት (Brown Spot)",
    2: "ጤናማ የሩዝ ቅጠል (Healthy Rice Leaf)",
    3: "ራይስ ብላስት (Rice Blast)",
}

disease_info = {
    0: {
        "text": (
            "🦠 *የተገኘው ውጤት፦ ባክቴሪያል ሊፍ ብላይት (Bacterial Leaf Blight)*\n\n"
            "📋 *የመከላከያ እና የእርምጃ ምክር፦*\n"
            "• በሽታው የታየባቸውን ቅጠሎች ከማሳው ላይ በጥንቃቄ ያስወግዱ።\n"
            "• ከመጠን ያለፈ የናይትሮጅን (ዩሪያ) ማዳበሪያ አጠቃቀምን ይቀንሱ።\n"
            "• በማሳው ውስጥ የውሃ መተኛት እንዳይኖር ያድርጉ።\n\n"
            "⚠️ _ማሳሰቢያ፦ ይህ መረጃ ለግንዛቤ የሚረዳ ነው። ማንኛውንም ኬሚካል ከመጠቀምዎ በፊት የአካባቢዎን የግብርና ልማት ባለሙያ (DA) ያማክሩ።_"
        ),
        "voice": "የተገኘው ውጤት ባክቴሪያል ሊፍ ብላይት የተባለ የሩዝ በሽታ ነው። በሽታው የታየባቸውን ቅጠሎች ከማሳው ላይ ያስወግዱ። ከመጠን ያለፈ የዩሪያ ማዳበሪያ አጠቃቀምን ይቀንሱ፣ እንዲሁም በማሳው ውስጥ ውሃ እንዳይተኛ ያድርጉ። ኬሚካል ከመጠቀምዎ በፊት የአካባቢዎን የግብርና ልማት ባለሙያ ያማክሩ።",
    },
    1: {
        "text": (
            "🍂 *የተገኘው ውጤት፦ ብራውን ስፖት (Brown Spot)*\n\n"
            "📋 *የመከላከያ እና የእርምጃ ምክር፦*\n"
            "• የተመጣጠነ ማዳበሪያ (በተለይ ፖታሺየም እና ፎስፈረስ) ይጠቀሙ።\n"
            "• የዘር ወቅትን ጠብቆ መዝራት እና ማሳውን ከአረም ማጽዳት ያስፈልጋል።\n"
            "• ለቀጣይ ወቅት ከበሽታ ነጻ የሆነ ምርጥ ዘር ይጠቀሙ።\n\n"
            "⚠️ _ማሳሰቢያ፦ ይህ መረጃ ለግንዛቤ የሚረዳ ነው። ማንኛውንም ኬሚካል ከመጠቀምዎ በፊት የአካባቢዎን የግብርና ልማት ባለሙያ (DA) ያማክሩ።_"
        ),
        "voice": "የተገኘው ውጤት ብራውን ስፖት የተባለ የሩዝ በሽታ ነው። የተመጣጠነ ማዳበሪያ በተለይም ፖታሺየም እና ፎስፈረስ ይጠቀሙ። ማሳውን ከአረም ያጽዱ፣ ለቀጣይ ወቅትም ከበሽታ ነጻ የሆነ ምርጥ ዘር ይጠቀሙ። ኬሚካል ከመጠቀምዎ በፊት የግብርና ባለሙያ ያማክሩ።",
    },
    2: {
        "text": (
            "✅ *የተገኘው ውጤት፦ ጤናማ የሩዝ ቅጠል (Healthy Rice Leaf)*\n\n"
            "📋 *ምክር፦*\n"
            "• የሩዝ ሰብልዎ ጤናማ ይመስላል! አሁን ያለዎትን የውሃ፣ የአረም እና የማዳበሪያ እንክብካቤ አጠናክረው ይቀጥሉ።\n"
            "• ማሳዎን በየጊዜው መከታተልዎን አይርሱ።"
        ),
        "voice": "እንኳን ደስ አለዎት! የሩዝ ሰብልዎ ጤናማ ይመስላል። አሁን ያለዎትን የውሃ፣ የአረም እና የማዳበሪያ እንክብካቤ አጠናክረው ይቀጥሉ።",
    },
    3: {
        "text": (
            "🔥 *የተገኘው ውጤት፦ ራይስ ብላስት (Rice Blast)*\n\n"
            "📋 *የመከላከያ እና የእርምጃ ምክር፦*\n"
            "• የተጠቁ የሩዝ ቅጠሎችን እና ተረፈ ምርቶችን በማቃጠል ወይም በመቅበር ያስወግዱ።\n"
            "• ከመጠን ያለፈ ዩሪያ ማዳበሪያ አይጠቀሙ፤ ማሳው እንዳይደርቅ በቂ ውሃ ይኑረው።\n\n"
            "⚠️ _ማሳሰቢያ፦ ይህ መረጃ ለግንዛቤ የሚረዳ ነው። ማንኛውንም ጸረ-ፈንገስ ኬሚካል ከመጠቀምዎ በፊት የአካባቢዎን የግብርና ልማት ባለሙያ (DA) ያማክሩ።_"
        ),
        "voice": "የተገኘው ውጤት ራይስ ብላስት የተባለ አደገኛ የሩዝ በሽታ ነው። የተጠቁ ቅጠሎችን እና ተረፈ ምርቶችን በማቃጠል ወይም በመቅበር ያስወግዱ። ከመጠን ያለፈ ዩሪያ ማዳበሪያ አይጠቀሙ፣ ማሳውም እንዳይደርቅ በቂ ውሃ ይኑረው። ጸረ ፈንገስ ኬሚካል ከመጠቀምዎ በፊት የግብርና ባለሙያ ያማክሩ።",
    },
}


async def text_to_amharic_speech(text, output_file="advice.mp3"):
    communicate = edge_tts.Communicate(text, "am-ET-MekdesNeural")
    await communicate.save(output_file)


def send_amharic_voice(chat_id, text, caption=None):
    try:
        filename = f"advice_{chat_id}.mp3"
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(text_to_amharic_speech(text, filename))
        finally:
            loop.close()
        with open(filename, "rb") as audio:
            bot.send_voice(chat_id, audio, caption=caption)
    except Exception as e:
        print("Voice error:", e, flush=True)


def is_plant_leaf(img):
    img_np = np.array(img, dtype=np.float32)
    R, G, B = img_np[:, :, 0], img_np[:, :, 1], img_np[:, :, 2]
    green_leaf = (G > R * 0.92) & (G > B * 1.18) & (G > 40) & (G < 235)
    yellow_spot = (R > B * 1.35) & (G > B * 1.25) & (R > 60)
    plant_pixels = green_leaf | yellow_spot
    too_blue = np.mean(B > G * 1.05) > 0.25
    return (np.mean(plant_pixels) > 0.30) and (not too_blue)


def main_menu():
    markup = types.ReplyKeyboardMarkup(resize_keyboard=True)
    markup.add(
        types.KeyboardButton("📸 አጠቃቀም መመሪያ"),
        types.KeyboardButton("🌾 የሩዝ በሽታዎች መረጃ"),
    )
    markup.add(
        types.KeyboardButton("📊 የምርመራ ታሪኬ"),
        types.KeyboardButton("📞 የግብርና ባለሙያ (DA) እርዳታ"),
    )
    return markup


@bot.message_handler(commands=["start", "help"])
def send_welcome(message):
    welcome_text = (
        "🌾 *እንኳን ወደ ፎገራ እና ወረታ የሩዝ በሽታ መለያ ቦት በደህና መጡ!*\n\n"
        "የሩዝ ቅጠሉን በግልጽ ፎቶ አንስተው ይላኩልኝ፤ በሽታውን ለይቼ የመከላከያ ምክር *በጽሑፍ እና በአማርኛ ድምጽ* እሰጥዎታለሁ።"
    )
    bot.reply_to(message, welcome_text, parse_mode="Markdown", reply_markup=main_menu())


@bot.message_handler(content_types=["text"])
def handle_text(message):
    txt = message.text.strip()
    txt_lower = txt.lower()
    user_id = message.from_user.id

    if txt == "📸 አጠቃቀም መመሪያ":
        bot.reply_to(
            message,
            "1. የታመመውን የሩዝ ቅጠል በብርሃን ቦታ በቅርበት ፎቶ ያንሱ።\n"
            "2. ፎቶውን ወደዚህ ቦት ይላኩ።\n"
            "3. ቦቱ በሰከንዶች ውስጥ በጽሑፍ እና በአማርኛ ድምጽ መፍትሄ ይሰጥዎታል።",
            reply_markup=main_menu(),
        )
    elif txt == "🌾 የሩዝ በሽታዎች መረጃ":
        bot.reply_to(
            message,
            "ይህ ቦት 3 ዋና ዋና የሩዝ በሽታዎችን ይለያል፦\n"
            "1. ባክቴሪያል ሊፍ ብላይት (Bacterial Leaf Blight)\n"
            "2. ብራውን ስፖት (Brown Spot)\n"
            "3. ራይስ ብላስት (Rice Blast)",
            reply_markup=main_menu(),
        )
    elif txt == "📊 የምርመራ ታሪኬ":
        history = user_history.get(user_id, [])
        if not history:
            bot.reply_to(
                message,
                "እስካሁን ምንም የሩዝ ቅጠል ፎቶ አልመረመሩም። ፎቶ በመላክ ይጀምሩ!",
                reply_markup=main_menu(),
            )
        else:
            counts = Counter(history)
            lines = [f"• {class_labels[k]}: *{v} ጊዜ*" for k, v in counts.items()]
            summary = (
                f"📊 *የእርስዎ የምርመራ ታሪክ (ጠቅላላ: {len(history)} ፎቶ)*\n\n"
                + "\n".join(lines)
            )
            bot.reply_to(message, summary, parse_mode="Markdown", reply_markup=main_menu())
    elif txt == "📞 የግብርና ባለሙያ (DA) እርዳታ":
        bot.reply_to(
            message,
            "📍 *የፎገራ እና ወረታ ወረዳ ግብርና ጽ/ቤት*\n"
            "ለተጨማሪ የኬሚካል እና የማሳ ምክር በአቅራቢያዎ የሚገኙ የቀበሌ የግብርና ልማት ጣቢያ ሰራተኞችን (DA) ያነጋግሩ።",
            parse_mode="Markdown",
            reply_markup=main_menu(),
        )
    elif any(k in txt_lower for k in ["ዩሪያ", "ማዳበሪያ", "urea", "fertilizer"]):
        bot.reply_to(
            message,
            "🌱 ከመጠን ያለፈ ዩሪያ (ናይትሮጅን) ማዳበሪያ ባክቴሪያል ሊፍ ብላይትን እና ራይስ ብላስትን ያባብሳል። የተመጣጠነ ፖታሺየም እና ፎስፈረስ ይጠቀሙ።",
            reply_markup=main_menu(),
        )
    elif any(k in txt_lower for k in ["ብላስት", "blast"]):
        bot.reply_to(message, disease_info[3]["text"], parse_mode="Markdown", reply_markup=main_menu())
    elif any(k in txt_lower for k in ["ብራውን", "brown"]):
        bot.reply_to(message, disease_info[1]["text"], parse_mode="Markdown", reply_markup=main_menu())
    elif any(k in txt_lower for k in ["ብላይት", "blight"]):
        bot.reply_to(message, disease_info[0]["text"], parse_mode="Markdown", reply_markup=main_menu())
    else:
        help_reply = (
            "👋 *ምን ልርዳህ ትፈልጋለህ?*\n\n"
            "• የሩዝ ቅጠል በሽታ ለመለየት ቅጠሉን በግልጽ *ፎቶ* አንስተህ ላክልኝ።\n"
            "• ወይም ከታች ካሉት ቁልፎች አንዱን ምረጥ።"
        )
        bot.reply_to(message, help_reply, parse_mode="Markdown", reply_markup=main_menu())
        send_amharic_voice(
            message.chat.id,
            "ምን ልርዳህ ትፈልጋለህ? የሩዝ ቅጠል በሽታ ለመለየት ፎቶ አንስተህ ላክልኝ፣ ወይም ከታች ካሉት ቁልፎች አንዱን ምረጥ።",
        )


@bot.message_handler(content_types=["photo"])
def handle_photo(message):
    try:
        bot.reply_to(message, "⏳ ፎቶውን በመመርመር ላይ ነኝ፣ እባክዎ ትንሽ ይጠብቁ...")

        file_info = bot.get_file(message.photo[-1].file_id)
        downloaded_file = bot.download_file(file_info.file_path)
        img = Image.open(io.BytesIO(downloaded_file)).convert("RGB").resize((224, 224))

        if not is_plant_leaf(img):
            err_msg = "የተላከው ፎቶ የሩዝ ቅጠል አይደለም። እባክዎ ትክክለኛ የሩዝ ቅጠል ምስል ያስገቡ።"
            bot.reply_to(
                message,
                f"❌ *የተሳሳተ ምስል ልከዋል!*\n\n{err_msg}",
                parse_mode="Markdown",
                reply_markup=main_menu(),
            )
            send_amharic_voice(message.chat.id, err_msg)
            return

        img_array = np.expand_dims(np.array(img, dtype=np.float32) / 255.0, axis=0)
        predictions = model.predict(img_array, verbose=0)[0]
        sorted_probs = np.sort(predictions)
        top1 = float(sorted_probs[-1]) * 100
        top2 = float(sorted_probs[-2]) * 100
        class_idx = int(np.argmax(predictions))
        confidence = top1

        if confidence < 78.0 or (top1 - top2) < 20.0:
            unsure_voice = "የተላከው ፎቶ የሩዝ ቅጠል ላይሆን ይችላል ወይም በደንብ አይታይም። እባክዎ የሩዝ ቅጠሉን ብቻ በብርሃን እና በቅርበት እንደገና ፎቶ አንስተው ይላኩ።"
            bot.reply_to(
                message,
                f"❓ *እርግጠኛ መሆን አልተቻለም (Unsure - {confidence:.1f}%)*\n\n{unsure_voice}",
                parse_mode="Markdown",
                reply_markup=main_menu(),
            )
            send_amharic_voice(message.chat.id, unsure_voice)
        else:
            user_id = message.from_user.id
            user_history.setdefault(user_id, []).append(class_idx)
            reply_text = (
                f"📊 *የእርግጠኝነት መጠን (Confidence): {confidence:.1f}%*\n\n"
                + disease_info[class_idx]["text"]
            )
            bot.reply_to(message, reply_text, parse_mode="Markdown", reply_markup=main_menu())
            send_amharic_voice(message.chat.id, disease_info[class_idx]["voice"])
    except Exception as e:
        bot.reply_to(message, f"⚠️ ፎቶውን ሲመረምር ስህተት ተፈጥሯል፦ {e}", reply_markup=main_menu())


print("Bot started polling!", flush=True)
bot.remove_webhook()
bot.infinity_polling(timeout=20, long_polling_timeout=20)
