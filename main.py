import os
import io
import struct
import asyncio
from huggingface_hub import InferenceClient
from threading import Thread
from flask import Flask
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import Application, CommandHandler, MessageHandler, CallbackQueryHandler, ContextTypes, filters
from google import genai
from google.genai import types

# ---------------------------------------------------------
# 1. Flask Web Server Setup (Render Health Check)
# ---------------------------------------------------------
app = Flask(__name__)

@app.route('/')
def health_check():
    return "Bot is live and running with Hugging Face & Gemini!", 200

def run_flask():
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)

# ---------------------------------------------------------
# 2. Environment Variables & API Clients Setup
# ---------------------------------------------------------
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
HF_TOKEN = os.environ.get("HF_TOKEN")

client = genai.Client(api_key=GEMINI_API_KEY)
hf_client = InferenceClient(token=HF_TOKEN)

# ---------------------------------------------------------
# 3. Presets Configuration
# ---------------------------------------------------------
VOICE_PRESETS = {
    "zephyr": {"label": "✨ Zephyr (အမျိုးသမီး)", "voice": "Zephyr", "type": "tts", "is_singing": False},
    "puck": {"label": "😊 Puck (အမျိုးသား)", "voice": "Puck", "type": "tts", "is_singing": False},
    "charon": {"label": "📖 Charon (အေးဆေး)", "voice": "Charon", "type": "tts", "is_singing": False},
    "kore": {"label": "📰 Kore (သတင်းဖတ်)", "voice": "Kore", "type": "tts", "is_singing": False},
    "singing": {"label": "🎶 သီချင်းဆိုသံ (Singing Mode)", "voice": "Zephyr", "type": "tts", "is_singing": True},
    "musicgen": {"label": "🎸 MusicGen AI (Hugging Face)", "type": "hf_music"}
}

# ---------------------------------------------------------
# 4. Helper Functions for PCM to WAV Conversion
# ---------------------------------------------------------
def parse_audio_mime_type(mime_type: str) -> dict[str, int]:
    bits_per_sample = 16
    rate = 24000
    if mime_type:
        parts = mime_type.split(";")
        for param in parts:
            param = param.strip()
            if param.lower().startswith("rate="):
                try:
                    rate = int(param.split("=", 1)[1])
                except (ValueError, IndexError):
                    pass
            elif param.startswith("audio/L"):
                try:
                    bits_per_sample = int(param.split("L", 1)[1])
                except (ValueError, IndexError):
                    pass
    return {"bits_per_sample": bits_per_sample, "rate": rate}

def convert_to_wav(audio_data: bytes, mime_type: str) -> bytes:
    parameters = parse_audio_mime_type(mime_type)
    bits_per_sample = parameters["bits_per_sample"]
    sample_rate = parameters["rate"]
    num_channels = 1
    data_size = len(audio_data)
    bytes_per_sample = bits_per_sample // 8
    block_align = num_channels * bytes_per_sample
    byte_rate = sample_rate * block_align
    chunk_size = 36 + data_size

    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", chunk_size, b"WAVE", b"fmt ",
        16, 1, num_channels, sample_rate, byte_rate, block_align, bits_per_sample,
        b"data", data_size
    )
    return header + audio_data

# ---------------------------------------------------------
# 5. Hugging Face MusicGen Music Generation (Async Non-Blocking)
# ---------------------------------------------------------
HF_MUSICGEN_MODEL = "facebook/musicgen-small"  # small = free-tier friendly, faster response

async def generate_hf_music(prompt_text: str) -> bytes:
    loop = asyncio.get_running_loop()

    audio_bytes = await loop.run_in_executor(
        None,
        lambda: hf_client.text_to_audio(
            prompt_text,
            model=HF_MUSICGEN_MODEL
        )
    )

    if not audio_bytes:
        raise Exception("Hugging Face မှ Audio ဒေတာ မရရှိပါဗျာ။")

    return audio_bytes

# ---------------------------------------------------------
# 6. Telegram Bot Handlers
# ---------------------------------------------------------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.chat_data["disabled"] = False

    keyboard = [
        [InlineKeyboardButton("✨ Zephyr", callback_data="style_zephyr"), InlineKeyboardButton("😊 Puck", callback_data="style_puck")],
        [InlineKeyboardButton("📖 Charon", callback_data="style_charon"), InlineKeyboardButton("📰 Kore", callback_data="style_kore")],
        [InlineKeyboardButton("🎶 သီချင်းဆိုသံ (Singing Mode)", callback_data="style_singing")],
        [InlineKeyboardButton("🎸 MusicGen AI (Hugging Face)", callback_data="style_musicgen")]
    ]
    reply_markup = InlineKeyboardMarkup(keyboard)
    current = context.user_data.get("style", "zephyr")
    preset_label = VOICE_PRESETS[current]["label"]

    msg = (
        f"မင်္ဂလာပါ အစ်ကိုအောင်! Gemini & Hugging Face AI Studio Bot မှ ကြိုဆိုပါတယ်။ ✨\n\n"
        f"လက်ရှိ Mode: **{preset_label}**\n\n"
        f"💡 **အသုံးပြုနည်း:**\n"
        f"• စာရိုက်ပို့ပါက ရွေးချယ်ထားသော Mode အတိုင်း ထုတ်ပေးပါမည်။\n"
        f"• Group ထဲတွင် သုံးပါက Bot စာကို Reply ပြန်ပြီး စာရေးပေးပါ။\n\n"
        f"🎸 **MusicGen AI သီချင်းထုတ်ရန်:** '🎸 MusicGen AI' ကို နှိပ်ပြီး မိမိလိုချင်သော သီချင်းပုံစံ (ဥပမာ `An energetic acoustic guitar melody for summer`) ကို စာရိုက်ပို့ပါ။\n\n"
        f"🛑 ရပ်လိုပါက `/stop`၊ ပြန်ဖွင့်လိုပါက `/start` ဟု ပို့ပါ။"
    )
    await update.message.reply_text(msg, reply_markup=reply_markup, parse_mode="Markdown")

async def stop(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.chat_data["disabled"] = True
    await update.message.reply_text("🛑 Bot အလုပ်လုပ်ခြင်းကို ခေတ္တ ရပ်ဆိုင်းလိုက်ပါပြီ။\nပြန်ဖွင့်လိုပါက `/start` ဟု ပို့ပေးပါ အစ်ကိုအောင်။", parse_mode="Markdown")

async def button_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    data = query.data
    if data.startswith("style_"):
        style_key = data.replace("style_", "")
        if style_key in VOICE_PRESETS:
            context.user_data["style"] = style_key
            await query.edit_message_text(f"✅ Mode ကို **{VOICE_PRESETS[style_key]['label']}** သို့ ပြောင်းလိုက်ပါပြီ။", parse_mode="Markdown")

async def generate_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if context.chat_data.get("disabled", False):
        return

    chat_type = update.effective_chat.type
    if chat_type in ["group", "supergroup"]:
        is_reply_to_bot = (
            update.message.reply_to_message and
            update.message.reply_to_message.from_user.id == context.bot.id
        )
        if not is_reply_to_bot:
            return

    user_text = update.message.text
    if not user_text:
        return

    current_style_key = context.user_data.get("style", "zephyr")
    preset = VOICE_PRESETS[current_style_key]

    status_msg = await update.message.reply_text(
        f"🎙️ {preset['label']} ဖြင့် ပြုလုပ်နေပါတယ်... ခဏစောင့်ပါ...",
        reply_to_message_id=update.message.message_id
    )

    try:
        # 1. Hugging Face MusicGen Generation
        if preset.get("type") == "hf_music":
            audio_bytes = await generate_hf_music(user_text)
            audio_file = io.BytesIO(audio_bytes)
            audio_file.name = "musicgen_output.wav"

            await update.message.reply_audio(
                audio=audio_file,
                filename="musicgen_output.wav",
                caption=f"🎵 Prompt: {user_text}\n🎸 Mode: {preset['label']}",
                title="MusicGen AI Song",
                performer="Meta MusicGen (Hugging Face)",
                reply_to_message_id=update.message.message_id
            )
            await status_msg.delete()
            return

        # 2. Gemini TTS Model
        model = "gemini-2.5-flash-preview-tts"
        if preset.get("is_singing"):
            prompt_input = (
                f"Speak or sing with a {preset['voice']}-style voice. "
                f"Sing the following lyrics like a song with rhythm, melody, and musical pitch. "
                f"Do not just read it, express it naturally like a singer: {user_text}"
            )
        else:
            prompt_input = (
                f"Read the following text aloud naturally using a {preset['voice']} voice style: {user_text}"
            )

        contents = [
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=prompt_input)],
            ),
        ]
        generate_content_config = types.GenerateContentConfig(
            temperature=1,
            response_modalities=["AUDIO"],
        )

        audio_data = bytearray()
        mime_type = ""
        text_fallback = []
        for chunk in client.models.generate_content_stream(
            model=model,
            contents=contents,
            config=generate_content_config,
        ):
            parts = chunk.parts
            if not parts and chunk.candidates and chunk.candidates[0].content:
                parts = chunk.candidates[0].content.parts
            if not parts:
                continue

            for part in parts:
                if part.inline_data and part.inline_data.data:
                    audio_data.extend(part.inline_data.data)
                    if part.inline_data.mime_type:
                        mime_type = part.inline_data.mime_type
                elif getattr(part, "text", None):
                    text_fallback.append(part.text)

        if audio_data:
            wav_bytes = convert_to_wav(bytes(audio_data), mime_type)
            audio_file = io.BytesIO(wav_bytes)
            audio_file.name = "voice_output.wav"

            await update.message.reply_audio(
                audio=audio_file,
                filename="voice_output.wav",
                caption=f"🎙️ Voice Mode: {preset['label']}",
                title=f"{preset['label']}",
                performer="Gemini Audio Studio",
                reply_to_message_id=update.message.message_id
            )
            await status_msg.delete()
        elif text_fallback:
            await status_msg.edit_text("⚠️ Audio မထွက်ဘဲ စာသားသာ ပြန်လာသည်:\n" + "".join(text_fallback))
        else:
            await status_msg.edit_text("❌ Audio ဖိုင် ထွက်မလာပါဗျာ၊ စာသား ပြန်စစ်ပေးပါ။")

    except Exception as e:
        error_detail = str(e) if str(e).strip() else repr(e)
        await status_msg.edit_text(f"❌ Error ဖြစ်သွားပါသည်: {error_detail}")

# ---------------------------------------------------------
# 7. Main Execution
# ---------------------------------------------------------
def main():
    flask_thread = Thread(target=run_flask)
    flask_thread.daemon = True
    flask_thread.start()

    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
    application = Application.builder().token(bot_token).build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("stop", stop))
    application.add_handler(CallbackQueryHandler(button_callback))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, generate_voice))

    print("Telegram Bot application starting with Hugging Face...")
    application.run_polling()

if __name__ == '__main__':
    main()
