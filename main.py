import os
import io
import struct
from threading import Thread
from flask import Flask
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    ContextTypes,
    filters,
)
from google import genai
from google.genai import types
from huggingface_hub import InferenceClient

try:
    import numpy as np
    import soundfile as sf
    import onnxruntime as ort
except ImportError:
    np = None
    sf = None
    ort = None

try:
    import rabbit
except ImportError:
    rabbit = None

# ---------------------------------------------------------
# 1. Flask Web Server Setup
# ---------------------------------------------------------
app = Flask(__name__)

@app.route("/")
def health_check():
    return "Bot is live and running!", 200

def run_flask():
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port, use_reloader=False)

# ---------------------------------------------------------
# 2. Environment Variables, Paths & Clients
# ---------------------------------------------------------
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
HF_TOKEN = os.environ.get("HF_TOKEN")

MODELS_DIR = os.environ.get("MODELS_DIR", "uploaded_models")
os.makedirs(MODELS_DIR, exist_ok=True)

DEFAULT_ASR_PATH = os.path.join(MODELS_DIR, "myanmar_asr.onnx")
DEFAULT_TTS_PATH = os.path.join(MODELS_DIR, "nara_mini_v1.onnx")

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
hf_client = InferenceClient(token=HF_TOKEN) if HF_TOKEN else None

# Cached ONNX sessions so we don't reload every single message
_ASR_SESSION = None
_ASR_SESSION_PATH = None
_TTS_SESSION = None
_TTS_SESSION_PATH = None

# ---------------------------------------------------------
# 3. Presets Configuration
# ---------------------------------------------------------
VOICE_PRESETS = {
    "zephyr": {"label": "✨ Zephyr (အမျိုးသမီး)", "voice": "Zephyr", "type": "tts", "is_singing": False},
    "puck": {"label": "😊 Puck (အမျိုးသား)", "voice": "Puck", "type": "tts", "is_singing": False},
    "charon": {"label": "📖 Charon (အေးဆေး)", "voice": "Charon", "type": "tts", "is_singing": False},
    "kore": {"label": "📰 Kore (သတင်းဖတ်)", "voice": "Kore", "type": "tts", "is_singing": False},
    "singing": {"label": "🎶 သီချင်းဆိုသံ (Singing Mode)", "voice": "Zephyr", "type": "tts", "is_singing": True},
    "offline_nara": {"label": "🖥️ Offline Nara / Kokoro (Uploaded ONNX)", "voice": "NaraMini", "type": "local_tts"},
    "musicgen": {"label": "🎸 HuggingFace MusicGen (Free Music)", "type": "hf_music"},
}

# ---------------------------------------------------------
# 4. Helper Functions
# ---------------------------------------------------------
def get_active_asr_path(context: ContextTypes.DEFAULT_TYPE) -> str:
    return context.bot_data.get("asr_model_path", DEFAULT_ASR_PATH)

def get_active_tts_path(context: ContextTypes.DEFAULT_TYPE) -> str:
    return context.bot_data.get("tts_model_path", DEFAULT_TTS_PATH)

def get_asr_session(model_path: str):
    global _ASR_SESSION, _ASR_SESSION_PATH
    if ort is None:
        raise RuntimeError("onnxruntime မရှိသေးပါ။")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"ASR ONNX model မတွေ့ပါ: {model_path}")
    if _ASR_SESSION is None or _ASR_SESSION_PATH != model_path:
        _ASR_SESSION = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        _ASR_SESSION_PATH = model_path
    return _ASR_SESSION

def get_tts_session(model_path: str):
    global _TTS_SESSION, _TTS_SESSION_PATH
    if ort is None:
        raise RuntimeError("onnxruntime မရှိသေးပါ။")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"TTS ONNX model မတွေ့ပါ: {model_path}")
    if _TTS_SESSION is None or _TTS_SESSION_PATH != model_path:
        _TTS_SESSION = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        _TTS_SESSION_PATH = model_path
    return _TTS_SESSION

def normalize_myanmar_text(text: str) -> str:
    if not text:
        return ""
    cleaned = text.strip()
    if rabbit is not None:
        try:
            cleaned = rabbit.zg2uni(cleaned)
        except Exception:
            pass
    return cleaned

def split_text_for_audio(text: str) -> list[str]:
    if "||" in text:
        parts = [p.strip() for p in text.split("||") if p.strip()]
        if parts:
            return parts
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) > 1:
        return lines
    return [text.strip()]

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

def transcribe_myanmar_offline(audio_bytes: bytes, model_path: str) -> str:
    if np is None or sf is None:
        raise RuntimeError("numpy နှင့် soundfile မရှိသေးပါ။")
    session = get_asr_session(model_path)

    audio_io = io.BytesIO(audio_bytes)
    samples, _ = sf.read(audio_io, dtype="float32")
    if samples.ndim > 1:
        samples = np.mean(samples, axis=1)

    input_name = session.get_inputs()[0].name
    # NOTE: Replace with exact feature extraction & CTC/token decoding for your exported myanmar_asr ONNX graph
    _ = session.run(None, {input_name: samples[np.newaxis, :]})
    return f"ONNX ASR model ({os.path.basename(model_path)}) ဖြင့် run ပြီးပါပြီ (model input/vocab decoder ကို သက်ဆိုင်ရာ ONNX graph အလိုက် ညှိပေးရပါမယ်)။"

def synthesize_tts_offline(text_chunk: str, model_path: str) -> bytes:
    session = get_tts_session(model_path)
    _ = session.get_inputs()
    # NOTE: Replace with exact phoneme/token input & audio output conversion for your Nara Mini / Kokoro ONNX graph
    raise NotImplementedError(
        f"TTS model ({os.path.basename(model_path)}) ကို load ပြီးပါပြီ။ သက်ဆိုင်ရာ phoneme/token tensor mapping ကို ဖြည့်စွက်ရန် လိုအပ်ပါသည်။"
    )

def synthesize_gemini_tts_chunk(text_chunk: str, voice_name: str, is_singing: bool = False) -> bytes:
    if client is None:
        raise RuntimeError("GEMINI_API_KEY မထည့်ရသေးပါ။")

    model = "gemini-3.1-flash-tts-preview"
    if is_singing:
        prompt_input = (
            f"Sing the following lyrics like a song with rhythm, melody, and musical pitch. "
            f"Do not just read it, express it naturally like a singer: {text_chunk}"
        )
    else:
        prompt_input = text_chunk

    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=prompt_input)],
        ),
    ]
    generate_content_config = types.GenerateContentConfig(
        temperature=1,
        response_modalities=["audio"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                    voice_name=voice_name
                )
            )
        ),
    )

    audio_data = bytearray()
    mime_type = ""
    for chunk in client.models.generate_content_stream(
        model=model,
        contents=contents,
        config=generate_content_config,
    ):
        if not chunk.parts:
            continue
        part = chunk.parts[0]
        if part.inline_data and part.inline_data.data:
            audio_data.extend(part.inline_data.data)
            mime_type = part.inline_data.mime_type or mime_type

    if not audio_data:
        raise RuntimeError("Audio ဖိုင် ထွက်မလာပါ။")

    return convert_to_wav(bytes(audio_data), mime_type)

def query_hf_musicgen(prompt_text: str) -> bytes:
    if hf_client is None:
        raise RuntimeError("HF_TOKEN မထည့်ရသေးပါ။")
    return hf_client.text_to_audio(
        prompt=prompt_text,
        model="facebook/musicgen-small"
    )

async def save_uploaded_onnx(update: Update, context: ContextTypes.DEFAULT_TYPE, role: str, pending_path: str | None = None):
    if pending_path and os.path.exists(pending_path):
        target_path = DEFAULT_ASR_PATH if role == "asr" else DEFAULT_TTS_PATH
        os.replace(pending_path, target_path)
    else:
        pending_file_id = context.user_data.get("pending_onnx_file_id")
        if not pending_file_id:
            await update.message.reply_text("❌ သိမ်းရန် `.onnx` ဖိုင် မတွေ့ပါ။ ဖိုင်ကို ထပ်ပို့ပေးပါ။")
            return
        tg_file = await context.bot.get_file(pending_file_id)
        target_path = DEFAULT_ASR_PATH if role == "asr" else DEFAULT_TTS_PATH
        await tg_file.download_to_drive(custom_path=target_path)
        context.user_data.pop("pending_onnx_file_id", None)

    if role == "asr":
        context.bot_data["asr_model_path"] = target_path
        label = "🎧 Myanmar ASR (Voice -> Text)"
    else:
        context.bot_data["tts_model_path"] = target_path
        context.bot_data["style"] = "offline_nara"
        label = "🖥️ Offline TTS (Text -> Voice)"

    size_mb = os.path.getsize(target_path) / (1024 * 1024)
    await update.message.reply_text(
        f"✅ **{label}** model ကို သိမ်းဆည်းပြီး အသင့်ပြင်လိုက်ပါပြီ!\n"
        f"📁 Path: `{target_path}` ({size_mb:.2f} MB)",
        parse_mode="Markdown",
    )

# ---------------------------------------------------------
# 5. Telegram Bot Handlers
# ---------------------------------------------------------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.chat_data["disabled"] = False

    keyboard = [
        [InlineKeyboardButton("✨ Zephyr", callback_data="style_zephyr"), InlineKeyboardButton("😊 Puck", callback_data="style_puck")],
        [InlineKeyboardButton("📖 Charon", callback_data="style_charon"), InlineKeyboardButton("📰 Kore", callback_data="style_kore")],
        [InlineKeyboardButton("🎶 သီချင်းဆိုသံ (Singing Mode)", callback_data="style_singing")],
        [InlineKeyboardButton("🖥️ Offline Nara (Uploaded ONNX)", callback_data="style_offline_nara")],
        [InlineKeyboardButton("🎸 HuggingFace MusicGen (Free Music)", callback_data="style_musicgen")],
    ]
    reply_markup = InlineKeyboardMarkup(keyboard)
    current = context.user_data.get("style", "zephyr")
    preset_label = VOICE_PRESETS[current]["label"]

    msg = (
        f"မင်္ဂလာပါ အစ်ကိုအောင်! Gemini & HuggingFace Studio Bot မှ ကြိုဆိုပါတယ်။ ✨\n\n"
        f"လက်ရှိ Mode: **{preset_label}**\n\n"
        f"💡 **အသုံးပြုနည်း:**\n"
        f"• `.onnx` model ဖိုင်ကို Telegram ထဲ တိုက်ရိုက်ပို့နိုင်ပါတယ် (caption မှာ `asr` သို့မဟုတ် `tts` ထည့်ရေးနိုင်သည်)။\n"
        f"• `/models` ဖြင့် လက်ရှိ ထည့်ထားသော model ဖိုင်များကို စစ်ဆေးနိုင်ပါသည်။\n"
        f"• စာပိုဒ်များစွာ (သို့မဟုတ် `||` ခွဲပြီး) ပို့ပါက အသံဖိုင်တွေ ခွဲထုတ်ပေးပါမည်။\n"
        f"• Voice Message / Audio ပို့ပါက ASR model ဖြင့် စာပြန်ထုတ်ပေးပါမည်။\n\n"
        f"🛑 ရပ်လိုပါက `/stop`၊ ပြန်ဖွင့်လိုပါက `/start` ဟု ပို့ပါ။"
    )
    await update.message.reply_text(msg, reply_markup=reply_markup, parse_mode="Markdown")

async def stop(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.chat_data["disabled"] = True
    await update.message.reply_text(
        "🛑 Bot အလုပ်လုပ်ခြင်းကို ခေတ္တ ရပ်ဆိုင်းလိုက်ပါပြီ။\nပြန်ဖွင့်လိုပါက `/start` ဟု ပို့ပေးပါ အစ်ကိုအောင်။",
        parse_mode="Markdown",
    )

async def models_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    asr_path = get_active_asr_path(context)
    tts_path = get_active_tts_path(context)

    asr_exists = os.path.exists(asr_path)
    tts_exists = os.path.exists(tts_path)

    asr_info = f"✅ ရှိပါတယ် ({os.path.getsize(asr_path)/(1024*1024):.2f} MB)" if asr_exists else "❌ မရှိသေးပါ"
    tts_info = f"✅ ရှိပါတယ် ({os.path.getsize(tts_path)/(1024*1024):.2f} MB)" if tts_exists else "❌ မရှိသေးပါ"

    await update.message.reply_text(
        f"📦 **Telegram Uploaded Models Status:**\n"
        f"• **ASR Model:** {asr_info}\n  `{asr_path}`\n"
        f"• **TTS Model:** {tts_info}\n  `{tts_path}`",
        parse_mode="Markdown",
    )

async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if context.chat_data.get("disabled", False):
        return

    doc = update.message.document
    if not doc or not doc.file_name:
        return

    if not doc.file_name.lower().endswith(".onnx"):
        await update.message.reply_text("⚠️ လောလောဆယ် `.onnx` model ဖိုင်များကိုသာ လက်ခံသိမ်းဆည်းပေးပါတယ်။")
        return

    caption = (update.message.caption or "").strip().lower()
    tg_file = await doc.get_file()

    if caption in ("asr", "myanmar_asr"):
        await tg_file.download_to_drive(custom_path=DEFAULT_ASR_PATH)
        context.bot_data["asr_model_path"] = DEFAULT_ASR_PATH
        size_mb = os.path.getsize(DEFAULT_ASR_PATH) / (1024 * 1024)
        await update.message.reply_text(
            f"✅ **{doc.file_name}** ကို **Myanmar ASR** model အဖြစ် သိမ်းပြီးပါပြီ ({size_mb:.2f} MB)။",
            parse_mode="Markdown",
        )
        return

    if caption in ("tts", "nara", "kokoro"):
        await tg_file.download_to_drive(custom_path=DEFAULT_TTS_PATH)
        context.bot_data["tts_model_path"] = DEFAULT_TTS_PATH
        context.user_data["style"] = "offline_nara"
        size_mb = os.path.getsize(DEFAULT_TTS_PATH) / (1024 * 1024)
        await update.message.reply_text(
            f"✅ **{doc.file_name}** ကို **Offline TTS** model အဖြစ် သိမ်းပြီး Mode ကိုလည်း ပြောင်းလိုက်ပါပြီ ({size_mb:.2f} MB)။",
            parse_mode="Markdown",
        )
        return

    pending_path = os.path.join(MODELS_DIR, f"pending_{doc.file_id}_{doc.file_name}")
    await tg_file.download_to_drive(custom_path=pending_path)
    context.user_data["pending_onnx_path"] = pending_path

    keyboard = [
        [
            InlineKeyboardButton("🎧 ASR Model အဖြစ်သုံးမည်", callback_data="onnxrole_asr"),
            InlineKeyboardButton("🖥️ TTS Model အဖြစ်သုံးမည်", callback_data="onnxrole_tts"),
        ]
    ]
    await update.message.reply_text(
        f"📥 **{doc.file_name}** ကို လက်ခံရရှိပါပြီ။ ဘယ်အတွက် အသုံးပြုမလဲ ရွေးပေးပါ အစ်ကိုအောင်:",
        reply_markup=InlineKeyboardMarkup(keyboard),
        parse_mode="Markdown",
    )

async def button_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    data = query.data

    if data.startswith("style_"):
        style_key = data.replace("style_", "")
        if style_key in VOICE_PRESETS:
            context.user_data["style"] = style_key
            await query.edit_message_text(
                f"✅ Mode ကို **{VOICE_PRESETS[style_key]['label']}** သို့ ပြောင်းလိုက်ပါပြီ။",
                parse_mode="Markdown",
            )
        return

    if data.startswith("onnxrole_"):
        role = data.replace("onnxrole_", "")
        pending_path = context.user_data.pop("pending_onnx_path", None)
        if not pending_path or not os.path.exists(pending_path):
            await query.edit_message_text("❌ ယာယီသိမ်းထားသော `.onnx` ဖိုင် မတွေ့တော့ပါ။ ထပ်ပို့ပေးပါ။")
            return

        target_path = DEFAULT_ASR_PATH if role == "asr" else DEFAULT_TTS_PATH
        os.replace(pending_path, target_path)

        if role == "asr":
            context.bot_data["asr_model_path"] = target_path
            desc = "Myanmar ASR (Voice -> Text)"
        else:
            context.bot_data["tts_model_path"] = target_path
            context.user_data["style"] = "offline_nara"
            desc = "Offline TTS (Text -> Voice)"

        size_mb = os.path.getsize(target_path) / (1024 * 1024)
        await query.edit_message_text(
            f"✅ **{desc}** အတွက် သိမ်းဆည်းပြီးပါပြီ ({size_mb:.2f} MB)!\n`{target_path}`",
            parse_mode="Markdown",
        )

async def handle_voice_or_audio(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if context.chat_data.get("disabled", False):
        return

    chat_type = update.effective_chat.type
    if chat_type in ["group", "supergroup"]:
        is_reply_to_bot = (
            update.message.reply_to_message
            and update.message.reply_to_message.from_user
            and update.message.reply_to_message.from_user.id == context.bot.id
        )
        if not is_reply_to_bot:
            return

    voice_obj = update.message.voice or update.message.audio
    if not voice_obj:
        return

    status_msg = await update.message.reply_text(
        "🎧 အသံကို စာပြောင်းနေပါတယ်... ခဏစောင့်ပါ...",
        reply_to_message_id=update.message.message_id,
    )

    try:
        tg_file = await voice_obj.get_file()
        audio_bytes = await tg_file.download_as_bytearray()
        asr_path = get_active_asr_path(context)
        transcript = transcribe_myanmar_offline(bytes(audio_bytes), asr_path)
        transcript = normalize_myanmar_text(transcript)

        await status_msg.edit_text(
            f"📝 **စာပြောင်းရလဒ်:**\n{transcript}",
            parse_mode="Markdown",
        )
    except Exception as e:
        await status_msg.edit_text(
            f"⚠️ ASR မလည်နိုင်သေးပါ: {str(e)}\n\n"
            f"💡 `.onnx` ASR model ဖိုင်ကို Telegram ထဲ ပို့ပြီး `asr` ဟု ရွေးပေးနိုင်ပါသည်။"
        )

async def generate_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if context.chat_data.get("disabled", False):
        return

    chat_type = update.effective_chat.type
    if chat_type in ["group", "supergroup"]:
        is_reply_to_bot = (
            update.message.reply_to_message
            and update.message.reply_to_message.from_user
            and update.message.reply_to_message.from_user.id == context.bot.id
        )
        if not is_reply_to_bot:
            return

    raw_text = update.message.text
    if not raw_text:
        return

    user_text = normalize_myanmar_text(raw_text)
    current_style_key = context.user_data.get("style", "zephyr")
    preset = VOICE_PRESETS[current_style_key]

    status_msg = await update.message.reply_text(
        f"🎙️ {preset['label']} ဖြင့် ပြုလုပ်နေပါတယ်... ခဏစောင့်ပါ...",
        reply_to_message_id=update.message.message_id,
    )

    try:
        if preset.get("type") == "hf_music":
            audio_bytes = query_hf_musicgen(user_text)
            audio_file = io.BytesIO(audio_bytes)
            audio_file.name = "generated_music.flac"

            await update.message.reply_audio(
                audio=audio_file,
                filename="generated_music.flac",
                caption=f"🎵 Prompt: {user_text}\n🎸 Mode: {preset['label']}",
                title="AI Generated Music",
                performer="Hugging Face MusicGen",
                reply_to_message_id=update.message.message_id,
            )
            await status_msg.delete()
            return

        chunks = split_text_for_audio(user_text)
        total_chunks = len(chunks)
        tts_path = get_active_tts_path(context)

        for idx, chunk_text in enumerate(chunks, start=1):
            if preset.get("type") == "local_tts":
                wav_bytes = synthesize_tts_offline(chunk_text, tts_path)
                performer_name = "Offline Nara / Kokoro"
            else:
                wav_bytes = synthesize_gemini_tts_chunk(
                    text_chunk=chunk_text,
                    voice_name=preset["voice"],
                    is_singing=bool(preset.get("is_singing", False)),
                )
                performer_name = "Gemini Audio Studio"

            audio_file = io.BytesIO(wav_bytes)
            filename = f"voice_part_{idx}.wav" if total_chunks > 1 else "voice_output.wav"
            audio_file.name = filename

            part_label = f" ({idx}/{total_chunks})" if total_chunks > 1 else ""
            await update.message.reply_audio(
                audio=audio_file,
                filename=filename,
                caption=f"🎙️ Voice Mode: {preset['label']}{part_label}\n📝 {chunk_text[:120]}",
                title=f"{preset['label']}{part_label}",
                performer=performer_name,
                reply_to_message_id=update.message.message_id,
            )

        await status_msg.delete()

    except Exception as e:
        await status_msg.edit_text(f"❌ Error ဖြစ်သွားပါသည်: {str(e)}")

# ---------------------------------------------------------
# 6. Main Execution
# ---------------------------------------------------------
def main():
    flask_thread = Thread(target=run_flask, daemon=True)
    flask_thread.start()

    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not bot_token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN environment variable မရှိပါ။")

    application = Application.builder().token(bot_token).build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("stop", stop))
    application.add_handler(CommandHandler("models", models_status))
    application.add_handler(CallbackQueryHandler(button_callback))
    application.add_handler(MessageHandler(filters.Document.ALL, handle_document))
    application.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handle_voice_or_audio))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, generate_voice))

    print("Telegram Bot application starting...")
    application.run_polling()

if __name__ == "__main__":
    main()
