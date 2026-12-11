import io
import mimetypes
import os
import shutil
import struct
import subprocess
import sys
import asyncio
import uuid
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
from huggingface_hub import InferenceClient, snapshot_download

try:
    import rabbit  # Zawgyi -> Unicode (optional)
except ImportError:
    rabbit = None

# ---------------------------------------------------------
# 1. Flask Web Server (Render health check)
# ---------------------------------------------------------
app = Flask(__name__)


@app.route("/")
def health_check():
    return "Bot is live and running!", 200


def run_flask():
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port, use_reloader=False)


# ---------------------------------------------------------
# 2. Environment, Paths & Clients
# ---------------------------------------------------------
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
HF_TOKEN = os.environ.get("HF_TOKEN")
GEMINI_TTS_MODEL = os.environ.get("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts")
GEMINI_ASR_MODEL = os.environ.get("GEMINI_ASR_MODEL", "gemini-2.5-flash")
# Render restart လုပ်တိုင်း disk ပျက်လို့ ဒီ voice ကို အလိုလို ပြန်ဒေါင်းပေးမယ် (မလိုရင် ဖယ်ထားပါ)
AUTO_INSTALL_VOICE = os.environ.get("AUTO_INSTALL_VOICE", "")

MODELS_DIR = os.environ.get("MODELS_DIR", "uploaded_models")
ENGINE_DIR = os.path.join(MODELS_DIR, "nara-voice-engine")
VOICES_DIR = os.path.join(MODELS_DIR, "voices")
os.makedirs(VOICES_DIR, exist_ok=True)

NARA_VOICES = ["shoon", "thazin", "ko-banyar", "htet-myat"]
ENGINE_REPO = "amkyawdev/nara-voice-engine"
VOICES_REPO = "amkyawdev/nara-mini-v1-voices"

client = (
    genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    if GEMINI_API_KEY
    else None
)
hf_client = InferenceClient(token=HF_TOKEN) if HF_TOKEN else None

# ---------------------------------------------------------
# 3. Presets
# ---------------------------------------------------------
VOICE_PRESETS = {
    "fola": {"label": "🎙️ Fola", "voice": "Fola", "type": "tts", "is_singing": False},
    "zephyr": {"label": "✨ Zephyr", "voice": "Zephyr", "type": "tts", "is_singing": False},
    "puck": {"label": "😊 Puck", "voice": "Puck", "type": "tts", "is_singing": False},
    "charon": {"label": "📖 Charon", "voice": "Charon", "type": "tts", "is_singing": False},
    "kore": {"label": "📰 Kore", "voice": "Kore", "type": "tts", "is_singing": False},
    "singing": {"label": "🎶 Singing", "voice": "Zephyr", "type": "tts", "is_singing": True},
    "nara_shoon": {"label": "🖥️ Nara Shoon", "voice": "shoon", "type": "local_tts"},
    "nara_thazin": {"label": "🖥️ Nara Thazin", "voice": "thazin", "type": "local_tts"},
    "nara_ko-banyar": {"label": "🖥️ Nara Ko Banyar", "voice": "ko-banyar", "type": "local_tts"},
    "nara_htet-myat": {"label": "🖥️ Nara Htet Myat", "voice": "htet-myat", "type": "local_tts"},
    "musicgen": {"label": "🎸 MusicGen", "type": "hf_music"},
}


# ---------------------------------------------------------
# 4. Helper Functions
# ---------------------------------------------------------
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
        for param in mime_type.split(";"):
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
    p = parse_audio_mime_type(mime_type)
    bits, rate, ch = p["bits_per_sample"], p["rate"], 1
    data_size = len(audio_data)
    block_align = ch * (bits // 8)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + data_size, b"WAVE", b"fmt ",
        16, 1, ch, rate, rate * block_align, block_align, bits,
        b"data", data_size,
    )
    return header + audio_data


def build_audio_bytes_and_ext(audio_data: bytes, mime_type: str) -> tuple[bytes, str]:
    ext = mimetypes.guess_extension(mime_type) if mime_type else None
    if ext is None or ext == ".raw":
        return convert_to_wav(audio_data, mime_type), ".wav"
    return audio_data, ext


# ---------- Nara (offline TTS) ----------
def engine_installed() -> bool:
    return os.path.isdir(os.path.join(ENGINE_DIR, "python", "nara_engine"))


def voice_installed(voice: str) -> bool:
    d = os.path.join(VOICES_DIR, voice)
    return all(os.path.exists(os.path.join(d, f)) for f in ("encoder.onnx", "decoder.onnx", "voice.json"))


def install_engine():
    """Nara engine (python code, သေးသေးလေး) ကို HuggingFace က ဒေါင်း"""
    if engine_installed():
        return
    snapshot_download(
        repo_id=ENGINE_REPO,
        local_dir=ENGINE_DIR,
        allow_patterns=["python/**"],
        token=HF_TOKEN,
    )
    if not engine_installed():
        raise RuntimeError("nara_engine ဖိုင် မတွေ့ပါ (repo ဖွဲ့စည်းပုံ ပြောင်းသွားနိုင်ပါတယ်)")


def install_voice(voice: str) -> float:
    """voice pack (encoder.onnx + decoder.onnx + voice.json ≈ 181MB) ကို ဒေါင်း"""
    if voice not in NARA_VOICES:
        raise ValueError(f"voice မမှန်ပါ: {voice}")
    install_engine()
    tmp = os.path.join(MODELS_DIR, "_dl")
    snapshot_download(
        repo_id=VOICES_REPO,
        local_dir=tmp,
        allow_patterns=[f"onnx/{voice}/*"],
        token=HF_TOKEN,
    )
    src = os.path.join(tmp, "onnx", voice)
    dst = os.path.join(VOICES_DIR, voice)
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        os.replace(os.path.join(src, f), os.path.join(dst, f))
    shutil.rmtree(tmp, ignore_errors=True)
    if not voice_installed(voice):
        raise RuntimeError("voice ဖိုင်တွေ မစုံပါ")
    return sum(os.path.getsize(os.path.join(dst, f)) for f in os.listdir(dst)) / (1024 * 1024)


def synthesize_nara(text: str, voice: str) -> bytes:
    """nara_engine ကို သီးခြား process နဲ့ run (RAM သက်သာအောင်)"""
    if not engine_installed() or not voice_installed(voice):
        raise RuntimeError(f"Nara '{voice}' မထည့်ရသေးပါ။ /install {voice} ကို အရင်ပို့ပါ။")
    out = os.path.join(MODELS_DIR, f"out_{uuid.uuid4().hex}.wav")
    env = dict(os.environ, PYTHONPATH=os.path.join(ENGINE_DIR, "python"))
    cmd = [sys.executable, "-m", "nara_engine", "--voices-dir", VOICES_DIR,
           "say", text, "-v", voice, "-o", out]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)
        if r.returncode != 0 or not os.path.exists(out):
            raise RuntimeError(((r.stderr or r.stdout) or "unknown error")[-500:])
        with open(out, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(out):
            os.remove(out)


# ---------- Gemini ----------
def synthesize_gemini_tts_chunk(text_chunk: str, voice_name: str, is_singing: bool = False) -> tuple[bytes, str]:
    if client is None:
        raise RuntimeError("GEMINI_API_KEY မထည့်ရသေးပါ။")

    if is_singing:
        prompt_text = (
            "## Transcript:\n"
            "Sing the following lyrics like a song with rhythm, melody, and musical pitch. "
            f"Do not just read it, express it naturally like a singer: {text_chunk}"
        )
    else:
        prompt_text = f"## Transcript:\n{text_chunk}"

    contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt_text)])]
    config = types.GenerateContentConfig(
        temperature=1,
        response_modalities=["audio"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
            )
        ),
    )

    audio_data = bytearray()
    mime_type = ""
    for chunk in client.models.generate_content_stream(
        model=GEMINI_TTS_MODEL, contents=contents, config=config
    ):
        if chunk.parts is None:
            continue
        if chunk.parts[0].inline_data and chunk.parts[0].inline_data.data:
            inline = chunk.parts[0].inline_data
            audio_data.extend(inline.data)
            mime_type = inline.mime_type or mime_type

    if not audio_data:
        raise RuntimeError("Audio ဖိုင် ထွက်မလာပါ။")
    return build_audio_bytes_and_ext(bytes(audio_data), mime_type)


def transcribe_with_gemini(audio_bytes: bytes, mime_type: str) -> str:
    """အသံ → စာ (Gemini free tier သုံး၊ RAM မစားဘူး)"""
    if client is None:
        raise RuntimeError("GEMINI_API_KEY မထည့်ရသေးပါ။")
    resp = client.models.generate_content(
        model=GEMINI_ASR_MODEL,
        contents=[
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
            "Transcribe this speech exactly as spoken. Write Burmese in Unicode "
            "(not Zawgyi). Output only the transcript, nothing else.",
        ],
    )
    return (resp.text or "").strip()


def query_hf_musicgen(prompt_text: str) -> bytes:
    if hf_client is None:
        raise RuntimeError("HF_TOKEN မထည့်ရသေးပါ။")
    return hf_client.text_to_audio(prompt=prompt_text, model="facebook/musicgen-small")


def is_ignored_in_group(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    """group ထဲမှာ bot ကို reply မလုပ်ရင် လျစ်လျူရှု"""
    if update.effective_chat.type in ("group", "supergroup"):
        r = update.message.reply_to_message
        return not (r and r.from_user and r.from_user.id == context.bot.id)
    return False


def build_style_keyboard() -> InlineKeyboardMarkup:
    buttons = [InlineKeyboardButton(p["label"], callback_data=f"style_{k}") for k, p in VOICE_PRESETS.items()]
    rows = [buttons[i:i + 2] for i in range(0, len(buttons), 2)]
    return InlineKeyboardMarkup(rows)


# ---------------------------------------------------------
# 5. Telegram Handlers
# ---------------------------------------------------------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.chat_data["disabled"] = False
    current = context.user_data.get("style", "fola")
    msg = (
        "မင်္ဂလာပါ အစ်ကိုအောင်! Voice Studio Bot မှ ကြိုဆိုပါတယ် ✨\n\n"
        f"လက်ရှိ Mode: {VOICE_PRESETS[current]['label']}\n\n"
        "💡 အသုံးပြုနည်း\n"
        "• စာရိုက်ပို့ရင် ရွေးထားတဲ့ Mode နဲ့ အသံထုတ်ပေးမယ်\n"
        "• `||` ခံပြီးရေးရင် အသံဖိုင်တွေ ခွဲထုတ်မယ်\n"
        "• အသံ (voice) ပို့ရင် စာပြောင်းပေးမယ်\n\n"
        "📋 Commands\n"
        "/install shoon – Nara မြန်မာအသံ ထည့်ရန် (thazin, ko-banyar, htet-myat လည်းရ)\n"
        "/report – bot အခြေအနေ အစီရင်ခံစာ\n"
        "/stop – ရပ်ရန်  |  /start – ပြန်ဖွင့်ရန်\n\n"
        "အောက်က Mode တစ်ခု ရွေးပါ 👇"
    )
    await update.message.reply_text(msg, reply_markup=build_style_keyboard())


async def stop(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.chat_data["disabled"] = True
    await update.message.reply_text("🛑 ခေတ္တရပ်လိုက်ပါပြီ။ ပြန်ဖွင့်ချင်ရင် /start ပို့ပါ။")


async def install_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/install shoon | thazin | ko-banyar | htet-myat | all"""
    arg = context.args[0].lower() if context.args else ""
    voices = NARA_VOICES if arg == "all" else ([arg] if arg in NARA_VOICES else [])
    if not voices:
        await update.message.reply_text(
            "အသုံးပြုနည်း:\n/install shoon\n/install thazin\n/install ko-banyar\n"
            "/install htet-myat\n\n(တစ်ခုချင်း ~181 MB၊ Render free မှာ တစ်ခုပဲ ထည့်ဖို့ အကြံပြုပါတယ်)"
        )
        return
    for v in voices:
        msg = await update.message.reply_text(f"⬇️ Nara '{v}' ကို HuggingFace က ဒေါင်းနေပါတယ်... (မိနစ်အနည်းငယ်ကြာမယ်)")
        try:
            size = await asyncio.to_thread(install_voice, v)
            context.user_data["style"] = f"nara_{v}"
            await msg.edit_text(f"✅ '{v}' ထည့်ပြီးပါပြီ ({size:.0f} MB)\nMode ကို Nara {v} သို့ ပြောင်းထားပါတယ်။ စာပို့ကြည့်ပါ!")
        except Exception as e:
            await msg.edit_text(f"❌ '{v}' မအောင်မြင်ပါ: {e}")


async def report_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    ok = lambda b: "✅" if b else "❌"
    style = context.user_data.get("style", "fola")
    disabled = context.chat_data.get("disabled", False)
    free_gb = shutil.disk_usage(MODELS_DIR).free / (1024 ** 3)

    voice_lines = []
    for v in NARA_VOICES:
        voice_lines.append(f"  • {v}: {ok(voice_installed(v))}")

    text = (
        "📋 BOT အစီရင်ခံစာ\n"
        "━━━━━━━━━━━━━━\n"
        f"▶️ အခြေအနေ: {'ရပ်ထား 🛑' if disabled else 'အလုပ်လုပ်နေ'}\n"
        f"🎚️ လက်ရှိ Mode: {VOICE_PRESETS[style]['label']}\n\n"
        "🔑 Keys\n"
        f"  • Gemini: {ok(bool(GEMINI_API_KEY))}\n"
        f"  • HuggingFace: {ok(bool(HF_TOKEN))}\n\n"
        "🗣️ အသံထုတ် (TTS)\n"
        f"  • Gemini TTS model: {GEMINI_TTS_MODEL}\n"
        f"  • Nara engine: {ok(engine_installed())}\n"
        + "\n".join(voice_lines) + "\n\n"
        "🎧 အသံ→စာ (ASR)\n"
        f"  • Gemini ({GEMINI_ASR_MODEL}): {ok(client is not None)}\n\n"
        f"💾 Disk လွတ်: {free_gb:.1f} GB\n"
        f"🔤 Zawgyi→Unicode (rabbit): {ok(rabbit is not None)}\n\n"
        "ℹ️ မှတ်ချက်\n"
        "• Render free disk က restart ရင် ပျက်တယ် → AUTO_INSTALL_VOICE=shoon လို့ Environment မှာ ထည့်ထားပါ။\n"
        "• Nara voice တစ်ခု RAM အတော်စားတယ်၊ error ပေါ်ရင် Render plan မလုံလောက်တာ ဖြစ်နိုင်ပါတယ်။"
    )
    await update.message.reply_text(text)


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if context.chat_data.get("disabled", False):
        return
    doc = update.message.document
    if doc and doc.file_name and doc.file_name.lower().endswith(".onnx"):
        await update.message.reply_text(
            "ℹ️ Telegram bot က 20 MB ထက်ကြီးတဲ့ ဖိုင်ကို လက်မခံနိုင်ပါဘူး။\n"
            "Model ကို ဖိုင်ပို့စရာမလိုဘဲ /install shoon ဆိုပြီး bot ကိုယ်တိုင် ဒေါင်းခိုင်းပါ။"
        )


async def button_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    data = query.data or ""
    if not data.startswith("style_"):
        return
    key = data[len("style_"):]
    if key not in VOICE_PRESETS:
        return
    context.user_data["style"] = key
    preset = VOICE_PRESETS[key]
    note = ""
    if preset.get("type") == "local_tts" and not voice_installed(preset["voice"]):
        note = f"\n\n⚠️ ဒီအသံ မထည့်ရသေးပါ။ /install {preset['voice']} ကို အရင်ပို့ပါ။"
    await query.edit_message_text(f"✅ Mode ကို {preset['label']} သို့ ပြောင်းလိုက်ပါပြီ။{note}")


async def handle_voice_or_audio(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if context.chat_data.get("disabled", False) or is_ignored_in_group(update, context):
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
        audio_bytes = bytes(await tg_file.download_as_bytearray())
        mime = "audio/ogg" if update.message.voice else (voice_obj.mime_type or "audio/mpeg")
        transcript = await asyncio.to_thread(transcribe_with_gemini, audio_bytes, mime)
        transcript = normalize_myanmar_text(transcript) or "(စကားသံ မကြားရပါ)"
        await status_msg.edit_text(f"📝 စာပြောင်းရလဒ်:\n\n{transcript}")
    except Exception as e:
        await status_msg.edit_text(f"⚠️ စာပြောင်း မရပါ: {e}")


async def generate_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if context.chat_data.get("disabled", False) or is_ignored_in_group(update, context):
        return
    raw_text = update.message.text
    if not raw_text:
        return

    user_text = normalize_myanmar_text(raw_text)
    style_key = context.user_data.get("style", "fola")
    preset = VOICE_PRESETS[style_key]

    status_msg = await update.message.reply_text(
        f"🎙️ {preset['label']} ဖြင့် ပြုလုပ်နေပါတယ်... ခဏစောင့်ပါ...",
        reply_to_message_id=update.message.message_id,
    )

    try:
        if preset.get("type") == "hf_music":
            audio_bytes = await asyncio.to_thread(query_hf_musicgen, user_text)
            f = io.BytesIO(audio_bytes)
            f.name = "generated_music.flac"
            await update.message.reply_audio(
                audio=f, filename=f.name,
                caption=f"🎵 Prompt: {user_text[:200]}",
                title="AI Generated Music", performer="MusicGen",
                reply_to_message_id=update.message.message_id,
            )
            await status_msg.delete()
            return

        chunks = split_text_for_audio(user_text)
        total = len(chunks)

        for idx, chunk_text in enumerate(chunks, start=1):
            if preset.get("type") == "local_tts":
                audio_bytes = await asyncio.to_thread(synthesize_nara, chunk_text, preset["voice"])
                ext, performer = ".wav", "Nara Mini v1"
            else:
                audio_bytes, ext = await asyncio.to_thread(
                    synthesize_gemini_tts_chunk, chunk_text, preset["voice"],
                    bool(preset.get("is_singing", False)),
                )
                performer = "Gemini Audio Studio"

            f = io.BytesIO(audio_bytes)
            f.name = f"voice_part_{idx}{ext}" if total > 1 else f"voice_output{ext}"
            part = f" ({idx}/{total})" if total > 1 else ""
            await update.message.reply_audio(
                audio=f, filename=f.name,
                caption=f"🎙️ {preset['label']}{part}\n📝 {chunk_text[:120]}",
                title=f"{preset['label']}{part}", performer=performer,
                reply_to_message_id=update.message.message_id,
            )

        await status_msg.delete()
    except Exception as e:
        await status_msg.edit_text(f"❌ Error ဖြစ်သွားပါသည်: {e}")


# ---------------------------------------------------------
# 6. Startup
# ---------------------------------------------------------
async def post_init(application: Application):
    """Render restart ပြီးရင် voice ကို အလိုလို ပြန်ဒေါင်း"""
    if AUTO_INSTALL_VOICE in NARA_VOICES and not voice_installed(AUTO_INSTALL_VOICE):
        async def _job():
            try:
                await asyncio.to_thread(install_voice, AUTO_INSTALL_VOICE)
                print(f"Auto-installed Nara voice: {AUTO_INSTALL_VOICE}")
            except Exception as e:
                print("Auto-install failed:", e)
        application.create_task(_job())


def main():
    Thread(target=run_flask, daemon=True).start()

    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not bot_token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN environment variable မရှိပါ။")

    application = Application.builder().token(bot_token).post_init(post_init).build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("stop", stop))
    application.add_handler(CommandHandler("install", install_cmd))
    application.add_handler(CommandHandler("report", report_cmd))
    application.add_handler(CallbackQueryHandler(button_callback))
    application.add_handler(MessageHandler(filters.Document.ALL, handle_document))
    application.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handle_voice_or_audio))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, generate_voice))

    print("Telegram Bot application starting...")
    application.run_polling()


if __name__ == "__main__":
    main()
