"""
MoliyaAI - Telegram Voice Bot (MVP)
Single-file example (Fast to prototype with polling).

Features:
- Receives voice messages (ogg/opus) from Telegram
- Downloads audio, converts to WAV (ffmpeg required)
- Sends audio to OpenAI Whisper (Speech-to-Text) via OpenAI API
- Sends user text + extracted structured data to OpenAI Chat (LLM) for:
  * Expense analysis
  * Debt optimization (AI Mix / Snowball / Avalanche)
  * Actionable plan generation
- Converts LLM text answer to speech via gTTS and sends voice reply

Requirements:
- Python 3.10+
- ffmpeg installed & in PATH
- pip install -r requirements.txt (see README below)

Environment variables (export or .env):
- TELEGRAM_TOKEN  -> Bot token from @BotFather
- OPENAI_API_KEY  -> OpenAI API key (for Whisper + Chat)

NOTE: This is an MVP/prototype. Add logging, DB (Postgres/Mongo), user consent flow,
security, rate-limits, and legal disclaimers before production.

"""

import os
import asyncio
import tempfile
import subprocess
import json
from pathlib import Path
from typing import Optional

from telegram import Update, InputFile
from telegram.ext import Application, ContextTypes, MessageHandler, filters, CommandHandler

import openai
from gtts import gTTS

# ---------- Configuration ----------
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if not TELEGRAM_TOKEN or not OPENAI_API_KEY:
    raise RuntimeError("Set TELEGRAM_TOKEN and OPENAI_API_KEY environment variables")

openai.api_key = OPENAI_API_KEY

# LLM model choices (adjust as needed)
LLM_MODEL = "gpt-4o-mini"  # replace with available model like gpt-4o or gpt-4 if you have access
WHISPER_MODEL = "whisper-1"

# Small helper - run shell commands
async def run_cmd(cmd: list[str]):
    proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    stdout, stderr = await proc.communicate()
    return proc.returncode, stdout.decode(errors='ignore'), stderr.decode(errors='ignore')

# Convert Telegram OGG/OPUS to WAV using ffmpeg
async def convert_to_wav(input_path: Path, output_path: Path):
    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-ar", "16000",  # 16 kHz
        "-ac", "1",
        str(output_path)
    ]
    rc, out, err = await run_cmd(cmd)
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed: {err}")

# Transcribe with OpenAI Whisper
async def transcribe_audio(openai_api_key: str, audio_path: Path) -> str:
    # openai library: use openai.Audio.transcribe in synchronous context - call in thread
    def _transcribe():
        with open(audio_path, "rb") as f:
            resp = openai.Audio.transcribe(WHISPER_MODEL, f)
            return resp["text"]
    loop = asyncio.get_event_loop()
    text = await loop.run_in_executor(None, _transcribe)
    return text

# Send prompt to LLM to analyze finances and produce JSON structure
async def analyze_finances(user_text: str, user_id: int) -> dict:
    system_prompt = (
        "You are MoliyaAI, a helpful Uzbek/Russian/English personal finance assistant. "
        "Provide concise, actionable advice. Always include a JSON with keys: 'summary', 'expenses_breakdown', 'debt_plan', 'actions'."
    )
    user_prompt = (
        f"User (id={user_id}) says: {user_text}\n\n"
        "Parse the user's message: detect income, recurring expenses, one-off costs, and list known debts (amount, rate, monthly payment). "
        "Then propose 3 debt strategies (snowball, avalanche, AI-mix) and estimate months-to-payoff and interest saved. "
        "Return a short human-readable answer (2-6 sentences) and a machine-friendly JSON exactly between <json>...</json> tags."
    )

    # call OpenAI ChatCompletion
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    resp = await asyncio.get_event_loop().run_in_executor(None, lambda: openai.ChatCompletion.create(
        model=LLM_MODEL,
        messages=messages,
        max_tokens=800,
        temperature=0.2,
    ))

    text = resp['choices'][0]['message']['content']

    # Extract JSON between <json>...</json>
    json_start = text.find('<json>')
    json_end = text.find('</json>')
    parsed = {}
    if json_start != -1 and json_end != -1 and json_end > json_start:
        json_blob = text[json_start+6:json_end].strip()
        try:
            parsed = json.loads(json_blob)
        except Exception:
            # fallback: try to locate first '{' ... '}'
            try:
                first_brace = text.index('{')
                last_brace = text.rindex('}')
                parsed = json.loads(text[first_brace:last_brace+1])
            except Exception:
                parsed = {"error": "Could not parse JSON from model output", "raw": text}
    else:
        parsed = {"error": "No JSON envelope found", "raw": text}

    # Also return the human-friendly portion (before <json> if present)
    human_friendly = text if json_start == -1 else text[:json_start].strip()

    return {"human": human_friendly, "json": parsed}

# Convert text to speech using gTTS (simple, good for prototype)
async def tts_and_send(text: str, filename: Path) -> Path:
    loop = asyncio.get_event_loop()
    def _make_tts():
        tts = gTTS(text=text, lang='uz')
        tts.save(str(filename))
        return str(filename)
    await loop.run_in_executor(None, _make_tts)
    return filename

# ---------- Telegram Handlers ----------
async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Assalomu alaykum! Men MoliyaAI - sizning moliyaviy maslahatchingizman. Ovozli yoki matnli so'rov yuboring. Eslatma: bu professional maslahat emas."
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Yordam: Ovozli xabar yuboring va qarzingiz yoki xarajatlaringiz haqida ayting. Misol: 'Oyiga 4 mln topaman, kredit 12 mln 18%...')")


async def voice_message_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = update.message
    user = msg.from_user

    # Acknowledge
    await msg.reply_text("Ovoz qabul qilindi. Tahlil qilinmoqda...")

    # Download file
    voice = msg.voice or msg.audio
    if not voice:
        await msg.reply_text("Iltimos, ovozli xabar yuboring.")
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_p = Path(tmpdir)
        input_path = tmpdir_p / "in.ogg"
        wav_path = tmpdir_p / "in.wav"

        file_obj = await context.bot.get_file(voice.file_id)
        await file_obj.download_to_drive(custom_path=str(input_path))

        # convert
        try:
            await convert_to_wav(input_path, wav_path)
        except Exception as e:
            await msg.reply_text(f"Audio konvertatsiya xatosi: {e}")
            return

        # transcribe
        try:
            user_text = await transcribe_audio(OPENAI_API_KEY, wav_path)
        except Exception as e:
            await msg.reply_text(f"Transkript xatosi: {e}")
            return

        # analyze
        try:
            analysis = await analyze_finances(user_text, user.id)
        except Exception as e:
            await msg.reply_text(f"Tahlil xatosi: {e}")
            return

        # prepare human readable answer
        human = analysis.get('human', 'Model javob yubordi')
        data_json = analysis.get('json', {})

        # send text reply
        await msg.reply_text(human)

        # generate TTS and send as voice
        try:
            tts_file = tmpdir_p / "reply.mp3"
            await tts_and_send(human, tts_file)
            with open(tts_file, 'rb') as f:
                await msg.reply_voice(voice=f)
        except Exception as e:
            # fallback: send text only
            await msg.reply_text("TTS xatosi: javob matni yuborildi.")

        # Optionally: save session data to disk (demo)
        session_file = Path('sessions')
        session_file.mkdir(exist_ok=True)
        record = {
            'user_id': user.id,
            'user_text': user_text,
            'analysis': data_json,
        }
        with open(session_file / f"session_{user.id}.json", 'w', encoding='utf-8') as fh:
            json.dump(record, fh, ensure_ascii=False, indent=2)


async def text_message_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = update.message
    user = msg.from_user
    user_text = msg.text

    await msg.reply_text("Tahlil qilinmoqda...")
    try:
        analysis = await analyze_finances(user_text, user.id)
    except Exception as e:
        await msg.reply_text(f"Tahlil xatosi: {e}")
        return

    human = analysis.get('human', '')
    await msg.reply_text(human)

    # TTS optional
    with tempfile.TemporaryDirectory() as tmpdir:
        tts_file = Path(tmpdir) / 'reply.mp3'
        try:
            await tts_and_send(human, tts_file)
            with open(tts_file, 'rb') as f:
                await msg.reply_voice(voice=f)
        except Exception:
            pass


# ---------- Application bootstrap ----------
def main():
    app = Application.builder().token(TELEGRAM_TOKEN).build()

    app.add_handler(CommandHandler('start', start_cmd))
    app.add_handler(CommandHandler('help', help_cmd))

    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, voice_message_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, text_message_handler))

    print("Bot started (polling). Ctrl-C to stop.")
    app.run_polling()


if __name__ == '__main__':
    main()


# ---------- README & Next steps (developer notes) ----------
# Requirements file (example):
# python-telegram-bot==20.5
# openai>=0.27.0
# gTTS
# ffmpeg (system)

# Next improvements:
# - Use a DB (Postgres) to store sessions and consent forms
# - Replace gTTS with a higher-quality TTS supporting Uzbek if available (Google Cloud TTS / Azure)
# - Implement billing limits and rate-limiting
# - Add explicit consent flow and privacy policy
# - Improve parsing: use structured JSON schema extraction from model
# - Add commands: /profile, /debts, /expenses, /plan
