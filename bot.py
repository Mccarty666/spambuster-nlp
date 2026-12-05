import os
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters
from src.inference import SpamPredictor

load_dotenv()
predictor = SpamPredictor()


async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Halo! Kirimkan teks SMS apa saja, dan SpamBuster akan mengecek apakah pesan tersebut SPAM atau HAM."
    )


async def handle_sms(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text
    res = predictor.predict(text)
    reply = (
        f"Hasil Klasifikasi: {res['label']}\n"
        f"Confidence: {res['confidence']}%\n"
        f"Probabilitas Spam: {res['prob_spam']}%\n"
        f"Probabilitas Ham: {res['prob_ham']}%\n"
        f"Latensi: {res['latency_ms']} ms"
    )
    await update.message.reply_text(reply)


def main():
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise ValueError("TELEGRAM_BOT_TOKEN belum diatur di file .env")
    app = ApplicationBuilder().token(token).build()
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_sms))
    app.run_polling()


if __name__ == "__main__":
    main()