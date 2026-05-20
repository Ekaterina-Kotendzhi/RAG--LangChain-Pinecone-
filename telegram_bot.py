"""
Telegram-интерфейс для RAG-агента на PyTelegramBotAPI (telebot).

Умный помощник: вопросы с поиском в Pinecone, чтение HTML-страниц по URL,
личная память (эмбеддинги), добавление фрагментов в общую базу — см. rag_agent.smart_reply.
"""

from __future__ import annotations

import html
import logging
import os

from dotenv import load_dotenv
from telebot import TeleBot, types

from rag_agent import RAGAgent, RAGAgentConfig, TELEGRAM_HELP_HTML

logger = logging.getLogger(__name__)

_MAX_MSG = 3900

_HINT_REPLIES: dict[str, str] = {
    "💬 Вопрос": (
        "✍️ <b>Вопрос</b>\nНапиши сообщение с вопросом — я сначала поищу релевантное в векторной базе, "
        "потом сформулирую ответ."
    ),
    "🔗 В базу по URL": (
        "🌐 <b>Страница в базу</b>\nПример:\n<code>Прочитай страницу https://example.com и кратко опиши</code>\n"
        "Нужны слова «прочитай страницу» / read the page и ссылка с http(s)."
    ),
    "📝 Запомнить…": (
        "🧠 <b>Личная память</b>\nПримеры:\n"
        "<code>Запомни, я предпочитаю короткие ответы</code>\n"
        "или: <code>Меня зовут …</code>, <code>Мне важно …</code>"
    ),
    "📚 В общую базу…": (
        "📖 <b>Общая база знаний</b>\n"
        "<code>Добавь в базу знаний: здесь текст факта или инструкции…</code>"
    ),
}


def _welcome_html(user_name: str | None) -> str:
    who = html.escape(user_name or "друг")
    return (
        f"🤖 <b>Привет, {who}!</b>\n\n"
        "Я RAG-помощник: отвечаю с опорой на <b>Pinecone</b>, умею читать <b>HTML по URL</b>, "
        "запоминать важное <b>про тебя</b> (векторная память) и добавлять текст в <b>общую базу</b>.\n\n"
        "👇 Выбери подсказку на клавиатуре или сразу напиши сообщение."
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    load_dotenv()
    os.environ.setdefault("USER_AGENT", "RAGAgent-Telegram/1.0")

    token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    if not token:
        raise SystemExit("Задайте TELEGRAM_BOT_TOKEN в .env")

    agent = RAGAgent(RAGAgentConfig.from_env())
    bot = TeleBot(token, parse_mode="HTML")

    kb = types.ReplyKeyboardMarkup(resize_keyboard=True, row_width=2)
    kb.add(
        types.KeyboardButton("💬 Вопрос"),
        types.KeyboardButton("🔗 В базу по URL"),
    )
    kb.add(
        types.KeyboardButton("📝 Запомнить…"),
        types.KeyboardButton("📚 В общую базу…"),
    )
    kb.add(
        types.KeyboardButton("📊 Статус"),
        types.KeyboardButton("ℹ️ Помощь"),
    )

    @bot.message_handler(commands=["start"])
    def cmd_start(message: types.Message) -> None:
        name = message.from_user.first_name if message.from_user else None
        bot.send_message(
            message.chat.id,
            _welcome_html(name),
            reply_markup=kb,
        )

    @bot.message_handler(commands=["help"])
    def cmd_help(message: types.Message) -> None:
        bot.send_message(message.chat.id, TELEGRAM_HELP_HTML, reply_markup=kb)

    @bot.message_handler(commands=["status"])
    def cmd_status(message: types.Message) -> None:
        uid = str(message.from_user.id) if message.from_user else "0"
        text = agent.smart_reply("📊 Статус", uid)
        bot.send_message(message.chat.id, html.escape(text))

    @bot.message_handler(content_types=["text"])
    def on_text(message: types.Message) -> None:
        raw = (message.text or "").strip()
        if not raw:
            return
        uid = str(message.from_user.id) if message.from_user else "0"

        if raw in _HINT_REPLIES:
            bot.send_message(message.chat.id, _HINT_REPLIES[raw], reply_markup=kb)
            return

        bot.send_chat_action(message.chat.id, "typing")
        try:
            reply = agent.smart_reply(raw, uid)
        except Exception as exc:
            logger.exception("smart_reply failed")
            reply = f"⚠️ Ошибка: {exc}"

        safe = html.escape(reply)
        if len(safe) > _MAX_MSG:
            safe = safe[: _MAX_MSG - 1] + "…"
        bot.send_message(message.chat.id, safe)

    print("🚀 Telegram-бот (PyTelegramBotAPI) запущен. Ctrl+C — остановка.")
    bot.infinity_polling(skip_pending=True, interval=0, timeout=60)


if __name__ == "__main__":
    main()
