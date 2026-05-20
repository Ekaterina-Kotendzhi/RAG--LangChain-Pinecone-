# RAG-агент (LangChain + Pinecone)

Проект содержит класс **`RAGAgent`**: семантический поиск в **Pinecone**, чат через **OpenAI-совместимый API** (в т.ч. свой `base_url`), инструмент RAG с **`@tool`**, эвристическая загрузка **веб-страниц по URL**, **личная память** и **добавление текста в общую базу** (эмбеддинги в Pinecone). Telegram: **`telegram_bot.py`** на **PyTelegramBotAPI** (`telebot`), интерфейс с эмодзи и клавиатурой — вызов **`smart_reply`**. Логика — **`rag_agent.py`**.

## Возможности

- **Pinecone** — запись чанков и поиск через официальный клиент `pinecone` и класс `PineconeEmbeddingStore` в `rag_agent.py` (эмбеддинги — `OpenAIEmbeddings`).
- **Агент** — `create_agent` из LangChain, системный промпт и инструмент `retrieve_context` для RAG (с учётом `user_id`: своя память + общая база).
- **URL** — если в сообщении есть ссылка и фразы вроде «прочитай страницу» / «read this page», страница парсится, режется на чанки, индексируется в Pinecone, затем агент отвечает на исходный вопрос.
- **Память о пользователе** — эвристика «запомни / меня зовут / …» → векторы с `kind=user_memory` и `memory_user_id` (доступны только этому пользователю при поиске).
- **Общая база** — префиксы вроде «Добавь в базу знаний: …» → чанки с `kind=user_knowledge` (видны всем при поиске).
- **Telegram** — кнопки-подсказки, `/start`, `/help`, `/status`, ответы с экранированием HTML.

## Требования

- **Python 3.11+**, в том числе **3.14**: векторное хранилище реализовано через официальный **`pinecone`** SDK (пакет `langchain-pinecone` не используется: на 3.14 в PyPI для него доступна только старая сборка с `numpy<2` и сборкой NumPy из исходников).

## Установка

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Шаблон переменных: **`.env.example`**. Скопируйте в **`.env`** и заполните:

`copy .env.example .env` (Windows) или `cp .env.example .env`.

## Переменные окружения

| Переменная | Обязательно | Описание |
|------------|-------------|----------|
| `OPENAI_API_KEY` | да | Ключ API |
| `PINECONE_API_KEY` | да | Ключ Pinecone |
| `PINECONE_INDEX_NAME` | да | Имя индекса (размерность должна совпадать с моделью эмбеддингов) |
| `OPENAI_BASE_URL` | нет | Свой OpenAI-совместимый endpoint (например `https://.../v1`) |
| `OPENAI_CHAT_MODEL` | нет | По умолчанию `gpt-4o-mini` |
| `OPENAI_EMBEDDING_MODEL` | нет | По умолчанию `text-embedding-3-small` |
| `RAG_RETRIEVAL_K` | нет | Число документов в выдаче поиска (по умолчанию `4`) |
| `RAG_CHUNK_SIZE` | нет | Размер чанка при разбиении URL (по умолчанию `1000`) |
| `RAG_CHUNK_OVERLAP` | нет | Перекрытие чанков (по умолчанию `200`) |
| `TELEGRAM_BOT_TOKEN` | нет (нужен для бота) | Токен от [@BotFather](https://t.me/BotFather) |

## Запуск

**Демонстрация в консоли** (оформленный вывод: подключение, примеры вопросов, добавление трёх тестовых документов в индекс, вопрос с URL; вызываются LLM и Pinecone — нужны ключи и квоты API):

```bash
python rag_agent.py
```

**Пример диалога** (нужны все ключи и рабочий чат-эндпоинт):

```bash
python example.py
```

**Telegram** (библиотека **PyTelegramBotAPI**, пакет `pyTelegramBotAPI`; нужен `TELEGRAM_BOT_TOKEN` в `.env` и те же ключи, что для агента):

```bash
python telegram_bot.py
```

## Использование в коде

```python
from dotenv import load_dotenv
from rag_agent import RAGAgent, RAGAgentConfig

load_dotenv()
agent = RAGAgent(RAGAgentConfig.from_env())

# явная проверка связи
agent.verify_vector_connection()

# вопрос с учётом личной памяти пользователя (Telegram user id)
answer = agent.ask("Что ты обо мне запомнил?", user_id="123456789")

# маршрутизация: память / база знаний / вопрос (как в боте)
reply = agent.smart_reply("Запомни, я люблю краткие ответы", user_id="123456789")
print(reply)
```

Основные методы **`RAGAgent`**: **`smart_reply`**, `ask` / **`query`** (опционально **`user_id`**), `ingest_url`, `maybe_ingest_urls_from_message`, **`save_user_memory`**, **`add_knowledge_from_user_text`**, **`verify_vector_connection`** / **`test_connection`**, **`add_knowledge_documents`**, **`index_vector_count`**.

## Структура репозитория

| Файл | Назначение |
|------|------------|
| `rag_agent.py` | Класс агента, инструменты, точка входа для теста Pinecone |
| `example.py` | Минимальный пример вызова |
| `telegram_bot.py` | Telegram на PyTelegramBotAPI: клавиатура, `smart_reply` |
| `.env.example` | Пример переменных окружения (в репозиторий можно коммитить) |
| `requirements.txt` | Зависимости |

## Документация LangChain

Актуальные паттерны: [RAG / агент](https://docs.langchain.com/oss/python/langchain/rag), [модели и `base_url`](https://docs.langchain.com/oss/python/concepts/providers-and-models), [клиент Pinecone](https://docs.pinecone.io/).
