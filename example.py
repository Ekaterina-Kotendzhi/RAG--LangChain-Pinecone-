"""
Пример использования RAGAgent (LangChain: create_agent, ChatOpenAI с base_url, Pinecone).

Перед запуском задайте в .env или окружении:
OPENAI_API_KEY, OPENAI_BASE_URL (опционально), PINECONE_API_KEY, PINECONE_INDEX_NAME
"""

from dotenv import load_dotenv

from rag_agent import RAGAgent, RAGAgentConfig


def main() -> None:
    load_dotenv()
    agent = RAGAgent(RAGAgentConfig.from_env())
    reply = agent.ask("Кратко: что такое RAG? Используй поиск по базе, если есть данные.")
    print(reply)


if __name__ == "__main__":
    main()
