import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()


def get_llm(provider: str = "openai"):
    """Erstellt die LLM-Instanz wahlweise für OpenAI oder OpenRouter (gpt-4o-mini)."""
    provider = provider.strip().lower()

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY fehlt in der .env Datei!")
        return ChatOpenAI(
            model="gpt-4o-mini",
            api_key=api_key,
            temperature=0.0,
        )

    elif provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY fehlt in der .env Datei!")
        return ChatOpenAI(
            base_url="https://openrouter.ai/api/v1",
            model="openai/gpt-4o-mini",
            api_key=api_key,
            temperature=0.0,
        )

    else:
        raise ValueError("Ungültiger Provider! Bitte 'openai' oder 'openrouter' wählen.")
