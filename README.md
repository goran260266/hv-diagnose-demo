# Automotive HV-Batterie Diagnose-Assistent (RAG & LangGraph Demo)

Dieses Projekt demonstriert eine **geführte Werkstatt-Fehlersuche** für Hochvolt-Batterien mithilfe von **Qdrant Hybrid RAG (Dense + Sparse BM25)** und **LangGraph**.

## Installation & Start (mit `uv`)

1. **Umgebung & Pakete installieren:**
   ```bash
   uv sync
   ```
2. **API-Keys hinterlegen:**
   Benenne `.env.example` in `.env` um und trage deinen OpenAI- und/oder OpenRouter-Key ein.
3. **Schritt 1 testen (RAG-Evaluierung):**
   ```bash
   uv run evaluate_rag.py
   ```
4. **Schritt 2 starten (Werkstatt-Diagnose im Terminal):**
   ```bash
   uv run main.py
   ```
