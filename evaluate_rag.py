from src.hv_diagnose_demo.rag_evaluator import evaluiere_rag

if __name__ == "__main__":
    fmt = input("Datenformat für RAG-Test wählen (csv / json) [Standard: csv]: ").strip().lower() or "csv"
    prov = input("Embedding-Provider wählen (openai / openrouter) [Standard: openai]: ").strip().lower() or "openai"
    evaluiere_rag(daten_format=fmt, llm_provider=prov)
