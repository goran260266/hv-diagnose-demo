import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from src.hv_diagnose_demo.data_loader import erstelle_langchain_dokumente
from src.hv_diagnose_demo.rag_engine import AutomotiveHybridRAG
from src.hv_diagnose_demo.llm_factory import get_llm

load_dotenv()


def fuehre_startroutine_aus(daten_format: str = "csv", llm_provider: str = "openai") -> AutomotiveHybridRAG:
    """
    Prüft vor dem Start der Werkstatt-Diagnose alle Systemkomponenten:
    1. API-Keys (.env)
    2. Wissensdatenbasis (CSV / JSON)
    3. Qdrant Hybrid RAG (Dense + Sparse)
    4. KI-Provider Verbindung (Ping)
    """
    print("\n" + "=" * 65)
    print("🔍 SYSTEM-STARTROUTINE (HEALTH CHECK)")
    print("=" * 65)

    key_name = "OPENROUTER_API_KEY" if llm_provider.lower() == "openrouter" else "OPENAI_API_KEY"
    if not os.getenv(key_name):
        raise RuntimeError(f"[FEHLER] {key_name} ist in der .env Datei nicht gesetzt!")
    print(f"[OK] .env Konfiguration & {key_name} gefunden")

    if daten_format.lower() == "csv":
        benoetigte_dateien = [
            "data_csv/dtc_fehlercodes.csv",
            "data_csv/tsb_bulletins.csv",
            "data_csv/schaltplan_verbindungen.csv",
            "data_csv/reparatur_historie_und_handbuch.csv",
        ]
        for datei in benoetigte_dateien:
            if not Path(datei).exists():
                raise FileNotFoundError(f"[FEHLER] CSV-Datei fehlt: {datei}")
    elif daten_format.lower() == "json":
        if not Path("data_json/wissensbasis_hv.json").exists():
            raise FileNotFoundError("[FEHLER] JSON-Datei fehlt: data_json/wissensbasis_hv.json")

    docs = erstelle_langchain_dokumente(daten_format)
    print(f"[OK] Wissensdatenbasis ({daten_format.upper()}) vollständig geladen ({len(docs)} Einträge)")

    rag = AutomotiveHybridRAG(daten_format=daten_format, llm_provider=llm_provider)
    test_treffer = rag.suche_wissen("P0AA6", dtc_code="P0AA6", top_k=1)
    if not test_treffer:
        raise RuntimeError("[FEHLER] Qdrant Hybrid RAG lieferte keine Test-Treffer!")
    print("[OK] Qdrant Hybrid RAG (Dense + Sparse BM25) einsatzbereit")

    llm = get_llm(llm_provider)
    antwort = llm.invoke([HumanMessage(content="Antworte nur mit: BEREIT")])
    if not antwort.content:
        raise RuntimeError(f"[FEHLER] Keine Antwort vom Provider {llm_provider}!")
    print(f"[OK] KI-Provider ({llm_provider.upper()} / gpt-4o-mini) antwortet")

    print("-" * 65)
    print("✅ SYSTEM BEREIT FÜR WERKSTATT-DIAGNOSE!")
    print("=" * 65 + "\n")

    return rag


def fuehre_health_check_durch(format_wahl: str = "csv", provider: str = "openai") -> tuple[bool, str]:
    """Streamlit-kompatible Startprüfung mit Ergebnis statt Ausnahme.

    Die ausführliche Startroutine bleibt unverändert und kann weiterhin
    direkt über ``fuehre_startroutine_aus`` aus der Kommandozeile genutzt werden.
    """
    try:
        fuehre_startroutine_aus(daten_format=format_wahl, llm_provider=provider)
        return True, "Alle Komponenten sind einsatzbereit."
    except Exception as exc:
        return False, str(exc)
