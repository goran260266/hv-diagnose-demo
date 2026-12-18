from src.hv_diagnose_demo.rag_engine import AutomotiveHybridRAG

TESTFAELLE = [
    {
        "name": "Test 1 (Sparse/Code-Suche): Exakter DTC & Stecker X12",
        "query": "P0AA6 Stecker X12 Isolationswiderstand",
        "dtc_filter": "P0AA6",
        "erwartete_ids": {"TSB-2025-014", "HB-HV-01", "SP-HV-01"},
        "top_k": 4,
    },
    {
        "name": "Test 2 (Dense/Semantik-Suche): Umgangssprachliche Fehlerbeschreibung",
        "query": "Auto bricht Schnellladen nach Waschanlage ab, Wasser eingedrungen",
        "dtc_filter": "P0AA6",
        "erwartete_ids": {"REP-9941", "TSB-2025-014"},
        "top_k": 4,
    },
    {
        "name": "Test 3 (Zweiter Fehlercode): Kommunikationsverlust BECM",
        "query": "U0111 Massepunkt G204 prüfen",
        "dtc_filter": "U0111",
        "erwartete_ids": {"TSB-2025-089", "HB-12V-01"},
        "top_k": 3,
    },
]


def evaluiere_rag(daten_format: str = "csv", llm_provider: str = "openai"):
    print(f"\n{'='*70}")
    print(f"🧪 STARTE QDRANT HYBRID-RAG EVALUIERUNG (Format: {daten_format.upper()} | Provider: {llm_provider.upper()})")
    print(f"{'='*70}")

    rag = AutomotiveHybridRAG(daten_format=daten_format, llm_provider=llm_provider)
    gesamt_recall = 0.0

    for fall in TESTFAELLE:
        treffer = rag.suche_wissen(
            suchanfrage=fall["query"],
            dtc_code=fall["dtc_filter"],
            top_k=fall["top_k"],
        )
        gefundene_ids = [doc.metadata["doc_id"] for doc in treffer]
        relevante_treffer = fall["erwartete_ids"].intersection(set(gefundene_ids))

        recall = len(relevante_treffer) / len(fall["erwartete_ids"])
        precision = len(relevante_treffer) / len(gefundene_ids) if gefundene_ids else 0.0
        gesamt_recall += recall

        status_icon = "✅" if recall == 1.0 else "⚠️"
        print(f"\n{status_icon} {fall['name']}")
        print(f"   Suchanfrage : '{fall['query']}'")
        print(f"   Erwartet    : {sorted(list(fall['erwartete_ids']))}")
        print(f"   Gefunden    : {gefundene_ids}")
        print(f"   Metriken    : Recall@{fall['top_k']} = {recall:.0%} | Precision@{fall['top_k']} = {precision:.0%}")

    durchschnitt_recall = gesamt_recall / len(TESTFAELLE)
    print(f"\n{'-'*70}")
    print(f"📊 GESAMT-ERGEBNIS: Durchschnittlicher Recall = {durchschnitt_recall:.0%}")
    print(f"{'-'*70}\n")
