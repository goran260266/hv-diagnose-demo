import uuid

import streamlit as st

from src.hv_diagnose_demo.health_check import fuehre_health_check_durch
from src.hv_diagnose_demo.graph import baue_diagnose_graph


st.set_page_config(
    page_title="HV-Batterie Diagnose-Assistent",
    page_icon="🔋",
    layout="wide",
)

st.title("🔋 HV-Batterie Werkstatt-Diagnose-Assistent")
st.caption("Hybrid RAG (Qdrant Dense + Sparse BM25) & LangGraph Human-in-the-Loop")

# --- Seitenleiste: Konfiguration & System-Check ---
with st.sidebar:
    st.header("⚙️ Werkstatt-Konfiguration")
    format_wahl = st.selectbox(
        "Wissensdatenbasis",
        options=["csv", "json"],
        index=0,
        help="Wählt zwischen den Excel-kompatiblen CSV-Tabellen oder der gebündelten JSON-Datei.",
    )
    provider_wahl = st.selectbox(
        "KI-Provider (LLM)",
        options=["openai", "openrouter"],
        index=1,
        help="Schaltet zwischen OpenAI (gpt-4o-mini) und OpenRouter (openai/gpt-4o-mini) um.",
    )

    if st.button("🔄 Neue Diagnose starten", use_container_width=True):
        for key in ["thread_id", "messages", "graph", "rag_docs", "wartet_auf_techniker"]:
            st.session_state.pop(key, None)
        st.rerun()

    st.divider()
    st.subheader("🩺 System-Startroutine")
    try:
        check_ok, check_details = fuehre_health_check_durch(
            format_wahl=format_wahl, provider=provider_wahl
        )
        if check_ok:
            st.success("Status: OK – Alle Systeme bereit")
        else:
            st.error("Status: FEHLER – Bitte Konfiguration prüfen")
        with st.expander("Check-Details anzeigen", expanded=not check_ok):
            st.write(check_details)
    except Exception as exc:
        check_ok = False
        st.error(f"Health-Check fehlgeschlagen: {exc}")


if not check_ok:
    st.warning("Bitte beheben Sie zuerst die Fehler in der Seitenleiste (z. B. .env API-Keys), bevor Sie starten.")
    st.stop()

# --- Session State initialisieren ---
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "rag_kontext" not in st.session_state:
    st.session_state.rag_kontext = ""
if "wartet_auf_techniker" not in st.session_state:
    st.session_state.wartet_auf_techniker = False

graph = baue_diagnose_graph()
config = {"configurable": {"thread_id": st.session_state.thread_id}}

# --- Hauptbereich: Chat & RAG-Quellen ---
col_chat, col_sources = st.columns([2, 1])

with col_chat:
    st.subheader("💬 Geführter Diagnose-Dialog")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    eingabe_hinweis = (
        "Messwert oder Prüfergebnis eingeben (z. B. 'Stecker X12 feucht, 4 MOhm')..."
        if st.session_state.wartet_auf_techniker
        else "Fehlercode (DTC) & Symptom eingeben (z. B. 'P0AA6 Isolationsfehler beim Laden')..."
    )

    if user_input := st.chat_input(eingabe_hinweis):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Analysiere Fahrzeugdaten & Wissensbasis..."):
                if not st.session_state.wartet_auf_techniker:
                    dtc_code = next(
                        (wort.upper() for wort in user_input.split() if wort.upper().startswith("P") and len(wort) >= 4),
                        "P0AA6",
                    )
                    initial_state = {
                        "daten_format": format_wahl,
                        "llm_provider": provider_wahl,
                        "dtc_code": dtc_code,
                        "fahrzeug_plattform": "EV-Platform-Gen3",
                        "rag_kontext": "",
                        "verlauf": [],
                        "letzte_anweisung": "",
                        "diagnose_abgeschlossen": False,
                    }
                    graph.invoke(initial_state, config=config)
                else:
                    state_snapshot = graph.get_state(config)
                    aktuelle_werte = state_snapshot.values if state_snapshot else {}
                    verlauf = list(aktuelle_werte.get("verlauf", []))
                    verlauf.append(f"Techniker-Rückmeldung: {user_input}")
                    graph.update_state(
                        config,
                        {
                            "daten_format": aktuelle_werte.get("daten_format", format_wahl),
                            "llm_provider": aktuelle_werte.get("llm_provider", provider_wahl),
                            "dtc_code": aktuelle_werte.get("dtc_code", "P0AA6"),
                            "fahrzeug_plattform": aktuelle_werte.get("fahrzeug_plattform", "EV-Platform-Gen3"),
                            "rag_kontext": aktuelle_werte.get("rag_kontext", ""),
                            "verlauf": verlauf,
                            "letzte_anweisung": aktuelle_werte.get("letzte_anweisung", ""),
                            "diagnose_abgeschlossen": aktuelle_werte.get("diagnose_abgeschlossen", False),
                        },
                        as_node="techniker_eingabe",
                    )
                    graph.invoke(None, config=config)

                state_snapshot = graph.get_state(config)
                values = state_snapshot.values if state_snapshot else {}

                st.session_state.rag_kontext = values.get("rag_kontext", "")
                antwort = values.get("letzte_anweisung") or "Diagnose wurde gestartet."

                st.markdown(antwort)
                st.session_state.messages.append({"role": "assistant", "content": antwort})

                st.session_state.wartet_auf_techniker = bool(
                    state_snapshot and state_snapshot.next
                )
                st.rerun()

with col_sources:
    st.subheader("📚 Gefundene Wissensquellen (RAG)")
    if not st.session_state.rag_kontext:
        st.info("Noch keine Dokumente abgerufen. Starten Sie eine Diagnose mit einem Fehlercode (z. B. P0AA6).")
    else:
        st.markdown(st.session_state.rag_kontext)
