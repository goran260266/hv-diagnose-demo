from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage

from src.hv_diagnose_demo.state import DiagnoseState
from src.hv_diagnose_demo.rag_engine import AutomotiveHybridRAG
from src.hv_diagnose_demo.llm_factory import get_llm


class DiagnoseAntwort(BaseModel):
    analyse_und_begruendung: str = Field(
        description="Kurze technische Begründung auf Basis von TSB, Schaltplan oder Handbuch."
    )
    naechste_anweisung_an_techniker: str = Field(
        description="Entweder die nächste konkrete Messanweisung (mit Sollwert) ODER die finale Reparaturmaßnahme."
    )
    diagnose_abgeschlossen: bool = Field(
        description="True, wenn die Fehlerursache eindeutig bewiesen ist. False, wenn noch gemessen werden muss."
    )


def rag_recherche_node(state: DiagnoseState):
    """Knoten 1: Holt alle relevanten Dokumente aus Qdrant Hybrid RAG."""
    rag = AutomotiveHybridRAG(
        daten_format=state["daten_format"],
        llm_provider=state["llm_provider"],
    )
    suchanfrage = f"Fehlercode {state['dtc_code']} {state['fahrzeug_plattform']} Diagnose Prüfschritte Sollwerte"
    treffer = rag.suche_wissen(suchanfrage=suchanfrage, dtc_code=state["dtc_code"], top_k=5)

    kontext_bloecke = [
        f"[{doc.metadata['quelle']} | ID: {doc.metadata['doc_id']}] {doc.page_content}"
        for doc in treffer
    ]
    rag_kontext = "\n".join(kontext_bloecke)

    return {
        "rag_kontext": rag_kontext,
        "verlauf": [f"Diagnose gestartet für Fahrzeug {state['fahrzeug_plattform']}, Fehlercode: {state['dtc_code']}"],
    }


def diagnose_agent_node(state: DiagnoseState):
    """Knoten 2: Analysiert RAG-Wissen + bisherige Messwerte und bestimmt den nächsten Schritt."""
    llm = get_llm(state["llm_provider"])
    structured_llm = llm.with_structured_output(DiagnoseAntwort)

    system_prompt = (
        "Du bist ein erfahrener Hochvolt-Diagnose-Ingenieur in einer Kfz-Werkstatt.\n"
        "Nutze AUSSCHLIESSLICH folgende abgerufene Dokumente aus der Wissensdatenbasis:\n\n"
        f"{state['rag_kontext']}\n\n"
        "Verbindliche Regeln:\n"
        "1. Schlage pro Schritt immer nur EINE konkrete Messung vor und nenne den exakten Sollwert.\n"
        "2. Sobald der Techniker einen Messwert nennt, der den Fehler eindeutig beweist (z. B. < 10 MOhm), "
        "setze 'diagnose_abgeschlossen' auf True und nenne die exakte Reparaturmaßnahme aus Handbuch/Reparaturbericht.\n"
        "3. Wenn ein gemessenes Bauteil in Ordnung ist (z. B. > 500 MOhm), leite anhand des Schaltplans den nächsten Prüfschritt ein."
    )

    bisheriger_verlauf = "\n".join(state["verlauf"])
    user_prompt = f"Bisheriger Diagnose-Verlauf:\n{bisheriger_verlauf}\n\nWie lautet dein nächster Schritt?"

    ergebnis: DiagnoseAntwort = structured_llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ])

    print("\n" + "=" * 65)
    print("🤖 KI-DIAGNOSE-ASSISTENT")
    print("=" * 65)
    print(f"📋 Analyse: {ergebnis.analyse_und_begruendung}")
    print(f"\n👉 {'FINALE REPARATUR-LÖSUNG' if ergebnis.diagnose_abgeschlossen else 'NÄCHSTE MESS-ANWEISUNG'}:")
    print(ergebnis.naechste_anweisung_an_techniker)

    neuer_verlauf = state["verlauf"] + [f"Assistent: {ergebnis.naechste_anweisung_an_techniker}"]

    return {
        "verlauf": neuer_verlauf,
        "letzte_anweisung": ergebnis.naechste_anweisung_an_techniker,
        "diagnose_abgeschlossen": ergebnis.diagnose_abgeschlossen,
    }


def techniker_eingabe_node(state: DiagnoseState):
    """Knoten 3: Platzhalter-Knoten nach dem Human-in-the-Loop Breakpoint."""
    return {}
