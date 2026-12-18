from typing import TypedDict, List


class DiagnoseState(TypedDict):
    daten_format: str
    llm_provider: str
    dtc_code: str
    fahrzeug_plattform: str
    rag_kontext: str
    verlauf: List[str]
    letzte_anweisung: str
    diagnose_abgeschlossen: bool
