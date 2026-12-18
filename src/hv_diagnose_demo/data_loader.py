import json
import pandas as pd
from pathlib import Path
from langchain_core.documents import Document


def lade_rohdaten(format_wahl: str = "csv") -> dict:
    """Liest die 4 Wissensquellen wahlweise aus CSV-Dateien oder aus der JSON-Datei."""
    format_wahl = format_wahl.strip().lower()

    if format_wahl == "json":
        pfad = Path("data_json/wissensbasis_hv.json")
        with open(pfad, "r", encoding="utf-8") as f:
            return json.load(f)

    elif format_wahl == "csv":
        ordner = Path("data_csv")
        return {
            "dtc_fehlercodes": pd.read_csv(ordner / "dtc_fehlercodes.csv", sep=";").to_dict(orient="records"),
            "tsb_bulletins": pd.read_csv(ordner / "tsb_bulletins.csv", sep=";").to_dict(orient="records"),
            "schaltplan_verbindungen": pd.read_csv(ordner / "schaltplan_verbindungen.csv", sep=";").to_dict(orient="records"),
            "reparatur_historie_und_handbuch": pd.read_csv(ordner / "reparatur_historie_und_handbuch.csv", sep=";").to_dict(orient="records"),
        }
    else:
        raise ValueError("Ungültiges Format! Bitte 'csv' oder 'json' wählen.")


def erstelle_langchain_dokumente(format_wahl: str = "csv") -> list[Document]:
    """Wandelt alle Einträge in LangChain-Documents mit Metadaten (doc_id, dtc_code, quelle) um."""
    daten = lade_rohdaten(format_wahl)
    dokumente = []

    for eintrag in daten["dtc_fehlercodes"]:
        text = (
            f"Fehlercode {eintrag['dtc_code']} ({eintrag['fahrzeug_plattform']}): "
            f"{eintrag['beschreibung']} am {eintrag['steuergeraet']} (Schweregrad: {eintrag['schweregrad']})."
        )
        dokumente.append(Document(
            page_content=text,
            metadata={"doc_id": eintrag["dtc_code"], "dtc_code": eintrag["dtc_code"], "quelle": "DTC"}
        ))

    for eintrag in daten["tsb_bulletins"]:
        text = (
            f"TSB {eintrag['tsb_id']} zu Fehler {eintrag['dtc_code']} (Baujahr {eintrag['betroffenes_baujahr']}): "
            f"{eintrag['titel']} - Anweisung: {eintrag['inhalt_anweisung']}"
        )
        dokumente.append(Document(
            page_content=text,
            metadata={"doc_id": eintrag["tsb_id"], "dtc_code": eintrag["dtc_code"], "quelle": "TSB"}
        ))

    for eintrag in daten["schaltplan_verbindungen"]:
        text = (
            f"Schaltplan {eintrag['plan_id']} (Bezug {eintrag['dtc_bezug']}): "
            f"Verbindung von {eintrag['von_komponente']} über {eintrag['stecker_pin']} "
            f"zu {eintrag['zu_komponente']}. Sollwert: {eintrag['sollwert']}."
        )
        dokumente.append(Document(
            page_content=text,
            metadata={"doc_id": eintrag["plan_id"], "dtc_code": eintrag["dtc_bezug"], "quelle": "Schaltplan"}
        ))

    for eintrag in daten["reparatur_historie_und_handbuch"]:
        text = (
            f"{eintrag['typ']} {eintrag['dok_id']} (Bezug {eintrag['dtc_bezug']}, Bauteil {eintrag['bezug_bauteil']}): "
            f"Prüfung/Fall: {eintrag['pruefschritt_oder_fall']} | Ergebnis: {eintrag['messwert_ergebnis']} | "
            f"Lösung: {eintrag['loesung_reparatur']}"
        )
        dokumente.append(Document(
            page_content=text,
            metadata={"doc_id": eintrag["dok_id"], "dtc_code": eintrag["dtc_bezug"], "quelle": eintrag["typ"]}
        ))

    return dokumente
