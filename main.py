from src.hv_diagnose_demo.health_check import fuehre_startroutine_aus
from src.hv_diagnose_demo.graph import baue_diagnose_graph

if __name__ == "__main__":
    print("🚗 AUTOMOTIVE HV-BATTERIE DIAGNOSE-SYSTEM")
    fmt_wahl = input("Datenformat wählen (csv / json) [Standard: csv]: ").strip().lower() or "csv"
    llm_wahl = input("KI-Provider wählen (openai / openrouter) [Standard: openai]: ").strip().lower() or "openai"

    fuehre_startroutine_aus(daten_format=fmt_wahl, llm_provider=llm_wahl)

    graph = baue_diagnose_graph()
    config = {"configurable": {"thread_id": "werkstatt-auftrag-001"}}

    dtc_input = input("Fehlercode eingeben (z. B. P0AA6 oder U0111) [Standard: P0AA6]: ").strip().upper() or "P0AA6"

    initial_state = {
        "daten_format": fmt_wahl,
        "llm_provider": llm_wahl,
        "dtc_code": dtc_input,
        "fahrzeug_plattform": "EV-Platform-Gen3",
    }

    graph.invoke(initial_state, config)

    while True:
        status = graph.get_state(config)
        if not status.next:
            print("\n" + "=" * 65)
            print("✅ WERKSTATT-DIAGNOSE ERFOLGREICH ABGESCHLOSSEN")
            print("=" * 65)
            break

        messwert = input("\n📟 Messwert / Beobachtung vom Techniker eingeben (z.B. '2.4 MOhm' oder '650 MOhm'): ")
        aktueller_verlauf = status.values["verlauf"] + [f"Techniker-Rückmeldung: {messwert}"]
        graph.update_state(config, {"verlauf": aktueller_verlauf})
        graph.invoke(None, config)
