from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from src.hv_diagnose_demo.state import DiagnoseState
from src.hv_diagnose_demo.nodes import rag_recherche_node, diagnose_agent_node, techniker_eingabe_node


def route_nach_ki(state: DiagnoseState) -> str:
    """Entscheidet, ob die Diagnose fertig ist oder auf eine Techniker-Messung gewartet wird."""
    if state["diagnose_abgeschlossen"]:
        return "ende"
    return "warte_auf_techniker"


def baue_diagnose_graph():
    """Erstellt und kompiliert den LangGraph-Workflow inklusive Human-in-the-Loop."""
    builder = StateGraph(DiagnoseState)

    builder.add_node("rag_recherche", rag_recherche_node)
    builder.add_node("diagnose_agent", diagnose_agent_node)
    builder.add_node("techniker_eingabe", techniker_eingabe_node)

    builder.add_edge(START, "rag_recherche")
    builder.add_edge("rag_recherche", "diagnose_agent")
    builder.add_conditional_edges(
        "diagnose_agent",
        route_nach_ki,
        {
            "ende": END,
            "warte_auf_techniker": "techniker_eingabe",
        },
    )
    builder.add_edge("techniker_eingabe", "diagnose_agent")

    memory = MemorySaver()
    return builder.compile(
        checkpointer=memory,
        interrupt_before=["techniker_eingabe"],
    )
