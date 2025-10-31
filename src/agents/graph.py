from __future__ import annotations
from typing import Dict, Any, TypedDict
from langgraph.graph import StateGraph, END

from .prompts import STATUTE_QA_PROMPT, BRIEF_GENERATION_PROMPT, DEFENSE_CRITIC_PROMPT, JUDGE_RUBRIC_PROMPT

def build_graph(llm, rag, cfg: Dict[str, Any], task: str, light: bool = False):
    """
    llm: LLM instance
    rag: RAG instance
    task: "statute_qa" | "brief"
    """

    class State(TypedDict, total=False):
        query: str
        attorney: str
        defense: str
        judge: str
    graph = StateGraph(State)

    def attorney_node(state: State):
        query = state["query"]
        context_blocks = []
        for i, hit in enumerate(rag.retrieve(query)):
            context_blocks.append(f"[doc={i}] {hit['content'][:400]}")
        context = "\n\n".join(context_blocks)

        if task == "statute_qa":
            prompt = STATUTE_QA_PROMPT.format(question=query, context=context)
        else:
            prompt = BRIEF_GENERATION_PROMPT.format(facts=query, context=context)
        out = llm.generate(prompt)
        state["attorney"] = out
        return state

    def defense_node(state: State):
        submission = state["attorney"]
        prompt = DEFENSE_CRITIC_PROMPT.format(submission=submission)
        critique = llm.generate(prompt)
        state["defense"] = critique
        return state

    def judge_node(state: State):
        submission = state["attorney"] + "\n\nDefense critique:\n" + state.get("defense","")
        prompt = JUDGE_RUBRIC_PROMPT.format(submission=submission)
        verdict = llm.generate(prompt)
        state["judge"] = verdict
        return state

    graph.add_node("attorney", attorney_node)
    graph.set_entry_point("attorney")
    if light:
        graph.add_edge("attorney", END)
    else:
        graph.add_node("defense", defense_node)
        graph.add_node("judge", judge_node)
        graph.add_edge("attorney", "defense")
        graph.add_edge("defense", "judge")
        graph.add_edge("judge", END)

    return graph.compile()