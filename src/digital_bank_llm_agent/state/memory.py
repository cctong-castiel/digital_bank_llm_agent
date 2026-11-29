import uuid
from typing import Annotated, TypedDict

from langchain_core.messages import (
    HumanMessage,
    RemoveMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph.message import add_messages
from langgraph.store.base import BaseStore

from digital_bank_llm_agent.security import Guardrails
from digital_bank_llm_agent.settings import summarizer
from digital_bank_llm_agent.agent import llm


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    summary: str

def summarize_memory(state: AgentState):
    '''
    For short-term memory: Summarize older messages and delete them via RemoveMessage

    Args:
        state AgentState: the state with messages and summary
    '''
    messages = state["messages"]
    if len(messages) <= 10:
        return {}

    # Walk back to a HumanMessage boundary so tool call/result pairs stay intact
    split_idx = len(messages) - 4
    while split_idx > 0 and not isinstance(messages[split_idx], HumanMessage):
        split_idx -= 1
    if split_idx <= 0:
        return {}

    old = messages[:split_idx]
    existing_summary = state.get("summary", "")
    summary_prompt = (
        f"Existing summary: {existing_summary or 'None'}\n"
        f"Extend this summary in 2 concise lines using these older messages:\n{old}"
    )
    # use llm to run summarization
    summarized_result = summarizer(summary_prompt, max_length=200, min_length=100)
    new_summary = summarized_result[0]["summary_text"]

    # With add_messages reducer, old messages must be explicitly deleted using RemoveMessage
    delete_messages = [RemoveMessage(id=m.id) for m in old if m.id is not None]
    return {"summary": new_summary, "messages": delete_messages}

async def save_long_term_memory(state: AgentState, config: RunnableConfig, output_guardrail: Guardrails, *, store: BaseStore):
    '''
    For long-term memory: Extract durable user facts/preferences for future threads.

    Args:
        state AgentState: the state with messages and summary
    '''
    last_user_msg = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None,
    )
    if not last_user_msg:
        return {}

    # [LLM CALL - MEMORY EXTRACTION]
    extracted = await llm.ainvoke(
        "Extract any durable user preference or fact (e.g., city, stack, role) in 1 short sentence, "
        f"or reply NONE if nothing worth remembering long-term:\n{last_user_msg}"
    ).content.strip()

    if extracted and extracted.upper() != "NONE":
        user_id = config["configurable"]["user_id"]

        # output guardrail
        safe_fact = output_guardrail(extracted)
        store.put(("memories", user_id), str(uuid.uuid4()), {"text": safe_fact})

    return {}