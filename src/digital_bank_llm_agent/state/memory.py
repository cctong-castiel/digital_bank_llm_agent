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


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    summary: str


async def summarize_memory(state: AgentState, config: RunnableConfig):
    """
    For short-term memory: Summarize older messages and delete them via RemoveMessage.

    Args:
        state AgentState: The current agent state containing messages and summary
        config RunnableConfig: Configuration containing the active LLM

    Return:
        dict: Updated state dictionary with new summary and deleted messages
    """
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

    active_llm = config.get("configurable", {}).get("llm")
    if active_llm is None:
        from digital_bank_llm_agent.agent import llm as default_llm

        active_llm = default_llm

    summary_response = await active_llm.ainvoke(summary_prompt)
    new_summary = summary_response.text.strip() if hasattr(summary_response, "text") else str(summary_response.content)

    # With add_messages reducer, old messages must be explicitly deleted using RemoveMessage
    delete_messages = [RemoveMessage(id=m.id) for m in old if m.id is not None]
    return {"summary": new_summary, "messages": delete_messages}

async def save_long_term_memory(
    state: AgentState,
    config: RunnableConfig,
    output_guardrail: Guardrails | None = None,
    *,
    store: BaseStore,
):
    """
    For long-term memory: Extract durable user facts/preferences for future threads.

    Args:
        state AgentState: The state with messages and summary
        config RunnableConfig: Configuration containing user_id and LLM
        output_guardrail Guardrails | None: Optional guardrails instance to sanitize facts
        store BaseStore: Store for persisting cross-thread memories

    Return:
        dict: Empty dictionary indicating completion
    """
    guardrail = output_guardrail or Guardrails()
    last_user_msg = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None,
    )
    if not last_user_msg:
        return {}

    configurable = config.get("configurable", {})
    active_llm = configurable.get("llm")
    if active_llm is None:
        from digital_bank_llm_agent.agent import llm as default_llm

        active_llm = default_llm

    # [LLM CALL - MEMORY EXTRACTION]
    extraction_response = await active_llm.ainvoke(
        "Extract any durable user preference or fact (e.g., city, stack, role) in 1 short sentence, "
        f"or reply NONE if nothing worth remembering long-term:\n{last_user_msg}"
    )
    extracted = extraction_response.text.strip() if hasattr(extraction_response, "text") else ""

    if extracted and extracted.upper() != "NONE":
        user_id = config["configurable"]["user_id"]

        # output guardrail
        safe_fact = guardrail.run_output_guardrails(text=extracted)
        store.put(("memories", user_id), str(uuid.uuid4()), {"text": safe_fact})

    return {}