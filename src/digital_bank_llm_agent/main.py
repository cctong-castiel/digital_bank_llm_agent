import asyncio
import logging
from typing import Literal

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.memory import InMemoryStore

from digital_bank_llm_agent.agent import call_model
from digital_bank_llm_agent.security import Guardrails
from digital_bank_llm_agent.state import (
    AgentState,
    save_long_term_memory,
    summarize_memory,
)
from digital_bank_llm_agent.tools import bank_tools

# logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def should_continue(state: AgentState) -> Literal["tools", "short_term_memory"]:
    last = state["messages"][-1]
    if last.tool_calls:
        return "tools"
    return "short_term_memory"

# build the workflow
workflow = StateGraph(AgentState)
workflow.add_node("agent", call_model)
workflow.add_node("tools", ToolNode(bank_tools))
workflow.add_node("short_term_memory", summarize_memory)
workflow.add_node("long_term_memory", save_long_term_memory)

workflow.add_edge(START, "agent")
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {"tools": "tools", "short_term_memory": "short_term_memory"},
)
workflow.add_edge("tools", "agent")
workflow.add_edge("short_term_memory", "long_term_memory")
workflow.add_edge("long_term_memory", END)

# For short-term memory: Persists thread state in RAM (use SqliteSaver/PostgresSaver for disk)
checkpointer = MemorySaver()
# For long-term memory: Persists cross-thread user memories in RAM (use PostgresStore in prod)
store = InMemoryStore()

app = workflow.compile(checkpointer=checkpointer, store=store)

# run the whole agent journey
async def chat(user_input: str, thread_id: str = "thread-123", user_id: str = "user-123"):
    '''
    It is the main logic of one round chat conversation with the agent

    Args:
        user_input str: the user input message
        thread_id str: the chat conversational id
        user_id str: the identity ID of the user
    '''

    # input guardrail
    guardrails = Guardrails()
    input_guardrails_flag, user_input = guardrails.run_input_guardrails(text=user_input)
    if input_guardrails_flag:
        logger.info(f"GUARDRAILS: {user_input}")
        return

    # memory management - thread_id for short-term memory; user_id for long-term memory
    config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}

    # run workflow
    result = await app.ainvoke(
        {"messages": [HumanMessage(content=user_input)]},
        config=config,
    )

    logger.info(f"AI: {result["messages"][-1].content}")
    logger.info(
        f"Short-term memory: {len(result['messages'])} messages | "
        f"Summary: {bool(result.get('summary'))}]"
    )


async def main():

    return None


if __name__ == "__main__":
    asyncio.run(main())