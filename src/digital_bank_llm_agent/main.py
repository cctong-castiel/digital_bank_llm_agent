import logging

from digital_bank_llm_agent.tools import (
    create_support_ticket,
    get_account_summary,
    initiate_transfer,
)
from digital_bank_llm_agent.security import Guardrails

# logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Tools
tools = [get_account_summary, create_support_ticket, initiate_transfer]





# run the whole agent journey
def chat(user_input: str, thread_id: str = "thread-123", user_id: str = "user-123"):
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
    