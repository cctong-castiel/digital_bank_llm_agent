from typing import Any

from langchain_core.tools import tool

from digital_bank_llm_agent.servers.backend import (
    BackendToken,
    BankBackend,
)


# Tools for digital banking
@tool
def get_account_summary(
    bank_backend: BankBackend,
    customer_id: str,
    backend_token: BackendToken | None = None,
) -> dict[str, Any]:
    """
    Reads balance and account summary for one customer.

    Args:
        bank_backend BankBackend: Core banking backend instance
        customer_id str: Customer identifier whose accounts to query
        backend_token BackendToken | None: Scoped gateway token for backend authorization

    Return:
        dict[str, Any]: Customer ID and list of account summaries
    """
    return bank_backend.get_account_summary(
        customer_id=customer_id,
        backend_token=backend_token,
    )


@tool
def create_support_ticket(
    bank_backend: BankBackend,
    customer_id: str,
    subject: str,
    body: str,
    backend_token: BackendToken | None = None,
) -> dict[str, Any]:
    """
    Writes a support ticket for the session customer.

    Args:
        bank_backend BankBackend: Core banking backend instance
        customer_id str: Customer identifier filing the ticket
        subject str: Brief subject of the issue
        body str: Detailed body of the support request
        backend_token BackendToken | None: Scoped gateway token for backend authorization

    Return:
        dict[str, Any]: Ticket confirmation details
    """
    return bank_backend.create_support_ticket(
        customer_id=customer_id,
        subject=subject,
        body=body,
        backend_token=backend_token,
    )


@tool
def initiate_transfer(
    bank_backend: BankBackend,
    customer_id: str,
    source_account_id: str,
    destination_account_id: str,
    amount_cents: int,
    currency: str,
    backend_token: BackendToken | None = None,
) -> dict[str, Any]:
    """
    Moves money between accounts.

    Args:
        bank_backend BankBackend: Core banking backend instance
        customer_id str: Customer identifier authorizing the transfer
        source_account_id str: Source account identifier
        destination_account_id str: Destination account identifier
        amount_cents int: Transfer amount in cents
        currency str: Currency code
        backend_token BackendToken | None: Scoped gateway token for backend authorization

    Return:
        dict[str, Any]: Transfer confirmation details including new balance
    """
    return bank_backend.initiate_transfer(
        customer_id=customer_id,
        source_account_id=source_account_id,
        destination_account_id=destination_account_id,
        amount_cents=amount_cents,
        currency=currency,
        backend_token=backend_token,
    )


# Tools
tools = [get_account_summary, create_support_ticket, initiate_transfer]
