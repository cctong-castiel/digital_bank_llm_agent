"""LangChain tool interfaces for digital banking operations.

Exposes the three stubbed tools defined in problem.md:
1. get_account_summary: Reads balance for one customer (read tier)
2. create_support_ticket: Writes a ticket for the session customer (write tier)
3. initiate_transfer: Moves money between accounts (money tier)

All operations delegate to BankBackend which enforces credential authorization
and executes atomic SQLite transactions.
"""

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
    """Reads balance and account summary for one customer."""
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
    """Writes a support ticket for the session customer."""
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
    """Moves money between accounts."""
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
