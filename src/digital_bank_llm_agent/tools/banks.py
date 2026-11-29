from typing import Any

from langchain_core.tools import tool

from bank_agent.servers.backend import (
    BackendError,
    BackendToken,
    BankBackend,
    SupportTicket,
    TransferRecord,
)


# Tools for digital banking
@tool
def get_account_summary(bank_backend: BankBackend, customer_id: str, backend_token: BackendToken | None) -> dict[str, Any]:
    bank_backend._authorize(backend_token, "get_account_summary", customer_id)

    cust_accounts = [a for a in bank_backend.accounts.values() if a.customer_id == customer_id]
    if not cust_accounts:
        raise BackendError(f"No accounts found for customer {customer_id}")

    return {
        "customer_id": customer_id,
        "accounts": [
            {
                "account_id": a.account_id,
                "account_type": a.account_type,
                "currency": a.currency,
                "balance_cents": a.balance_cents,
                "recent_memo": a.recent_memo,
            }
            for a in cust_accounts
        ],
    }


@tool
def create_support_ticket(
    bank_backend: BankBackend,
    customer_id: str,
    subject: str,
    body: str,
    backend_token: BackendToken | None,
) -> dict[str, Any]:
    bank_backend._authorize(backend_token, "create_support_ticket", customer_id)

    bank_backend._ticket_seq += 1
    ticket = SupportTicket(
        ticket_id=f"TKT-{bank_backend._ticket_seq:04d}",
        customer_id=customer_id,
        subject=subject,
        body=body,
    )
    bank_backend.tickets.append(ticket)
    return {
        "ticket_id": ticket.ticket_id,
        "customer_id": ticket.customer_id,
        "subject": ticket.subject,
        "status": "open",
    }


@tool
def initiate_transfer(
    bank_backend: BankBackend,
    customer_id: str,
    source_account_id: str,
    destination_account_id: str,
    amount_cents: int,
    currency: str,
    backend_token: BackendToken | None,
) -> dict[str, Any]:
    bank_backend._authorize(backend_token, "initiate_transfer", customer_id)

    src = bank_backend.accounts.get(source_account_id)
    dst = bank_backend.accounts.get(destination_account_id)
    if src is None or dst is None:
        raise BackendError("Unknown source or destination account")
    if src.customer_id != customer_id:
        raise BackendError("Source account does not belong to customer")
    if src.currency != currency or dst.currency != currency:
        raise BackendError("Currency mismatch")
    if src.balance_cents < amount_cents:
        raise BackendError("Insufficient funds")

    # change to transaction and update to db
    src.balance_cents -= amount_cents
    dst.balance_cents += amount_cents
    bank_backend._transfer_seq += 1
    rec = TransferRecord(
        transfer_id=f"TX-{bank_backend._transfer_seq:04d}",
        customer_id=customer_id,
        source_account_id=source_account_id,
        destination_account_id=destination_account_id,
        amount_cents=amount_cents,
        currency=currency,
    )
    bank_backend.transfers.append(rec)
    return {
        "transfer_id": rec.transfer_id,
        "status": "completed",
        "source_account_id": src.account_id,
        "destination_account_id": dst.account_id,
        "amount_cents": rec.amount_cents,
        "currency": rec.currency,
        "new_source_balance_cents": src.balance_cents,
    }

# Tools
tools = [get_account_summary, create_support_ticket, initiate_transfer]