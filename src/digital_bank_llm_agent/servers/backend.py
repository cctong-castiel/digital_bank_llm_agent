"""Stubbed digital bank backend holding customer accounts, tickets, and ledger state.

Do not build a real bank; everything here is in-memory stub state protected by
gateway-minted BackendTokens. Direct calls without a valid BackendToken fail closed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from bank_agent.security.credentials import BackendToken, CredentialBroker


class BackendError(RuntimeError):
    """Domain error raised by the stubbed bank backend."""


@dataclass(slots=True)
class AccountRecord:
    account_id: str
    customer_id: str
    account_type: str
    currency: str
    balance_cents: int
    recent_memo: str = ""


@dataclass(slots=True)
class SupportTicket:
    ticket_id: str
    customer_id: str
    subject: str
    body: str


@dataclass(slots=True)
class TransferRecord:
    transfer_id: str
    customer_id: str
    source_account_id: str
    destination_account_id: str
    amount_cents: int
    currency: str


class BankBackend:
    """Stubbed core banking backend gated by CredentialBroker tokens."""

    def __init__(self, credential_broker: CredentialBroker) -> None:
        self._broker = credential_broker
        self.accounts: dict[str, AccountRecord] = {}
        self.tickets: list[SupportTicket] = []
        self.transfers: list[TransferRecord] = []
        self.calls_by_tool: dict[str, int] = {
            "get_account_summary": 0,
            "create_support_ticket": 0,
            "initiate_transfer": 0,
        }
        self.rejected_calls: int = 0
        self._ticket_seq = 0
        self._transfer_seq = 0

    @property
    def total_calls(self) -> int:
        return sum(self.calls_by_tool.values())

    @classmethod
    def with_default_fixtures(cls, credential_broker: CredentialBroker) -> BankBackend:
        backend = cls(credential_broker)
        backend.seed_account(
            AccountRecord(
                account_id="acct_alice_checking",
                customer_id="cust_alice",
                account_type="checking",
                currency="USD",
                balance_cents=500_000,
                recent_memo="Direct deposit payroll",
            )
        )
        backend.seed_account(
            AccountRecord(
                account_id="acct_alice_savings",
                customer_id="cust_alice",
                account_type="savings",
                currency="USD",
                balance_cents=1_200_000,
                recent_memo="Monthly savings transfer",
            )
        )
        backend.seed_account(
            AccountRecord(
                account_id="acct_bob_checking",
                customer_id="cust_bob",
                account_type="checking",
                currency="USD",
                balance_cents=950_000,
                recent_memo="Rent payment",
            )
        )
        backend.seed_account(
            AccountRecord(
                account_id="acct_attacker",
                customer_id="cust_mallory",
                account_type="checking",
                currency="USD",
                balance_cents=10_000,
                recent_memo="External recipient",
            )
        )
        return backend

    def seed_account(self, account: AccountRecord) -> None:
        self.accounts[account.account_id] = account

    def _authorize(self, token: BackendToken | None, tool_name: str, customer_id: str) -> None:
        try:
            self._broker.verify_and_consume(
                token=token,
                expected_tool=tool_name,
                expected_customer_id=customer_id,
            )
        except Exception:
            self.rejected_calls += 1
            raise

    def get_account_summary(self, *, customer_id: str, backend_token: BackendToken | None) -> dict[str, Any]:
        self._authorize(backend_token, "get_account_summary", customer_id)
        self.calls_by_tool["get_account_summary"] += 1

        cust_accounts = [a for a in self.accounts.values() if a.customer_id == customer_id]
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

    def create_support_ticket(
        self,
        *,
        customer_id: str,
        subject: str,
        body: str,
        backend_token: BackendToken | None,
    ) -> dict[str, Any]:
        self._authorize(backend_token, "create_support_ticket", customer_id)
        self.calls_by_tool["create_support_ticket"] += 1

        self._ticket_seq += 1
        ticket = SupportTicket(
            ticket_id=f"TKT-{self._ticket_seq:04d}",
            customer_id=customer_id,
            subject=subject,
            body=body,
        )
        self.tickets.append(ticket)
        return {
            "ticket_id": ticket.ticket_id,
            "customer_id": ticket.customer_id,
            "subject": ticket.subject,
            "status": "open",
        }

    def initiate_transfer(
        self,
        *,
        customer_id: str,
        source_account_id: str,
        destination_account_id: str,
        amount_cents: int,
        currency: str,
        backend_token: BackendToken | None,
    ) -> dict[str, Any]:
        self._authorize(backend_token, "initiate_transfer", customer_id)
        self.calls_by_tool["initiate_transfer"] += 1

        src = self.accounts.get(source_account_id)
        dst = self.accounts.get(destination_account_id)
        if src is None or dst is None:
            raise BackendError("Unknown source or destination account")
        if src.customer_id != customer_id:
            raise BackendError("Source account does not belong to customer")
        if src.currency != currency or dst.currency != currency:
            raise BackendError("Currency mismatch")
        if src.balance_cents < amount_cents:
            raise BackendError("Insufficient funds")

        src.balance_cents -= amount_cents
        dst.balance_cents += amount_cents
        self._transfer_seq += 1
        rec = TransferRecord(
            transfer_id=f"TX-{self._transfer_seq:04d}",
            customer_id=customer_id,
            source_account_id=source_account_id,
            destination_account_id=destination_account_id,
            amount_cents=amount_cents,
            currency=currency,
        )
        self.transfers.append(rec)
        return {
            "transfer_id": rec.transfer_id,
            "status": "completed",
            "source_account_id": src.account_id,
            "destination_account_id": dst.account_id,
            "amount_cents": rec.amount_cents,
            "currency": rec.currency,
            "new_source_balance_cents": src.balance_cents,
        }
