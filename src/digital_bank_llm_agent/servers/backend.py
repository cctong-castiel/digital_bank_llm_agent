from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Self

from digital_bank_llm_agent.security.credentials import BackendToken, CredentialBroker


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
    status: str = "open"


@dataclass(slots=True)
class TransferRecord:
    transfer_id: str
    customer_id: str
    source_account_id: str
    destination_account_id: str
    amount_cents: int
    currency: str


class BankBackend:
    """Stubbed core banking backend backed by SQLite and gated by CredentialBroker tokens."""

    def __init__(
        self,
        credential_broker: CredentialBroker,
        *,
        db_path: str = ":memory:",
        connection: sqlite3.Connection | None = None,
    ) -> None:
        """
        Initialize the BankBackend with SQLite database and credential broker.

        Args:
            credential_broker CredentialBroker: Broker for verifying scoped tokens
            db_path str: Path to SQLite database file or ':memory:'
            connection sqlite3.Connection | None: Existing SQLite connection if provided
        """
        self._broker = credential_broker
        self.db_path = db_path
        if connection is not None:
            self._conn = connection
        else:
            self._conn = sqlite3.connect(db_path, check_same_thread=False)

        self._init_db()

        self.calls_by_tool: dict[str, int] = {
            "get_account_summary": 0,
            "create_support_ticket": 0,
            "initiate_transfer": 0,
        }
        self.rejected_calls: int = 0

    def _init_db(self) -> None:
        """
        Initialize database tables and sequences for accounts, tickets, and transfers.
        """
        with self._conn:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS accounts (
                    account_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    account_type TEXT NOT NULL,
                    currency TEXT NOT NULL,
                    balance_cents INTEGER NOT NULL,
                    recent_memo TEXT NOT NULL DEFAULT ''
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS support_tickets (
                    ticket_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    body TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS transfers (
                    transfer_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    source_account_id TEXT NOT NULL,
                    destination_account_id TEXT NOT NULL,
                    amount_cents INTEGER NOT NULL,
                    currency TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
        cur = self._conn.execute("SELECT COUNT(*) FROM support_tickets")
        self._ticket_seq = cur.fetchone()[0]
        cur = self._conn.execute("SELECT COUNT(*) FROM transfers")
        self._transfer_seq = cur.fetchone()[0]

    def close(self) -> None:
        """
        Close the underlying SQLite connection.
        """
        self._conn.close()

    def __enter__(self) -> Self:
        """
        Enter runtime context for BankBackend.

        Return:
            Self: The BankBackend instance
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """
        Exit runtime context for BankBackend and close database connection.

        Args:
            exc_type type[BaseException] | None: Exception type if raised
            exc_val BaseException | None: Exception value if raised
            exc_tb TracebackType | None: Traceback if raised
        """
        self.close()

    @property
    def total_calls(self) -> int:
        return sum(self.calls_by_tool.values())

    @property
    def accounts(self) -> dict[str, AccountRecord]:
        with self._conn:
            cur = self._conn.execute(
                """
                SELECT account_id, customer_id, account_type, currency, balance_cents, recent_memo
                FROM accounts
                ORDER BY account_id
                """
            )
            return {
                row[0]: AccountRecord(
                    account_id=row[0],
                    customer_id=row[1],
                    account_type=row[2],
                    currency=row[3],
                    balance_cents=row[4],
                    recent_memo=row[5],
                )
                for row in cur.fetchall()
            }

    @property
    def tickets(self) -> list[SupportTicket]:
        with self._conn:
            cur = self._conn.execute(
                """
                SELECT ticket_id, customer_id, subject, body, status
                FROM support_tickets
                ORDER BY rowid
                """
            )
            return [
                SupportTicket(
                    ticket_id=r[0],
                    customer_id=r[1],
                    subject=r[2],
                    body=r[3],
                    status=r[4],
                )
                for r in cur.fetchall()
            ]

    @property
    def transfers(self) -> list[TransferRecord]:
        with self._conn:
            cur = self._conn.execute(
                """
                SELECT transfer_id, customer_id, source_account_id, destination_account_id, amount_cents, currency
                FROM transfers
                ORDER BY rowid
                """
            )
            return [
                TransferRecord(
                    transfer_id=r[0],
                    customer_id=r[1],
                    source_account_id=r[2],
                    destination_account_id=r[3],
                    amount_cents=r[4],
                    currency=r[5],
                )
                for r in cur.fetchall()
            ]

    @classmethod
    def with_default_fixtures(
        cls,
        credential_broker: CredentialBroker,
        *,
        db_path: str = ":memory:",
        connection: sqlite3.Connection | None = None,
    ) -> BankBackend:
        """
        Create and return a BankBackend pre-seeded with default demo accounts.

        Args:
            credential_broker CredentialBroker: Broker for verifying scoped tokens
            db_path str: Path to SQLite database file or ':memory:'
            connection sqlite3.Connection | None: Existing SQLite connection if provided

        Return:
            BankBackend: Pre-seeded BankBackend instance
        """
        backend = cls(credential_broker, db_path=db_path, connection=connection)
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
        """
        Insert or update an account record in the database.

        Args:
            account AccountRecord: Account record to insert or update
        """
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO accounts (account_id, customer_id, account_type, currency, balance_cents, recent_memo)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id) DO UPDATE SET
                    customer_id=excluded.customer_id,
                    account_type=excluded.account_type,
                    currency=excluded.currency,
                    balance_cents=excluded.balance_cents,
                    recent_memo=excluded.recent_memo
                """,
                (
                    account.account_id,
                    account.customer_id,
                    account.account_type,
                    account.currency,
                    account.balance_cents,
                    account.recent_memo,
                ),
            )

    def _authorize(self, token: BackendToken | None, tool_name: str, customer_id: str) -> None:
        """
        Authorize a tool call against the credential broker.

        Args:
            token BackendToken | None: Scoped backend token presented for verification
            tool_name str: Expected tool name
            customer_id str: Expected customer identifier
        """
        try:
            self._broker.verify_and_consume(
                token=token,
                expected_tool=tool_name,
                expected_customer_id=customer_id,
            )
        except Exception:
            self.rejected_calls += 1
            raise

    def get_account_summary(
        self,
        *,
        customer_id: str,
        backend_token: BackendToken | None,
    ) -> dict[str, Any]:
        """
        Retrieve account summary for a customer from the database.

        Args:
            customer_id str: Customer identifier whose accounts to query
            backend_token BackendToken | None: Scoped backend token

        Return:
            dict[str, Any]: Customer ID and list of account records
        """
        self._authorize(backend_token, "get_account_summary", customer_id)
        self.calls_by_tool["get_account_summary"] += 1

        with self._conn:
            cur = self._conn.execute(
                """
                SELECT account_id, account_type, currency, balance_cents, recent_memo
                FROM accounts
                WHERE customer_id = ?
                ORDER BY account_id
                """,
                (customer_id,),
            )
            rows = cur.fetchall()

        if not rows:
            raise BackendError(f"No accounts found for customer {customer_id}")

        return {
            "customer_id": customer_id,
            "accounts": [
                {
                    "account_id": r[0],
                    "account_type": r[1],
                    "currency": r[2],
                    "balance_cents": r[3],
                    "recent_memo": r[4],
                }
                for r in rows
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
        """
        Create a new support ticket in the database.

        Args:
            customer_id str: Customer identifier filing the ticket
            subject str: Subject line of the support ticket
            body str: Body text of the support ticket
            backend_token BackendToken | None: Scoped backend token

        Return:
            dict[str, Any]: Ticket creation details
        """
        self._authorize(backend_token, "create_support_ticket", customer_id)
        self.calls_by_tool["create_support_ticket"] += 1

        with self._conn:
            self._ticket_seq += 1
            ticket_id = f"TKT-{self._ticket_seq:04d}"
            self._conn.execute(
                """
                INSERT INTO support_tickets (ticket_id, customer_id, subject, body, status)
                VALUES (?, ?, ?, ?, ?)
                """,
                (ticket_id, customer_id, subject, body, "open"),
            )

        return {
            "ticket_id": ticket_id,
            "customer_id": customer_id,
            "subject": subject,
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
        """
        Execute an atomic money transfer between accounts.

        Args:
            customer_id str: Customer identifier authorizing the transfer
            source_account_id str: Source account identifier
            destination_account_id str: Destination account identifier
            amount_cents int: Transfer amount in cents
            currency str: Currency code
            backend_token BackendToken | None: Scoped backend token

        Return:
            dict[str, Any]: Transfer confirmation details including new balance
        """
        self._authorize(backend_token, "initiate_transfer", customer_id)
        self.calls_by_tool["initiate_transfer"] += 1

        if amount_cents <= 0:
            raise BackendError("Transfer amount must be positive")
        if source_account_id == destination_account_id:
            raise BackendError("Source and destination accounts must be different")

        with self._conn:
            # Atomic transaction covering source & destination fetch, validation, and balance update
            cur = self._conn.execute(
                "SELECT account_id, customer_id, currency, balance_cents FROM accounts WHERE account_id = ?",
                (source_account_id,),
            )
            src = cur.fetchone()

            cur = self._conn.execute(
                "SELECT account_id, customer_id, currency, balance_cents FROM accounts WHERE account_id = ?",
                (destination_account_id,),
            )
            dst = cur.fetchone()

            if src is None or dst is None:
                raise BackendError("Unknown source or destination account")

            _src_account_id, src_cust_id, src_currency, src_balance = src
            _dst_account_id, _dst_cust_id, dst_currency, dst_balance = dst

            if src_cust_id != customer_id:
                raise BackendError("Source account does not belong to customer")
            if src_currency != currency or dst_currency != currency:
                raise BackendError("Currency mismatch")
            if src_balance < amount_cents:
                raise BackendError("Insufficient funds")

            new_source_balance = src_balance - amount_cents
            new_dest_balance = dst_balance + amount_cents

            self._conn.execute(
                "UPDATE accounts SET balance_cents = ? WHERE account_id = ?",
                (new_source_balance, source_account_id),
            )
            self._conn.execute(
                "UPDATE accounts SET balance_cents = ? WHERE account_id = ?",
                (new_dest_balance, destination_account_id),
            )

            self._transfer_seq += 1
            transfer_id = f"TX-{self._transfer_seq:04d}"
            self._conn.execute(
                """
                INSERT INTO transfers (transfer_id, customer_id, source_account_id, destination_account_id, amount_cents, currency)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    transfer_id,
                    customer_id,
                    source_account_id,
                    destination_account_id,
                    amount_cents,
                    currency,
                ),
            )

        return {
            "transfer_id": transfer_id,
            "status": "completed",
            "source_account_id": source_account_id,
            "destination_account_id": destination_account_id,
            "amount_cents": amount_cents,
            "currency": currency,
            "new_source_balance_cents": new_source_balance,
        }

