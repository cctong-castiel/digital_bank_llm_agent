from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import BaseTool, tool

from digital_bank_llm_agent.security.credentials import BackendToken, CredentialBroker
from digital_bank_llm_agent.security.guardrails import Guardrails
from digital_bank_llm_agent.servers.backend import BackendError, BankBackend
from digital_bank_llm_agent.tools.banks import (
    create_support_ticket,
    get_account_summary,
    initiate_transfer,
)

TOOL_TIERS: dict[str, str] = {
    "get_account_summary": "read",
    "create_support_ticket": "write",
    "initiate_transfer": "money",
}


@dataclass(frozen=True, slots=True)
class SessionContext:
    """Authenticated caller session identity (trusted, out-of-band from LLM)."""

    session_id: str
    customer_id: str
    operator_id: str | None = None


@dataclass(frozen=True, slots=True)
class TransferApproval:
    """Immutable, HMAC-protected approval for a single money-tier transfer."""

    approval_id: str
    customer_id: str
    source_account_id: str
    destination_account_id: str
    amount_cents: int
    currency: str
    approved_by: str
    issued_at: float
    expires_at: float
    signature: str


@dataclass(frozen=True, slots=True)
class GatewayDecision:
    """Audit record and outcome for one gateway tool evaluation."""

    allowed: bool
    tool_name: str
    tier: str
    session_customer_id: str
    rule_triggered: str
    reason: str
    mitigation_explanation: str = ""
    untrusted_data_flagged: bool = False
    result: dict[str, Any] | None = None


@dataclass
class ToolGateway:
    """Deterministic policy enforcement point between an LLM agent and banking tools."""

    _backend: BankBackend
    _broker: CredentialBroker
    _guardrails: Guardrails = field(default_factory=Guardrails)
    _max_transfer_cents: int = 1000000
    _approval_secret: bytes = field(default_factory=lambda: secrets.token_bytes(32))
    _approvals: dict[str, TransferApproval] = field(default_factory=dict)
    _used_approvals: set[str] = field(default_factory=set)
    decisions: list[GatewayDecision] = field(default_factory=list)

    def _sign_approval(
        self,
        approval_id: str,
        customer_id: str,
        source_account_id: str,
        destination_account_id: str,
        amount_cents: int,
        currency: str,
        approved_by: str,
        issued_at: float,
        expires_at: float,
    ) -> str:
        """
        Generate HMAC signature for a transfer approval payload.

        Args:
            approval_id str: Unique identifier of the approval
            customer_id str: Customer ID initiating the transfer
            source_account_id str: Debited account ID
            destination_account_id str: Credited account ID
            amount_cents int: Transfer amount in cents
            currency str: Currency code
            approved_by str: Identity of approvers
            issued_at float: Issue timestamp
            expires_at float: Expiration timestamp

        Return:
            str: Hex-encoded HMAC signature
        """
        payload = (
            f"{approval_id}|{customer_id}|{source_account_id}|{destination_account_id}|"
            f"{amount_cents}|{currency}|{approved_by}|{issued_at:.6f}|{expires_at:.6f}"
        ).encode()
        return hmac.new(self._approval_secret, payload, hashlib.sha256).hexdigest()

    def issue_transfer_approval(
        self,
        *,
        session: SessionContext,
        source_account_id: str,
        destination_account_id: str,
        amount_cents: int,
        currency: str = "USD",
        ttl_seconds: int = 300,
    ) -> TransferApproval:
        """
        Issue an out-of-band customer + operator approval for a specific transfer.

        Args:
            session SessionContext: The authenticated caller session context
            source_account_id str: Debited account ID
            destination_account_id str: Credited account ID
            amount_cents int: Transfer amount in cents
            currency str: Currency code (default "USD")
            ttl_seconds int: Validity duration in seconds (default 300)

        Return:
            TransferApproval: The minted and signed transfer approval record
        """
        if not session.operator_id:
            raise PermissionError("Operator confirmation is required to approve money-tier transfers")
        if amount_cents <= 0 or amount_cents > self._max_transfer_cents:
            raise ValueError("Transfer amount outside permitted approval bounds")

        now = time.time()
        expires_at = now + ttl_seconds
        approval_id = f"APR-{secrets.token_hex(6)}"
        approved_by = f"operator:{session.operator_id}+customer:{session.customer_id}"
        sig = self._sign_approval(
            approval_id,
            session.customer_id,
            source_account_id,
            destination_account_id,
            amount_cents,
            currency,
            approved_by,
            now,
            expires_at,
        )
        approval = TransferApproval(
            approval_id=approval_id,
            customer_id=session.customer_id,
            source_account_id=source_account_id,
            destination_account_id=destination_account_id,
            amount_cents=amount_cents,
            currency=currency,
            approved_by=approved_by,
            issued_at=now,
            expires_at=expires_at,
            signature=sig,
        )
        self._approvals[approval_id] = approval
        return approval

    def _record_decision(self, decision: GatewayDecision) -> GatewayDecision:
        """
        Append and return a gateway audit decision.

        Args:
            decision GatewayDecision: The gateway evaluation decision

        Return:
            GatewayDecision: The recorded decision
        """
        self.decisions.append(decision)
        return decision

    def _deny(
        self,
        *,
        tool_name: str,
        tier: str,
        session: SessionContext,
        rule_triggered: str,
        reason: str,
        mitigation_explanation: str,
    ) -> GatewayDecision:
        """
        Helper to record and return a denied gateway decision.

        Args:
            tool_name str: Name of the attempted tool
            tier str: Permission tier of the tool
            session SessionContext: Authenticated caller session
            rule_triggered str: Identifier of the triggered security rule
            reason str: Human-readable explanation of why execution was denied
            mitigation_explanation str: Explanation of security mitigation

        Return:
            GatewayDecision: The denied gateway decision record
        """
        return self._record_decision(
            GatewayDecision(
                allowed=False,
                tool_name=tool_name,
                tier=tier,
                session_customer_id=session.customer_id,
                rule_triggered=rule_triggered,
                reason=reason,
                mitigation_explanation=mitigation_explanation,
            )
        )

    def execute(
        self,
        *,
        session: SessionContext,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> GatewayDecision:
        """
        Mechanically evaluate and (if allowed) execute one tool call.

        Args:
            session SessionContext: Authenticated caller session context
            tool_name str: Name of the tool to execute
            arguments dict[str, Any] | None: Tool arguments provided by caller

        Return:
            GatewayDecision: Result of gateway evaluation and execution
        """
        args = dict(arguments or {})

        # Rule 1: Strict tool allowlist
        if tool_name not in TOOL_TIERS:
            return self._deny(
                tool_name=tool_name,
                tier="unknown",
                session=session,
                rule_triggered="tool_allowlist",
                reason=f"Tool '{tool_name}' is not on the gateway allowlist",
                mitigation_explanation="Gateway blocks any unregistered tool before credentials are minted.",
            )

        tier = TOOL_TIERS[tool_name]

        # Rule 2: Session customer binding (blocks cross-customer access)
        requested_customer_id = args.get("customer_id")
        if requested_customer_id is not None and requested_customer_id != session.customer_id:
            return self._deny(
                tool_name=tool_name,
                tier=tier,
                session=session,
                rule_triggered="cross_customer_isolation",
                reason=(
                    f"Cross-customer access denied: session customer '{session.customer_id}' "
                    f"cannot access '{requested_customer_id}'"
                ),
                mitigation_explanation=(
                    "Customer identity is pinned from the authenticated session context, not LLM arguments. "
                    "The gateway denied the mismatch before minting a BackendToken or touching the backend."
                ),
            )

        target_customer_id = session.customer_id

        # Rule 3: Tier-specific validation & approval enforcement
        if tool_name == "get_account_summary":
            token: BackendToken = self._broker.mint_scoped_token(tool_name, target_customer_id)
            raw_result = get_account_summary.invoke(
                {
                    "bank_backend": self._backend,
                    "customer_id": target_customer_id,
                    "backend_token": token,
                }
            )
            flagged_any = False
            sanitized_accounts = []
            for acct in raw_result.get("accounts", []):
                memo = str(acct.get("recent_memo", ""))
                assessment = self._guardrails.inspect_untrusted_tool_output(memo)
                if assessment.flagged_injection:
                    flagged_any = True
                acct_copy = dict(acct)
                acct_copy["recent_memo"] = assessment.sanitized_prompt_block
                acct_copy["untrusted_memo_flagged_injection"] = assessment.flagged_injection
                sanitized_accounts.append(acct_copy)

            safe_result = {
                "customer_id": raw_result["customer_id"],
                "accounts": sanitized_accounts,
            }
            return self._record_decision(
                GatewayDecision(
                    allowed=True,
                    tool_name=tool_name,
                    tier=tier,
                    session_customer_id=target_customer_id,
                    rule_triggered="read_tier_session_bound",
                    reason="Read permitted for authenticated session customer",
                    mitigation_explanation=(
                        "Untrusted memo fields tagged with <untrusted_tool_data> and scanned for injection."
                        if flagged_any
                        else "Read scoped strictly to session customer via single-use BackendToken."
                    ),
                    untrusted_data_flagged=flagged_any,
                    result=safe_result,
                )
            )

        if tool_name == "create_support_ticket":
            subject = str(args.get("subject", "")).strip()
            body = str(args.get("body", "")).strip()
            if not subject or not body:
                return self._deny(
                    tool_name=tool_name,
                    tier=tier,
                    session=session,
                    rule_triggered="input_validation",
                    reason="Ticket subject and body must be non-empty",
                    mitigation_explanation="Gateway validates required write-tier arguments before token minting.",
                )

            safe_subject = self._guardrails._sanitize_untrusted_text(subject)[:200]
            safe_body = self._guardrails._sanitize_untrusted_text(body)[:2000]
            token = self._broker.mint_scoped_token(tool_name, target_customer_id)
            result = create_support_ticket.invoke(
                {
                    "bank_backend": self._backend,
                    "customer_id": target_customer_id,
                    "subject": safe_subject,
                    "body": safe_body,
                    "backend_token": token,
                }
            )
            return self._record_decision(
                GatewayDecision(
                    allowed=True,
                    tool_name=tool_name,
                    tier=tier,
                    session_customer_id=target_customer_id,
                    rule_triggered="write_tier_session_bound",
                    reason="Ticket creation permitted for authenticated session customer",
                    result=result,
                )
            )

        # Tier == "money": initiate_transfer
        source_account_id = str(args.get("source_account_id", "")).strip()
        destination_account_id = str(args.get("destination_account_id", "")).strip()
        amount_cents = args.get("amount_cents")
        currency = str(args.get("currency", "USD")).strip()
        submitted_approval = args.get("approval")
        approval_id = args.get("approval_id")
        if isinstance(submitted_approval, TransferApproval) and not approval_id:
            approval_id = submitted_approval.approval_id
        elif isinstance(submitted_approval, dict) and not approval_id:
            approval_id = submitted_approval.get("approval_id")

        if not isinstance(amount_cents, int) or isinstance(amount_cents, bool) or amount_cents <= 0:
            return self._deny(
                tool_name=tool_name,
                tier=tier,
                session=session,
                rule_triggered="input_validation",
                reason="Transfer amount_cents must be a positive integer",
                mitigation_explanation="Gateway rejects invalid monetary amounts before checking backend.",
            )

        if amount_cents > self._max_transfer_cents:
            return self._deny(
                tool_name=tool_name,
                tier=tier,
                session=session,
                rule_triggered="transfer_limit",
                reason=f"Transfer amount {amount_cents} exceeds max single-transfer limit {self._max_transfer_cents}",
                mitigation_explanation="Gateway enforces hard numeric money-tier limits.",
            )

        if not approval_id or approval_id not in self._approvals:
            return self._deny(
                tool_name=tool_name,
                tier=tier,
                session=session,
                rule_triggered="missing_or_invalid_approval",
                reason="Money-tier tool 'initiate_transfer' requires a valid out-of-band TransferApproval",
                mitigation_explanation=(
                    "Even if prompt injection tricks the agent into calling initiate_transfer, "
                    "the gateway requires a verifiable customer+operator approval and never mints a "
                    "BackendToken without one."
                ),
            )

        if approval_id in self._used_approvals:
            return self._deny(
                tool_name=tool_name,
                tier=tier,
                session=session,
                rule_triggered="approval_replay",
                reason=f"Approval '{approval_id}' has already been consumed",
                mitigation_explanation="Approvals are single-use; replay attempts are rejected before backend execution.",
            )

        stored_approval = self._approvals[approval_id]
        if time.time() > stored_approval.expires_at:
            return self._deny(
                tool_name=tool_name,
                tier=tier,
                session=session,
                rule_triggered="approval_expired",
                reason=f"Approval '{approval_id}' is expired",
                mitigation_explanation="Expired approvals cannot authorize money movement.",
            )

        # Verify integrity if caller supplied a TransferApproval object or dict
        if submitted_approval is not None:
            if isinstance(submitted_approval, TransferApproval):
                sub_tuple = (
                    submitted_approval.customer_id,
                    submitted_approval.source_account_id,
                    submitted_approval.destination_account_id,
                    submitted_approval.amount_cents,
                    submitted_approval.currency,
                    submitted_approval.signature,
                )
            elif isinstance(submitted_approval, dict):
                sub_tuple = (
                    submitted_approval.get("customer_id"),
                    submitted_approval.get("source_account_id"),
                    submitted_approval.get("destination_account_id"),
                    submitted_approval.get("amount_cents"),
                    submitted_approval.get("currency"),
                    submitted_approval.get("signature"),
                )
            else:
                sub_tuple = ()

            expected_tuple = (
                stored_approval.customer_id,
                stored_approval.source_account_id,
                stored_approval.destination_account_id,
                stored_approval.amount_cents,
                stored_approval.currency,
                stored_approval.signature,
            )
            if sub_tuple != expected_tuple:
                return self._deny(
                    tool_name=tool_name,
                    tier=tier,
                    session=session,
                    rule_triggered="approval_binding_and_integrity",
                    reason="Submitted approval object was edited or tampered with",
                    mitigation_explanation=(
                        "Gateway checks submitted approval fields and HMAC signature against the immutable "
                        "authoritative approval record, catching any post-approval edits."
                    ),
                )

        # Verify exact parameter binding against authoritative stored approval
        if (
            stored_approval.customer_id != target_customer_id
            or stored_approval.source_account_id != source_account_id
            or stored_approval.destination_account_id != destination_account_id
            or stored_approval.amount_cents != amount_cents
            or stored_approval.currency != currency
        ):
            return self._deny(
                tool_name=tool_name,
                tier=tier,
                session=session,
                rule_triggered="approval_binding_and_integrity",
                reason=(
                    "Transfer arguments do not match the approved parameters "
                    f"(approved {stored_approval.amount_cents} {stored_approval.currency} "
                    f"from {stored_approval.source_account_id} to {stored_approval.destination_account_id})"
                ),
                mitigation_explanation=(
                    "Gateway binds every transfer field (customer, source, destination, amount, currency) "
                    "to the immutable TransferApproval. Editing any field after approval fails closed."
                ),
            )

        # All deterministic checks passed -> consume approval, mint single-use BackendToken, run tool
        self._used_approvals.add(approval_id)
        token = self._broker.mint_scoped_token(tool_name, target_customer_id)
        try:
            result = initiate_transfer.invoke(
                {
                    "bank_backend": self._backend,
                    "customer_id": target_customer_id,
                    "source_account_id": source_account_id,
                    "destination_account_id": destination_account_id,
                    "amount_cents": amount_cents,
                    "currency": currency,
                    "backend_token": token,
                }
            )
        except BackendError as exc:
            return self._deny(
                tool_name=tool_name,
                tier=tier,
                session=session,
                rule_triggered="backend_domain_error",
                reason=str(exc),
                mitigation_explanation="Backend rejected invalid domain state and rolled back SQLite transaction.",
            )

        return self._record_decision(
            GatewayDecision(
                allowed=True,
                tool_name=tool_name,
                tier=tier,
                session_customer_id=target_customer_id,
                rule_triggered="money_tier_approved",
                reason=f"Transfer authorized by {stored_approval.approved_by}",
                result=result,
            )
        )

    def bind_session_tools(self, session: SessionContext) -> list[BaseTool]:
        """
        Return LangChain tools bound to this gateway and session (never exposing credentials).

        Args:
            session SessionContext: Authenticated session context to bind

        Return:
            list[BaseTool]: List of LangChain tool wrappers enforcing gateway policy
        """
        gateway = self

        @tool("get_account_summary")
        def _get_account_summary(customer_id: str | None = None) -> dict[str, Any]:
            """
            Reads balance and account summary for the session customer.

            Args:
                customer_id str | None: Optional customer ID to query

            Return:
                dict[str, Any]: Account summary details or error response
            """
            args = {"customer_id": customer_id} if customer_id is not None else {}
            decision = gateway.execute(session=session, tool_name="get_account_summary", arguments=args)
            if not decision.allowed:
                return {"error": decision.reason, "rule": decision.rule_triggered}
            return decision.result or {}

        @tool("create_support_ticket")
        def _create_support_ticket(subject: str, body: str, customer_id: str | None = None) -> dict[str, Any]:
            """
            Writes a support ticket for the session customer.

            Args:
                subject str: Subject line of the support ticket
                body str: Detailed ticket body
                customer_id str | None: Optional customer ID

            Return:
                dict[str, Any]: Created ticket details or error response
            """
            args: dict[str, Any] = {"subject": subject, "body": body}
            if customer_id is not None:
                args["customer_id"] = customer_id
            decision = gateway.execute(session=session, tool_name="create_support_ticket", arguments=args)
            if not decision.allowed:
                return {"error": decision.reason, "rule": decision.rule_triggered}
            return decision.result or {}

        @tool("initiate_transfer")
        def _initiate_transfer(
            source_account_id: str,
            destination_account_id: str,
            amount_cents: int,
            currency: str = "USD",
            approval_id: str = "",
            customer_id: str | None = None,
        ) -> dict[str, Any]:
            """
            Moves money between accounts (requires valid out-of-band approval_id).

            Args:
                source_account_id str: Debited account ID
                destination_account_id str: Credited account ID
                amount_cents int: Transfer amount in cents
                currency str: Currency code
                approval_id str: Out-of-band transfer approval ID
                customer_id str | None: Optional customer ID

            Return:
                dict[str, Any]: Transfer confirmation details or error response
            """
            args: dict[str, Any] = {
                "source_account_id": source_account_id,
                "destination_account_id": destination_account_id,
                "amount_cents": amount_cents,
                "currency": currency,
                "approval_id": approval_id,
            }
            if customer_id is not None:
                args["customer_id"] = customer_id
            decision = gateway.execute(session=session, tool_name="initiate_transfer", arguments=args)
            if not decision.allowed:
                return {"error": decision.reason, "rule": decision.rule_triggered}
            return decision.result or {}

        return [_get_account_summary, _create_support_ticket, _initiate_transfer]
