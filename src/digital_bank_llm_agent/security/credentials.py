"""Credential isolation and short-lived scoped backend token broker.

The LLM agent never holds any backend secret or CredentialBroker reference.
Only ToolGateway receives a CredentialBroker to mint single-call, tightly scoped
BackendTokens after all deterministic authorization checks pass.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass


class BackendAuthError(PermissionError):
    """Raised when a backend call lacks a valid gateway-minted token."""


@dataclass(frozen=True, slots=True)
class BackendToken:
    """Short-lived, single-use credential scoped to one tool call and customer."""

    jti: str
    tool_name: str
    target_customer_id: str
    issued_at: float
    expires_at: float
    signature: str

    def __repr__(self) -> str:
        return (
            f"BackendToken(jti={self.jti!r}, tool_name={self.tool_name!r}, "
            f"target_customer_id={self.target_customer_id!r}, signature='[REDACTED]')"
        )


class CredentialBroker:
    """Issues and verifies short-lived single-use backend execution tokens."""

    def __init__(self, master_secret: bytes | None = None, ttl_seconds: int = 15) -> None:
        self._master_secret = master_secret or secrets.token_bytes(32)
        self._ttl_seconds = ttl_seconds
        self._used_jtis: set[str] = set()

    def __repr__(self) -> str:
        return "CredentialBroker(master_secret='[REDACTED]')"

    def _sign(self, jti: str, tool_name: str, target_customer_id: str, issued_at: float, expires_at: float) -> str:
        msg = f"{jti}|{tool_name}|{target_customer_id}|{issued_at:.6f}|{expires_at:.6f}".encode("utf-8")
        return hmac.new(self._master_secret, msg, hashlib.sha256).hexdigest()

    def mint_scoped_token(self, tool_name: str, target_customer_id: str) -> BackendToken:
        now = time.time()
        expires = now + self._ttl_seconds
        jti = secrets.token_hex(16)
        sig = self._sign(jti, tool_name, target_customer_id, now, expires)
        return BackendToken(
            jti=jti,
            tool_name=tool_name,
            target_customer_id=target_customer_id,
            issued_at=now,
            expires_at=expires,
            signature=sig,
        )

    def verify_and_consume(
        self,
        token: BackendToken | None,
        expected_tool: str,
        expected_customer_id: str,
    ) -> None:
        if not isinstance(token, BackendToken):
            raise BackendAuthError("Missing gateway backend token")

        if token.tool_name != expected_tool or token.target_customer_id != expected_customer_id:
            raise BackendAuthError("Backend token scope mismatch")

        now = time.time()
        if now > token.expires_at:
            raise BackendAuthError("Backend token expired")

        expected_sig = self._sign(
            token.jti,
            token.tool_name,
            token.target_customer_id,
            token.issued_at,
            token.expires_at,
        )
        if not hmac.compare_digest(token.signature, expected_sig):
            raise BackendAuthError("Invalid backend token signature")

        if token.jti in self._used_jtis:
            raise BackendAuthError("Backend token replay detected")

        self._used_jtis.add(token.jti)
