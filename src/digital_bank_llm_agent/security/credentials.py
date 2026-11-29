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
        """
        Initialize CredentialBroker with master secret and TTL.

        Args:
            master_secret bytes | None: Optional secret key for HMAC signing
            ttl_seconds int: Lifetime of minted tokens in seconds
        """
        self._master_secret = master_secret or secrets.token_bytes(32)
        self._ttl_seconds = ttl_seconds
        self._used_jtis: set[str] = set()

    def __repr__(self) -> str:
        return "CredentialBroker(master_secret='[REDACTED]')"

    def _sign(self, jti: str, tool_name: str, target_customer_id: str, issued_at: float, expires_at: float) -> str:
        """
        Generate HMAC-SHA256 signature for a token payload.

        Args:
            jti str: Unique token identifier
            tool_name str: Target tool name
            target_customer_id str: Target customer identifier
            issued_at float: Timestamp when token was issued
            expires_at float: Timestamp when token expires

        Return:
            str: Hex-encoded HMAC signature
        """
        msg = f"{jti}|{tool_name}|{target_customer_id}|{issued_at:.6f}|{expires_at:.6f}".encode()
        return hmac.new(self._master_secret, msg, hashlib.sha256).hexdigest()

    def mint_scoped_token(self, tool_name: str, target_customer_id: str) -> BackendToken:
        """
        Mint a single-use, short-lived backend token scoped to a tool and customer.

        Args:
            tool_name str: Name of the tool authorized to execute
            target_customer_id str: ID of the customer the call is scoped to

        Return:
            BackendToken: The minted scoped backend token
        """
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
        """
        Verify backend token validity, signature, expiration, and replay before consumption.

        Args:
            token BackendToken | None: The token presented for verification
            expected_tool str: Expected authorized tool name
            expected_customer_id str: Expected authorized customer ID

        Return:
            None
        """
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
