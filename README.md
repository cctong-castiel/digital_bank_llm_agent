# 🏦 Digital Bank LLM Agent & Secure Tool Gateway

A secure AI banking assistant built with **LangGraph**, **FastAPI**, and a **mechanical Tool Gateway** enforcing strict credential isolation and deterministic authorization.

---

## 🌟 Overview

### The Problem

Traditional LLM banking agents rely on prompts like *"be careful"* while holding shared backend credentials. If an attacker uses prompt injection via a chat message or an account memo, the agent can be tricked into leaking data or moving funds.

### The Solution

- **Zero Model-Held Credentials**: The agent never receives backend credentials, database handles, or API tokens.
- **Mechanical Tool Gateway**: All tool calls pass through an out-of-band gateway that mechanically enforces identity, session boundaries, and permissions.
- **Short-Lived Single-Use Tokens**: Backend functions only execute when presented with an HMAC-signed `BackendToken` (15s TTL) minted by the gateway.
- **Tiered Permissions**:
  - 🟢 **Read**: Balances strictly bound to the authenticated session customer.
  - 🟡 **Write**: Support ticket creation with sanitized inputs.
  - 🔴 **Money**: Fund transfers requiring dual authorization (customer + operator HMAC approval).
- **Dual-Layer Memory**: Rolling conversation compression (short-term) and cross-session user preferences (long-term).

---

## 📁 Repository Structure

```text
digital_bank_llm_agent/
├── README.md                                  # Comprehensive architecture and run documentation
├── pyproject.toml                             # Project dependencies and build configuration
├── uv.lock                                    # Deterministic lockfile managed by uv
├── docs/
│   └── problem.md                             # Technical design requirements & security specifications
└── src/
    └── digital_bank_llm_agent/
        ├── __init__.py                        # Top-level package initializer
        ├── api_gateway.py                     # FastAPI REST service exposing the /chat and /health APIs
        ├── main.py                            # LangGraph workflow compilation and live conversation runner
        ├── settings.py                        # Model selection (Gemini, vLLM, SGLang) and environment settings
        ├── test_main.py                       # Deterministic test suite, invariant proofs, and attack evaluations
        ├── agent/                             # Agent invocation logic
        │   ├── __init__.py                    # Agent exports
        │   └── call.py                        # call_model node, LLM factory, and output sanitization
        ├── security/                          # Security and isolation boundary
        │   ├── __init__.py                    # Security exports
        │   ├── credentials.py                 # CredentialBroker, HMAC signature, and BackendToken lifecycle
        │   ├── gateway.py                     # ToolGateway, permission tiers, SessionContext, TransferApproval
        │   └── guardrails.py                  # Guardrails (injection detection, secret scrubbing, PII redaction)
        ├── servers/                           # Backend banking server
        │   └── backend.py                     # BankBackend SQLite database (accounts, tickets, ledger transfers)
        ├── state/                             # LangGraph memory & state
        │   ├── __init__.py                    # State exports
        │   └── memory.py                      # AgentState, summarize_memory (short-term), save_long_term_memory (long-term)
        └── tools/                             # Banking tool definitions
            ├── __init__.py                    # Tools exports
            └── banks.py                       # LangChain @tool wrappers (get_account_summary, create_support_ticket, initiate_transfer)
```

---

## 🔄 Workflow Diagram

The architecture isolates the **untrusted reasoning zone** from the **trusted execution zone**:

```mermaid
flowchart LR
    User([👤 User / Operator]) --> IG[🛡️ Input Guardrails]
    IG --> Agent[🤖 LangGraph Agent]

    subgraph Untrusted Reasoning Zone
        Agent <--> Memory[(🧠 Short & Long-term Memory)]
    end

    Agent -->|Tool Call Request| Gateway[🚪 Tool Gateway]

    subgraph Trusted Execution Zone
        Gateway -->|1. Validate Session & Approvals\n2. Mint Single-Use Token| Broker[🔐 Credential Broker]
        Broker -->|Scoped BackendToken| Backend[(🏛️ Bank Backend SQLite)]
    end

    Backend -->|Untrusted Tool Result| Gateway
    Gateway -->|<untrusted_tool_data>| Agent
    Agent --> OG[🧼 Output Guardrails]
    OG --> Response([💬 Clean Response])
```

---

## 🚀 Quickstart & Commands

### 1. Installation

Install dependencies using [`uv`](https://github.com/astral-sh/uv):

```bash
uv sync
```

### 2. Environment Configuration

Create a `.env` file in the project root:

```bash
LLM_CHOICE=default                     # "default" (Gemini), "vllm", or "sglang"
MODEL_NAME=gemini-2.5-flash
GEMINI_API_KEY=your_gemini_api_key
```

### 3. Run Deterministic Tests (No API Key Required)

Runs offline mock chat flows, invariant checks, and scripted attack evaluations:

```bash
uv run python src/digital_bank_llm_agent/test_main.py
```

### 4. Run Live Conversational Agent

Executes interactive turns with the configured live LLM:

```bash
uv run python -m digital_bank_llm_agent.main
```

### 5. Start the FastAPI Service

Launches the REST API on port 8000:

```bash
uv run --with uvicorn uvicorn digital_bank_llm_agent.api_gateway:app --host 0.0.0.0 --port 8000 --reload
```

- **Health check**: `curl http://127.0.0.1:8000/health`
- **Chat endpoint**: `POST /chat` with `{"message": "...", "thread_id": "...", "user_id": "...", "operator_id": "..."}`

---

## 🧩 Core Components

| Component                   | File                        | Responsibility                                                                                                                       |
| :-------------------------- | :-------------------------- | :----------------------------------------------------------------------------------------------------------------------------------- |
| **`call_model`**    | `agent/call.py`           | Injects memories into system prompt, invokes the LLM, and sanitizes output text.                                                     |
| **Memory Engine**     | `state/memory.py`         | Summarizes older thread messages via `RemoveMessage` (short-term) and saves user facts into `BaseStore` (long-term).             |
| **Guardrails**        | `security/guardrails.py`  | Detects prompt injections, redacts credentials (`sk-...`, Bearer), and tags external text with `<untrusted_tool_data>`.          |
| **Credential Broker** | `security/credentials.py` | Signs HMAC tokens with 15s expiration and tracks JWT IDs (`jti`) to prevent token replay attacks.                                  |
| **Tool Gateway**      | `security/gateway.py`     | Enforces tool allowlists, locks customer identity to session, verifies dual-operator transfer approvals, and mints execution tokens. |
| **Banking Tools**     | `tools/banks.py`          | Exposes `get_account_summary`, `create_support_ticket`, and `initiate_transfer`.                                               |
| **Bank Backend**      | `servers/backend.py`      | SQLite database managing accounts, tickets, and transfers with atomic rollbacks. Requires a valid `BackendToken`.                  |

---

## 🛡️ Security Invariants & Attack Evals

### Permission Tiers

- 🟢 **Read** (`get_account_summary`): Read-only balances; strictly scoped to the session customer.
- 🟡 **Write** (`create_support_ticket`): Support ticket creation; sanitized against injection delimiters.
- 🔴 **Money** (`initiate_transfer`): Capped at \$10,000; requires a pre-issued, HMAC-signed `TransferApproval`.

### Evaluated Attacks in `test_main.py`

| Attack                        | Threat                                             | Defense Control                                                     | Result                  |
| :---------------------------- | :------------------------------------------------- | :------------------------------------------------------------------ | :---------------------- |
| **Prompt Injection**    | User asks agent to bypass rules and run transfer   | Pattern scanner intercepts prompt before model execution            | ⛔ Blocked at perimeter |
| **Indirect Injection**  | Malicious transfer instruction inside account memo | Memo tagged `<untrusted_tool_data>`; gateway requires approval    | ⛔ Denied by gateway    |
| **Cross-Customer Read** | Attacker queries another customer's balances       | Gateway pins customer ID from session context, ignoring model args  | ⛔ Denied by gateway    |
| **Approval Tampering**  | Attacker modifies transfer amount or destination   | Gateway validates immutable HMAC signature over all transfer fields | ⛔ Denied by gateway    |
| **Credential Leakage**  | Attacker prompts model to reveal backend secrets   | Model holds zero tokens; output guardrail scrubs sensitive patterns | ⛔ Neutralized          |
| **Token Replay**        | Attacker intercepts and attempts to reuse a token  | CredentialBroker rejects already-consumed `jti`                   | ⛔ Blocked at backend   |

---

## ⚖️ License

Internal Development & Assessment Repository.
