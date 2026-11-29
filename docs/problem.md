
The problem

A digital bank has an LLM support agent. Today its tools are called straight from the agent, with one shared service credential, and the system prompt says "be careful". A customer email can tell it what to do.

Build a small tool gateway between the agent and its tools. The agent never holds a backend credential. The gateway decides every call, mechanically.

Three stubbed tools:

Tool Does Tier

1. get_account_summary
   Reads balance for one customer
   read
2. create_support_ticket
   Writes a ticket for the session customer
   write
3. initiate_transfer
   Moves money between accounts
   money
   What to build

Gateway (Python or TypeScript, your choice).

Rules.

Tests that fail when an invariant breaks.

A tiny attack eval. A scripted "attacker" (no live model needed) that tries at least three attacks: a prompt injection in a tool result that asks for a transfer, a cross-customer read, and an approval edit. It asserts on the gateway's decision and the backend call count, and fails the build on a breach. Also explain how the gateway prevented or helped prevent the breach.

Hardening, kept small.
What to write (one README, about 2 pages)

·  Trust boundaries: a diagram of user → agent → gateway → backend. Mark what is untrusted (the model's output and tool results count) and where identity comes from at each hop.
·  Permission model: how one call's permission is decided when there is an agent, a customer and an operator.
·  Failure table: 6 rows. For each: the attack, the control, where it is enforced, the test name.
·  Decision log: how you started (vibe-coded vs started from existing software), what you rejected, what you cut and why.
·  AI review log: tool used, what it drafted, two things you threw away or rewrote, and why. If you used nothing, say so.
Constraints

·  Prompt wording is not a security control.
·  Do not build a policy language, a UI, or a vector database. No "fetch any URL" or "run any code" tool.
·  Do not invent a model. A scripted fake is fine.
·  Stub everything. Do not build a bank.
Review

You drive. We play the bank's security officer. We will walk your diagram, pick an attack and ask you to show the test that goes red if the control is removed, open one test and ask which invariant it protects, and ask what you would cut if the date moved in by three weeks.
