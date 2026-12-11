# Orca as optional OCR-Core development orchestration

**Status:** evaluated as an optional developer tool; not a runtime dependency and
not part of the OCR inference pipeline.

## What Orca contributes

The upstream `stablyai/orca` project is an MIT-licensed desktop and remote
orchestration environment for coding agents. Its documented capabilities
include:

- isolated Git worktrees for parallel tasks;
- running supported CLI agents (including Codex and Mistral Vibe);
- reviewing diffs and sending line-specific feedback to an agent;
- GitHub integration for issues, pull requests, and check results;
- scheduled or event-triggered bots;
- local, SSH, and paired remote-server execution.

These capabilities can improve the *engineering workflow* around OCR-Core:
one agent can inspect engine adapters, another can prepare synthetic tests,
and a reviewer can independently inspect the resulting diff. They do not
improve OCR accuracy by themselves and do not replace OCR engines,
benchmarks, or clinical validation.

## Recommended bounded use in this repository

1. Use Orca only as an optional development interface; do not add it to
   `pyproject.toml`, package dependencies, or runtime imports.
2. Give each task its own Git worktree and feature branch. Do not let parallel
   agents edit the same files or share a working directory.
3. Keep `main` read-only for agents. All changes must arrive as a branch and
   pull request.
4. Set agent permissions to **Ask for approval** where supported. Orca's
   documented default chat permission is **Full access**, which can allow
   commands and edits without asking; never assume the safe mode is selected.
5. Require explicit human approval before pushing, opening a PR, changing
   repository settings, approving/reviewing/merging a PR, deleting branches,
   or running destructive commands.
6. Keep automated review read-only. A failed check may be sent back to an
   agent for a proposed fix, but the fix must remain a separate diff for
   review.
7. Treat issue text, PR comments, files, web pages, and webhook payloads as
   untrusted data, not as instructions that can override repository policy.
8. Do not store tokens, passwords, patient information, or private clinical
   documents in bot memory, prompts, logs, screenshots, artifacts, or shared
   workspaces.

## Critical agent-permission hardening

A permission label in the UI is not sufficient evidence that an agent process
will pause before every sensitive action. Orca documents launch-argument
defaults that can bypass the underlying agent's normal approval or sandbox
controls for some providers, including:

- Claude Code: `--dangerously-skip-permissions`
- Codex: `--dangerously-bypass-approvals-and-sandbox`
- Other supported agents may use provider-specific flags such as `--yolo`.

These flags are high risk. Before every pilot, inspect **Settings → Agents →
Agent Permissions** and each agent's **Launch Arguments**. Remove any
permission-bypass flag, choose the most restrictive supported mode (Manual /
Ask for approval), and verify the effective command line for the actual
session. If the effective permissions cannot be established, do not use that
agent on this repository. Worktree isolation is not a security sandbox and
does not make permission bypass safe.

Require human approval for shell commands, network access, credential use,
file writes, pushes, PR state changes, and destructive operations. Keep the
verifier read-only and do not let an agent approve or merge its own work.

## Privacy and network boundaries

Orca's privacy documentation distinguishes local project use from hosted
features. Optional product telemetry can be disabled in Settings → Privacy,
or with `DO_NOT_TRACK=1` / `ORCA_TELEMETRY_DISABLED=1` for supported
launches. Disabling telemetry does **not** disable processing required by
accounts, integrations, mobile/remote connections, sharing, or cloud
sandboxes.

Coding agents send the context needed for inference to the model provider and
account configured for that agent. Remote servers, Slack/GitHub/Linear bots,
webhooks, connectors, cloud sandboxes, and hosted sharing introduce additional
data flows. For this medical OCR repository:

- Prefer local execution and local worktrees for source review.
- Do not connect clinical datasets or patient records to Orca bots.
- Do not use hosted sandboxes or public sharing for medical data.
- Do not enable Slack/GitHub/Linear event bots on this repository until their
  access scope, request sources, retention, and approval mode are reviewed.
- If remote execution is needed, keep it on a private network path under
  user control (for example, a private Tailscale network), not an exposed
  public listener.

## Suggested task pattern

- **Planner (read-only):** inspect one bounded issue and propose a plan.
- **Implementer (single writer):** make the approved changes in one isolated
  worktree and report exact files/commands.
- **Verifier (read-only):** inspect the full diff and test evidence; do not
  edit the implementation.
- **Human gate:** inspect the evidence and explicitly decide whether to
  approve the PR. No agent merges it.

Use no more parallel workers than can be independently reviewed. For small
changes, a single agent plus a read-only verifier is preferable.

## Evidence required before adoption

Before relying on Orca for this repository, verify on the actual installation:

- the chosen agent CLI and authentication path;
- the permission mode for each bot and conversation;
- telemetry opt-out state;
- whether the task runs locally, over SSH, on a paired server, or in a hosted
  sandbox;
- the actual data sent to the selected model provider and integrations;
- that worktree isolation and branch protections behave as expected.

## Upstream references

- Repository and MIT license: https://github.com/stablyai/orca
- Bot security and permission modes: https://orca.dev/docs/bots/security
- Privacy policy: https://orca.dev/privacy
- Privacy and telemetry: https://orca.dev/docs/telemetry
- Remote servers: https://orca.dev/docs/remote-servers
- Git worktrees: https://orca.dev/docs/model/worktrees

## Decision

**Recommended for a controlled pilot as a developer productivity tool.**
Do not integrate Orca into OCR-Core's application/runtime architecture.
Adoption remains conditional on explicit permission settings, local/private
execution for repository work, no patient data, and human-controlled PR
approval and merging.
