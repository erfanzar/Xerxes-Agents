<!--
Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
Licensed under the Apache License, Version 2.0.
-->

# Xerxes TUI ⇄ Daemon Wire Protocol

`/plugin-creator` is a client session shortcut, like `/creator`: it uses the existing new-session flow with `agent_preset: "plugin-creator"`. It adds no RPC method or wire format. Busy-session switching remains guarded and prior sessions remain saved.

This is the frozen contract between the **TypeScript/OpenTUI frontend** (`xerxes/src/ui/`)
and the **Bun TypeScript daemon** (`xerxes/src/cli.ts daemon`). The
frontend owns the screen; the daemon owns sessions, tools, model calls, and
command logic. The TS client is a JSON-RPC peer over a Unix domain socket — it
does not import or launch a second runtime.

The Bun implementation sources for this document are:

- Transport + framing: `xerxes/src/daemon/server.ts`
- RPC dispatch + params: `DaemonServer.dispatch()` in that file
- Runtime/session lifecycle: `xerxes/src/daemon/runtime.ts`
- UI connection bootstrap: `xerxes/src/ui/gatewayClient.ts`

> **Stability:** this document is enforced, not aspirational.
> `xerxes/test/daemonProtocolContract.test.ts` reads the dispatcher and the
> daemon's emit sites and fails when a method or event here drifts from the
> code — in either direction, and including the *(bridge only)* flags below.
> The event-name map (snake_case ⇄ PascalCase) is asserted by
> `xerxes/test/streamingWireEvents.test.ts`; end-to-end event delivery by
> `xerxes/test/daemonServer.test.ts` and the TUI gateway tests in
> `xerxes/src/ui/__tests__/`. If you change an event name or add an event,
> update those tests **and** `gatewayTypes.ts`.

---

## 1. Transport

Newline-delimited JSON (NDJSON), one JSON-RPC 2.0 object per line, UTF-8, over a
**Unix domain socket**. There is no length prefix; `\n` terminates every frame.

### Connection bootstrap

Optional reconnect ownership: `initialize` may advertise
`connection_lease_supported: true`. Before submitting work, call
`connection.lease {}` to obtain an opaque `token` and `grace_ms` (30000).
Keep this credential in client memory only. After a transport drops, call
`connection.lease {token, project_dir}` on its replacement **before** resuming
the saved session with `initialize`. Only a detached connection in the same
workspace can be reclaimed; a connected owner cannot be taken over.
A lease that expires (no reclaim within `grace_ms`, or more missed events than
the replay journal holds) does not cancel the owner's work: its running turns
and armed goal continue in the background, and the client reattaches to the
live session through `session.active_list` and `initialize {session_key}`.
The exception is a turn waiting on that owner's approval or answer, which is
cancelled. A connection that never took a lease keeps the older behaviour:
its disconnect cancels the turns it submitted.
Initialization returns `pending_interactions` (type/payload pairs) for unanswered
permission/question requests owned by the connection. After a reclaimed lease,
`reconnect_events` contains ordered missed event frames: retain the current
session's rendered transcript, apply these frames once, then restore pending
interactions. The journal is bounded to 1 MiB; overflow expires the lease and
cancels the turn rather than silently omitting output. Reclaiming without
completing initialization does not extend the deadline.
RPC replies stay bound to the socket that issued them.

After expiry, `{ok:false, code:"lease_expired"}` permits normal saved-session
reopening and a new lease; cancelled work does not restart automatically.
Lease expiry retains normal cancellation for connection-owned turns. Daemon
shutdown still cancels and drains all turns. Clients that do not opt into a
lease retain immediate disconnect cancellation for connection-owned turns. Older
daemons omit the capability and must not receive the optional method. This is
an additive v35 capability; existing requests and events are unchanged.

### Session-owned work

**Private Desktop personalization.** Local Electron main may add a single-use
`personalization_proof` to `initialize` on the default owner socket. The proof
is a 30-second nonce and project-bound MAC using a private per-daemon key;
neither key nor proof is exposed in renderer IPC, responses, events or history.
Only `personalization_supported: true` in the direct reply enables chat-bound personalization.
Reconnect needs fresh proof, even with a lease. Custom sockets, WS, SSH,
Hub, shared, delegated, remote-provider and external ACP sessions are excluded.
The host account, not arbitrary software running as that same OS user, is the
security boundary. Chat-bound requests require the exact active `session_key`
and `session_id`. Scope derives from that session, not a supplied project.

For global Settings without a private chat, local Electron main uses a separate
uninitialized owner socket. Each get, update or scan uses `global:true` and a
fresh `personalization_proof` bound to NUL followed by the exact method name
instead of the project path. No lease, session IDs, project, Hub credentials or
paths are accepted. This grants no turn access. Only global rows are visible
or writable and chat exclusions are unavailable. All profile calls use the
normal serialized queue and skip workspace startup.

- `personalization.get` returns `{ok:true,profile}` with `revision`, `enabled`,
  `learning`, `chatOff`, visible `notes` and last `used` note IDs/reasons.
  Global and current project only. `learning` is always false while `enabled` is.
- `personalization.update` also requires `revision` and `mutation` (action:
  `configure`, `chat`, `save`, `forget` or `import`; see
  `client/personalization.ts`). Returns the updated profile. Errors include
  `{ok:false,code:'stale',error}`; refresh rather than replaying writes.
  `save` and `import` accept `enable:true` to turn memory on in the same write.
  Desktop sends it only when the owner leaves that choice on.
  Safety bounds: 10,000 characters per note, 10,000 notes per import and per
  profile, 12 MiB per stored profile. The last keeps a request or reply within
  the 16 MiB socket frame. `import` is all or nothing.
- `personalization.legacy` returns `{ok:true,text}` for bounded, sanitized
  legacy user notes on explicit request (chat-bound compatibility).
- `personalization.scan` takes only the binding above. On explicit request it
  returns `{ok:true,sources:LocalProfilePreview[]}` (see `client/personalization.ts`).
  Each entry contains a source, display path, filtered drafts with preview-only
  file locations, file and skip
  counts and a limit flag. Only the owner's Xerxes `memory/USER.md`,
  `~/.claude/projects/*/memory/*.md` and `~/.codex/memories/{memory_summary.md,MEMORY.md}`
  are checked. No raw files or chat history are returned. Preview writes nothing.
  Only entries the owner chooses use the existing revision-checked `import` action, with
  `legacy`, `claude` or `codex` provenance. Manual imports use `paste`, `import`
  or `chatgpt`. Recall treats all notes as untrusted data.
- `personalization.superagent` takes `action` of `list`, `correct` or `delete`.
  Changes require the saved `key` and matching `original` text. Corrections
  also require new `text`. Returns `{ok:true,entries:[{key,kind,text,updatedAt,reading?,quote?}]}`
  for up to 500 local owner notes or a stale, busy, invalid or unavailable
  error. A reading is Xerxes’s interpretation. Only the verified quote contains the
  owner’s wording. Sensitive legacy values are masked. Use the returned key
  and displayed text for deletion. Corrections keep recent chat visible.
  Deleting hides the linked sentence until a new statement by the owner.
  The original transcript and shared agent files stay unchanged.

Recall and automatic saving default on, with no review step. A stored profile
with `learning` on and `enabled` off predates this and loads with both on. Both
off stays off. `chat` with `off:true` suppresses both even before a first turn; it follows the session ID
on resume. Only a direct human `turn.submit` from the composer with
`personalization_input:true` can acquire request-only context. The marker is
not authentication. Steers, `if_busy` collaboration, queued continuations,
automation and composed prompts cannot acquire it.
With memory on, all saved notes go to the chosen model when they fit in
36,000 rendered characters or about 5% of its context window, whichever is
smaller. Larger profiles send a fixed set plus notes that share words with the
message. Answers can reflect them. Notes are never added to stored messages.
Lasting facts the owner types about themselves are saved in such a turn. The
`RememberAboutUser` tool works only there too. It saves a note when that typed
message asks for it or states it as a lasting fact, and supplies the words.
Otherwise it refuses. Delegated agents cannot use it.

On a local desktop connection, `initialize` may include `superagent_questions: true`
alongside `session_owned_turns: true`. The client requests private Superagent review
of ordinary native questions in its own unshared turns. Local Superagent launches
also request review. A configured Superagent can answer the exact pending request
with Autopilot off. Existing watch-only and automatic modes keep their own policies.
Permissions, plans, explicit screen consent, provider prompts and ACP stay outside
this review. During review, defer the user prompt. On escalation update the same
request ID in place. A response or cancellation ends the request as usual.

`initialize {session_owned_turns: true, ...}` opts a client into daemon-owned
turn lifetime. Supporting runtimes advertise `session_owned_turns_supported:
true`; desktop and TUI request this mode on fresh opening and resume. Omitting
the flag preserves the legacy connection-owned contract above. Older runtimes
ignore the optional field and do not provide this guarantee.

For an opted-in client, ordinary, slash-submitted and background turns retain
session ownership when the window, terminal or transport closes. Expiring or
overflowing the reconnect journal releases transport state without cancelling
that work. Reopen the same session to load its transcript/inflight snapshot and
receive subsequent events. Short reconnects retain the existing bounded journal.
Reclaiming a lease stops its outage deadline; a journal that then overflows, or
an `initialize` that never arrives within the grace period, drops only the
replay, so the reply carries no `reconnect_events` and the client rebuilds from
its history snapshot. Journaling ends in the same step as the `initialize`
reply, so `reconnect_events` always precede newer live frames.
Explicit `turn.cancel`, session eviction and daemon shutdown still stop work
(`turn.cancel` stops the turn; eviction and shutdown also stop its agents).
Slash `/new` therefore refuses while the session it leaves is still working (a
turn, agents, or an armed goal), and leaves a session another client still
shows in place.
This does not promise execution through daemon/process failure, reboot or host
sleep; saved sessions and recovery rules remain unchanged.

Local Supervisor task turns belong to the session after the short-lived launch
request returns. Pending tool permissions and questions remain unanswered in the session. An
initialized observer of that same session receives `pending_interactions` and
may answer them; another session cannot. No unattended approval is implied.
Client-owned setup flows and provider grants retain their existing ownership.
In particular, closing a local-provider forwarding connection still revokes its
remote binding immediately. Such work reports unavailable authority; it never
silently switches to remote credentials. Independent SSH work needs a provider
and any required integrations available on the daemon host.

1. Resolve the project dir to the nearest Git root when available; otherwise
   use `realpath(cwd)` (falling back to the absolute path).
2. Compute the per-user global socket path through the native `daemonPaths()`
   helpers (default layout):

   ```md
   $XERXES_HOME/daemon/global-<sha256(resolved_xerxes_home)[:16]>.sock
   ```

   where `$XERXES_HOME` defaults to `~/.xerxes`. (`.pid` sits next to `.sock`.)
   `XERXES_DAEMON_SOCKET` can explicitly override the socket path; the gateway
   and daemon use the same deterministic home-path calculation.
3. Try to `net.connect({ path })`. A compatible daemon already listening on the
   socket is attached without replacing it.
4. If not reachable, spawn the daemon and poll `runtime.status` until the
   configured startup timeout expires (15 seconds by default):

   ```sh
   bun xerxes/src/cli.ts daemon \
     --project-dir <dir> \
     --socket <sock-path> \
     --pid-file <pid-path>
   ```

   The gateway resolves the command in this order:

   | Setting | Purpose |
   | --- | --- |
   | `XERXES_TUI_BUN` or `XERXES_BUN` | Bun executable (default: `bun`) |
   | `XERXES_TUI_BUN_DAEMON` or `XERXES_BUN_DAEMON` | Explicit TypeScript daemon CLI path; relative paths are resolved from the project root |
   | no daemon-path setting | A colocated `xerxes/src/cli.ts` or built `xerxes/dist/cli.js` |

   `GatewayClient` also accepts `bunBinary` and `bunDaemonPath` for embedders
   that should not depend on process environment.

   Spawn detached, ignore standard input/output, and capture `stderr` into an
   in-memory ring (≤200 lines) for diagnostics — never write child stderr to
   the terminal.
5. Each TS connection picks a connection-local session key: `tui:<uuid12>`.
   The daemon binds sessions per-connection, so concurrent clients don't cross
   the streams.

### Frame shapes

**Request** (client → daemon):

```json
{ "jsonrpc": "2.0", "id": 7, "method": "prompt", "params": { "user_input": "hi" } }
```

**Response** (daemon → client, echoes `id`):

```json
{ "jsonrpc": "2.0", "id": 7, "result": { "ok": true } }
```

**Error response**:

```json
{ "jsonrpc": "2.0", "id": 7, "error": { "code": -32000, "message": "..." } }
```

Codes: `-32700` invalid JSON, `-32000` handler raised. Unknown method →
`{ "result": { "ok": false, "error": "Unknown method: X" } }` (note: a *result*,
not a JSON-RPC error). Most handlers return `{ "ok": bool, ... }`; treat
`ok === false` as a soft failure to surface, not a transport error.

**Event** (daemon → client, no `id`, may be broadcast to all clients):

```json
{ "jsonrpc": "2.0", "method": "event",
  "params": { "type": "text_part", "payload": { "session_id": "…", "text": "hello" } } }
```

The client must demux by presence of `id`: a frame with `id` is a
response/error; a frame with `method === "event"` is a streaming event.

> **Casing — read this.** The **daemon socket emits `type` in snake_case**
> (`text_part`, `turn_begin`, `tool_call`, `question_request`, …).
> `DaemonServer` forwards those native names verbatim. The optional native
> bridge can expose Kimi-style PascalCase aliases for external clients; the TUI
> keys on snake_case and tolerates the alias through `normalizeEventType()`.

---

## 2. Requests (methods the TS client calls)

`params` shapes are handled by `DaemonServer.dispatch()`. Omitted optional
params fall back to per-connection defaults.

| Method                               | Params                                         | Result                                                         | Notes                                                                             |
| ------------------------------------ | ---------------------------------------------- | -------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| `initialize`                         | `{}` (impl-specific)                           | `{ ok, ... }` + emits `InitDone`                               | Handshake; sets up the connection session. `cwd_missing: true` means the thread's folder is gone (see `workspace.relocate`).                                        |
| `prompt`                             | `{ user_input, mode?, plan_mode? }`            | `{ ok }`                                                       | Submit a user turn. Streams events back.                                          |
| `turn.submit`                        | `{ session_key?, text, mode?, plan_mode?, images? }` | `{ ok }`                                              | Lower-level submit; `prompt` wraps this. Optional `images`: `[{ media_type, data(base64) }]` — validated (strict base64, png/jpeg/gif/webp magic-byte sniff, 10MB/image, 20MB/turn) and sent to the provider as `image_url` data-URL content parts. |
| `turn.background`                    | `{ session_key?, text }`                       | `{ ok, task_id, session_key }`                               | Dispatch a new independent live session without changing the connection's attached session. Agent View uses this for its bottom prompt; `/background` itself is a local detach action. |
| `turn.steer` / `steer`               | `{ session_key?, content, images? }`           | `{ ok }`                                                       | Inject a steer into the active turn. Optional `images` use the `turn.submit` contract (same validation and limits); the steer then reaches the model as a text part plus `image_url` parts, and `content` may be empty when images are present. `steer_input` adds `image_count` when images were attached. |
| `turn.cancel` / `cancel`             | `{ session_key?, expected_question_id?, expected_session_id? }` | `{ ok }` | Local question recovery may supply both expected IDs to cancel only while that same native question is the sole pending interaction in that session and no messages are queued. Older runtimes can ignore the extra fields. | Cancel this connection's turn. Only the turn stops: delegated agents (background, or awaited inside the cancelled tool call) keep running and deliver their results to the next turn. When any are still running the turn ends with an info `notification` `Stopped the turn. N agent(s) is/are still running.` carrying additive `running_agents: N`. Stop agents with `subagent.interrupt`. |
| `cancel_all`                         | `{}`                                           | `{ ok, cancelled }`                                            | Cancel every session.                                                             |
| `session.open`                       | `{ session_key?, agent_id?, project_dir? }`    | `{ ok, session, pending_interactions }`                                              | Open/attach a session within the active or explicit project boundary. `agent_id` is the DSH-style agent preset; changing it is rejected after the first transcript message. Mid-turn, `session.inflight` additively carries `started_at` (epoch seconds), `steers?: string[]` (mid-turn steers already injected into the active turn), `thinking`, `tools: [{ id?, name, arguments?, ok?, duration_ms?, error? }]`, and (when `history_limit !== 0`) chronological `messages` + `executions` snapshots — the turn's work so far in exact order, since the transcript only covers completed turns. The session payload also carries cumulative `llm_duration_ms`, `llm_steps`, `tool_duration_ms`, `tool_steps`, `ttft_total_ms`, `ttft_samples`, and `ttft_avg_ms` when observed. Attaching also drains that session's pending background-completion notices as `notification` events (at-most-once; they accumulate while no client is attached). `pending_interactions` (`[{ type, payload }]`, same shape as `initialize`) re-offers the approvals and questions this session's turn raised while the connection was in front of another session, which were routed only to that session's observers. |
| `agentPreset.list`                   | `{}`                                           | `{ ok, presets, default_id, authorable, has_document }`         | Uncached roster of built-in, user, and project agent compositions; broken presets remain visible with a reason. |
| `agentPreset.select`                 | `{ agent_preset, session_key? }`                | `{ ok, agent_preset }`                                         | Recompose a blank session only. A started session returns `agent-preset-locked`. |
| `agentPreset.read`                   | `{ agent_preset }`                              | `{ ok, preset, content, guarded_write }`                       | Read the exact `agent.yaml` composition; advertises optimistic editing support. |
| `agentPreset.copy`                   | `{ from, agent_preset, name? }`                 | `{ ok, preset, path }`                                         | Duplicate a known-good preset into the user root; ids match `[a-z0-9][a-z0-9-]*`. |
| `agentPreset.write`                  | `{ agent_preset, content, expected_content? }`  | `{ ok, preset }`                                               | Replace one user composition atomically after strict version-1 validation. When provided, expected content must match the current file. |
| `agentPreset.setDefault`             | `{ agent_preset }`                              | `{ ok, preset, default_id }`                                   | Changes only the default for sessions created later. |
| `agentPreset.openDocument` / `agentPreset.remove` | `{ agent_preset }`                    | `{ ok, path? }`                                                | User presets only; running sessions are unaffected. |
| `session.active_list`                | `{}`                                           | `{ ok, sessions }`                                             | List live top-level and subagent sessions. Agent View filters subagents into their parent and polls this for live state. |
| `session.list`                       | `{ kind?, scope?, project_dir?, limit?, query? }` | `{ ok, sessions }`                                          | For `/resume` picker. `query` keeps only the `/resume <id\|name>` matches (id prefix, or exact key or title, case-insensitive) across every saved session before `limit` applies. |
| `goal.inspect`                       | `{}`                                           | `{ ok, session_id, goal, token_usage, continuation }`            | Reads the connection's active goal, evidence and durable continuation receipt. |
| `goal.decision`                      | `{ session_id, goal_id, revision, criterion_id, summary }` | `{ ok, session_id?, goal?, token_usage?, continuation?, error? }` | Records a user acceptance note against the displayed criterion; requires an idle session and matching revision. |
| `session.status`                     | `{ session_key? }`                             | `{ ok, session: { ..., profile_name } \| null }`                | `profile_name` is the exact matching stored profile or `null` for an overridden/unmatched runtime. |
| `runtime.status`                     | `{}`                                           | `{ ok, runtime_ready, pid, daemon_protocol, daemon_build_id, active_subagents?, channels, ... }` | Liveness probe; `runtime_ready` reports configured-provider readiness and `active_subagents` protects live child work during upgrades. |
| `runtime.reload`                     | `{ reflection?: "goals" \| "all" \| "off", ... }` | `{ ok, reflection, ... }`                                      | Reload runtime config; re-emits status. `reflection` defaults to `goals`; `all` also enables long-turn background review and `off` disables it. `runtime.status` reports the same policy. `/xerxes` and the additive learning methods below share review behavior. |
| `learning.list`                      | `{ session_key?: string }`                     | `{ ok: true, workspace: string, proposals: StoredReflectionProposal[], lessons: Lesson[], counts: { pending_proposals: number, pending_lessons: number } }` or `{ ok: false, error }` | Read-only and concurrency-safe. Workspace is the named/active session's cwd. All visible proposals, newest first; private `user_workflow` records and counts require the authenticated private Desktop owner. Lessons are pending/approved only (no rejected, expired or superseded records), approved first then newest. Unconfigured services refuse explicitly. |
| `learning.review`                    | `{ session_key?: string, target: 'proposal' \| 'lesson', id: string, action: 'approve' \| 'reject' \| 'rollback', reason?: string }` | `{ ok: boolean, report: string, proposal?: StoredReflectionProposal, lesson?: Lesson, error?: string }` | Human authority, shared with typed `/xerxes` review. Reason is required for reject/rollback; rollback is lessons-only and expires the lesson while returning its prior record. Proposal approve invokes the shared applier in the active session. Unauthorized private workflow IDs appear not found. Validation, not-found/not-pending and failed applies return ok false, not exceptions. |
| `lessons.shared.list`                | `{ project_dir: string, after_id?: string }` | `{ ok: true, repo: string \| null, lessons: SharedLessonWire[], next_after_id: string \| null }` | Session-less, concurrent; local unsigned or Hub-signed `session.read`. IDs ascending; exclusive cursor. At most 1000 lessons and 1 MiB per page. Follow `next_after_id` until null (complete). Explicit project enrollment uses `project_dir`, never the active session. |
| `lessons.shared.apply`               | `{ project_dir: string, repo: string, lessons: SharedLessonWire[] }` | `{ ok: true, applied: number, retired: number, skipped: { id, reason }[] }` or `{ ok: false, code: 'repo_mismatch' \| 'invalid_request' \| 'disabled', error }` | Session-less, concurrent; local unsigned or Hub-signed `lessons.sync` (agent-allowed, not human-only). At most 200 lessons / 1 MiB per call. Same IDs, auto-approved imports, immutable content, retirement absorbs active. |
| `browser.manage`                     | `{ action?, cdp_url? }`                        | `{ ok, status?, pages?, error? }`                              | `connect` attaches to an explicitly supplied, already-running Chromium CDP endpoint; `disconnect` only detaches. |
| `slash`                              | `{ command, quiet? }`                          | `{ ok }`                                                       | Native daemon slash dispatch; `quiet: true` leaves out the readable notification, for app pages that show the reply themselves; unsupported commands report an explicit result. `/sampling` replies `{ ok, sampling, defaults, profile? }` for the profile the chat uses, where `defaults` holds what an unset `temperature`, `top_p`, `top_k` or `min_p` means there (empty for a hosted API); `/sampling <key> default` clears one saved value. Client-side controls (`/paste`, `/queue`, `/skin`, `/statusbar`, `/voice`) additionally return `handled: boolean` — see below. |
| `set_plan_mode`                      | `{ enabled \| plan_mode, mode? }`              | `{ ok }`                                                       | Re-emits `StatusUpdate`.                                                          |
| `set_mode`                           | `{ mode }`                                     | `{ ok }`                                                       | Re-emits `StatusUpdate`.                                                          |
| `permission_response`                | `{ request_id, response, option_id? }`         | `{ ok }`                                                       | `response ∈ approve \| approve_for_session \| reject` (optional `option_id` selects a specific ACP permission option). Answers `ApprovalRequest`. |
| `plan_response` | `{session_key, request_id, decision, feedback?}` | `{ok, error?}` | Supervisor only, `permission.delegated`, exact waiting native `ExitPlanModeTool`. `continue` approves once without a policy change; `revise` rejects with 1–2000 characters of feedback. Never answers other permissions. |
| `question_response`                  | `{ request_id, answers }`                      | `{ ok }`                                                       | `answers: {questionId: value}`. Answers `QuestionRequest`.                        |
| `channel.list`                       | `{}`                                           | `{ ok, channels }`                                             | Multi-platform channels.                                                          |
| `channel.enable` / `channel.disable` | `{ name }`                                     | `{ ok }`                                                       |                                                                                   |
| `fetch_models` / `provider_models`   | `{ profile_name }`                             | `{ ok, models, catalog?, source, warning? }`                    | Catalog rows may carry effective `context_limit`, `max_output_tokens`, provenance sources, and `overridden`; credentials never leave the daemon. |
| `provider_model_override`            | `{ profile_name, model, context_limit?, max_output_tokens? }` | `{ ok, model }`                          | Positive safe integers set per-model user overrides; `null` clears a field. Precedence: user override → provider metadata → generated Pi catalog → unknown. Explicit runtime/profile `max_tokens` still wins for requests. |
| `provider_list`                      | `{}`                                           | `{ ok, profiles }`                                             |                                                                                   |
| `provider.import`                    | `{ profiles: [{ name, provider, base_url, api_key, model, responses_api?, sampling? }], active? }` | `{ ok, imported, updated, skipped, selected? }` + emits `InitDone` when anything changed | Used by the desktop on SSH connect. Adds key-based profiles the host does not have; a same-named profile on the same endpoint takes a rotated key (`updated`) and keeps its model and limits, one on another endpoint is kept. A host that never chose a provider selects `active` (the sender's active profile) or else the first usable copied profile, reported as `selected`; a host choice is never changed. |
| `provider_save`                      | `{ name, base_url, api_key, model?, provider, responses_api? }` | `{ ok, profile }` + emits `InitDone`                           | `model` is optional: an edit keeps the saved model; a new profile without one discovers the models its key can use and starts on the first, or fails with the provider's reason (and nothing is saved). `responses_api` (boolean) routes OpenAI-compatible requests to `/responses` instead of `/chat/completions` for this profile. |
| `provider_select`                    | `{ name }`                                     | `{ ok }` + emits `InitDone`                                    |                                                                                   |
| `provider_delete`                    | `{ name }`                                     | `{ ok }` + emits `InitDone`                                    |                                                                                   |
| `shutdown`                           | `{}`                                           | `{ ok }`                                                       | Stops the daemon.                                                                 |

### Session state and history

| Method                  | Params                                                      | Result                                                     | Notes                                                                                                                                              |
| ----------------------- | ----------------------------------------------------------- | ---------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `outputs.list`          | `{ session_key? }`                                           | `{ ok, cwd, outputs[] }` or `{ ok: false }`                 | Every file the task wrote, by any tool or script, recorded at the end of each turn: `outputs[]` rows are `{ path, turn, size, modified_at }`, `path` relative to `cwd`, newest first. Hidden files and bytecode caches are left out; a file deleted since drops out. |
| `artifacts.list`        | `{ session_key? }`                                           | `{ ok, artifacts[] }` or `{ ok: false, error }`             | Titled documents saved with `ArtifactTool` under `<xerxes home>/artifacts/<session id>/`, plus read-only `agy:<filename>` documents and images from the linked Antigravity session. Rows are `{ id, title, kind, language?, size, created_at, updated_at, pinned, version }` without content: `kind` is `markdown`, `html`, `code`, `text` or `image`, `size` is the content's UTF-8 bytes, pinned rows first, then newest `updated_at` first. Corrupt files are skipped. |
| `artifacts.read`        | `{ session_key?, id }`                                       | `{ ok, artifact }` or `{ ok: false, error }`                | One list row plus `content` (2 MiB maximum for native artifacts and Antigravity Markdown). Read-only Antigravity HTML supports up to 12 MiB, at most 15 MiB JSON-encoded; validated images up to 4 MiB are returned as data URLs. Missing, empty HTML and oversized previews return errors, never truncated HTML. |
| `artifacts.pin`         | `{ session_key?, id, pinned }`                               | `{ ok, artifact }` or `{ ok: false, error }`                | Pin or unpin an artifact (`pinned` boolean). Returns the updated row without content; `version` and `updated_at` do not change. |
| `artifacts.update`      | `{ session_key?, id, content, title? }`                      | `{ ok, artifact }` or `{ ok: false, error }`                | Replace an artifact's content (a person's edit from the viewer), optionally its title. Bumps `version` and `updated_at`; returns the artifact with content. Antigravity (`agy:`) artifacts are read-only and return `{ ok: false, error }`. |
| `session.usage`         | `{ session_key? }`                                           | `{ ok, ..., models?, advisor? }` or `{ ok: false }`         | Token/telemetry totals for one session, with the resolved context limit. `models[]` and `advisor` are described under "Per-task model usage".      |
| `usage.report`          | `{ session_key?, refresh? }`                                 | `{ ok, fetched_at, profiles[], session?, models?, models_since? }` | Session statistics plus every imported provider profile: `status` `ok` (plan `windows[]` with `usedPercent`/`resetsAt`/`resetAfterSeconds`, or an API `balance`, plus optional `facts[]` label/value rows such as OpenRouter credit left and spend today/this week/this month/all time), `unsupported`, or `error` with `message`. `models[]` (when the daemon keeps a usage ledger) totals the rounds recorded since `models_since` (30 days) per model and profile: `calls`, `input_tokens`, `output_tokens`, `cache_read_tokens`, `cache_write_tokens`, and `cost_usd` only when a published price exists. Cached per credential for 60s; `refresh` bypasses it. `cost_basis: "subscription"` (on `session`, each `models[]` row, `status_update`, session payloads and the `/cost` result) marks calls a plan pays for (Claude Code, Codex, Copilot, keyless Anthropic): `cost_usd` is then only what API prices would charge, clients show "Included in plan" and leave it out of spend totals. Absent means per-token billing. Each `models[]` row also carries `local` (true on this machine, false in the cloud, null when the profile is unknown), and `session` carries the task's own `models[]` and `advisor` (see "Per-task model usage"). |
| `plugins.secret.set`    | `{ plugin, name, value, session_key? }`                      | `{ ok, plugin, name, stored }` or `{ ok: false, error }`    | Store one secret a managed or project plugin declares in `permissions.secrets`. The value goes straight to the encrypted store (mode 0600) and never appears in a reply, notification, transcript or log; empty or over-16 KB values are refused. Clients send it from a password field, never a slash command. |
| `plugins.secret.status` | `{ plugin, session_key? }`                                   | `{ ok, plugin, declared[], set[] }`                         | Secret names a plugin declares and which of them have a stored value. Never returns values. |
| `session.title`         | `{ session_key?, title \| value }`                            | `{ ok, ... }`                                              | Rename the named (default: attached) session; also emits `session_title`. Like `session.save`, `session.undo`, `session.compress`, `changes.undo` and `workspace.worktree`, it never re-binds the connection to `session_key`. |
| `session.save`          | `{ session_key?, title? }`                                   | `{ ok, ... }`                                              | Persist the active session under an explicit title.                                                                                                |
| `session.undo`          | `{ session_key? }`                                           | `{ ok, ... }`                                              | Discard the last completed turn from the transcript. Not a filesystem undo — see `changes.undo`.                                                   |
| `session.rewind`        | `{ session_key?, message_index?, match_text?, inclusive? }`  | `{ ok, dropped, remaining_messages, turn_count, restored_prompt, external_acp, session }` | Rewind the transcript to a specific user message (`message_index` and/or `match_text`, defaulting to the last user turn). `inclusive` defaults to `true` (drops the target user message and everything after it and returns `restored_prompt` for editing; `false` keeps the target user message and drops everything after it). Refused while a turn is running. Not a filesystem undo. |
| `session.delete`        | `{ session_id \| id \| key }`                                 | `{ ok, ... }`                                              | Delete a saved session; a live session is evicted first.                                                                                           |
| `session.most_recent`   | `{ project_dir? }`                                           | `{ ok, session? }`                                         | Newest saved session in the resolved project boundary; used by resume-last.                                                                        |
| `session.compress`      | `{ session_key? }`                                           | `{ ok, ... }`                                              | Provider-backed compaction on demand. Progress surfaces as `status_update` plus slash `notification`s, not as `compaction_begin`/`compaction_end`. |
| `session.search`        | `{ query \| text, session_id?, limit? }`                      | `{ ok, results, stats }`                                   | Full-text search across every saved transcript, newest first; it stops reading once `limit` is met, so `stats` covers the transcripts read. `session_id` scopes to one transcript; `limit` defaults to 20 and must be a positive integer.                          |
| `context_breakdown`     | `{ session_key? }`                                           | `{ ok, ... }`                                              | Estimated context sizes, measured from the live messages while a turn runs. `system_prompt_tokens` (which includes `memory_tokens`), `tools_tokens` and `messages_tokens` (which includes `tool_result_tokens`) do not overlap. `run_tokens` is what the running turn added; it is absent when idle or when a mid-turn summary replaced the earlier messages. `assembled` is false until the first turn after a restart. `external` marks an agent that manages its own context. `context_limit` and `compact_at_tokens` are `0` when unknown or off. Also `model`, `total_tokens` and `summary_count` (at most 100).                                                                                       |
| `changes.undo`          | `{ session_key?, path? }`                                    | `{ ok, ... }`                                              | Reverse recorded text edits for one exact recorded path, or all of them when `path` is empty. Not a general Git discard.                            |
| `workspace.worktree`    | `{ session_key?, action: "create", name }`                   | `{ ok, ... }`                                              | Only `action: "create"` is supported; any other action is an explicit error.                                                                        |
| `workspace.relocate`    | `{ from, to }` (absolute paths)                               | `{ ok, from, to, moved, warnings?: string[] }` or `{ ok: false, error }` | A project folder was renamed or moved: point every saved and open thread, the project's notes and its schedules at `to`. Refused while `from` still exists, when `to` is not a folder, and while a thread in the project is working. `moved` counts threads. Serialized; never accepted with `hub_auth`. |
| `git.branch` | `{ session_key? }` | `{ ok, branch }` | Lightweight current Git branch name of the session cwd (`""` outside a repository or on detached HEAD). |
| `git.status` | `{ session_key? }` | `{ ok, repository \| null, reason? }` | Source Control state of the repository containing the session cwd: branch, upstream, ahead/behind, and staged / unstaged / untracked / conflict groups (porcelain v2). `repository: null` outside a git worktree. |
| `git.diff` | `{ session_key?, path, staged?, untracked?, commit?, orig_path? }` | `{ ok, lines, truncated }` | One file: index vs HEAD when `staged`, worktree vs index otherwise, `/dev/null` vs file when `untracked`; with `commit` (a hash), the file as that commit changed it (`orig_path` for renames). |
| `git.show` | `{ session_key?, commit }` | `{ ok, commit, files }` | One commit by hash: subject, body, author, date, parent count, and the files it changed against its first parent (`--root` for the first commit). Refs and ranges are refused. |
| `git.stage` / `git.unstage` | `{ session_key?, paths? , all? }` | `{ ok, status }` | Literal pathspecs, repository-relative, no traversal. `all: true` stages or unstages everything. |
| `git.discard` | `{ session_key?, paths }` | `{ ok, status }` | Restores tracked files from the index and deletes untracked ones. Never touches staged content. |
| `git.commit` | `{ session_key?, message, amend? }` | `{ ok, commit, status }` | Commits the index. An empty message is refused unless amending. |
| `git.fetch` / `git.pull` / `git.push` | `{ session_key? }` | `{ ok, status }` | Client-initiated only. Pull is `--ff-only`; the first push of a branch sets its upstream. Never prompts for credentials. Dispatched concurrently. |
| `git.branches` / `git.switch` | `{ session_key? } / { branch, create? }` | `{ ok, branches } / { ok, status }` | Local branches, newest first; switch or create-and-switch. |
| `git.log` | `{ session_key?, limit? }` | `{ ok, commits }` | Recent commits (default 20, max 200). |
| `git.base` | `{ session_key? }` | `{ ok, comparison: { base, added, removed } \| null }` | Tracked line changes since the branch left the remote's default branch (`origin/HEAD`, then `origin/main`, `origin/master`), committed or not. Uses local refs only; never fetches. Null without such a ref. Dispatched concurrently. |
| `git.pulls` | `{ session_key? }` | `{ ok, available, pulls, has_more }` | Pull requests read through the host's signed-in `gh`: the current branch's own first (`current: true`, any state), then up to 30 open ones. Rows are `{ number, title, url, state, checks, current }`; `state` is `open`, `draft`, `merged` or `closed`, `checks` is `passed`, `failed`, `pending` or `none`. `available: false` without `gh` or a Git remote; other `gh` failures and local-only mode are errors. Cached for 60s. Dispatched concurrently. |
| `machine.stats` | `{ session_key? }` | `{ ok, cpu_percent, memory: { used, total }, disk }` | Usage of the machine running this daemon, in bytes. `cpu_percent` covers the time since the previous call (null when unknown); `disk` is the filesystem holding the session cwd, `{ used, total }` or null. Read-only, dispatched concurrently. |
| `git.commitMessage` | `{ session_key? }` | `{ ok, message, staged, truncated }` | Drafts a message from the staged diff (or all changes when nothing is staged) with the session model, matching recent commit subjects. Dispatched concurrently. |
| `terminal.open` | `{ session_key?, cols?, rows? }` | `{ ok, terminal_id }` | Opens a login shell PTY in the session folder, owned by the session (listed by `terminal.list` with `kind: "pty"`, empty `command`). Input and kill use `terminal.control`. |
| `terminal.run` | `{ session_key?, command, cols?, rows? }` | `{ ok, terminal_id, opened }` | A person's "Run" on a code block: types `command` (≤16 KiB, no NUL) plus Enter into one of the session's user shells that waits at its prompt, or opens a new user shell (`opened: true`). Never writes into an agent PTY or a busy shell. Not accepted from the Hub (`hub_auth`). |
| `terminal.attach` / `terminal.detach` | `{ session_key?, terminal_id }` | `{ ok, data, running, exit_code }` / `{ ok }` | Attach replays up to 200K retained characters and subscribes this connection to `terminal_output` events in the same synchronous step (no gap, no duplicate). Subscriptions end on detach, exit, or disconnect. |
| `terminal.resize` | `{ session_key?, terminal_id, cols, rows }` | `{ ok }` | Resizes an owned PTY (SIGWINCH to the program). |

On one connection, `terminal.attach`, `terminal.control`, `terminal.detach`, `terminal.inspect`, `terminal.list`, `terminal.output` and `terminal.resize` with a `session_key` of a live session keep their own order in a separate lane, so typing never waits behind a slow request. `terminal.open`, `terminal.run`, calls without `session_key` and Hub calls stay in the connection's normal order. Await `terminal.open` before using its `terminal_id`.

### Discovery, configuration and maintenance

| Method                 | Params                                          | Result                                        | Notes                                                                                                                   |
| ---------------------- | ----------------------------------------------- | --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `commands.catalog`     | `{}`                                             | `{ ok, ... }`                                 | Daemon-owned slash commands grouped by category; the TUI merges its local-only commands on top.                          |
| `set_harness_mode`     | `{ session_key, harness_mode: 'lean' \| 'full' }` | `{ ok: true, harness_mode }` or error          | Native chat only. Emits a `status_update` scoped by `session_id`. |
| `set_reasoning`        | `{ reasoning_effort \| effort }`                  | `{ ok, ... }`                                 | Missing effort is an explicit error. Re-emits `StatusUpdate`.                                                            |
| `provider_types`       | `{}`                                             | `{ ok, types }`                               | Adapter registry: names, default endpoints and the environment variable each type falls back to. Keys never cross.       |
| `skill_suggestions`    | `{ session_key? }`                               | `{ ok, suggestions }`                         | Skills the session observed as relevant but has not loaded.                                                              |
| `creator_trace`        | `{ session_key? }`                               | `{ ok, trace }`                               | Authoring actions (`forge.*`, skill/preset writes) recorded against the session.                                         |
| `runtime.update_status`| `{ ... }`                                        | `{ ok, ... }`                                 | Managed-runtime update progress for the desktop shell.                                                                   |
| `daemon.wipe_memory`   | `{}`                                             | `{ ok, ... }`                                 | Destructive; clears persistent memory for the connection's scope.                                                        |
| `daemon.wipe_history`  | `{}`                                             | `{ ok, ... }`                                 | Destructive; clears saved transcripts for the connection's scope.                                                        |

### Declarative forge

Text-template tool packages (`extensions/declarativeForge.ts`). Definitions are
persistent and immutable, so both mutating calls require `confirm: true`.

| Method            | Params                                                     | Result                          | Notes                                                                             |
| ----------------- | ---------------------------------------------------------- | ------------------------------- | ---------------------------------------------------------------------------------- |
| `forge.list`      | `{}`                                                        | `{ ok, packages }`              | Metadata only.                                                                     |
| `forge.inspect`   | `{ name, version? }`                                        | `{ ok, package }`               | Includes the template body.                                                        |
| `forge.run`       | `{ name, version?, input? }`                                | `{ ok, ... }`                   | Synchronous interpolation.                                                         |
| `forge.define`    | `{ name, version, description?, template, parameters?, confirm: true }` | `{ ok, package }`   | Without `confirm: true` the call is refused, not silently ignored.                 |
| `forge.undefine`  | `{ name, version, confirm: true }`                          | `{ ok, removed }`               | Same confirmation requirement.                                                     |
| `forge.stop`      | `{}`                                                        | `{ ok: false, error }`          | Always refuses: forge runs are synchronous, so no run is ever in flight to stop.   |

`forge.define`, `forge.run`, `forge.undefine` and `forge.stop` append a
`creator_trace` entry to the attached session; the two read methods do not.

**Migrated/removed** (return `{ ok: false, error: MIGRATED_ERROR }`): `task.submit`,
`task.cancel`, `task.list`, `task.status`, bare `submit` / `list` / `status`.

> Slash routing: the TS client handles presentation-only commands locally and
> sends daemon-owned commands to the Bun daemon. `/creator` visibly starts a
> fresh session initialized with the built-in `creator` preset; `/preset` lists
> and manages the live roster. The v35 daemon provides
> completion, session controls, approval/question replies, profile CRUD/model
> discovery, browser CDP attachment, plugins, skills, runtime controls, and
> cron/session workflows. Unknown or unavailable operations return an explicit
> native error; neither layer fabricates success.

The TUI compatibility method `session.peek` is intentionally not a daemon RPC.
`GatewayClient` maps it to a targeted, read-only `session.status` request so Agent
View can preview and reply to a live chat without calling `session.open` or changing
the connection's attached session.

---

## 3. Events (daemon → client)

Every event arrives as `params: { type, payload }`. The `type` is the
discriminator. Over the **daemon socket** transport `type` is **snake_case**
(see the casing note in §1). The optional native bridge can emit PascalCase
aliases for compatible external clients, so the table below lists both. **The
TS client keys on the snake_case column** and maps the PascalCase column to the
same handler as a tolerated alias.

Every event emitted by a submitted turn also carries the owning `session_id`
in its payload. A single TUI connection can keep several sessions live, so
clients must route late text, reasoning, tool, interaction, status, and
terminal turn events by that identity instead of the currently selected tab.

### Event name map

> **Not every row reaches a socket client.** The names below marked *(bridge
> only)* have no producer in `daemon/` or `streaming/` — only the optional
> native bridge (`src/bridge/`) can emit them. They stay in the vocabulary so a
> bridge-backed client keeps working, but a client that talks to the daemon
> directly will never receive one, and should not gate behavior on their
> arrival. `daemonProtocolContract.test.ts` keeps this classification honest.

| PascalCase (bridge alias) | snake_case (daemon wire) | Payload fields                                                                          |
| ------------------ | --------------------- | --------------------------------------------------------------------------------------- |
| `InitDone`         | `init_done`           | `model, session_id, cwd, git_branch, context_limit, agent_name, skills[]`               |
| `TurnBegin`        | `turn_begin`          | `user_input: string \| Part[]`                                                          |
| `TurnEnd`          | `turn_end`            | optional `stop_reason`, `cancelled`, `unstarted`, `failed`, `error`, `session_title`                                                                  |
| `StepBegin`        | `step_begin` *(bridge only)* | `n`                                                                                     |
| `StepEnd`          | `step_end` *(bridge only)* | `n`                                                                                     |
| `StepInterrupted`  | `step_interrupted` *(bridge only)* | —                                                                                       |
| `SteerInput`       | `steer_input`         | `content`                                                                               |
| `SteerApplied`     | `steer_applied`       | `contents: string[], count` — the steers just handed to the model at a step boundary; clients stop showing them as queued (a long goal round may not reach `turn_end` for hours). Optional `attachments: { index, image_count, images? }[]` carries the images of `contents[index]` as data URLs; `images` omits any that do not fit one event. Image data is never written to the event journal file. |
| `CompactionBegin`  | `compaction_begin` *(bridge only)* | —                                                                                       |
| `CompactionEnd`    | `compaction_end` *(bridge only)* | —                                                                                       |
| `HookTriggered`    | `hook_triggered` *(bridge only)* | `hook_name, trigger_type`                                                               |
| `HookResolved`     | `hook_resolved` *(bridge only)* | `hook_name`                                                                             |
| `MCPLoadingBegin`  | `mcp_loading_begin` *(bridge only)* | `server_name`                                                                           |
| `MCPLoadingEnd`    | `mcp_loading_end` *(bridge only)* | `server_name, success`                                                                  |
| `BtwBegin`         | `btw_begin` *(bridge only)* | —                                                                                       |
| `BtwEnd`           | `btw_end` *(bridge only)* | —                                                                                       |
| `TextPart`         | `text_part`           | `text` (assistant text delta)                                                           |
| `ThinkPart`        | `think_part`          | `think` (reasoning delta)                                                               |
| `ImageURLPart`     | `image_url_part` *(bridge only)* | `url, alt?`                                                                             |
| `AudioURLPart`     | `audio_url_part` *(bridge only)* | `url`                                                                                   |
| `VideoURLPart`     | `video_url_part` *(bridge only)* | `url, alt?`                                                                             |
| `ToolCall`         | `tool_call`           | `id, name, arguments?: string`                                                          |
| `ToolCallPart`     | `tool_call_part` *(bridge only)* | `arguments_part` (streamed args delta)                                                  |
| `ToolResult`       | `tool_result`         | `tool_call_id, return_value, duration_ms, display_blocks[]`                             |
| `ToolCallRequest`  | `tool_call_request` *(bridge only)* | `id, tool_call_id, name, arguments: object`                                             |
| `ApprovalRequest`  | `approval_request`    | `id, tool_call_id, action, description`                                                 |
| `ApprovalResponse` | `approval_response`   | `request_id, response, feedback?`                                                       |
| `QuestionRequest`  | `question_request`    | `id, tool_call_id, questions: QuestionItem[], can_delegate?: true, requires_consent?: true, superagent_review?: 'reviewing' or 'needs_user'` — only ordinary native model questions can be delegated.                                           |
| `QuestionResponse` | `question_response`   | `id, answers: {string: string}, answered_by?: 'superagent', auto?: true` — `auto` when the daemon answered a model question with its recommended option after nobody answered within an explicitly configured `questionAutoAnswerMs` interval. By default, even goal and scheduled turns wait for a reply or cancellation. Clients retire only the matching request and retain any others. |
| `StatusUpdate`     | `status_update`       | `context_tokens, max_context, mcp_status, plan_mode, mode, reasoning_effort, llm_duration_ms?, ttft_ms?, tokens_per_second?, cache_hit_rate?, cwd_missing?` |
| `AgentPresetSelected` | `agent_preset_selected` | `session_id, agent_preset`                                                           |
| `Notification`     | `notification`        | `id, category, type, severity, title, body, payload`                                    |
| `PlanDisplay`      | `plan_display` *(bridge only)* | `content, file_path?`                                                                   |
| `SubagentEvent`    | `subagent_event`      | `parent_tool_call_id?, agent_id?, subagent_type?, group?: {id, label?, phase?}, event: WireEvent` (nested, recursive). `group` marks agents started by a `Workflow` run (`id` is the run, `label` its name, `phase` the script's current `phase()`); the same object appears on the agent's `subagent_snapshots` row. |

The following have no PascalCase bridge alias — they exist only on the daemon
socket. They are broadcast or connection-scoped notices about work that is not
part of the attached turn's stream, so a client may ignore any of them without
losing turn output.

| snake_case (daemon wire) | Scope | Payload fields |
| --- | --- | --- |
| `session_title`      | broadcast  | `session_id, title` — the model-written title, once per session. Both clients rename the tab on this. |
| `session_attention`  | observer broadcast | `session_id, session_title?, cwd, event_type, payload` — delivered to connected `sessionObservers` currently viewing a different session when another session finishes/stops/fails (`turn_end`), needs user input (`approval_request`, `question_request`), saves an artifact (`tool_result`), or hits a terminal/blocked goal phase (`status_update`). |
| `channel_status`     | broadcast  | Channel roster after an enable/disable. |
| `background_changed` | broadcast  | `{}` — invalidation ping; re-read `background.activity` / `session.active_list` rather than trusting a cached count. |
| `learning_changed` | workspace broadcast | `{ workspace: string, counts: { pending_proposals: number, pending_lessons: number } }` — emitted after a proposal is stored or reviewed and after lesson record/review/rollback/correction, including shared-store tool calls. Only clients whose active session is in that workspace receive it. Private workflow changes and counts go only to authenticated private Desktop owners, never through the shared journal or lease replay. Refresh `learning.list` for visible records. |
| `cron_run`           | broadcast  | `job_id, session_key` — a scheduled job started a turn. |
| `cron_event`         | broadcast  | `job_id, event_type, payload` — one nested turn event from a job that is not streaming to a caller. |
| `cron_complete`      | broadcast  | `job_id, deliver, recipient, archive_path`. |
| `background.complete`| connection | `task_id, text` — a `turn.background` task settled. Dot-separated by history; it is not a namespace. |
| `ui_command`         | connection | `action, argument, session_key` — a control only a UI can perform (`paste`, `queue`, `skin`, `statusbar`, `voice`). A headless client may ignore it; the daemon still reports the slash outcome separately. |
| `swarm_event`        | broadcast  | `session_id, kind, head, status?, message?, member?, activity?` — live Xerxes Immortals lifecycle, worker activity, or board update (`titled`, `member_added`, `member_updated`, `member_killed`, `member_activity`, `message_posted`, `channel_updated`, `overview_updated`). |
| `btw_event`          | broadcast  | `session_id, request_id, kind, question?, delta?, answer?, model?, error?, tool?` — live ephemeral side-question (`/btw` / `/side`) stream (`begin`, `delta`, `tool`, `end`, `error`). Never mutates session history. |
| `acp_status`         | broadcast  | `session_id, binding, agents?` — active external ACP runtime binding (`AcpSessionBinding \| null`, e.g., Claude Code, Antigravity, custom stdio ACP, or `null` for native Xerxes) and discovered agent roster. |
| `superagent_event`   | broadcast  | `kind, message_id?, sentence?, stop?, dot_id?, message?, step?, working?, working_since?, confirmation?, config?, autopilot?, autopilot_settings?, tasks?, dots?, item?, unread_count?, todos?, computer_use?, phase?, transaction?` — live local-first Superagent stream (`voice`, `message`, `step`, `status`, `confirmation`, `config`, `autopilot`, `tasks`, `dots`, `inbox`, `todos`, `computer_use`, `app_update`, `needs`) emitted by the daemon's embedded `LocalSuperagent`. A `needs` event carries nothing else: what needs the owner changed, so read `superagent.needs` again. A `computer_use` event carries `{enabled,available,autonomous}` after the owner switches Xerxes screen control or Autonomous computer control. An `app_update` event with `phase:'quitting'` and `transaction` asks the local Desktop to flush drafts and quit gracefully for an owner-confirmed update; it carries no paths. Thread events include `dot_id` for a Dot. A `todos` event carries the thread's full live checklist `{revision, items:[{id,content,status:'pending'\|'in_progress'\|'completed'}]}` after a `todo_write` changes it; clients keep the highest revision. `status` carries boolean `working`. Confirmations may include ISO `created_at`, `requested_by`, `confirmed_by`, `auto`, and `message`. Each `step` carries `{ id?, kind?: 'say' | 'tool', tool?, text, state?: 'running' | 'done' | 'error', at }` and updates in place by `id` across `running → done | error`. A local `voice` event carries the submitted `message_id` and either one speakable `sentence` or a terminal supervisor `stop`. Sentences include queue acknowledgments and short redacted action announcements. An `autopilot` event follows every Autopilot change, including expiry, and carries the same `autopilot` and `autopilot_settings` as `superagent.list {kind:'autopilot'}`. In a settings row `mode` is only the saved choice; `active:false` means Autopilot is off whatever `mode` says. Events omit raw audio, reasoning and tool payloads. |

**Reflection proposal notifications.** The native `notification` payload for a new stored proposal is exactly:

```ts
{
  level: 'info', category: 'reflection', type: 'proposal',
  message: 'Reflection proposal <id>: <kind> <target>. Nothing was changed. Review it with /xerxes.',
  session_id: string,
  reflection: { id: string, kind: string, target: string, rationale: string, evidence_count: number }
}
```

`rationale` is the first line, not the full proposal text. `session_id` routes the in-chat card to the originating session; this notice does not apply anything. The workspace `learning_changed` event independently updates each active client's visible review counts. `StoredReflectionProposal` and `Lesson` retain their native JSON fields (camelCase within records), including full proposal content/evidence and lesson cue/text/evidence/confidence/reviewStatus.

**Client-side controls are the client's job.** For those five commands the daemon
emits `ui_command`, calls a host `DaemonUiControlPort` if one is installed, and
returns `{ ok: true, action, handled }`. `handled` is true only when a host port
ran; with no port the daemon has emitted the event and nothing more, and cannot
observe whether the client applied it. Treat `handled: false` as "this is yours
to do" — do not render it as a completed action. The daemon previously answered
"Sent native UI command `/skin` to the connected client", which a client with no
`ui_command` handler surfaced as a success that never happened.

Context capacity fields are provider-reported metadata, never a model-name or
provider fallback. A missing field or numeric `0` means **unknown**; clients must
not render a percentage, infer a denominator, or trigger threshold compaction.

### Nested types

```ts
// TurnBegin.user_input items, ToolResult.display_blocks, etc.
type Part =
  | { type: 'text'; text: string }
  | { type: 'think'; think: string }
  | { type: 'image_url'; url: string; alt?: string | null }
  | { type: 'audio_url'; url: string }
  | { type: 'video_url'; url: string; alt?: string | null }

type QuestionItem = {
  id: string
  question: string
  options: string[]
  allow_free_form: boolean
}

type DisplayBlock =
  | { type: 'brief'; body: string }
  | { type: 'diff'; diff: string; language: string }
  | { type: 'todo'; items: object[] }
  | { type: 'background_task'; title: string; status: string }
  | { type: 'generic'; content: string }
```

`SubagentEvent.event` is itself a `{ type, payload }` (or a flat WireEvent) and
must be decoded recursively — that's how subagent activity is multiplexed into
the parent stream for the delegation/subagent tree.

---

## 4. Prompt flows (daemon pauses, asks the client)

The daemon can block a turn and request structured input. These map to in-tree
UI branches in the TS app, not separate screens:

- `ApprovalRequest` → approval prompt → reply via `permission_response`
  - Private native Plan ready cards may also carry `can_delegate_plan:true`, `plan_id`, `plan_version`, `plan_title`, `plan_text` (16 KiB), `plan_truncated`, `plan_policy`. Local `superagent.send` with `{plan_request_id,session_id,session_key}` returns `{ok,accepted}` immediately for a review limited to `pending_interactions` and `answer_plan` for that request. The human can still win. An undecided review leaves a `notification` with `category: plan_review` and `request_id`. A winning supervisor emits `approval_response` with `decided_by: xerxes`, `plan_decision` and optional `feedback`. Other permissions stay human-only.
  (`approve` / `approve_for_session` / `reject`).
- `QuestionRequest` → clarify/choice prompt → reply via `question_response`
  with `answers: { [questionItem.id]: value }`. `allow_free_form` enables an
  "Other" free-text entry.

Sudo/secret masked-input flows, if present, surface through `Notification` /
provider-flow `QuestionRequest`s; the masked editor is a client concern.

---

## 5. Client → daemon event echoes

`ApprovalResponse` / `QuestionResponse` are defined as wire events too (the
daemon may echo them), but the **client answers via the RPC methods**
(`permission_response` / `question_response`), not by emitting events. The
echo goes to every connection the request reached (for a session-owned turn,
each client attached to that session), so a surface that did not answer can
drop its card.

## Durable run history (optional host capability)

Hosts configured with run history accept `run.list`, `run.inspect`, and
`run.acknowledge` without changing existing v35 methods. Unconfigured hosts
return `{ ok: false, error }`. Session resolution matches terminal methods.

- `run.list`: optional `unread_only: boolean`; returns `{ ok, runs }` with
  metadata only, newest first (maximum 100). Output is obtained through inspect.
- `run.inspect`: required `run_id`; returns `{ ok, run }` including the retained
  output tail and `outputTruncated` flag. Unknown or differently owned runs are
  not exposed.
- `run.acknowledge`: required `run_id` and positive integer `revision`; succeeds
  only for the revision the user actually saw. It does not cancel execution.

Records include `id`, `ownerSessionId`, `workspace`, `kind`, `sourceId`, `title`,
`state`, `startedAt`, `endedAt`, `error`, `revision`, and `unread`. States are
`running`, `succeeded`, `failed`, `cancelled`, and `interrupted`. A recovered
record whose process exited is interrupted, never a restored live process.

`/runs [list|unread|inspect <id>|ack <id> <revision>]` exposes the same history
through the native slash path. The initial adapter records cron turn execution;
delivery outcomes and other run kinds are separate integration work.

Terminal runs additionally expose `terminalKind` and `exitCode` in run records.
Existing `terminal.list`/`terminal.inspect` responses can contain archived rows
with an opaque `run:<uuid>` terminal ID. All archived controls are false;
`terminal.control` does not reinterpret that ID as a live process. Run completion
uses an existing `notification` event with `payload.run_id` and `revision`, sent
only to connections attached to the owning session. A notification does not
acknowledge the durable result.

Run RPCs optionally accept `scope: "workspace"`; omission keeps session scope.
Workspace list, inspect and acknowledge use the workspace resolved from the
session on the daemon, not a caller-supplied filesystem path. The UI defaults
to workspace scope and offers W to toggle. Agent runs use `kind: "agent"` and
`sourceId` identifies the delegated task; each attempt has a distinct run `id`.

`/monitors [list|stop <id>]` manages owner-scoped live terminal watches when the
host configures them. Matching output uses the existing notification event with
`payload.run_id`, `sequence`, and `session_id`. Match notifications are scoped
to attached owner sessions. Monitor runs appear with `kind: "monitor"`; the
source process remains controlled through terminal methods. No new background
model turn is implied by a monitor notification.

### Incremental run evidence

`run.events` is an additive read-only RPC for durable evidence on a run. It
accepts `run_id`, optional integer `after_sequence` (exclusive, default 0),
optional integer `limit` (1–50, default 20), and the same session/workspace
`scope` as `run.inspect`. Workspace identity is resolved by the server.
It returns `{ok, events: [{sequence, text, at}], next_cursor, has_more}`.
Reading does not acknowledge the run or consume evidence. Retain the last
cursor only after processing that page; repeating a cursor safely repeats the
same evidence. Unknown or inaccessible runs fail without exposing events.

In the TUI, `/runs` → V opens saved events for the selected run. N/P navigate
event pages; R refreshes the current page or retries the failed request without
skipping evidence; Escape returns to the selected result. Page content remains
visible on transport failure. Event text scrolls independently at narrow widths.

`/preset manage` opens full composition inspection and editing. Shipped presets
are read-only; copy one with `/preset copy <source> <new-id>` before editing.
`agentPreset.read` additively advertises `guarded_write: true`. Editors may send
`expected_content` to `agentPreset.write`; a mismatch returns
`code: "agent-preset-stale"` before writing. Omitting it preserves legacy callers.
The TUI requires that capability for writes, retains failed drafts, and keeps
drafts scoped to the session and preset when the editor closes. Ctrl+S saves,
Escape keeps the draft, and Ctrl+D explicitly discards it. O shows the folder
returned by `agentPreset.openDocument`; it does not claim to launch an editor.

Terminal monitor events are stored with contiguous per-run sequence numbers
and their displayed output in one transaction before live notification. A
conflicting duplicate or gap fails; an identical duplicate is idempotent.
Each match increments the run revision and makes it unread while still running.
The existing revision acknowledgement therefore cannot hide a later match.
Event text is bounded to 8,300 characters and a run supports at most 1,000
monitor events, matching the monitor admission limit. The full event history
survives loss of the shorter displayed tail and daemon reconnection.

This evidence cursor is not a model-delivery acknowledgement or a promise that
a model has acted. Durable wakeup claiming, cancellation generations, budgets,
and reaction outcomes are separate pending runtime work.

`run.inspect` additionally returns nullable `run.reaction_health` for a watch
with a reaction policy: `state`, `attempts`, `maxReactions`, `pendingEvents`,
`expiresAt`, `activeClaimId`, `lastOutcome`, and `lastError`. States are waiting,
queued, running, cancelling, awaiting-cleanup, cancelled, expired, or exhausted.
An expired deadline with an unresolved executor remains awaiting-cleanup, not
completed cancellation. Inspection and health resolution use the same run owner
and workspace authorization as output inspection. This read does not admit work.

Reaction health additionally includes `usage: {inputTokens, outputTokens,
complete}` for observed parent-turn tokens across claims. Missing reports,
legacy records and unsettled/failed attempts without a report make `complete`
false. These counters are not a spending cap and do not promise aggregate
child-agent or auxiliary-call accounting.

### Monitor inspector

`monitor.list` returns `{ok, monitors}` for the active authenticated session.
Each row contains watch metadata, reaction health and `eventCount`; event bodies
are omitted from list responses. `monitor.inspect` accepts `monitor_id` and
returns `{ok, monitor}` with the latest 20 events plus `omittedEvents` (including
older events removed from the live tail). Durable older evidence remains in
`run.events`. `monitor.stop` accepts `monitor_id` and returns the stopped watch;
it revokes that watch's reactions and does not stop its source command. Unknown
or other-session identities fail. No caller-supplied owner is trusted.
Rows expose `stopAction` as `stop-watch`, `cancel-reactions`, or null. The UI
labels and enables S from this capability. A completed entry may still have
queued/active reactions to cancel; a detached entry has no local stop action.
New watches persist configuration with their run. Lists include up to 100 stored
watch records in addition to attached in-memory watches. Stored rows report
`archived`, `interrupted` or `detached` state and optional `sourceStatus`
explaining the retained outcome and lack of attachment. They do not imply a
restored process handle. Stopping an archived/interrupted watch revokes its
remaining reaction grant; its stored execution outcome is unchanged. Detached
watches belonging to another daemon cannot be stopped through this host.
Pre-existing run records without watch configuration remain available in Runs.

`monitor.create` accepts `terminal_id`, literal `match`, `duration_seconds`
(integer 1–86400, default 3600), `react` (boolean, default false),
`max_reactions` (integer 1–10, default 3), and `reaction_timeout_seconds`
(integer 1–120, default 60). It returns `{ok, monitor}`. The source must be a
live terminal owned by the authenticated session. Invalid settings or an
unavailable source fail without creating a watch. Enabling reactions requires
a configured reaction host; there is no silent notification-only fallback.

File watches use `source_kind: "file"`, `file_path`, and `trigger: "change"`
instead of `terminal_id` and `match`. The path must resolve to an existing
regular file within the authenticated session's workspace; traversal and
symlink escapes are rejected. The optional summary `source` is
`{kind: "file", path, workspace}` with canonical paths. An allowed in-workspace
symlink is resolved once at attachment; the watch follows that target file,
not subsequent retargeting of the original symlink. `terminalId` is
empty. Legacy terminal summaries can omit `source`. File events describe
metadata changes, deletion and recreation; they never include file contents.
Rapid changes may coalesce. Event limits, expiry, ownership and reaction
budgets apply equally to file watches. Shutdown interrupts file watches;
stored inspection reports an observation gap and requires a new watch to
establish a baseline. Restart does not automatically reattach a file watch.

WebSocket watches use `source_kind: "websocket"`, `websocket_url`,
`trigger: "output"`, and a case-insensitive literal `match`, without
`terminal_id` or `file_path`. Summary `source` is `{kind: "websocket", url}`;
`terminalId` is empty. The endpoint must use `wss://`, or loopback `ws://`.
URL credentials, query parameters and fragments are rejected. This generic
adapter receives server-pushed text; it does not send authentication headers
or application subscription frames. Binary messages and text messages over
64 KiB fail the watch. Matching messages are deduplicated by content within
a rolling 256-entry set; retained evidence is limited to 8192 characters per
event and marks truncated messages.

After a connected socket drops, the source records an observation gap and
tries up to three lifetime reconnections, delayed 250 ms, 1 s and 4 s.
Connection attempts time out after five seconds. Gap events count toward the
event limit and may enter an explicitly granted reaction queue even when they
do not contain `match`. Generic feeds do not offer a replay cursor, so messages
lost during disconnection are not claimed as recovered. `sourceStatus` shows
connection health. Shutdown interrupts the watch, and later inspection reports
that missed messages were not observed; restart does not reconnect it.

Bare `/monitors` opens the inspector; explicit `/monitors list` and
`/monitors stop <id>` retain native text behavior. The inspector uses arrows to
select, S to stop, R to refresh, Page Up/Down to scroll evidence and Escape to
close. N opens creation: Tab/Shift-Tab changes fields, left/right selects a
source or reaction mode, Enter submits, and Escape returns to inspection.
Failed submission preserves the form. User-opened inspection survives turn
completion and restores the chat.

### Schedule management extension

`schedule.list` returns `{ok, jobs}` scoped to the connection's current project.
`schedule.inspect`, `schedule.pause`, `schedule.resume`, `schedule.cancel` and
`schedule.run` accept `schedule_id`. Unknown or other-project jobs return
`{ok:false,error}`. Legacy jobs with no project association are not included in
this workspace API; existing `/cron` management remains available.
Schedule RPCs optionally accept `expected_project_directory`. On a connection
without an open session (the `xerxes schedule` CLI talking to the shared
daemon), it names the project whose jobs the request reads or changes. On a
connection with an open session it is a caller-side assertion: a mismatch with
the session's canonical project rejects the request before reading or changing
jobs, and the field cannot select another project.

Inspection and pause/resume return `{ok,job}`. Job fields include the existing
cron payload plus `project_root`, `metadata`, and `execution_state` (`idle`,
`running`, `cancelling`). Resume recalculates the next recurring fire; pause
prevents future scheduled admission but does not cancel an active run.
Cancel returns `{ok,requested,job}`: `requested:false` means no active local
execution. A true value acknowledges the cancellation request, not completed
cleanup. Admission remains held until the underlying runner settles.

Run uses the same lease/concurrency checks and archive/delivery path as
`/cron run`; it returns the normal cron run result after execution. It does not
silently dispatch to another daemon when this daemon lacks the scheduler lease.
These methods operate on the cron store; reconciliation of the separate durable
trigger store is still pending.

`schedule.remove` accepts `schedule_id` and uses the same workspace visibility
rules. It returns `{ok:true,schedule_id,removed:true}` only after removal. Running
or cancelling jobs and jobs with unreconciled execution receipts cannot be
removed. A revision check under the store writer lock rejects changes between
inspection and deletion. This does not remove archived run output or delivery
history. The native `xerxes schedule` CLI uses these project daemon RPCs and does
not create or execute legacy triggers.

Bare `/schedules` opens a workspace list/detail panel using schedule.list and
schedule action RPCs. The registered native `/schedules <arguments>` is an alias
of the existing `/cron` command. The panel preserves the transcript and draft,
survives turn completion, and blocks background shortcuts until Escape closes
it. Arrow keys select; P pauses/resumes; G runs; X cancels; R refreshes; Page
Up/Down scrolls details. Manual run requests do not block cancellation controls.

`schedule.create` takes `prompt` (1–32000 trimmed characters), required boolean
`paused`, and exactly one of `schedule` (five-field cron), `interval_seconds`, or
`at` (future ISO timestamp with explicit timezone). Optional `timezone` is an
IANA zone for recurring cron; create defaults to UTC and update preserves the
stored zone when omitted. Job responses include the canonical zone. Nonexistent
local times are skipped; repeated local times can fire twice. Interval and
one-shot timing remain elapsed seconds and absolute instants respectively.
It returns `{ok,job}` and assigns the
connection's project, ignoring caller-supplied ownership. Default delivery is
none. Invalid settings fail before persistence.

`schedule.preview` accepts the same timing fields (`schedule`, `interval_seconds`
or `at`, plus optional `timezone`) without a prompt or job ID. It returns
`{ok,next_run_at,timezone}` using the create/update timing validator and does not
persist or execute a job. The ISO instant is an estimate from the current daemon
clock; saving recomputes it. Paused jobs remain paused regardless of the preview.

`schedule.options` returns `{ok,destinations:[{name,enabled}]}` containing archive
only (`none`) and configured native channel names/status, without credentials.
Create/update accept `deliver` and `recipient`; omitted fields preserve existing
delivery settings on update. New external destinations must name a configured
adapter and a nonempty single-line recipient/room ID (maximum 512 characters).
Use `deliver:"none",recipient:""` to disable forwarding. Saving does not send
a notification or start an adapter. Actual execution archives output and uses
the existing durable delivery outbox; delivery failure does not rerun the model.

Create/update accept optional `missed_run_policy` (`coalesce` or `skip`) and
`misfire_grace_seconds` (integer 1–86400) default to `coalesce` and 300 on create;
omitted fields preserve the stored policy on update. Coalesce runs one occurrence
after downtime. Skip advances recurring jobs beyond the current clock when they
are later than the allowance; missed one-shots pause for review. Skips record
`metadata.last_missed_run` and never update `last_run_at`. Existing execution
receipts still require review before any missed-run handling. Job responses
expose these settings and `overlap_policy: "forbid"`; overlapping runs are never
admitted. Manual run is an explicit override of timing, subject to the same lease
and concurrency limits.

`max_model_calls` is optional on create/update: integer 1–10000 limits logical
model-call admissions per execution attempt, `null` removes the limit, and an
omitted update preserves it. Parent and native child streaming attempts and
auxiliary `completeLlm` requests share the counter. Provider-internal HTTP retries
are not individual admissions; this is not a token or billing cap. Required-call
exhaustion fails the run and prevents normal output delivery. Optional auto-title
generation skips when no admission remains. The job records
`metadata.model_call_usage:{used,maximum,exhausted}`. Closed scopes reject later
model calls. Each schedule retry starts a new execution attempt and counter.

`schedule.update` takes those same settings plus `schedule_id` and `revision`
from list/inspect. It rejects stale revisions and jobs running/cancelling in
this daemon. Updates preserve identity, project and delivery configuration.
Job responses now include an opaque revision of the persisted record. This
check protects edits within the daemon; cross-process write serialization is
still a separate prerequisite before concurrent-host editing is advertised.

The schedule panel now exposes N create and E edit. It snapshots the selected
job's revision when editing; background refresh cannot silently replace an
in-progress draft. The form uses Tab/Shift-Tab for fields, arrows for timing and
paused state, Enter to save, and Escape to return. A rejected request retains
its input. New jobs default to paused and use a 09:00 UTC cron expression until
changed. One-shot mode submits an explicit timezone-bearing timestamp instead.

Cron writes now acquire a shared SQLite writer lock alongside the JSON store;
the revision is checked again under that lock. Contention returns an error for
retry rather than blocking the event loop. The OS releases the lock when its
process exits. This coordinates updated clients; older executables that write
the JSON directly must be stopped before enabling concurrent management.

`run.list` accepts optional `kind` (schedule/terminal/agent/monitor) and
`source_id` filters. These apply within the authorized session/workspace scope,
before the existing 100-result limit. Unknown kinds are rejected. The schedule
panel's H action opens the existing Runs inspector with kind=schedule and the
selected job ID; Escape returns to schedules without closing that overlay.

`schedule.deliveries` accepts `schedule_id` and lists bounded delivery metadata
without output bodies. `schedule.delivery.inspect` additionally takes
`delivery_id` and returns `{ok,delivery}` including the retained payload.
All delivery methods enforce the same current-workspace job check as schedules.

`schedule.delivery.send` sends only a pending entry through the configured
native channel manager, without a model turn or a new archive. Missing channel
configuration leaves it pending; sending/uncertain entries cannot be retried
implicitly. Sent entries are idempotent while their receipt is retained.

`schedule.delivery.resolve` takes delivery_id, schedule_id, the observed
`attempts` integer and `decision: sent|retry`. Only uncertain entries at that
attempt count can change. `sent` records an operator-confirmed outcome; `retry`
makes it pending but does not send. Operators must check the destination before
choosing retry because an uncertain prior send may already have arrived. Active
or unresolved sending claims cannot be reset through this API.

The schedule panel's D action opens retained deliveries. It displays destination,
state, attempts and the inspected payload. S sends pending output; A/T propose
sent/retry reconciliation for uncertain outcomes and Enter confirms the selected
decision. Retry resolution never automatically invokes send. Sending entries
have no reset control. Arrow keys select, Page Up/Down scroll, R refreshes and
Escape returns. Action errors survive refresh.

New delivery claims persist an executor PID and a unique claim ID. Opening the
outbox converts sending entries with a confirmed-dead executor to uncertain,
with an unknown-outcome message. They still require explicit reconciliation.
Live/reused PIDs and legacy entries without executor identity remain fenced.
Settlement checks the claim ID, so a stale completion cannot settle a newer
attempt. Recovery does not establish whether the destination received output.

Schedule create/update optionally accept `timeout_seconds` (integer 1–3600)
and `max_retries` (integer 0–10, one-shot prompt failures only). Omission on
update preserves existing values. Job responses expose both fields, null for
inherited daemon defaults. Persisted jobs use additive timeout_ms/max_retries
fields; older records remain valid. The scheduler uses per-job values for both
manual timeout and automatic admission; cancellation retains cleanup ownership.

Schedule create/update accepts `interval_seconds` (integer 1–86400) as a third,
mutually exclusive timing mode alongside `schedule` and `at`. Responses expose
interval_seconds (null for other modes); persisted records add the same field.
Changing timing mode clears the previous interval. Resume starts the next
interval from the current time. The poll runner coalesces missed intervals and
retains the job after success. UI timing choices include Interval, and editing
preserves an interval job's mode.

Legacy schedule migration uses native slash commands through the existing
command surface: `/schedules legacy` returns `triggers` with `id`, `owner`,
`objective`, `enabled`, `destination`, `supported`, and `reason`, together with
`project_root`. `/schedules migrate <trigger-id>` returns the imported `job` in
the same shape as schedule management responses. Imported jobs are paused and
workspace-bound; unsupported conversions fail before disabling their source.
`/cron` accepts these same subcommands. No wire-version change is required.

`run.list` accepts optional `before_started_at` (nonnegative integer milliseconds)
and `before_id` (nonempty string) together. The pair is an exclusive cursor in
`startedAt DESC, id DESC` order. Scope, unread, source and kind filters apply
before paging. Responses contain up to 100 `runs` and additive `has_more`.
Use the last row's startedAt/id as the next cursor; no offset is needed and new
results do not shift the older-page boundary. Invalid or incomplete cursors fail.

`run.list` additionally accepts `state`: `running`, `succeeded`, `failed`,
`cancelled`, or `interrupted`. Omit it for all states. Unknown values fail.
The state filter combines with kind, scope, source, unread and page cursors and
is applied in the store before the page limit.

`run.inspect` includes `cancel_label` (string or null) for a live supported owner
control. `run.cancel` takes `run_id`, `revision` and the same session/workspace
scope as inspection. It rejects stale revisions, completed/unsupported rows and
foreign scope. A successful response `{ok:true,requested:true}` acknowledges the
request, not process termination. Terminal controls stop their owner process;
watch controls stop the watch without killing its source. Reaction cancellation
also revokes future reactions for that watch. Schedule cancellation targets only
the exact active execution and leaves future scheduling configuration unchanged.

Scheduled execution metadata may contain `execution_receipt` and
`execution_recovery_required`. An unfinished receipt prevents automatic replay
and pauses the job for review. `schedule.resume` and native `/cron resume`
acknowledge that receipt, retain `previous_execution_receipt`, and clear the
recovery fence only while the local execution is idle. The UI warns that an
overdue one-shot may repeat prior effects. Recurring resume selects a future
occurrence. These fields are additive; older jobs without receipts retain their
normal scheduling behavior.

Reaction usage now also includes observed counters for children whose
`subagent_event` turn begins during the reaction. Cumulative events for the same
agent/task are deduplicated. A reaction with children remains `complete: false`
until the child event contract can attest to complete usage. Failed/cancelled
executions preserve measured counters with `complete: false`; unknown usage
must not be interpreted as zero cost. Runs labels these measured reaction
counts rather than parent-only tokens.

`/hooks [list]` returns `{ok, inspection}` for the active session's loaded shell
hook runner. Inspection contains workspace, workspaceTrusted, loadedAt, sources,
errors, hooks (event, command, matcher, timeoutMs, blocking, and agentEvent for
hooks in Claude Code's format), and recent
execution results (event, one-based hookIndex, status, at, durationMs). Recent
results optionally include failureKind (`timeout`, `exit`, or `execution`) and
exitCode for a nonzero exit. These fields do not contain error output. Recent
results are bounded to 100 per cached workspace runner, are not persisted,
and contain no hook input/output. Unmatched hooks are omitted. It is read-only
and reflects cached configuration. Unsupported host runners return an explicit
unavailable result. `/hooks reload` reads the configuration again for every
workspace. `/hooks available` returns `{ok, choices:{source,file,hooks,saved}}`:
the hooks Xerxes found by itself (what installed skills declare in `hooks/hooks.json`,
`hooks.json` or `hooks:` in `SKILL.md`, what their installers wrote into an app's settings in
the user's home, and the user's own in Claude Code) and those in `<XERXES_HOME>/hooks.json`, each with
`id,event,matcher,command,timeoutSeconds?,added,problem?`. `added` means it runs in
Xerxes. Rows in `hooks` also have `origin` (`skill` with `skill`, or `claude-code`),
`whenUsed` when the hook runs only in chats that use the skill, and
`state`: `on`, `off`, `other-app` (it reports the chat as another app's, so it needs an
explicit add), `offered` (a separate `XERXES_HOME` or `XERXES_AUTO_HOOKS=0` takes nothing
over by itself) or `unsupported`. `/hooks add <id>…` turns hooks on and `/hooks remove
<id>` turns one off; what is off is kept in `<XERXES_HOME>/hooks-off.json` and survives
skill updates. Both reload and return the new `choices`. An ID is a hash of the hook, so a
changed hook needs a fresh list. Hooks of a project are never turned on this way. The TUI command forwards through native slash without
replacing the transcript or changing workspace trust.

`agent.settings.options` accepts optional `provider_profile` and `model` and
returns `{ok, model, reasoning_efforts}` from catalog/provider capabilities,
including the authenticated Codex catalog with offline fallback. Results and
save validation use the selected profile; reasoning caches are scoped by
profile name, endpoint and model. This read-only lookup does not hold the
connection's session-mutation queue while waiting for discovery.
An omitted profile uses the active profile; an omitted model uses that profile's
model. Missing or unsupported profiles fail explicitly. It neither changes the
active profile nor returns credentials.

`/permissions` reports the current session's effective policy, falling back to
the daemon default only when that session has no explicit choice. A successful
`/permissions <mode>` saves the choice with the existing durable session before
acknowledging it. Failed saves leave the prior policy active and return an
actionable storage error. The TUI retains its transcript and ordinary command
completion; retry after resolving storage failure. Concurrent session writes
are serialized, and cancelling a turn does not publish a rejected choice.
As with other settings, empty sessions do not create a history entry until work
has been saved.

`agent.settings.get` returns `{ok, revision, settings, profiles}` without profile
credentials. `agent.settings.save` takes `revision` and a complete `settings`
object. Settings retain the existing default/light/balanced/smart keys. Tier
values may be legacy model strings or `{model, provider_profile?,
reasoning_effort?}`. Provider profiles and reasoning values are validated before
atomic persistence; stale revisions fail. The TUI `/config` overlay preserves
the transcript/draft and closes with Escape. `config runtime` retains the native
text configuration view. Newly spawned native children carry profile and effort
through their run configuration and retry snapshots.

`memory_guard.get` returns `{ok, supported, limit_mb, effective_mb, default_mb,
total_mb, environment_override}` for the guard that stops an agent command's
process tree once its physical footprint (GPU memory included on macOS) passes
the limit. `limit_mb` is the saved value, `null` for the default (half of
`total_mb`) and `0` for off; `effective_mb` is what applies after
`XERXES_COMMAND_MEMORY_LIMIT_MB`, which overrides the saved value when set.
`memory_guard.save` takes `{limit_mb}` (a whole number of megabytes, `0`, or
`null` for the default), applies it to the running guard and returns the same
shape. A stopped command's tool result carries a `[memory guard] Stopped` note
in its stderr, and every client receives a warning `notification`. A person's
own terminal shells are never stopped.
`compaction.settings.get` returns `{ok, threshold, label, default_threshold,
default_label, saved}`: `threshold` is a share of the prompt budget (`0 < n <= 1`),
a token count (`n >= 1024`) or `0` for off; `label` reads it back (`60%`,
`400K tokens`, `off`). `compaction.settings.save` takes `{threshold}` as a number or
text (`"60%"`, `0.7`, `"400k"`, `"off"`), or `null` to return to the default (60%),
saves it to `daemon/compaction.json`, applies it to running sessions and children,
and returns the same shape. An unreadable value is a validation error naming
`auto_compact_threshold`, and nothing is saved.
The `subagent.retry` response also includes optional `provider_profile` and
`reasoning_effort` fields alongside `model`. Resetting a recovered child and
sending new input retains these settings; rejected empty input does not consume
the reset permission.
`subagent.interrupt {task?, session_key?}` stops live delegated work: a named
task narrows the cancel to that child (same ownership rules as
`subagent.retry`); unnamed, every live child of the session. Interrupted
handles stay inspectable and retryable. The response carries `ok`, `found`
(whether a stoppable child was targeted — clients gate the stop UI on it) and
`interrupted` (how many children were cancelled). Interrupting the parent
turn (`turn.cancel`) no longer cancels children; the unnamed form of this
method is the explicit "stop all agents" action (the desktop agents card
offers it while agents are working). Session eviction and daemon shutdown
still cancel a session's children.

Steering wakes blocking waits. A `turn.steer` that lands while the turn is
blocked in a wait-only tool (`AwaitAgents`, `check_command` with `wait_ms`,
`computer_use` `wait`) or in the end-of-turn wait for background agents ends
that wait early. The steer is applied (`steer_applied`) at the next model round
of the same turn. Running commands and agents are not stopped. `AwaitAgents`
reports the additive `wake_reason: "steer"`. A steer is saved for the next turn
only when the turn has really ended.
Model-tool `SendMessageTool` queues input for running native children and continues
finished or interrupted open children under the same identity and saved history.
Recovered children follow the same path with existing workspace, provider-route,
budget and policy validation. Concurrent id/name messages are admitted in order;
acceptance does not wait for completion. Explicitly closed children require
explicit resume, and policy-invalidated children require a new authorized agent.
Live subagent events and persisted snapshot rows carry optional
`provider_profile` and `reasoning_effort` alongside the assigned model. Clients
preserve these across partial progress updates. The agent inspector renders
explicit assignments; missing fields do not imply a fabricated provider or
reasoning setting.

`subagent.steer {task, message}` queues a message for one **running** child,
delivered at its next provider/tool boundary — the same mechanism and the same
`[steer from user]` framing as `turn.steer`, and equally not a conversation:
the text joins the agent's context and the agent may or may not act on it.
Ownership is narrowed by `sourceId` inside the runtime port, so a connection
can only reach children of its own session. Replies are
`{ok, delivered?, error?}`; `delivered:false` means the child was unknown,
already terminal, or over its queue cap (8) and **nothing was delivered** —
callers must report that rather than implying the message landed.

`subagent.inspect {task, session_key?}` reads one child by exact runtime ID from
the selected parent's retained manifest. It returns `{ok, agent}` with the same
identity/status/configuration fields as `subagent_snapshots`, plus bounded
`prompt` and `output` strings (at most 16,000 characters each) and `retained: true`.
Without `history_limit` the response is exactly that and is saved evidence, not
a transcript. Missing or foreign children return `{ok:false,error}`; inspection
does not start, resume, or cancel work.

Additive and opt-in: `subagent.inspect {task, history_limit, before?}` (limit
1–100, cursor as for `session.history`) also returns one page of the child's own
saved conversation, read without writing from its `history_session_id`
transcript: `{ok, agent, history_session_id, history: {actions, has_more, before,
total_actions, clipped?}}`. `actions` have the `session.history` shape, so a
client renders them with its main-transcript fold. The page is bounded: every
text (reply, reasoning, call arguments, tool result) is clipped to 32,000
characters (`clipped: true` marks it) and the action count halves until the page
serializes within 512 KiB. Execution records omit `result` (the tool message
carries it). Tool calls still in flight at the end of a running child's
checkpoint stay unanswered rather than showing a resume sentinel. When the child
saved no conversation, the file is unreadable, or it names a different child or
parent, the reply is `{ok:true, agent, history:null, history_note}` so the rest
of the inspection still renders. A daemon that predates this field omits
`history`; clients fall back to the retained summary view. Live progress keeps
arriving as `subagent_event`. Provider configuration and arbitrary manifest metadata are excluded. The
ordinary parent snapshot continues to omit child prompt and output bodies.
Desktop agent rows open this inspector, preserve reported base-agent and explicit
provider/effort assignments, and keep pending spawn requests distinguishable from
identified, controllable runtime agents. Older daemons may reject the additive
method; clients retain already received activity and expose the error.
Terminal `status_update` events from the native turn adapter include optional
`stop_reason` from the streaming loop. Scheduled execution treats explicit
reasons other than `completed` and `objective_verified` as failure, preserving
partial output in run history and skipping success delivery. Older/injected
runners that omit the field retain their existing completion behavior.
Monitor reactions likewise reject explicit non-success stop reasons. Their
mailbox outcome is failed, measured usage remains recorded (with completeness
false), and partial output remains available in run history. A failed reaction
does not reset the configured attempt limit.

### Todo state on session reattachment

Session payloads include additive `todos: [{id,content,status}]`, independent of
whether the turn is running. The daemon reads the latest successful canonical
TodoWriteTool result, preferring the current in-flight result over persisted tool
execution history. An explicit empty update returns `[]`. Activation/resume
restores this list after clearing the previous chat; starting another turn in the
same chat retains it until a replacement arrives. Existing transcripts need no
migration. Replayed and in-flight tool rows use the same semantic formatter as
live rows, including bounded legacy argument previews.

Schedule metadata includes additive `token_usage` for the last attempt: `input_tokens`, `output_tokens`, `measured_calls`, `settled_calls`, `pending_calls`, and `complete`. Counts are provider-reported, not billing estimates. Failed, cancelled, missing-usage, or still-pending calls prevent `complete: true`. `model_call_usage.maximum` is null when unlimited. Neither object is a token cap or an aggregate over all historical attempts.

Run records expose additive nullable `tokenUsage` with the same token/count/completeness fields as schedule metadata `token_usage`. The snapshot is persisted atomically with the terminal run outcome; older records return null. It is scoped to one attempt, remains available through `run.inspect`, and follows existing owner/workspace authorization. Repeated finalization cannot replace its original usage evidence.

For running scheduled attempts, `tokenUsage` is checkpointed before provider-call admission and after settlement. These checkpoints do not increment the acknowledgement revision or emit completion notifications. Recovery preserves the checkpoint when marking a dead owner's run interrupted. Pending calls remain unknown; completed run snapshots cannot be overwritten by late receipts.

Monitor reaction run records now include `tokenUsage` and live usage checkpoints from the shared provider-call scope. Their existing `reaction_health.usage` aggregate receives the same observed token totals at settlement (failed outcomes remain incomplete). Event-only injected runners may provide partial counters, but cannot set shared-call completeness. A watch record itself has no model-call usage; each reaction is a separate run.

Live `reaction_health.usage` includes absolute checkpoints from the active claim, always incomplete until settlement. Recovery retains these counters, sets completeness false, and preserves the existing interrupted/cancelled recovery fence. Claim checkpoints are owner/range/deadline scoped and monotonic. They are written before the run projection; cross-store atomicity is not implied.

`slash.exec` supports `hooks preview <event> [tool-name]`. It returns `{ok:true,preview:{event,toolName,executed:false,matched,hooks}}`; hooks include execution-order index, matching status, command, matcher, timeout and blocking capability. Selection uses loaded trusted configuration only. Invalid events or syntax return an error. No command execution, verdict prediction or trust mutation occurs. The normal notification carries the readable preview, preserving the transcript like hook inventory.

`slash.exec` supports `hooks failures [event]`, returning `{ok:true,failures:{event,retainedExecutions,failed,denied,results}}`. Event aliases normalize through the hook configuration resolver; absent filters return `event:null`. Results are newest-first failed/denied entries from the existing bounded in-memory history. Inspection never runs hooks. The notification includes retention/reset semantics and configuration errors; TUI help and native command forwarding expose the command.

### Learn from this task

`slash` with `{ session_key, command: "/xerxes learn <skill-name>" }` creates a pending
`skill_create` proposal (`trigger: "user_workflow"`) and returns `{ ok, report, proposal }`.
It requires the active private native Desktop session and its authenticated local
socket grant, both for the original direct composer turn and for this command.
The named skill must be new and lower-kebab-case. Only the last live turn in this
chat qualifies, not resumed history. A new turn invalidates the previous candidate.
Cancelled, failed, steered, delegated, remote, external ACP, unsupported or
unpaired operations, ambiguous completion and sequences over 32 calls are refused.
Each step requires successful native execution verified by the host before result
hooks. Neither a permission grant nor a transcript or wire result is evidence.

Append `--preview` for a non-persisting draft `{ ok: true, source, steps, report }`.
`source` is an opaque ephemeral UUID; `steps` contains only semantic operation names.
Desktop can submit `--source <uuid> --modes <digits>` instead, one digit per step
(`0` standard, `1` confirm first, `2` verify afterwards). Stale previews and invalid
edits fail closed. Only the daemon's fixed instructional templates, placeholders
and user-selected generic name enter the proposal, not tool arguments or output.
No additional model call, replay or activation occurs. The private Desktop owner
can inspect proposals via `learning.list` or `/xerxes show` and decide via
`learning.review` or `/xerxes approve|reject` in the workspace. Other clients and
agent reflection tools cannot see private IDs, records, suggestions or counts.
Failures return `{ ok: false, error }`.

### Retained workspaces slash inspection

`slash.exec` forwards `workspaces [list|after <cursor>|inspect <id>]` for the
active session's repository. The daemon returns `{ok:true,inventory:{records,next?}}`
or `{ok:true,review}` and emits readable slash output. Records contain allocation
`id`, `path`, `branch`, and either `taskId` or an `error`; review also contains
`base`, optional `snapshotTree`, `head`, `status` and `diff`. Invalid ownership,
invalid arguments and bounded-output failures return `{ok:false,error}`. This is
inspection only; mutation uses the separate checked apply RPC below. The TUI preserves the
transcript and uses the existing native slash output/error path.

`workspace.list` (`after?: string`) and `workspace.inspect` (`workspace_id: string`)
return the same inventory/review shapes without slash transcript notifications.
Both require an active session and use its repository; there is no fallback to
the daemon working directory. The TUI opens its workspace review overlay for bare
`/workspaces`; explicit slash subcommands retain the textual inspection path.

Workspace reviews include `reviewId`, a SHA-256 identity of the workspace ID,
starting baseline, source HEAD and full binary-capable patch. `workspace.checkApply`
requires `workspace_id` and `review_id` in an active session. It rechecks ownership
and the review identity, runs Git's apply check against that session's parent
repository and returns `{ok:true,check:{reviewId,destination,destinationHead,
checkedAt,canApply,destinationState?,error?}}`. Stale/invalid review identities return `{ok:false,error}`.
No files or indexes are applied. Check results describe only check-time state;
they are not reusable mutation authorization. Older daemons without reviewId
continue to support inspection but cannot offer a bound integration check.

`workspace.apply` requires an active session, `workspace_id`, `review_id`,
`destination_state` and `confirm:true`. The destination fingerprint binds the
canonical parent directory, HEAD and affected file contents/modes/link targets.
The backend revalidates the review and destination before applying, keeps the
index and source checkout intact, and persists original/expected states and
backups. Success returns `{ok:true,integration:{id,status:"applied",destination,
backupPath}}`; failures return `{ok:false,error}` including the backup location
when application began. Concurrent content is preserved on rollback. An unknown
RPC outcome must not trigger an automatic retry. The TUI enables A only after a successful fingerprinted check,
then requires Y confirmation (Esc cancels). Selection/refresh and every apply
attempt invalidate the check. Earlier daemons remain check/inspection-only.

`workspace.integrations` takes `after?: string` and returns
`{ok:true,inventory:{records,next?}}` for the active session repository. Records
include `id`, `backupPath`, and validated `destination`, `status`, `paths`, or an
`error` for an unavailable artifact. Pages contain at most 100 records. Inventory
does not read/verify backup contents and does not imply that an owner is dead.
`workspace.recover` requires `integration_id` and `confirm:true`. It validates all
backups, serializes recovery via an OS-released SQLite transaction lock, rejects
live/unverifiable owners, and re-reads state under ownership before restoring.
Completed applies only release leftover locks and preserve their files. Success returns `{ok:true,recovery:{id,
status,conflicts,backupPath}}`, with status `abandoned`, `applied`, `rolled-back` or `needs-recovery`.
Conflicts preserve newer content. Errors return `{ok:false,error}`. I opens
integration history in the workspace panel; B requests restoration, Y confirms,
Esc cancels or returns to review. Recovery completion refreshes the inventory.

Apply publishes a `preparing` record before atomically publishing its lock owner.
No destination writes occur before the durable `prepared` transition. Recovery
of `preparing` records returns `abandoned` without restoring files; apply checks
that preparation was not abandoned after acquiring ownership. Terminal
`applied`, `rolled-back` and `abandoned` records only release leftover locks,
preserving current files. Malformed artifacts remain unavailable rather than
being assumed safe to discard. A directory lost before its first record was
written has no published integration lock.

`workspace.integration.inspect` requires `integration_id` in an active session.
It validates the record and backup hashes and returns `{ok:true,inspection:{id,
destination,status,backupPath,files,checkedAt,headChanged}}`. File entries carry
`path`, `action` (`restore`, `unchanged`, `conflict`, `preserve`) and `reason`.
A changed HEAD or unreadable/different destination file is a conflict. Terminal
operations preserve files. Inspection is read-only, is not a reservation, and
recovery rechecks current state. The recovery panel loads this preview on
selection, discards stale replies, pages file rows with PgUp/PgDn and scrolls
long paths/reasons with Left/Right. Corrupt backups are reported as inspection
errors rather than assumed restorable.

Workspace reviews may include optional `setup: string`, a bounded presentation
of persisted setup status/error/stdout/stderr. The TUI displays it in workspace
inspection; older records without setup remain valid. Incomplete records do not
assert that setup is still alive. Setup runs via the native allocation host,
not through a UI-side process or new model-controlled setup argument.

`monitor.create` additionally accepts `trigger: "output" | "completion"`
(default `output`). `match` is required for output watches only. Completion
watches accept live or already-finished terminals owned by the session, store
one exit result, and use the existing reaction settings. Monitor summaries
include `trigger`; older summaries can omit it. No process input capability is
implied by either trigger.

### Incremental terminal output

`terminal.output` takes `terminal_id`, optional `cursor: {streamId, offset}`,
and `max_output_chars` (1–200000, default 20000). It returns
`{ok:true,page:{text,cursor,droppedChars,hasMore,running}}`. Pass the returned
cursor to continue; reads never consume another reader's output. Offsets count
UTF-16 code units. `droppedChars` reports the gap when retention overtakes a
cursor. A wrong stream identity or future offset is rejected, not silently reset.
Use `run:<run_id>` to read archived terminals with the same cursor. Legacy run
records without cursor metadata return an actionable error; `terminal.inspect`
continues to expose their saved tail. Live snapshots retain the registry's bound;
durable snapshots retain 64000 code units and checkpoint at most every 250 ms
while output is flowing, with a final checkpoint before completion.

Workspace-scoped `run.list` additionally returns `upcoming_total` and `upcoming`
(up to three records sorted by next due time, then ID). Each record includes
`id`, bounded `title`, `next_run_at`, `timezone` and `execution_state`. These are
unpaused schedules in the active workspace, independent of execution-history
filters. Session scope returns an empty upcoming list. Older daemons can omit
these additive fields; clients retain their history-only view.

`run.list` additionally returns `attention_total` and up to three `attention`
records `{id,kind,title}`, where kind is `approval` or `question`. These describe
live waits for the authenticated current session, including when listing
workspace history. Tool arguments are omitted. These fields are read-only and
confer no permission to answer; existing response ownership rules still apply.
Clients connected to older daemons may omit this section.

On hosts with durable run history, `terminal.output` commits the observed offset
before returning a live cursor. Persistence failure returns an error rather than
acknowledging an offset absent from recovery storage. Retention gaps and legacy
record limitations remain as above; hosts without run history provide live-only
cursors.

### Snapshot restore preview through slash

`slash` with command `/rollback diff <snapshot-id>` returns
`{ok:true,snapshot_id,revision,diff,truncated}` and a slash notification. Diff direction is
current captured files to the target snapshot; no restore occurs. `diff` is capped
at 100,000 characters. Git output above 2 MiB returns `{ok:false,error}` rather than
an incomplete successful patch. Ignored uncaptured files are excluded. Failure
uses the existing slash error result; no protocol version change is required.
The TUI forwards this via its native slash adapter and preserves the transcript.
Legacy `rollback.diff` is not a native RPC alias.

`/rollback apply <snapshot-id> <revision>` validates the SHA-256 preview revision
against the target commit and pre-restore captured tree before workspace writes.
A mismatch returns `{ok:false,error}` and a slash error notification. The existing
direct restore syntax remains available without this guard. Validation is not
a filesystem lock against external writers; ignored uncaptured data is excluded.

### Snapshot timeline reads

`snapshot.list` accepts the normal session key and returns `{ok:true,snapshots}`
using existing snapshot payloads (including optional session/turn coordinates).
`snapshot.preview` accepts `snapshot_id` and returns
`{ok:true,snapshot_id,revision,diff,truncated}` with the same limits and restore
revision as `/rollback diff`. Both resolve the session workspace and return
`{ok:false,error}` on unavailable session, invalid input or capture failure.
Neither emits slash transcript notifications. The TUI gateway maps its session ID
to the native session key. Restores still use the guarded native slash command
and retain its notification and error behavior.

`snapshot.preview` additionally returns `files`, a list of changed literal paths.
An optional `path` scopes its diff and revision to a single regular file or
symlink and returns `action: "restore" | "remove"`. A path absent from both trees,
a directory/submodule path, or traversal is rejected. Full preview revision
semantics are unchanged; selected-file revisions bind target, path, and current
captured entry (including mode), so unrelated edits do not invalidate them.

`snapshot.restoreFile` requires `snapshot_id`, literal `path`, and a file preview
`revision`. It checks the revision before writing, captures a backup and restores
that file, or removes the backed leaf when absent from the target. Returns
`{ok:true,path,previous,snapshot}` using existing snapshot records and emits a
slash completion notification. Errors return `{ok:false,error}`. The gateway
maps session IDs for this RPC as for snapshot reads. It does not accept an
unguarded deletion or infer permission to restore the whole workspace.

`snapshot.list` additionally returns `restore_attempts` from the bounded private
restore journal. Each entry contains `id`, `targetId`, `backupId`, `path` (null for
full restore), `phase` (`prepared`, `completed`, `failed`, `recovered`, `reverted`), `updatedAt`
and optional bounded `error`. Prepared/failed entries keep their backup snapshots
from ordinary pruning. Prepared is not proof of a live process. Reads and backup
selection do not trigger recovery; an explicit successful backup restore covering
the original scope marks that attempt recovered. Corrupt journals return an error
rather than silently hiding recovery evidence or allowing an unjournaled restore.

Recovery attempt history is not an unlimited audit log. Retrying the same backup
and scope replaces its previous unresolved retry record while retaining the
original unfinished recovery anchor. Completed-history retention shrinks as
needed to keep the private journal within its validated entry limit. The original
backup remains pinned until successful recovery covers that scope.

Caught restore failures attempt conditional reversal to the captured backup.
A fully verified reversal records `reverted` and still returns `ok:false` with
the original error and recovery outcome. Unknown concurrent content, path
obstructions, verification failures and unprocessed files retain phase `failed`
with bounded conflict details. No automatic reversal runs after process death.

### Runtime tool inventory

`superagent.observe` is an additive session-less read route for the Hub supervisor.
It accepts `{project_dir,ability,...fields}` for the registered workspace. The Hub pool pins
`project_dir`; model tools cannot choose it. `ability` is one of `workspace.read`,
`workspace.ls`, `workspace.grep`, `workspace.git`, `workspace.diff`, `workspace.artifacts`,
`machine.health`, `github.read`, or `ui.screenshot`; each has a closed schema. Replies are
`{ok:true,observation:{...}}`, bounded to 60 KiB. File/list/search use descriptor-anchored
reads and refuse secret, symlink and escaping paths. Git is read-only and subtree-scoped.
Missing GitHub, accelerator or UI screenshot hosts remain explicitly unsupported. Signed
callers need `session.read`; the Hub additionally requires whole-workspace thread readability,
not a session-only grant. This route never runs arbitrary commands or edits files.

#### Local-first Superagent RPCs (local clients only)

The daemon embeds a local-first Superagent (`LocalSuperagent`, backed by `<xerxes home>/local-superagent.sqlite`)
so `/superagent` and `/god` run locally on the host machine using the daemon's own `profileStore`
and workspaces without requiring a remote Hub. All `superagent.{open,send,cancel,respond,config,list,control}`
methods are for local clients and stream live updates over the
`superagent_event` broadcast notification, which is never written to the event journal.

One signed caller is accepted: the Hub owner in person (`principal_kind: user`, `hub_owner: true`),
through the Hub installed on the same computer. The daemon compares the enrolled key with that Hub's own key.
It advertises `owner_chat_v1_supported: true` in `runtime.status` and accepts only these forms:

- `superagent.open {remotes?}` (`session.read`): the main thread. Each pending confirmation carries either
  `detail` (every argument in full, up to 4 KiB) or `local_only: true`.
- `superagent.send {text,source?,message_id,remotes?}` (`session.submit`). A repeated `message_id` returns `duplicate: true`.
- `superagent.cancel {}` (`session.cancel`) and `superagent.respond {confirmation_id,decision}` (`permission.respond`).
- `superagent.config {profile?,model?,effort?}` (`session.configure`).
- `superagent.safety {revision?,paused?,killed?,limits?}` (`session.configure`): pause, stop and daily limits only.
- `superagent.needs {id?,action?,minutes?}` (`session.submit`): reads the list of what needs the owner, or snoozes, dismisses
  or asks again for one item. It never approves anything.

`remotes` has the `workspaces` shape of `superagent.remotes.sync` and lists projects on machines the Hub links.
It never removes projects reported by Desktop. A message sent this way cannot start or steer Antigravity, use the
screen or update the app, and a `local_only` card can be cancelled but not confirmed. `workspace.run`,
`workspace.write`, `workspace.edit` and swarm actions always wait for Confirm. Wakes, schedules, subscriptions and
jobs created or changed by such a message are stored as `untrusted`, so Autopilot never runs actions for them without
Confirm. After such a message, every wake needs Confirm for workspace and swarm actions, and anything it schedules is
`untrusted`, until Auto starts again in that workspace, from off or Watch only, through `superagent.control` on this
computer. Editing a running Auto does not count, nor does changing a workspace's own settings while Auto runs there
through All workspaces. Switching the workspace to Watch only and back to Auto always counts. Work stored as
`untrusted` stays so afterwards. Task or goal text that opens with `/immortals` or `/swarm` counts as a swarm action.
Every other `superagent.*` method, and every other Hub, person or agent, is refused.

The local adapter relays private
`supervisor.thread_event` messages here, including a review outcome or a question
that still needs the owner. Only `superagent_event` is sent over the daemon connection.

`superagent.open` with `summary_only: true` reads the main local Superagent's
status, even if `dot_id` is supplied. It returns only
`{ok:true, working:boolean, pending_count:number, config:{profile,model,effort} | null}`.
It returns no transcript, selects no model, makes no model request, refreshes no
remote sessions and dispatches no action. The option is ignored unless its value
is the boolean `true`; the default open behavior is unchanged. Only a summary with
`screen_preview:true` also returns `screen_ticket` (an opaque identifier for this
daemon's current model and provider profile, or `null` if unconfigured). A ticket
is not authorization. Desktop displays the destination before confirmation. The
daemon rechecks the route when registering and again when sending the draft.

Full `superagent.open` responses and `status` events include `working_since` (Unix milliseconds
for this thread's active turn, or `null` when idle). The start survives reopening
the view and queueing a follow-up. Older daemons may omit the field.
Messages retain an optional `causal_message_id` linking a reply to the request
or an action notice to its confirmation record, including same-thread Autopilot
receipts. Steps retain `turn_id` and their original start time (`at`) when a
tool finishes, so an update to an existing step stays before later messages.

The owner can set `autopilot: {workspace_id?, enabled, mode?, instruction?, expires_at?}`
with `superagent.control`. Omitting the workspace selects `*` (all workspaces).
Mode is `auto` or `observe`. Expiry is an ISO timestamp or null. Full open, list
and control responses retain the aggregate `autopilot` summary. Use
`autopilot_settings: {can_edit, all, workspaces}` for switches. Each row has
`workspace_id, label, enabled, active, mode, instruction, expires_at, enabled_by, updated_at`
and optional `via_all`. Auto covers ordinary voice actions and trusted first
deliveries of private owner schedules, job reviews and events in the same workspace.
On those wakes, only `task.start`, `task.steer`, `task.stop`, `agent.message`,
`model.set`, `workspace.run`, `workspace.edit` and `workspace.write` can dispatch
without Confirm. The owner must be alone in context and Auto is rechecked before
dispatch. `model.set` requires a session-only runtime guarantee. The local
`set_model` call sets `session_only: true` and leaves defaults and credentials
unchanged. `task.stop` can pause an existing goal. A separate `goal.set` still
needs Confirm, as do risky actions, swarms, Antigravity, other workspaces,
World Watcher and Satrap wakes, retries and unverified origins.
Task permissions always require a person.

| Method | Params | Result |
| --- | --- | --- |
| `superagent.open` | `{session_key?,dot_id?,summary_only?,screen_preview?}` | With `summary_only: true`, only the main-thread status described above. Otherwise `{ok:true,hostname,live_voice,config,messages,confirmations,working,working_since,steps,workspaces,tasks,todos,dots,inbox_unread,active_dot,autopilot,autopilot_settings,control}` — `todos` is the opened thread's live checklist `{revision,items}`; lazily initializes the local Superagent, returns live/interacted session `tasks`, active child `dots`, `inbox_unread`, `active_dot` (switching transcript to `dot:<id>` when `dot_id` is supplied), and upserted structured `steps` (`{id?,kind?,tool?,text,state?,at}`), and auto-selects a local `(profile, model)` if none is saved. `live_voice` advertises local voice support for the main thread. |
| `superagent.attach` | `{path,proof,screen?,screen_ticket?}` | Desktop host only, over the owner socket. A single-use path-bound proof registers a trusted selection. With `screen:true`, a current `screen_ticket` is required and bound into the separate `superagent.attach.screen` proof namespace along with the path, and the image is marked as a host-captured screenshot (screen look); videos are refused. Returns `{ok:true,attachment:{id,name,kind,preview?}}` or `{ok:false,error}`. Unsent IDs expire after an hour. |
| `superagent.discard` | `{id}` | `{ok:true,discarded}` for an unsent local attachment. |
| `superagent.preview` | `{id}` | `{ok:true,preview}` with the cached, verified JPEG data URL for a sent image or null. Owner messages in open and message events carry only `attachments?: [{id,name,kind}]`. |
| `superagent.send` | `{text,session_key?,dot_id?,message_id?}` or `{text?,attachment_ids,message_id?}` for 1–4 single-use IDs in the private local owner thread (4 frames and 512 KiB total) or `{text,source:"voice",message_id,attachment_ids?}` for a local owner utterance (`attachment_ids` only as exactly one unexpired host-captured screenshot registered with `superagent.attach` `screen:true`; every other voice attachment is refused) or `{question_request_id,session_id,session_key}` for a single live native question. The last form asks local Superagent to answer that request and leaves it pending until a valid reply wins. Permissions, provider setup, Antigravity and other external agent sessions are excluded. | `{ok:true,accepted,message_id?,dot_id?,error?,approval_pending?}` — submits a user message to the local Superagent turn runner (or to a child Dot thread when `dot_id` is supplied) and runs best-effort post-turn memory distillation on direct typed owner prompts. Only final owner utterances are submitted. Eligible actions in the private owner thread can run with active Auto for that workspace. Voice never confirms cards or grants permissions. A standalone answer such as “yes” returns `accepted:false,approval_pending:true` while a confirmation or permission is pending. Otherwise it is an ordinary message. An explicit request such as “go ahead and run the tests” always follows normal action admission. Risky actions always need owner confirmation. During work, spoken requests and standalone answers join the writer queue and get a spoken acknowledgment. Questions use an ordered, tool-free snapshot reply. Main-thread senders can specify a unique `message_id` (1–80 ASCII letters, digits or hyphens) for targeted cancellation. |
| `superagent.cancel` | `{}` or `{dot_id}` or `{message_id}` | `{ok:true,cancelled}` — stop active and queued work in the local main conversation or the named Dot. A `message_id` instead targets only the matching main-thread submission, including pending media admission on the same socket, queued work and active snapshot replies. Invalid or unknown targets return `cancelled:false` without falling back to a general stop. Hub writer cancellation is unchanged. |
| `superagent.respond` | `{confirmation_id,decision}` | `{ok:true,state}` — confirms (`confirm`) or cancels (`cancel`) a pending local confirmation card. |
| `superagent.config` | `{profile?,model?,effort?,session_key?}` | `{ok:true,config}` — reads or validates and persists the local Superagent `(profile, model, effort)` against `profileStore` and broadcasts a `config` `superagent_event`. |
| `superagent.list` | `{kind:'run_preview',confirmation_id}` | Local owner only. A pending, unexpired `workspace.run` returns `{ok:true,kind:'script'\|'argv',preview,cwd?}` with the original script or JSON argument vector. Otherwise `{ok:false}`. Full previews are never broadcast. |
| `superagent.list` | `{kind,dot_id?,include_retired?,unread_only?,limit?}` | `{ok:true,jobs?\|entries?\|schedules?\|control?\|autopilot?\|autopilot_settings?\|dots?\|watches?\|items?,unread_count?}` — reads `jobs`, `memory`, `schedules`, `control`, `autopilot`, `dots`, `watches`, or `inbox` state from the local Superagent. A schedule whose last run failed carries `last_error`. Three checks in a row that could not be done (the model declined, or the task or its project is gone) pause it and set `auto_paused:true`; a good run or resuming it clears both. An unreachable model or computer and a used-up daily limit are recorded but do not count. |
| `superagent.list` | `{kind:'risk_preview',confirmation_id}` | Local owner only. For the owner's own pending, unexpired typed `risk.execute` card returns server-authored detail: `{ok:true,kind:'app_update',update:{revision,from,to,impact,rollback,trust}}` for `app.update`, or `{ok:true,kind:'computer_use',computer_use:{app,step}}` for `computer.use`. Otherwise `{ok:false}`. Never broadcast. |
| `superagent.computer_use` | `{enabled?,autonomous?,proof?}` | Local Desktop connection only. Without `enabled` or `autonomous`, returns `{ok:true,computer_use:{enabled,available,autonomous}}`. With boolean `enabled`, requires a single-use Desktop owner proof bound to `\0superagent.computer_use`; turning it off revokes immediately, invalidates pending screen-control cards and also turns Autonomous computer control off (turning screen control back on never restores it). With boolean `autonomous` alone, requires a proof bound to `\0superagent.computer_use.autonomous` and screen control on; while on, `computer.use` steps proposed in reply to the owner's own live private message (typed or spoken) run without a per-step Confirm card through the same audited confirm/dispatch/outcome path, and every other risky operation still needs Confirm. Every change bumps the consent epoch. Broadcasts a `computer_use` `superagent_event`. A model, wake, remote client or Hub cannot change either switch. |
| `superagent.control` | `{paused?,autopilot?,dot?,watch?,schedule?,inbox_read?}` | `{ok:true,control?,autopilot?,autopilot_settings?,dot?,dots?,watch?,schedule?,unread_count?}` — pauses/resumes the local Superagent, toggles local Autopilot, controls a child Dot (`pause`/`resume`/`retire`/`wake_now`), controls a World Watcher (`toggle`/`remove`/`check_now`), pauses, resumes or deletes one of the owner's Superagent schedules (`schedule:{id,action:'toggle'\|'remove',enabled?}`, answered with `schedule:{id,enabled}` or `schedule:{id,removed}`; resuming clears its failures and never raises its rights), or marks Inbox items read (`id` or `'all'`). |
| `superagent.safety` | `{revision?,paused?,killed?,limits?}` | `{ok:true,control:{revision,paused,killed,limits,usage}}` — without a change it only reads. A change needs the `revision` last read; an old one is refused with `Stale control revision`. `limits` replaces the whole set of daily UTC limits (`actions`, `wakes`, `modelCalls`, `tokens`, `usd`). Token and dollar limits admit calls until the limit is reached, so the last call can go over; plan-paid and local models count as 0 dollars, and a call whose price is unknown is refused. The owner's chat gets one message a day for each limit that reaches 80%, and another if that limit is changed. Every change broadcasts a `control` `superagent_event`. |
| `superagent.needs` | `{id?,action?:'snooze'\|'dismiss'\|'ask_again',minutes?}` | `{ok:true,needs:[{id,kind,title,detail?,since,can_dismiss,can_ask_again?,recommended?,workspace_id?,task_id?,card_id?,job_id?,schedule_id?,inbox_id?,dot_id?,request_id?}],hidden:[…]}` — the one list of what needs the owner, the same on every device, at most 50 items. `kind` is `question`, `approval`, `card`, `expired`, `failed`, `blocked`, `job`, `schedule` or `report`. What still waits for an answer comes first, longest wait on top. Each `id` names one occurrence, so hiding it never hides the next one. Without `id` and `action` it only reads. `snooze` hides an item for `minutes` (5 to 10080), and a `needs` event follows when it returns. `hidden` lists the snoozed and dismissed items that would otherwise still be in `needs`. `dismiss` hides it for good and is refused while `can_dismiss` is false; it marks an Inbox item read. `ask_again` proposes an `expired` card once more with fresh checks; the new card always waits for Confirm, even with Autopilot on Auto, and screen control and app updates cannot be asked again. The answer to a change also carries `applied`: it is false when the `id` was no longer on the list, so nothing changed. Expired cards, failures and blocked goals leave the list after three days. `recommended` appears only when the asker marked an option as recommended. |
| `superagent.remotes.sync` | `{workspaces:[{id,label,host,project_dir,socket_path}]}` | `{ok:true,count}` — local-only RPC used by Desktop to federate currently connected SSH remote workspaces (via Desktop's live local forwarded Unix sockets) into the Mac's local Superagent so it can inspect and control remote sessions without running Superagent on the remote host. |

`workspace.filePreview` accepts `{session_key,path,allow_global?}` for an active session and returns
`{ok:true,path,content,truncated}`. Relative paths resolve strictly inside that session's
workspace (including symlinks); non-sensitive absolute paths inside global agent config/skills
directories (or any non-sensitive absolute host path when `allow_global:true` is passed) open
read-only (`read_only:true`, without `version`), while `..` traversals, sensitive
credential/system files, non-owned Antigravity brain directories, and non-regular files
are rejected. UTF-8 text is limited to 128 KiB and retains whitespace; binary or invalid UTF-8
files return errors. This read-only operation does not append messages, execute a
tool, or call a provider. Older daemons may report an unsupported method. A preview of
a whole file (not `truncated`) also carries `version`, the SHA-256 of its bytes.

#### Rich file previews (additive)

A client that can draw more than text adds `kinds`: the preview kinds it renders, from
`table`, `image`, `pdf`, `sheet`, `document` and `html` (at most 16 names; names a
daemon does not know are ignored, so newer clients stay compatible). Without `kinds` the
request and reply are exactly as above. With `kinds`, the file's extension picks its
kind; when that kind is not in `kinds`, the reply is the text preview above plus
`kind:"text"` and `size` (bytes on disk). A client shows a file's source by leaving its
rendered kind out (a CSV's `table`, an SVG's `image`, a page's `html`).

Every rich reply is `{ok:true,path,kind,size,...}`:

| Extensions | `kind` | Fields |
| --- | --- | --- |
| `.csv` `.tsv` `.tab` | `table` | `delimiter` (sniffed for `.csv`: `,` `;` tab `\|`), `encoding` (`utf-8`, `utf-16le`, `utf-16be` or `windows-1252`), `header` (first record), `rows` (data records), `total_rows` (data records in the file), `total_columns` (widest record), `truncated` |
| `.xlsx` `.xlsm` | `sheet` | `sheets` (`[{name,hidden}]` in workbook order), `sheet` (zero-based index shown), `rows` (dense cells from A1), `total_rows`, `total_columns` (last row and column holding a value), `truncated`, optional `notice` (why a sheet has no cells, e.g. a chart sheet) |
| `.docx` `.docm` | `document` | `blocks`, `truncated` |
| `.png` `.jpg` `.jpeg` `.gif` `.webp` `.svg` | `image` | `media_type` (`image/png`, `image/jpeg`, `image/gif`, `image/webp` or `image/svg+xml`, decided by the bytes for raster images), `data` (base64) |
| `.pdf` | `pdf` | `media_type:"application/pdf"`, `data` (base64) |
| `.html` `.htm` `.xhtml` | `html` | `content` (UTF-8 text), `truncated:false`, and `version` when the page fits the 128 KiB editor |

`sheet` (integer 0–4095, default 0) picks the workbook sheet; an index past the last
sheet shows the last one, and the reply's `sheet` says which. Sheet cells are strings as
Excel displays them: shared and inline strings, `TRUE`/`FALSE`, error codes, numbers under
their number format (percent, decimals, grouping, currency literals), dates and times as
ISO `YYYY-MM-DD` / `HH:MM[:SS]`; a formula without a cached value shows as `=FORMULA`.
`blocks` are `{type:"heading",level,text}`, `{type:"paragraph",runs}`,
`{type:"list_item",ordered,level,marker,runs}` (the marker Word prints, such as `2.` or
`1.a)`) and `{type:"table",rows}`, where `runs` are `[{text,bold?,italic?,underline?}]`.
Tracked deletions, hidden text and field codes are left out.

Tables and sheets carry at most 1,000 rows, 100 columns, 1,000 characters per cell and
2 MiB of cell text; documents at most 5,000 blocks and 2 MiB of text. `truncated` is true
when anything was left out, and the totals still count the whole file. Files larger than
a kind's limit are not read: images and PDFs 10 MiB (one reply must fit a 16 MiB frame),
HTML 4 MiB, tables, workbooks and documents 32 MiB, with no single archive part inflated
past 64 MiB.

A file that cannot be shown is a typed reply, not an RPC error:
`{ok:false,path,reason,error,size}` where `reason` is `too_large` (also `limit`, in
bytes), `unsupported` (not text and no kind the client renders) or `unreadable` (the
bytes do not match the extension, a damaged archive, or a password-protected or legacy
binary Office file). Invalid `path`, containment failures, and invalid `kinds` or `sheet`
remain RPC errors. Clients must treat an unknown `kind` as unsupported.

`workspace.fileWrite` accepts `{session_key,path,content,base_version}` and saves an
edit made by the person in a client (it is not a tool call and appends nothing to the
conversation). The path follows the same containment rules as `workspace.filePreview`
and must name an existing regular file; content is UTF-8 text up to 128 KiB without NUL.
When the file's current bytes no longer hash to `base_version`, nothing is written and
the reply is `{ok:false,conflict:true,path,error}`; otherwise `{ok:true,path,version}`
with the new version. Older daemons may report an unsupported method.

`capabilities.list` returns a read-only catalog for the attached session:
`{ok:true,skills,total_skills,tools,tools_source,usage_scope,model,provider_profile,reasoning_effort}`.
Skills contain name, description, tags, source, platform_supported and uses;
tools extend the tool inventory records with uses. `usage_scope` is
`retained session history`: tool execution records and canonical user skill
activation messages, not lifetime totals. At most 1000 skills are returned;
`total_skills` reports the full discovered count. Discovery preserves existing
skill trust rules. `capabilities.inspect` accepts `{name}` from that catalog
and returns `{ok:true,instructions,source,truncated}` with a 32000-character
preview. It does not expand commands, activate skills, or call a provider.
Missing sessions, unknown skills and discovery failures return `{ok:false,error}`.
Neither endpoint appends transcript messages. The TUI `/features` opens this
catalog; the daemon's existing text `/features` response remains compatible.

`tool.inventory` is a read-only session-scoped projection of the runtime tool
registry, with an optional embedding-host catalog taking precedence. It returns
`{ok:true,tools,source,execution_readiness}`. Sources are `runtime-registry`,
`host-catalog`, or `unavailable`; readiness is `not_checked` for an attached
inventory or `unknown` when absent. Runtime entries include name, optional
description, exposure (`loaded`, `deferred`, `filtered`, `unexposed`) and reason.
Exposure follows the current transcript's deferred loading and agent/mode filters.
It is not a permission or connectivity verdict. Invalid enforcement profiles
return `{ok:false,error}`. Reads invoke neither a tool nor a provider and produce
no transcript notification; `/tools` renders the same data. Gateway session IDs
are mapped to native session keys.

### MCP connection inventory

Read-only `mcp.status({session_key?})` returns `{ok: true, configured, servers,
config_path?, settings_revision?, warnings, reload_blocked}`. Pass the selected session key for its
workspace; a stale explicit key fails rather than falling back to the default.
This rereads the user file and trusted project file **without** opening a new
workspace, launching clients, changing registrations or emitting notifications.
`config_path` is the user file display path (home-relative when possible).
Top-level `configured` indicates a native manager. `settings_revision` is the
user file revision observed with the rows, omitted when management is unavailable.
Use it for row actions. A connected client without a chat may omit the key to
use the host's current manager. An external ACP session cannot write settings. `servers` is a name-keyed
union of saved entries and runtime registrations. Each has `configured` (saved),
`source` (`user`, `project` or `runtime`), optional `shadows_project` and
`conflict` flags, `enabled` (desired if saved, otherwise runtime), `live` (registered, even if
disabled or failed), `pending` (registration differs from disk, including
removals), `connected`, `tools`, `resources`, `prompts`, `state` (`connected`,
`disabled`, `failed`, `disconnected`) and optional generic `lastError`. Counts
and connection state describe the current client, not the next reload. No raw
launch data, server errors or credentials are returned. Show `warnings` even
when rows exist. Session `mcp_status` remains a runtime-only projection.

Native `/mcp [status|reconnect <name>]` exposes this inventory or explicitly retries
one enabled registration. Reconnect returns `{ok, server}`; missing and disabled
registrations return an actionable error. The explicit `slash` command
`/reload-mcp` with the same `session_key` rereads disk and reconciles only
that native workspace, returning `{ok, configured, servers: [{name, reconnected}],
warnings, error?}`. It stages replacements before retiring working clients,
applies disabled and deleted registrations, leaves non-file registrations alone,
and refreshes the runtime inventory even after removing the last server. User
entries take precedence over trusted project entries. Invalid, unreadable,
partially valid or duplicate configurations block reconciliation; valid rows
remain inspectable. A missing file means no entries from that source. Active
settings saves and reloads exclude one another. Do not reconnect when
`reload_blocked` is true or on a legacy daemon lacking this field. Hosts without
file backing retain in-memory retries. Re-read `mcp.status` after reconnect.

MCP registration removal/replacement now interrupts pending reconnect backoff.
Shutdown removes all registrations, cancelling their retry timers. Already-running
transport connections still settle under their transport lifecycle; superseded
clients cannot publish capabilities and are disconnected when they return.

### Read-only skill inspection

Native slash `skills inspect <name>` returns `{ok, skill}` with `name`, `source`,
`metadata`, `platform_supported`, `execution_readiness: "not_checked"`, literal
`instructions` (at most 100,000 characters), and `truncated`. It emits a slash
inspection notification but does not append a model turn or expand instructions.
Only skills admitted by normal discovery/trust can be inspected. Missing names
and invalid arguments return `{ok:false,error}`. `complete` supports
`/skills inspect <prefix>` with actual registry names, without subcommand suffixes.
The TUI forwards inspection to this native handler and retains the transcript.

Native `skills diagnostics` returns `{ok:true, diagnostics, total, truncated}`.
Each diagnostic has registry `kind`, `path`, `detail`, and optional `name`.
The daemon refreshes discovery before projecting at most 200 entries, each with
at most 1,000 detail characters. This is a discovery snapshot rather than an
execution-readiness check. `/skills` argument completion offers `list`, `inspect`
and `diagnostics`; extra diagnostics arguments fail with usage guidance.

### Plugin registration provenance

`plugins [list]` preserves `plugins` and `slash_commands` and adds `source`
(`host-registry` or `unconfigured`), `inventory`, and
`execution_readiness: "not_checked"`. Inventory entries carry name, version,
description, dependency strings, capability-name arrays, and `source` as either
`{kind:"module",path}` or `{kind:"host-registration"}`. Module paths describe
successful discovery registration; programmatic registrations have no invented
filesystem source. `plugins inspect <name>` returns one entry as `plugin` or an
error for an unknown registration. Completion resolves inspection names from the
current registry. Neither command invokes plugin callbacks or enables modules.

MCP tools in daemon-backed sessions now appear in the native tool inventory under
stable `mcp__` names derived from exact server/tool identity. Startup connection
success and `/mcp reconnect` or `/reload-mcp` rebuild the runner inventory.
Namespaced calls use ordinary tool schemas, events, permissions and errors; no
new tool-execution RPC bypass is introduced. Reconnect invalidates old-client
handlers instead of silently redirecting them. The CLI owns MCP shutdown cleanup.

### Darius Immortals

Only a private, native Desktop `initialize` reply can advertise `factory_supported: true`
and return `factory_run` for a saved build. No project, process, or agent handles are sent.
`factory.run({session_key, session_id, proof, action, ...})` requires this exact local socket,
the active session and a fresh `\0factory.run` proof supplied by Electron main. It is not a
Hub, external-runtime, or remote-workspace API. The reply is `{ok:false,error}` or, for
an individual job, `{ok:true,run}`. Workspace actions use the same proof and binding:

- `board` returns `{ok:true,board,truncated}` with up to 100 recent private jobs from
  this workspace. Each row has job and session IDs, private title, stage, status, revision,
  timestamps, safe progress text, check/review counts, repairs and, where available,
  dependency ID, workflow version, issue categories and usage. No requests, patches,
  previews, commands, worker output or integration handles. Listing cannot resume a job.
- `insights` returns `{ok:true,insights:{preferences,proposals}}` for the latest 50 distinct
  jobs. At least two affected jobs are needed for a suggestion. `preference` takes a
  **project** `revision` and `change`: `{kind:'concurrency',value:1|2}` (default 2),
  `{kind:'adopt'|'dismiss',recipe,proposalId}` or `{kind:'rollback',recipe}`. Recipes
  `earlyPreflight` and `fullReview` start off. Success returns the updated insights;
  stale revisions or proposals require a refresh. Changes never rewrite a job's recipe.

`factory.names({proof})` returns `{ok:true,names}`, private job titles by session ID for the 200 most
recent jobs in every project. It needs a fresh `\0factory.names` proof from Electron main on a local
socket, but no open build, so the Desktop thread list can name jobs after a restart. Shared session
lists keep the generic title `Darius Immortals`.

- `draft` takes plain `text`, optional turn `images` and optional `window:'open'` (explicit
  opt-in only; otherwise standard) in a new Code thread. Read-only
  scouting and planning produce success and failure `cases` and a brief. No worker can edit until `start` supplies the
  reviewed `brief` with `outcome`, `scope`, optional `constraints` (defaults to empty) and
  1–24 `{description,command}` checks. Commands are at most 2,048 characters. Simple quoted
  arguments and focused test filters are supported; checks must have distinct approved argv,
  run in the offline sandbox (15 minutes per command), and produce actual host receipts.
  The host issues each approved command itself; no model decides whether it runs.
- `brief.edits` is an optional list of up to 40 exact project-relative files that are normally
  locked (existing tests, manifests and runner settings) and that this build may change.
  Repository control, credentials and agent instructions can never be listed. Before the owner
  sees a brief, an independent read-only `critic` looks for contradictions, missing behavior and
  checks that prove nothing. The planner corrects the brief once; what is left for the owner is
  returned as `run.concerns` (up to 12 strings) and never blocks `start`.
- `draft` and new checkouts need a Git project opened at its main folder with at least one commit.
- A usable but invalid planner response is returned as an editable `proposal`, never an
  executable `brief`. `start` still validates the whole submitted brief. `continue` on a
  ready proposal retries just the planner. A missing result blocks the brief with
  `continuation:'plan'` and, if only one worker is missing, `retryWorker:'scout'|'planner'`.
  Retries and pause/resume keep valid peer work; a revision starts fresh. An unavailable
  runner can return a ready brief with `problemCheck` (zero-based index into its checks).
- Optional `run.progress` is a per-stage snapshot keyed by `scout`, `planner`, `critic`,
  `builder`, `verifier`, `code`, `security`, `ui`, `ux` or `final`. Entries contain `state` (`active`,
  `done`, `needsEdit`, `failed`), `event` (`started`, `responding`, `waiting`, `retrying`,
  `tool`, `result`, `toolError`, `denied`, `finished`), coordinator event time `at` in epoch
  milliseconds, `actions` (dispatched known tool calls, not successes) and optionally a
  known `tool` name. Polling does not advance the clock. No tool arguments, results,
  reasoning or provider messages are included in progress. Older jobs may omit it.
- The planner may supply a private `run.title` in the same response as the brief. This
  redacted plain-text label (up to 60 characters) falls back to a safe outcome summary
  when possible, stays stable across revisions, and may be absent on older checkpoints.
  Never publish the label, request or brief in metadata, session lists or broadcasts.
  New builds use the public placeholder `Darius Immortals` unless manually named.
- Poll `status` while `queued`, `running` or `applying`. Other job operations after draft include `id` and
  `revision`; `pause` and `stop` also accept prior progress revisions of the same active run.
  `resume` continues a paused job with its remaining budget. Losing the Desktop connection
  pauses a job with `interrupted:true` instead of failing it. No work runs until a newly
  authorized window sends `resume`, which Desktop does when that thread opens. Pending
  approvals are cancelled and asked again, never replayed. A daemon restart does the same. An
  interrupted check runs again, because checks see the project read-only. An interrupted Apply
  still blocks, because its outcome is unknown. `discuss` asks a read-only question (`text`); `revise`
  takes feedback (`text`, optionally with the owner's unsaved `brief`) and returns to a new brief.
  It works on a ready brief, a blocked job and a ready handoff. A completed handoff needs explicit
  `apply` with `reviewId` and `destinationState`; both must still match. No automatic replay.
- Actions that start or continue work fail before any model call when the thread's project
  folder no longer exists. `stop`, `inspect`, `editChecks` and `status` still work.
- `start` and budget/repair `continue` accept `window`: `standard` (30 minutes, 100 model
  calls, 2 repairs), `extended` (120 minutes, 400 calls, 8 repairs), or `open` (no Darius
  time, call or repair cap; provider costs may continue). Omission keeps the chosen window.
  This does not relax enclosing budgets, command timeouts, permissions, isolated checks or
  manual Start and Apply. Only explicit `continue` with `continuation:'budget'|'repair'`
  renews an exhausted build window; `plan`, `build`, `verify` and `review` retries do not renew it.
  Every blocked job before Apply carries a `continuation`. Refused tools, early stops, connection
  losses, malformed answers, failed or timed-out checks and reviewer findings are handled inside
  the job. An open window stops by itself only when the same problem returns 12 times in a row,
  or after 15 rounds of review objections or 40 repairs since the owner last acted.
- A blocked job that needs the owner has `ask`: `{kind:'files',files}` (the builder needs locked
  files), `{kind:'localAccess'}` (a check needs local ports or Metal), `{kind:'preview'}` (the
  required rendered preview is impossible) or `{kind:'decision'}` (only the owner can choose;
  `message` is the question). `continue` with `allow:true` grants exactly what a files, localAccess
  or preview ask names, and is refused otherwise. `continue` with `text` (at most 4,000 characters)
  answers or redirects the build; the first question from a review (never a security one, at most three per build) is settled by the
  builder and listed in `run.settled` instead of blocking; answers are kept in `run.decisions` and given to the builder and
  reviewers. The job continues in the same checkout and keeps valid evidence.
- `rebuild` is for a blocked or stopped job after the brief. It copies the owner's current files
  to a fresh checkout, carries the finished patch over when it still applies, and verifies and
  reviews everything again. Owner edits during a build are handled the same way without a request,
  up to three times; then, or after an Apply that no longer fits, the job blocks with `stale:true`.
  `repairs` is cumulative across windows, reopened checks and revised briefs. Board review
  counts belong to the current patch only. Review retries keep evidence only for the identical
  verified patch; any other patch is verified again from the first check. `editChecks` reopens a stopped or blocked
  pre-handoff brief in the same checkout without starting work. A new `start` is required.
- `start` can also specify `waitingFor` (a different job ID before checkout), `fullReview`,
  `render` and `localAccess` (booleans). `localAccess` lets this job's checks use loopback
  ports and compile Metal shaders; other network access stays blocked. It is recorded as
  `workflow.localAccess:true`. Without it, a check refused such access asks for it
  with `ask` instead of starting a repair. Checks read the installed Rust, Node, Python, Go and
  Swift toolchains and package caches, never their credentials. Installed project dependencies are
  copied into the checkout, and compiler output is kept in a private temporary cache per job. The
  final checks never use a cache the builder wrote to. A dependency must be applied before the fresh checkout and
  does not occupy a build slot. Missing, stopped, ambiguous or circular dependencies block.
  Jobs wait in workspace order; Apply is serialized and rechecks the destination. `overlaps`
  warns only about paths in the job's own patch. A restored queue requires explicit `resume`.
- `baseline` lists `{command,exitCode,excerpt}` for the approved checks run once on the untouched
  checkout, before the builder starts. `summary` is the builder's own redacted account, never proof.
  Failed evidence can carry a `note` explaining a timeout (exit code 124) or a run without tests.
- `workflow` records version, model, route binding, budget window, review minimum and
  preview policy. `rounds` keep bounded, patch-bound check excerpts and independent
  verdicts. Code is required; interface work adds UI and UX, sensitive work adds Security.
  Full review requires all four. Every check must pass before review. Specialists settle
  before one combined repair or a separate final decision. A changed patch needs new proof.
  `rendered`, when requested, is an isolated static HTML layout result (passed, failed
  or unavailable), with a bounded 1280 × 900 PNG on success, never proof of interaction.
  Missing required evidence blocks handoff. Legacy handoffs do not gain synthetic verdicts.
- `replay` requires `confirm:true` for each pair. With the original request, brief, cases,
  workflow and owned Git snapshot available, compare runner detection before approval on
  two disposable checkouts under one 30-second budget. No model, project check, setup,
  saved approvals or integration is invoked. The optional `comparison` records per-side
  completion, elapsed time and flagged check indexes; tokens and cost are null. Never
  score a partial pair. A failed replay replaces any prior comparison with a bounded
  `replayError`, not a new job verdict or conversation. `stop` during comparison
  cancels only the pair, not the job.
- During a build, `diff` can be a sample of the actual isolated changes. An empty string
  means an inspection found no changes; absence is unknown. On an older stopped run with
  a checkout and no snapshot, `inspect` reads the owned checkout and saves that result without
  resuming or granting Apply. Only a verified handoff can be applied. Text patches within the
  worktree's 1 MiB Git output bound are reviewed in consecutive parts; every part must pass.
- `run` includes `id`, `sessionId`, `revision`, `request`, `model`, `stage` (brief, build,
  verify, review, handoff), `status` (queued, running, ready, paused, blocked, stopped, applying,
  applied), `updatedAt`, `message`, `activity`, `repairs`, `conversation`, and `evidence`
  (check, exit code and bounded output). Optional `brief`, `workspaceId`, `diff`, static
  `preview`, `review`, `reviewId`, and `destinationState` appear as they become available.
  Ordinary approval and question events go directly to the initiating window; only its
  live owner can answer. A lost grant interrupts active work. A restored checkpoint never
  automatically starts model calls, verification or integration.

### MCP settings host

`mcp.connectors({action, session_key?, id?, readonly?, key?, client_id?, proof})` is for the main frame of an
authenticated private native Desktop chat only. Electron main adds a single-use `\0mcp.connectors`
proof on the physical local socket. `status` lists saved, pending and failed connections; `connect`
and `reconnect` take a catalog `id`, optional supported `readonly` and, for key providers only,
`key`. A provider that needs the user's own app (Slack) takes that app's public `client_id` on `connect`;
`reconnect` reuses the saved one unless another is given. `cancel` aborts that socket's pending action; `disconnect` removes a saved connection by ID.
Poll `status` during `pending`. Replies are `{ok:false,error}` or `{ok:true,connections:[{id,installed,
state,tools,readonly?,stage?,error?}]}`; `tools` lists discovered names, and state is `pending`, `connected`,
`disconnected`, `expired`, `disabled` or `failed`. Only pending rows carry an optional `stage`: `preparing`,
`consent` (browser open), `exchange`, `discovery` or `saving` (commit started; no longer cancellable).
Errors are safe display strings. Never return credentials,
accept arbitrary endpoints, or forward these servers to external ACP. The host restores saved connections
after private Desktop initialization, not on catalog reads. `connected` requires successful tool discovery
with at least one usable tool. The initiating socket and session must remain eligible during setup and
private tool use; a resumed lease does not restore that authority. Normal tool permissions apply on the next turn.

`mcp.google({action, session_key?, service?, client_id?, client_secret?, proof})` is local macOS Desktop only.
Electron main adds a single-use owner proof bound to `\0mcp.google` on the physical local socket.
`configure` stores a Desktop OAuth client in Keychain; `signin` and `signout` take `service` (`gmail` or `calendar`).
Poll `status` while `pending` names a service. Replies expose `ok`, `configured`, `gmail` and `calendar`
(`connected`, `disconnected` or `expired`) and optional `pending` and safe `error` text, never credentials.
Browser consent, loopback and refresh stay in the daemon. Native Google tools are for private local Desktop turns,
not external ACP sessions. No Google grant is serialized into MCP server configuration.
Google mutations emit `approval_request` with `allow_permanent: false`; every invocation requires a new decision.

Native `computer_use` confirmations also set `allow_permanent: false`. Only the originating native socket or its
resumed lease on a native socket may answer, even for `session_owned_turns`; session observers cannot answer.
Eligible children present their exact inputs on the active parent turn. No approval is persisted or shared with
another call. Native sockets without a verified private Desktop composer grant (including TUI and SSH forwards)
require an explicit decision even with autonomous control enabled. Hub and WebSocket turns cannot authorize
native control. Revocation cancels pending confirmations and blocks subsequent driver calls within the action.

For `computer_use` actions that may raise a window, `approval_request.description` includes a foreground
notice. The same notice is in `reason` for clients that render `inputs` instead of `description`. Show it
alongside the exact arguments. Approval covers one action, not one transport attempt. If background delivery
is known to be unavailable **before dispatch**, the runtime may revalidate the named window and use foreground
delivery once. It does not replay an acknowledged, partial or uncertain input. `focus_app` is a separate action
that can open or raise an app; it must be followed by a fresh observation before input.

`mcp.settings.get({session_key?, edit_name?})` reads the explicitly injected user MCP settings file. It returns
`ok`, `source`, `revision`, and `servers` containing `name`, `enabled`, `transport`,
`timeout_ms`, `configured_fields`, and current connection `state`. The user entry
selected by `edit_name` also returns `allow_private_network`, `env_keys` and
`header_keys` (names only). Commands, launch arguments,
URLs, environment values and headers are write-only on this surface. No settings
read or save emits transcript notifications. A missing settings host or an invalid
file returns `ok: false`; project-only registrations are not editable here.

`mcp.settings.save` accepts `{session_key?, name, revision, changes, create?: boolean,
secret_changes?}` or `{session_key?, name, revision, remove: true}`. Removal is
exclusive of changes and creation. It returns `server: null`, stops the user
registration and leaves project files untouched. A shadowed trusted project
entry can start on the next explicit reload or workspace startup. With
`create: true`, the name must be absent from both the file and live manager;
the supplied fields define a new server. A missing user file reads as an empty
configuration with a stable revision and is created only after successful
candidate discovery. Shutdown/removal invalidates pending creation. Omitted fields retain
existing values; null removes a field; supplied `env`/`headers` objects replace the
whole corresponding record. For per-key edits, `secret_changes` maps `env` and/or
`headers` to objects with string replacements and null deletions. Omitted keys
are preserved. Do not mix whole-record and per-key operations on the same field.
Server rename and mutations of project or runtime registrations are rejected.
Every open native workspace stages the affected server before one guarded file
commit and registry swap. Unrelated servers are untouched. Disabled entries
retain settings without connecting. Native tools refresh on the next turn.
External agents receive MCP configuration when a new chat is established. Success returns
`{ok: true, revision, warnings, server}` and refreshes runtime tool inventory.
For stdio launches, a leading `~/` in the executable or an individual argument
expands against the runtime host's home directory, not the candidate's `env`.
There is no shell expansion, and the settings retain the literal supplied values.
A refresh failure is a successful settings commit with a warning to restart.
Stale revisions, file locks, invalid configuration and failed connections return
`ok: false`, preserving the current live registration. A candidate connection or
discovery failure returns `{ok: false, code: "mcp_candidate_failed", error}` with
fixed diagnostic text and confirms the candidate was not committed. Clients may
keep the draft and revision for an explicit, user-initiated retry. A missing or
unrecognized outcome does not confirm noncommit; reload before retrying.
Client disconnect cancels a pending candidate before commit; an active connect
must settle before cleanup.
The transport must retain its normal authenticated/trusted client boundary: this
RPC can change executable commands and must never be exposed as a model tool.

Monitor summaries may include `deliveryError`, a bounded diagnostic from the most
recent failed event-notification callback. It is distinct from execution/storage
`error`: delivery failure preserves the monitor state, committed events and already
queued reaction. A subsequent successful output notification clears it. This field
is currently in-memory health, not durable retry state.

### Language-server health

`lsp.status` uses the active session (or the normal session selector) and returns
`{ ok: true, servers: [...] }`. Each server contains `name`, `languageId`,
`extensions`, `state` (`disabled`, `idle`, `starting`, `stopping`, `ready`, `failed`, `closed`)
and optional fixed `detail` text. Inspection is read-only and never starts a
server. Missing sessions, unavailable host integration and workspace lookup
failures return `{ ok: false, error }`. Command/argument/environment values are
not included. `/lsp [status]` renders this health data through the existing slash
output path and does not replace the transcript. Manual edits to user `lsp.json` require restart; `/config lsp` applies edits live through the settings RPC.

`lsp.release` takes `{ name }` and the normal session selector. It releases only
the named server host in that session's workspace. Success returns
`{ ok: true, name, message }`; missing names/configurations/host support and
cleanup failures return `{ ok: false, error }`. `/lsp release <name>` exposes the
same lifecycle through the native slash handler. It may interrupt requests using
that host. It does not modify configuration, replay requests or immediately start
a replacement. The next request may initialize a new host after cleanup succeeds.

### Editor completion and formatting

These serve the desktop file editor. Both require an active session (the normal
session selector) and take `{ path, text }`: `path` is non-empty and at most
4096 characters, and `text` is the editor's current, possibly unsaved, buffer
of at most 1 MiB. Invalid input returns `{ ok: false, code: 'invalid_request', error }`.

`lsp.complete` also takes nonnegative integer `line` and `character` (0-based)
and returns `{ ok: true, items, incomplete }` from the workspace's language
server. Only the newest request per connection runs: a newer one aborts the
previous one, which answers `{ ok: false, code: 'cancelled' }`. A missing host
answers `code: 'unavailable'` and a server error answers `code: 'failed'` with
a message clipped to 500 characters.

`code.format` returns `{ ok: true, text, formatter }` with the formatted
buffer and the name of the formatter used. It never writes the file; the
editor applies the text. Missing host support answers `code: 'unavailable'`
and formatter errors answer `code: 'failed'`.

### Language-server settings RPC

`lsp.settings.get` requires an active session and returns `{ ok: true, revision,
servers, warnings }`. Each masked server row contains `name`, `enabled`,
`languageId`, `extensions`, effective `timeoutMs` and `configuredFields`. Saved
commands, arguments and environment values are not returned.

`lsp.settings.save` accepts `{ revision, name, action, changes? }`, where action is
`create`, `update` or `remove`. Create/update require a changes object; remove
rejects one. Omitted fields preserve saved values; null clears optional args, env
or timeoutMs. Names cannot be changed through changes. Saves validate the complete
candidate, stop changed hosts, persist with revision checks, publish live settings
and refresh tool inventory. Responses use the same masked shape. Post-commit
refresh/durability warnings accompany success. Validation, stale revisions,
unavailable hosts and cleanup failures return `{ ok: false, error }`; raw saved
configuration and server errors are not echoed. Disconnect cancels uncommitted
saves. Other clients' simultaneous edits may fail and require reload. These are
host settings operations, not model tools. `/config lsp` opens the native settings overlay, which preserves failed drafts and uses confirmation before removal.

### Goal evidence inspector

`goal.inspect` includes `token_usage` (null when no ledger is available) with
`inputTokens`, `outputTokens`, `measuredCalls`, `settledCalls`, `pendingCalls`
and `complete`. The goal may include `maxTotalTokens`. F10 keeps missing,
pending and incomplete usage distinct from a verified zero count.
`/goal --tokens <positive integer>` edits the cap without resetting spend;
native create/edit tools accept `max_total_tokens`. `get_goal` exposes the
ledger projection too. Admission is checked for each tracked provider call and
before further goal rounds; previously admitted calls may overshoot. Capped
resume refuses unknown prior usage or foreign pending calls. Legacy goals with
no ledger do not receive an invented complete baseline.

Goals may carry optional `maxDurationMs`, a wall-time limit from `createdAt`.
The deadline includes pauses and process downtime. `/goal --duration 30m`
sets or raises that total duration on the current goal (whole `s`, `m`, or `h`).
The native `create_goal` and human-authorized `update_goal` edit actions accept
`max_duration_ms`; `get_goal` returns the configured duration and `deadlineAt`.
F10 shows elapsed/remaining time and expiry. At expiry the daemon aborts live
goal work and blocks further rounds with `time-limit`; raising the duration
does not implicitly resume a blocked goal. Legacy goals have no time limit.

`goal.inspect` is read-only and scoped to the connection's active session. It
returns `{ok, session_id, goal}`; goal is null or the durable goal view including
revision, phase, objective, roundsStarted/maxGoalRounds, blocker and optional
criteria. Each criterion has id, description and optional evidence with
toolCallId, summary and recordedAt, or `{kind: "user-decision", decisionId,
summary, recordedAt}`. F10 refreshes this view while open and on R;
failed refreshes preserve the last valid view.

`goal.decision` records an explicit user acceptance note for one criterion. The
daemon generates its decision ID and timestamp, checks the displayed goal ID and
revision, and persists before acknowledging. The session ID must match the
connection's active session; it cannot retarget the request. A running turn or
pending session operation refuses the action. Active, paused and blocked goals
accept decisions without changing their phase; completed goals are immutable.
The UI distinguishes user decisions from model-assessed tool relevance. Failed
submission retains the note for review. This RPC is exposed to trusted daemon
clients, not through model goal tools or MCP tool registration. The transport
does not attest that a human physically supplied the input.

`/goal resume` is the human authorization that stages continuation. It records
one durable, per-session continuation receipt (`goal_wake`) for the current goal
ID and revision in state `queued`; it does not persist a prompt. The background
admission path waits for already queued human work, then reserves the next goal
round, regenerates its prompt from the current goal, and persists the claim and
round together before sending the prompt to the provider. Completing a human
turn also stages continuation for an active, armed goal. `goal.inspect` includes
the current continuation receipt when it belongs to the displayed goal.
The `continuation` value is null when no receipt belongs to that goal; otherwise
it is the persisted `goal_wake` record with `version`, `id`, `sessionId`,
`goalId`, `revision`, `state`, `queuedAt`, and applicable claim or settlement
fields.

Queued receipts are disarmed across restart and are not replayed automatically;
another `/goal resume` is required. A running receipt owned by a different
daemon is recovered as `interrupted` because its provider result is unknown, so
the round is never replayed. Settled, interrupted and cancelled receipts remain
durable for inspection, while a later explicit resume may stage a new receipt.

Model goal tools accept `criteria: [{id, description}]` on create/edit and
`update_goal` action `record_evidence` with criterion_id, evidence_summary and
optionally tool_call_id or evidence_tool. With tool_call_id, evidence resolves against
that unique completed tool call in the same session. Without it, the host cites the
session's most recent successful call (of evidence_tool when set): models do not see
provider call ids, so an id-only contract left criteria unprovable. Failed, denied, pending and goal-management calls cannot qualify.
The host checks execution outcome; the relevance claim remains the model's
assessment and is labelled as such. No command-name verification whitelist is
used. Declared criteria must have evidence before completion. Changed criteria
or objective invalidate affected evidence; revisions and the change log retain
the edit history. Legacy goals without criteria keep their prior behavior.

Goal payloads may include `currentMilestone`, a human-readable checkpoint of up
to 1,000 characters. Native `create_goal` and human-authorized `update_goal`
action `edit` accept optional `current_milestone` (`string` or `null` on edit).
`update_goal` action `milestone` requires `current_milestone` (string or null),
goal_id and revision; other edit fields are rejected. It is available to a
direct human turn or the goal's own current continuation round, never to
subagents or unrelated background turns.
The host records milestone changes as goal revisions and durable change history;
they do not complete a goal, add criterion evidence, spend a round or alter a
budget. `/goal milestone <text>` sets it, bare `/goal milestone` displays it,
and `/goal milestone clear` removes it. Active, paused and blocked goals accept
these changes; completed goals retain their last milestone and reject setters.
An objective change clears the old milestone unless that edit supplies a
replacement value.

### Context inspector

`context.inspect` reads only the connection's active session; a caller-supplied
session_id cannot select another owner. Optional `section` is instructions,
memory, conversation or tools; `offset` is a nonnegative integer. Responses
include sections with availability, provenance, count and estimated_tokens;
entries with index, title, text, truncated and estimated_tokens; generation,
section, offset, next_offset, captured_at and a scope/estimate note. Pass the
returned generation when paging. A changed content fingerprint rejects a stale
page. Pages contain at most 20 entries and 8000 text characters per entry.
This inspects latest scaffold plus retained transcript, not an exact live wire
request. Native `/context` returns the summary without provider calls or
transcript changes; the TUI opens a restorable inspector. `/usage` is unchanged.

Memory entries may include `control: {scope, path, pinned, excluded}` and the
page includes `controls_revision`. These are optional source snapshots, separate
from the assembled reference; source-preview estimates are not added to section
totals. In Memory, J/K selects, I pins/unpins, and X excludes/includes a source.
`context.control` accepts `action` (pin, unpin, exclude, include), `scope`, `path`,
`revision`, and inspector `generation`. It applies only to the connection's active
session and validates both revisions and source identity. Pin contents come from
the daemon snapshot, never caller-supplied text. Mandatory assembly layers and
self-memory are not controllable through this RPC. Excluding a pinned source
removes the pin. Including restores eligibility for the next retrieval; another
turn may be required before a source can be pinned again.

Controls require an idle session with conversation history and are persisted in
`metadata.context_controls`. Success returns `applies_next_turn: true`. Pins are
bounded snapshots (16 pins, 8000 UTF-8 bytes each, 32000 total); exclusions are
scope/path identities (128 maximum). They survive source edits, restart and
compaction. After restart, controls remain visible even though assembled source
snapshots are unavailable until the next turn. Exclusions govern automatic memory
recall, not explicit memory-reading tools. Full branches inherit controls;
historical branches omit them along with other current derived metadata.

The tools section lists retained `role: tool` results in transcript order, then
the latest assembled tool schemas. Result titles identify their original message
position and tool name when present. Results are available even before a scaffold
has been assembled. They remain in the conversation section too; section token
estimates overlap and must not be summed. Inspection does not delete, exclude or
replay any tool result, and the standard excerpt and pagination bounds apply.

Conversation entries label retained user-turn numbers. Native slash
`/branch --through-turn N [title]` creates an independent branch through the chosen
completed retained turn. Invalid/incomplete boundaries fail before allocation.
The branch excludes later messages and mutable derived metadata, marks aggregate
usage incomplete, and records `branch_through_retained_turn` and
`branch_message_count` in lineage metadata. Current model/reasoning/permission
settings are retained; workspace files are not restored. The TUI resumes the new
branch while keeping the source open. Branching requires an idle source session.

`context.inspect` additionally accepts section `compaction`. Its section summary
has `available: true`, zero `estimated_tokens` (history is not model context),
and provenance `Persisted compaction metadata`. At most 100 successful stamps are
retained in session metadata, displayed newest first through the existing bounded
paging contract. Main and subagent compaction record history before their normal
transcript flush. Legacy `last_compaction` is retained and is used if history is
absent. Recorded archive paths are not verified or read by this RPC. History changes
invalidate the generation just like transcript changes.

Schedule create/update accepts optional `max_runs`: integer 1–10000 or null to
remove the lifetime admission limit. Omission preserves the current limit on edit.
Job payloads include `max_runs` and `runs_started`. The counter is host-owned and
cannot be reset through schedule settings. All scheduler admissions, including
manual executions and retries, share it; exhausted admissions fail before execution.

Schedule create/update accepts optional `expires_at` (ISO timestamp with explicit
timezone, or null to clear). Omission preserves the existing value on edit. New
expiry values must be future instants; persisted past values remain readable.
Payloads return the normalized UTC timestamp. At or after expiry, new admissions
are rejected without consuming `runs_started`; scheduled eligibility checks pause
the job and retain `metadata.schedule_expired_at`. Existing active work is governed
by its execution timeout/cancel control, not the new-admission expiry.

Schedule create/update accepts `target: "session" | "independent"`. A new session
target is bound server-side to the authenticated active session ID; caller-supplied
IDs are not accepted as binding input. Session mode requires max_runs and expires_at.
An omitted target preserves the binding on edit. Editing a bound job with session
mode retains its original ID; independent clears it. Payloads expose target_session_id.
Execution serializes through that conversation's operation queue and revalidates
identity/workspace on open/resume. Queued expiry and cancellation prevent a late
provider turn. Events are delivered to clients viewing the bound conversation.

`/loop` is a registered native slash command. Its bare TUI form opens a restorable
conversation follow-up panel; daemon slash dispatch supports list, pause, resume,
cancel and run. `schedule.list` and schedule control RPCs accept `scope: "session"`
to filter/authorize against the authenticated active session's target_session_id.
Other scope values are rejected. The unscoped workspace schedule interface remains
available. New /loop drafts use the existing schedule.create contract with target
session, paused=true, interval_seconds=600, max_runs=10 and a 24-hour expires_at.

### Live goal display

`status_update` may carry `goal` and `goal_phase`. Strings replace the displayed
objective and phase; explicit `null` clears them. Omitted fields leave the current
goal display untouched, allowing partial telemetry frames. The daemon sends goal
changes during a running turn and after `session.goal`, so the header, Tasks card,
and goal inspector do not need a session reload. Goal tools and human commands use
the same live compare-and-set history during a turn.

### Conversation follow-up status

For `schedule.list` with `scope: "session"`, the response includes
`owner_session_id`. Each job includes `latest_attempt` (null if unavailable), a
bounded projection of the run ID, state, start and end times from run history.
No archived output is loaded for this projection. Clients may supply
`owner_session_id` on scoped schedule requests; the daemon rejects a mismatch
with the currently attached conversation before listing or acting on jobs.

The session header and F10 inspector read this scoped status without model calls.
They distinguish active/cancelling work from future eligibility: paused, expired,
and attempt-exhausted jobs do not promise a next wake. L in F10 opens /loop;
existing pause/cancel/history controls retain their meanings. Late responses for
a previous conversation are ignored, and failures replace stale wake information.

### Follow-up stop conditions

Schedule create/update accepts nullable `stop_condition` (1–4000 characters when
set), restricted to session-bound follow-ups. Omission preserves it on edit;
null clears it. Records expose this field and retain completion reports in
metadata. The model-only `manage_schedule` action `complete` requires the active
host-owned follow-up context, matching schedule/session IDs and nonempty
`evidence` (up to 8000 characters). It is not a general external schedule RPC.
Reports are explicitly model-reported; up to 20 are retained on the job.
Completion pauses new wakes, survives restart, and requires explicit resume.
Cancellation and completion retain separate meanings.

Scoped `schedule.list` accepts `summary: true` for polling: prompts are excerpted
to 500 characters and metadata contains status flags only, excluding report
history and evidence. Inspectors request the full record on demand.

Schedule create/update additionally accepts `max_total_tokens: integer | null`;
job payloads return the same nullable field. It is a lifetime measured-token
admission threshold, including cache input, across attempts and descendants.
In-flight calls may overshoot. Unknown historical usage prevents admission when
configured. Clearing the threshold retains cumulative usage. Durable accounting
is stored in job metadata as `total_token_usage` (version 1, attempt, usage).

Every schedule job payload, including session `summary: true` responses, now has
`token_budget: { used: number | null, complete: boolean, maximum: number | null,
blocked: boolean }`. Null usage denotes invalid/unavailable accounting; incomplete
usage can contain a known lower bound. `blocked` means configured token admission
cannot currently proceed. Running/cancelling state takes display precedence because
existing in-flight work may still settle. Clients must not promise a future wake
for an idle token-blocked job, even before the scheduler persists its paused state.

`monitor.create` accepts optional positive-safe-integer `max_total_tokens` when
`react: true`. A configured reaction health payload includes
`tokenBudget: { maximum: number, blocked: boolean }` alongside cumulative `usage`.
Idle budget-blocked grants use state `exhausted`; active work keeps its existing
running/cancelling state. The threshold includes parent, child and auxiliary calls.
Already-admitted calls may overshoot. Grant replacement remains a new watch.

`monitor.update` edits reaction limits for the selected owner's watch. Required
fields: `monitor_id`, `revision`, `max_reactions` (1–10),
`reaction_timeout_seconds` (1–120), and `max_total_tokens` (positive safe integer
or null). The revision and current settings are returned as `reactionHealth.policy`.
The atomic update retains attempts, consumption and usage. It rejects stale edits,
unresolved executions, cancelled/expired grants and edits below attempts spent.
Successful host edits dispatch already-pending eligible evidence through normal
session admission. Source match/expiry changes still require a new watch.

### Model routing notes

`model.routing_note.get` accepts `provider_profile` (an existing profile name)
and optional `model` (blank means provider-wide). Returns
`{ok:true,routing_note:{provider_profile,model,note,revision}}`; absent notes have
revision 0. `model.routing_note.save` also requires `note` (at most 2000 characters)
and the last observed `revision`. It atomically saves and increments the revision;
stale revisions fail. Empty notes retain a revision tombstone. Notes are global
user preferences shared across sessions, editable through `/config` F6, and read
by the model inventory host. They never modify provider credentials or quotas.

### Authenticated webhook monitor extension

`monitor.sources` resolves the current authenticated session owner and returns
`{ok:true,webhooks:[{name}]}`. Names refer only to explicitly host-configured
sources; secrets and environment values are never returned. An unconfigured host
returns an empty list. `monitor.create` additionally accepts
`source_kind:"webhook"`, `webhook_name`, `trigger:"output"`, `match` and the existing
expiry/reaction settings. Other source selectors (`terminal_id`, `file_path`,
`websocket_url`) are rejected for webhook creation. Summary `source` is
`{kind:"webhook",name}` and `terminalId` is empty. Existing owner scoping,
inspection, policy editing, event retention and stopping semantics are preserved.

The daemon's explicit monitor HTTP host receives signed UTF-8 deliveries as
documented in the configuration guide. Delivery data is untrusted evidence, not
new authorization. Shutdown interrupts the watch and closes its subscription;
restart requires a new watch and does not claim recovery of missed deliveries.

### Project specialist editing and machine handoff

Additive v35 RPCs under `agentPreset.*` use the selected session's project:

- `agentPreset.projectList {}` → `{ok, agents:[{id,description,error?}]}`.
- `agentPreset.projectRead {id}` → `{ok,id,content,revision}`.
- `agentPreset.projectWrite {id?,content,revision}` → `{ok,id,content,revision}`.
  New definitions use `revision:null` and may derive the id from YAML `name`.
  Existing definitions require the read revision. Validation/conflict errors
  return `ok:false`; the client preserves its draft. Successful saves refresh
  runtime definitions.

`slash.exec` with `command:"machine list"` returns `{ok,machines,output}`.
Each machine is `{alias,target,workspacePath}`. `machine add <name> <ssh-target>
<absolute-path>` and `machine remove <name>` mutate the user registry;
`machine connect <name>` resolves a saved machine and returns `{ok,machine}`.
`machine hosts` returns `{ok,hosts:string[]}` discovered from concrete Host aliases
in the daemon user's `~/.ssh/config` and Include files. No config is modified.
`machine browse <ssh-target> [base64url-utf8-path]` returns
`{ok,path,directories:string[],truncated:boolean}`; an omitted path means remote home.
Directory names are immediate children, including hidden folders. Listings stop at
1,000 entries and 1 MiB, with a 15-second SSH deadline. Browsing uses BatchMode and
strict host-key verification. Browsing, TUI setup and its RPC tunnel explicitly
disable SSH agent and X11 forwarding even when an SSH alias enables them.
TUI setup and transport also require an already verified host key; establish the
host's identity with ordinary SSH before connecting a new destination.
Setup, tunnel and folder browsing use a temporary mode-0600 SSH configuration
that includes the normal user/system files by reference. It retains aliases and
identity-file references, then clears `SendEnv`; a fixed `SetEnv XERXES_SSH=1`
entry prevents configured environment assignments from being forwarded.
The private configuration also disables inherited control-connection reuse,
LocalCommand, and all configured port/socket forwards. The long-lived tunnel
creates its own private control master with no forwards, then adds only the
selected daemon socket through `ssh -O forward` with no user configuration.
This avoids reopening unrelated LocalForward, RemoteForward or DynamicForward
entries. Master readiness and socket creation have a bounded startup deadline;
cancellation and failures close the owned master. A dropped master follows the
same bounded same-destination recovery path and does not replace the renderer.
No credential or configuration contents are copied into that wrapper. It is
removed when the connection/browse ends. SSH failure diagnostics are classified
into fixed messages rather than exposing subprocess output. The managed
bootstrap's private `setup.log` records only known stage messages; installer,
dependency and build output is not retained there or tailed into the TUI.
Errors return `{ok:false,error}`; cancelled TUI
pickers discard late replies. F2 on the host/folder field opens these pickers;
Escape restores the unfinished form. These are read-only slash RPC extensions.
Arguments may be single- or double-quoted. Resolution does not prove connectivity
or change daemon session ownership. The terminal client prepares the remote daemon,
forwards its Unix socket through SSH, and starts a local renderer with a connect-only
GatewayClient. That client never starts or signals a local daemon on tunnel failure.
The previous local renderer is restored on exit. Errors return `{ok:false,error}`.

An established TUI handoff retains that renderer during transient tunnel loss.
It retries the same destination and private socket at most three times (250 ms,
1 s, 2 s), without repeating bootstrap. Authentication/host-key failures stop
automatic retries. A private mode-0600 status file contains fixed transport
messages, never SSH stderr. Terminal failure leaves the renderer available for
draft inspection/copying; exiting does not silently start another renderer.
The gateway waits up to 30 seconds for the replacement socket and reclaims its
advertised connection lease before resuming. The UI retains its draft and view,
buffers live events until restored session ownership is installed, then consumes
missed events once and restores only currently pending interactions. If another
drop discards an undelivered journal, it reloads persisted/inflight state instead.
Expired leases reopen saved state without restarting cancelled work. Exhausted
recovery is visibly disconnected; it must not report idle or submit new work.

`workspace.diff` is an additive read-only RPC with no required parameters. It
uses the active session's cwd (or the daemon project before initialization). Optional
`path` selects one literal workspace-relative file with its own output budget; absolute
paths and traversal segments are rejected. It never changes the workspace or Git index.
It returns `{kind:'clean'}`, `{kind:'error',message}`
or `{kind:'ok',diff:{lines,files,insertions,deletions,truncated,untracked,untrackedTruncated}}`.
Lines have `kind`, `text`, and optional `oldLine`/`newLine`. Untracked text is
represented as additions, so it supports the same file navigation as tracked changes.
Git output, duration and rendered rows are bounded; symlinks are not followed.
Optional `untracked_limit` (integer 1–10000, default 50) expands the new-file
list without increasing the diff-content budget. `untrackedTruncated` identifies
remaining entries; GUI "Load more new files" and TUI `M` request a larger list.
Clients may use the existing bounded `workspace.filePreview` for a known untracked
file when an older daemon ignores `path` and omits it from a truncated overview.
They must not present the complete content of a tracked file as an added-file diff.

`background.status` is a read-only session-scoped RPC returning
`{ok:true,shells:number,watchers:number}`. It counts currently running terminal
registry entries and monitors in the `watching` state, without reading output or
consuming events. The gateway maps `session_id` to `session_key`. The composer
now uses the additive `background.activity` RPC and `background_changed` event.
The event carries no data: it invalidates the snapshot on shell, monitor or
schedule lifecycle changes, without forwarding output bytes. Clients subscribe
before reading and coalesce events received during requests. Disconnects clear
stale counts; reconnect initialization refreshes the snapshot.

`background.activity` returns `{ok:true,session_id,rows,omitted}`. Rows carry
`id,kind,title,detail,state,startedAt,endedAt,action,scope`; schedules also carry
`revision,nextRunAt,lastState,lastEndedAt`. Times are epoch milliseconds or null,
except nextRunAt (ISO). Shells/watches belong to the session; schedules include
its follow-ups and independent schedules in the same workspace. Other sessions'
follow-ups are excluded. At most 200 rows are returned, active work first.
`/activity` opens the unified panel; existing terminal.control, monitor.stop and
schedule.pause/cancel RPCs perform explicit user actions. A stopped watcher does
not kill its source shell. Finished/failed badges expire after thirty seconds;
retained history remains inspectable in the panel and /runs.

`set_model` accepts optional `provider_profile`, validated with the model before
mutating the session. The picker sends one request instead of provider_select
followed by set_model. Session metadata persists provider_profile (name only,
never credentials). `remember: true` keeps the choice, with `session_only: true` too, as the
owner's last picked model without changing the active provider. A new chat opened by
`initialize` with `last_model: true` starts on it, with that profile's saved thinking level,
unless its agent names a model of its own. Choosing an active provider or its model afterwards
replaces the remembered pick. Calls carrying `hub_auth` are never remembered. Runtime routing resolves that profile for each turn and
inherited child. Ambiguous legacy routes fail with a request to use /model.

`slash.exec` also exposes local extension management: `skills search <query>`,
`skills browse`, `skills install <directory-or-SKILL.md>`, `skills catalog`
(`{ok,catalog:[{name,title,description,category,repo,license,url,files,bytes,installed}]}`),
`skills add <name>` (downloads a listed skill from its pinned commit and returns
`{ok,name,path}`), `plugins install
<module.ts>`, and `plugins enable|disable <name-or-path>`. Host availability,
validation and import errors are returned explicitly. Plugin management is an
injected daemon host capability; the production CLI supplies it.

Remote handoff now bootstraps a dedicated user-owned installation through SSH.
It checks GitHub main, builds a missing revision with locked dependencies in a
staging directory, verifies the CLI, and promotes it only after success. A setup
lock prevents concurrent installation; errors preserve previous releases. Bun
1.3+ is installed when absent/outdated. SSH transports RPC only; the local TUI
owns the terminal. Exiting restores the previous local renderer. No provider
credentials, project files, or existing Xerxes installations are overwritten.

Bang-command adapter responses preserve native `{code,stdout,stderr}` even when
`ok:false` denotes a nonzero process exit. The TUI displays these streams before
submitting one `turn.submit` through `prompt.submit`, carrying command/output as
context and retaining output in `display_text`. Session switches and explicit
interrupts suppress late automatic follow-ups. Interpolation remains output-only.

`agentPreset.projectGenerate {description}` returns `{ok,id,content,revision:null}`
for an unsaved, validated project-agent Markdown draft. It uses the session's
provider/model, accepts 1–12,000 characters, and bounds the provider call to 90
seconds. Failure returns `{ok:false,error}`. It does not write files or modify the
conversation. Review/edit and use `agentPreset.projectWrite` to save explicitly.

Compaction lifecycle uses `status_update` with `kind: "compressing"` and a
user-facing `text` while work is in progress, followed by `kind: "compaction"`
when the attempt ends. These events also cover mid-turn automatic compaction and
context-overflow recovery. The end event clears the activity indicator; it does
not imply success unless `compacted: true` is present. Error reporting remains
separate. Ordinary telemetry does not clear an active compaction indicator.

Provider requests emit `status_update` with `kind: "provider_wait"` before
waiting for output and `kind: "provider_ready"` when output begins or that
attempt ends. These activity events do not replace usage or session metadata.

Model request recovery uses `status_update` with `kind: "network_retry"`,
one-based `attempt`, `delay` in milliseconds and optional `cause` (`empty_reply`,
`connection`, `timeout`, `interrupted`, `unavailable` or `rate_limit`). Clients
derive countdown copy from these fields, not free-form provider diagnostics.
For classified retries keep the visible draft: repeated text is suppressed in the
stream, so the next delta can be just a suffix. Without `cause`, show `Retrying
connection…` and use the legacy draft reset. Clear the status on `provider_ready`,
turn end, cancellation or disconnect. It is not a transcript message.
Eligible foreground native turns retry recoverable requests without a default
attempt limit; explicit network caps, safety and budget limits still apply.
Backoff is capped, Stop interrupts the wait and TLS verification stays enabled.

The `complete` RPC accepts optional `path_prefix` for directory browsing.
Unlike mention completion, this is a literal path prefix (spaces are preserved),
`./` lists the workspace root, and unreadable directories return an RPC error.
Results retain the existing `value`, `label`, and `meta: "file" | "dir"` format
and a 50-entry bound. Optional `path_offset` (safe integer 0–100000, default 0)
pages the sorted results. Hidden entries appear when the basename prefix begins with `.`.

### Idle runtime replacement

The local update helper supplies `app_update_pid` to `runtime.restart_if_idle`.
This additional restriction refuses a different process, force, or update blockers including armed goals.
`runtime.restart_if_idle` returns `{ok:false,busy:true}` while sessions, queued
session operations, subagents, scheduled runs, shells, monitors, or configured
channels keep the runtime in use. When idle it closes request admission, stops
scheduled dispatch, acknowledges `{ok:true}`, and gracefully shuts down. A local
desktop transport reconnects using its bundled runtime and resumes the same
session. Remote transports require an update on the remote host. Older daemons
that do not recognize this method are never restarted automatically. An explicit
desktop restart click can migrate a legacy daemon after checking runtime status,
all active sessions, terminals, and monitors; unavailable activity checks block
the restart. This legacy check is advisory rather than atomic across clients.
The desktop attempts replacement once per app instance; busy work defers
it, while failures remain visible and require retry rather than a restart loop.

An armed goal no longer blocks replacement forever. The first request while a
goal is armed holds its next round; the reply is `{ok:false, busy:true,
waiting_for_goal_round:true}` until the running round ends. The restart then
writes `goal_rearm_after_restart: {goal_id, revision, at}` to that session and
lists the session in the daemon's goal re-arm file. The fresh runtime reopens
every listed session at startup and re-arms and continues the same goal without
waiting for a client; a session reopened first (`initialize` with
`resume_session_id`, or `session.open`) re-arms there instead. A marker for a
different goal, a changed phase, or older than six hours is dropped
unhonoured. A round that a forced restart stopped mid-way continues rather than
blocking the goal as an unknown outcome. If the client stops asking for two
minutes, the hold lapses and the held rounds run. On an SSH workspace each ask
is a whole remote bootstrap, so the desktop re-checks a busy host only every two
minutes, except one replying `waiting_for_goal_round`, which it asks again
every 20 seconds to keep the hold alive until the round ends.

### Shared local daemon ownership

TUI and desktop derive the same control address under `$XERXES_HOME/daemon` from the resolved Xerxes home, independent of project directory. Projects remain explicit on `initialize` and `session.open`; sessions retain their own cwd, permissions and instructions. Skill registries, MCP managers, agent presets and turn runners are scoped to the workspace within this one process. The v35 frames remain unchanged.

Closing a TUI detaches its connection; it does not terminate the daemon. Build updates request `runtime.restart_if_idle`, which checks work across every session atomically. Explicit socket overrides and remote endpoints remain supported.

Migration preserves old work: clients first attach to an already-running legacy project socket. The global daemon refuses to take that workspace while its old socket is alive, preventing two writers to a saved session. Clients migrate an idle legacy runtime only after its atomic restart endpoint approves shutdown. Busy runtimes and older servers without that endpoint remain attached. Once a legacy runtime exits, subsequent clients use the global socket.

### TUI parity workflows (2026-09-15)

The following are native terminal workflows, not additional wire protocols:

- `/runs` → **V** opens durable event history. **N/P** page using the daemon cursor;
  **R** retries the failed page. Inspecting events does not acknowledge the run.
- `/forge` discovers and inspects packages. **Enter** opens parameter inputs,
  **N** defines a package, **Ctrl+S** reviews and then confirms a definition,
  and **D**, then **Y**, removes the selected version. Invalid inputs and immutable
  version errors retain the draft. `/forge inspect <name> [version]` is also supported.
- `/preset manage` reads complete composition YAML; **E** edits a user composition,
  **Ctrl+S** performs a guarded save, **Ctrl+D** discards a draft, and **O** reports
  its document location. Shipped presets can be copied with `/preset copy`.
  `/custom-agents` remains the separate project-specialist editor.
- `/file <path>` previews numbered workspace text. Completion uses literal
  `complete.path_prefix`, including spaces. `/undo-edits <recorded path|--all>`
  confirms reversal of recorded text edits; it does not discard arbitrary Git changes.
- `/terminals` → **Enter**, **V** reads retained output with cursor paging.
  Retention gaps are explicit. Failed input writes preserve the draft; repeated
  submission while pending cannot duplicate writes.
- `/tool-output [list|last|number|id]` pages the complete tool result received in
  this client. Compact transcript summaries remain short. Historical daemon
  replay can contain only summaries; unavailable historical output is not fabricated.
- `/search [--session <id>] [--limit 1–500] <text>` displays results in a pager,
  with conversation identities, resume instructions and index-coverage warnings.
- `/daemon status` reports shared-runtime identity and readiness. `/restart`
  and `/daemon restart` use `runtime.restart_if_idle` after confirmation;
  `/daemon stop` explicitly confirms stopping every workspace through `shutdown`.
  Quitting one terminal only detaches that client.

On same-session transport recovery, the TUI keeps the inspector identity and
cursor page, composer draft and manual transcript position. Stale confirmation,
approval and question state is cleared; reconnect does not grant authority to an
old dialog. A deliberate session switch resets session-specific inspectors.

See `docs/daemon-tui-gaps.md` for the audit and acceptance evidence.

### Incremental desktop history

`initialize` and `session.open` optionally accept `history_limit` (integer 0–100).
Omitting it preserves the existing v35 transcript and replay behavior. With 1–100,
`session.history` in the returned session payload contains `{ actions, before,
has_more, total_actions }` instead of `transcript`, `tool_executions` and
`thinking_content`; initialize does not additionally emit the full historical
replay. Each action contains an `id`, ordered `messages`, `executions`, and
`thinking`. One complete tool call/result pair is one action.

The `session.history` RPC accepts `{ session_key?, before?, history_limit? }`
and returns `{ ok, session_id, history }`. Limits default to 100 (maximum 100);
`before` is the opaque cursor from the preceding response. Pages are chronological
and exclusive of the cursor boundary. Appending new messages does not shift
older pages. A rewritten boundary or cursor from another session is rejected;
clients must retain their current display and offer a reload/retry rather than
silently splice unrelated history.

When a user image exceeds the inline message or page budget, the fallback
text part can include an opaque `xerxes_image_ref`. Keep that part in image
order. Direct clients can request one original attachment on demand with
`session.image` using `{ session_key?, session_id, ref }`. The response is
`{ ok: true, session_id, url }` for a bounded raster data URL in that open
session, or `{ ok: false, error }` for unavailable images, stale sessions and
Hub requests. The lookup never opens a path or fetches a network resource.
Older clients can continue displaying the fallback text. Paged history includes
the start of long active ACP turns even when the compact live tail has moved on.

`session.active_list` includes `pending_interaction_count` on each live row. A positive count takes priority over an active turn for the waiting indicator. Clients refresh the list on `session_attention` and on `background_changed` with `interactions_changed: true`. The count contains no question or permission contents.

`session.status` and `session.active_list` also accept `history_limit: 0` to omit
transcripts, executions and thinking. Counts, active-turn state, telemetry, goals,
todos, agent state and a bounded first-user-message `preview` remain available.
When the final message has a validated turn outcome, `last_stop_reason` carries
its canonical reason without the message contents, and `last_turn_id` names that
turn. A retry can repeat a `turn_count`, but never a `last_turn_id`. An idle `provider_failed` or
`turn_failed` is a failure; a waiting interaction or new live turn takes precedence.
Metadata reads do not change a connection's session selection. Explicit export
requests may still retrieve the full transcript.

Additive (0.8.24): with `history_limit: 0`, `session.active_list` rows carry
`subagent_snapshots` cut to summary fields. The per-agent `files_read`,
`files_written`, `toolsets` and `rules` lists are left out; `session.status` and
`subagent.inspect` still return them. Every `session.status` session carries
`subagent_revision`, a hash of its agent rows. A caller that sends
`subagent_revision` equal to the current one gets `subagent_snapshots_unchanged:
true` and no `subagent_snapshots`; a caller that sends none gets the full rows.
Clients polling agent state should keep one read in flight at a time.

### Local provider relay authority (additive v35)

`initialize` advertises `provider_relay_control_supported: true` for the local
authority RPCs below. These are client control operations, not model tools or
slash commands. The remote binding and SSH review flows below use this authority.
A renderer must not read local profile files or provider keys to use this API.

- `provider.relay.inventory {}` returns `{ok:true, profiles}` with profile name,
  provider, model, supported status, output-limit mode, credential source and an explicitly
  unverified readiness label. It omits provider endpoints and credentials.
- `provider.relay.authorize` requires `{consent:true, destination, workspace,
  profile, model, expires_at, max_requests, max_output_tokens, max_concurrent}`.
  The caller must obtain explicit user consent for that complete scope first;
  selecting a machine is not consent. Workspace must be absolute, expiry is a
  future Unix timestamp in milliseconds (at most eight hours), request limit is
  1–10000, numeric output limit is 1–1000000 tokens per request, concurrency is 1–16.
  Numeric limits are checked against the final native provider payload, after
  thinking expansion or minimum-output floors. Exceeding the approved limit
  fails with `output_limit` before submitting that request; lower reasoning or
  explicitly authorize a larger limit before retrying.
  Codex subscription and Claude Code (a subprocess run as a model only, tools
  off) do not accept an output cap. Numeric grants for those
  transports fail with `output_limit_unsupported`. It requires the separate
  policy `{max_output_tokens:null, consent_provider_controlled_output:true}`
  after explicit consent to provider-controlled output. Omitting the numeric
  field or the extra consent flag is not consent. Other transports cannot use
  this null policy. Expiry, request, concurrency and revocation limits still apply.
  Returns `{ok:true, grant:{id, ...}, capabilities?}`. The optional capability
  snapshot describes reasoning controls for the exact authorized local model;
  it contains no credentials, endpoints, provider prose or profile defaults.
  Local catalog discovery is bounded to three seconds and falls back to the
  local bundled catalog/provider table with explicit provenance. Authorization
  is rechecked after discovery; expiration or revocation cannot return an active
  grant. The grant view shows destination,
  workspace, exact profile/model, limits, usage, status, local provider execution
  and memory-only persistence. `outputLimitMode` is `request-bound` or
  `provider-controlled`, with `maxOutputTokens:null` only for the latter.
  `id` is an opaque connection-owned handle, not a
  bearer token. Neither the engine token nor provider credentials leave the daemon.
- `provider.relay.next {id, frame}` accepts a native relay pull or cancellation
  frame and returns `{ok:true, reply}`. The bounded codec is defined in
  `security/providerRelayProtocol.ts`; provider diagnostics are replaced with
  fixed failure codes. Pending pulls do not serialize revocation or cancellation
  behind a provider response.
- `provider.relay.status {id}` returns `{ok:true, grant}` with current usage/state.
- `provider.relay.revoke {id}` returns `{ok:true}` and aborts active calls. Pending
  and future pulls report `grant_revoked`.

Revoked or expired grants release their authority resources after backend work
settles. The daemon retains at most 128 recent terminal status records, without
tokens or client resolvers; an evicted handle reports `grant_unavailable`.
Recent repeated revocation is idempotent. Noncooperative backend work continues
to count as active until it settles. Exhausting the request allowance does not
discard an already-started request's buffered final output.

An authority/ownership failure returns `{ok:false, code, error}` with fixed text.
A provider-stream failure appears inside `reply.error`. No arbitrary exception
text is forwarded. The exact approved route is checked again before each request;
changing it requires renewed consent, with no fallback to another provider.

Grants belong to the requesting connection's existing lease owner. A client
without a reconnect lease loses its grants immediately on disconnect; an opted-in
client retains the owner until the existing lease expires. Lease expiry and daemon
shutdown abort and remove grants. A new owner cannot recover them by knowing an
id. Grants are never stored in a session or configuration file. Idle restart
refuses while a grant is active, including gaps between provider requests; explicit
shutdown still revokes authority. The production binding and consent lifecycle
is described below; reconnect never silently grants fresh authority.

The local-only `ui/lib/localProviderBroker.ts` bridge can own one authorized grant
on the parent TUI's existing daemon connection. It listens only on a Unix socket
inside a mode-0700 temporary directory, with mode-0600 socket permissions. One
bounded newline-delimited relay envelope is accepted per connection; it exposes
no general daemon RPC, grant id, token, profile configuration or provider credential.
Requests are limited to 16 MiB plus envelope overhead, replies to 1 MiB plus
overhead, concurrent sockets to 16, and each exchange to a hard 60-second deadline.
Incomplete and pipelined frames are rejected; UTF-8 decoding occurs after assembly.
Abandoned pending pulls send cancellation to the owning daemon. Expiry, explicit
close and the owner's abort signal revoke the grant and remove the private endpoint;
the broker never retries a request or renews authority. Lost daemon ownership cannot
be restored by reconnecting and retaining the old grant id.

This broker is a local host primitive, not a general daemon transport. Its caller
must obtain consent for the exact scope before
creation, keep the same owning gateway connected, give the socket path only to the
local renderer for that reviewed destination/workspace, and close the broker when
the handoff ends. Socket permissions protect against other OS users; they do not
isolate mutually untrusted processes running under the same local account.

### Partial turns and activity status

Native turns retain text and reasoning already emitted by a terminally interrupted
provider attempt. Cancellation, terminal failure, retry-backoff cancellation and
iterator abandonment persist that partial assistant content without inventing
tool calls or placing error diagnostics in model history. A successful retry still
replaces its failed attempt rather than concatenating replayed output. Resume
marker cleanup preserves assistant whitespace when no provider marker was removed.
This does not yet persist interrupted/failed outcome annotations for the history
view; preserving content alone is not proof that a turn completed successfully.

Terminal titles report current activity explicitly: idle, working, waiting or
disconnected. A disconnected connection takes precedence over retained busy or
approval state. Idle is neutral, including after failure or cancellation; it does
not show a successful-completion checkmark.

### Complete notices

Status notices wrap in a bounded preview below the composer. While a notice is
visible, **Alt+N** (or clicking it) opens its complete message in the existing
keyboard pager. Escape returns to the same draft and conversation. This shortcut
does not override an active approval, question or other blocking overlay.
Background follow-up polling owns its inline error display; stale poll failures
from another conversation do not write into the current transcript.

Explicit `initialize {resume_session_id}` rejects missing persisted history
instead of creating a replacement conversation. A supplied `session_key` that
still names the same live session can be reattached after lease expiry without
requiring its first saved transcript. A mismatched key never changes the requested
identity; workspace checks remain in force. Failed resume leaves the connection's
current selection intact. Explicit new-session creation is unchanged.

The TUI header's configured-model label (the model id's last path segment) reports
configuration only. It does not assert credential validity, provider availability or
successful connectivity.

### Remote setup review

Daemons advertise additive `remote_provider_bundle_supported` capability metadata.
On supporting hosts, one TUI setup approval covers up to 32 supported local
profiles and their configured models for the selected remote task/workspace.
Limits are per provider, with one shared expiration time; provider-controlled
output is accepted once for all affected profiles. Credentials and refresh stay
local. Unsupported profiles are listed with setup guidance and are not granted.
Older hosts retain the single-provider path rather than silently dropping choices.

`provider.remote.bind` accepts optional `alternatives`, an array of up to 31
additional `{source, profile, model, capabilities?}` selections. Its returned
binding includes corresponding alternatives with independent private binding IDs.
All belong to the connection owner and session workspace. Disconnect/release
closes the entire group; partially failed preparation revokes all grants already
created. Persisted selections confer no authority after restart. Existing private
request/reply frames and single-provider calls retain their format.

`provider_list` and `fetch_models` accept `for_model_selection: true` to project
approved local choices for a locally bound task. Ordinary provider management
still addresses remote configuration. `list_available_models` projects the same
approved choices and treats empty/whitespace `provider_profile` as omitted.
`/model` and explicit delegated provider selections may use any approved pair
without another consent screen. Unapproved models cannot switch a same-named
local profile to remote credentials. `/provider` remains the explicit remote
override. New providers/models, reconnection, expiry and revoked access require
fresh setup; destination trust is not persisted.

`/machine` → Enter and `/machine connect <name>` open the same setup review
before handoff. Tab/Left/Right choose an integration; arrows, PageUp/PageDown,
Home and End scroll its explanation. Enter prepares the remote task and opens
the provider-location review; Escape returns without connecting. The review identifies the target host/workspace,
execution and configuration locations, persistence and remote setup commands.
It labels remote readiness uninspected. The next review offers existing remote
setup or explicitly approved local provider reuse.

The review reads no provider credentials. At handoff, the resolved host and
workspace must still match the reviewed record; a changed destination requires
reopening the machine list. Pending resolution is single-flight, and cancellation
ignores its late response. Existing daemon machine RPCs are unchanged.

### Opt-in remote provider binding transport

Hosts that supply the same `RemoteProviderBindings` instance to the server and
native runner advertise `remote_provider_binding_supported:true`. The ordinary
CLI daemon now supplies this registry and can execute bound sessions without a
remote provider configuration. The TUI machine review prepares the remote task
and requests explicit scoped consent before creating local authority. Its parent
owns the relay; the child receives only a public remote session ID/key.

`provider.remote.bind` accepts `{consent:true,source,profile,model,capabilities?}` for the
connection's idle session. It returns `{ok:true,binding}` with a nonsecret opaque
binding ID, display source/profile/model, workspace and version. No credential
or local grant token is accepted. The session stores a local-provider requirement;
that marker alone confers no authority. A runner without its matching live
binding fails explicitly even if a remote provider or fallback model is configured.

The optional version-1 capability snapshot has `{version:1,model,reasoning:
{shape,efforts,canDisable,provenance}}`. `shape` is `effort`, `toggle` or
`inherent`; provenance is `provider_reported`, `bundled_catalog` or
`provider_fallback`. The exact model, bounded effort names and allowed fields
are validated at the local broker, remote bind and persisted-read boundaries.
Only this public metadata is retained in the requirement marker. It never
restores authority after a disconnect or grants access to provider configuration.

Bound sessions do not inherit the remote daemon's provider sampling, output,
thinking, retry-route or context-window defaults. The local authority snapshots
validated sampling fields from the selected local profile at authorization and
applies them on the local host; explicit request overrides retain precedence.
Profile sampling edits take effect on a new grant, while same-route credentials
are resolved per request. Explicit session/agent reasoning is preserved, including
off; unrelated remote settings reloads do not change local default reasoning.
Context capacity remains `0` (unknown), and unpinned reasoning is displayed as
`local default`; the reasoning snapshot does not claim either value. These are display values,
not claims that local thinking is off or that remote model capacity applies.

The relay adds a local-only output authority annotation that cannot be serialized
or supplied through JSON. Native adapters validate their final requested output
cap before sending it. This validates Xerxes's outgoing request, not an external
provider's implementation of its API contract. Codex subscription is available
only under the separately consented provider-controlled policy above; a numeric
grant never silently changes to that policy. The consent panel requires a
separate provider-controlled-output acknowledgement before authorization.

The daemon sends `{jsonrpc:"2.0",method:"provider.remote.request",params:
{binding,request_id,frame}}` privately to the owning physical transport.
The gateway intercepts it before UI events, transcript conversion and reconnect
buffers. An explicitly supplied local authority callback handles the frame;
without one, the gateway replies `grant_unavailable`. The reply RPC is
`provider.remote.reply {binding,request_id,reply}`; another connection and late
or duplicate replies are rejected. Both ends bound concurrent pulls and waiting.
The native relay codec still validates model scope and completion/delta shapes.

Physical disconnect closes remote bindings immediately, rejects pending pulls,
and retains the persisted local-provider requirement. Reclaiming a session lease
does not reauthorize a provider. A fresh explicit binding is required; pending
model context is never replayed through the UI journal. `provider.remote.release`
closes this connection's bindings while retaining their requirements, so release
cannot silently select remote credentials. User-facing setup/revocation and
explicit remote-provider override flows remain unfinished.

Automatic titles, manual/pre-turn compaction and project-agent draft generation
honor the session's provider binding or saved provider pin. A local-bound title
uses only its authorized model, without a cheaper model substitution. Missing
or released local authority never selects remote credentials for these calls;
optional title generation retains the provisional title. Private provider replies
and release requests bypass a waiting auxiliary RPC on Unix and WebSocket
transports, while ordinary session mutations retain their queue ordering.
Release sends cancellation for tracked provider streams before rejecting pending
waits. The CLI planner, mid-turn compaction and native subagents also resolve the
source session binding before remote profiles. Child route fingerprints survive
persistence; a replaced binding cannot revive an old child authority.

The relay reports provider context overflow using the fixed `context_overflow`
error code so the native loop can compact and retry without forwarding raw
provider diagnostics. The codec validates and strips internal boolean compaction
summary provenance before sending history to the provider.

### Client-only appearance

`/appearance` toggles **Transparent** (default) and **Chrome**. `/appearance transparent` and
`/appearance chrome` select one explicitly. The choice is applied live and
stored in the TUI host's `$XERXES_HOME/tui-appearance.json` (default
`~/.xerxes/tui-appearance.json`), independently of daemon/session configuration.
It stays local when the TUI connects to an SSH daemon. No RPC or daemon catalog
change is required for this client-only command; it is available in local
completion and `/help`, including with older daemons.

Transparent uses the terminal's default background, including its configured
opacity. It does not change terminal window opacity. Foregrounds still follow
terminal light/dark detection; popup, selection and diff grounds remain filled
for readability. A failed save leaves the prior appearance active and reports
an actionable local notice. Switching appearance does not navigate or replace
session, transcript, draft, viewport or running-work state.

### Durable turn outcomes (additive v35 fields)

A native terminal turn carries optional `stop_reason` on `turn_end`, using the
same reason vocabulary as the streaming `status_update`. It distinguishes
`completed` / `objective_verified`, `aborted`, `provider_failed`, `turn_failed`,
`context_overflow`, `output_limit`, `tool_budget_exhausted`,
`objective_guard_exhausted`, and `unconfigured_tools`. Absence means unknown,
not successful completion. `unstarted` still suppresses transcript artifacts.

The last persisted message of a turn can carry `turn_outcome`:
`{ "version": 1, "reason": "aborted", "turn_id": "abcdef012345" }`.
It can be on a user message when no assistant output was received, or on a tool
result when no final narration followed. The optional ID is an opaque hex turn
identity. These are presentation fields, excluded from native model messages;
no diagnostic, credential, or assistant text is placed in this object.

Full history replay emits `notification` with `category: "history"`,
`type: "replay_outcome"`, and the validated object in `payload`. Paged history
represents each outcome once as its own action (an empty assistant record carrying
`turn_outcome`), after its message/tool actions. Clients render a status receipt,
not an empty assistant reply. Old records remain readable and have unknown
outcomes. Compaction archives retain outcome metadata; a summary does not invent
an outcome for the turns it replaces. A process crash before final persistence
can still leave an unknown outcome.

Session/init payloads may include `local_provider_label`, a nonsecret requirement
label rather than a connectivity claim. An empty string clears a previous label.
Explicit idle-task `provider_select` or `set_model` with `provider_profile` can
select remote credentials and remove the local requirement; implicit model
changes cannot. Active provider work prevents the override. Failed selection
retains the local requirement and does not restore revoked authority.
`set_model {provider_profile, host_credentials: true}` selects this host's own
profile even when it has the same name as a relayed route (the desktop moves a
relayed task onto the host's working sign-in this way). A host that applied it
answers `host_credentials: true`; a client must treat a reply without it as "not
switched" and keep the relayed route. `host_credentials` without
`provider_profile` is refused.

The machine consent defaults to keeping current setup. Enter opens a local
profile review; A authorizes only its displayed scope. C additionally accepts
provider-controlled output where supported. Exit, expiry or owner disconnect
revokes the in-memory grant. Reopening requires fresh review; no provider is
silently substituted. Other integrations continue on their documented host.

SSH task preparation uses `initialize` with `history_limit:0` while inspecting a
saved task, followed by metadata-only `session.status`. It does not need replay
rows to request consent. The child TUI still resumes its transcript normally.
Gateway resume adopts the authoritative returned `session.key` before subsequent
scoped RPCs, whether initialize attached a prepared live task or loaded history.
An explicit resume ID first resolves an existing live task, including an untouched
task without durable history. The workspace check still runs before attachment
or configuration changes. This does not save empty conversations or reconstruct
them after daemon loss; missing saved history remains an error.

Explicit reasoning changes on a task with a local-provider requirement stay on
that task and never update a remote profile's defaults. Native task reasoning is
saved before acknowledging success when the task has history. A runtime without
a task reasoning setter refuses the local change rather than reloading global
defaults. Failed effort saves retain the previous live and durable choice, including
context deltas. Writes are serialized per session so a pending setting or concurrent
flush cannot persist a rejected effort; storage failures return an actionable
bounded message and allow retry.

For locally bound tasks, `reasoning_levels` and effort validation use the negotiated
local snapshot exclusively. The picker names its provenance and explains that
fallback tables are not live-verified. Missing or damaged legacy metadata yields
`shape:"unknown"`, `source:"unavailable"` and no selectable levels, with an
instruction to reopen/review through an updated local TUI and daemon. It never
guesses from the remote profile. Long explanations and recovery instructions
are scrollable with PageUp/PageDown, including at 40 columns. Automatic remote
model discovery skips locally bound tasks and discards results after the task
or provider route changes; it cannot inject an unrelated remote-provider warning.

Native `initialize`, `init_done`, full `status_update` events, live session
snapshots and native `set_model` results include the effective `harness_mode`
(`lean` or `full`). Before a pin, this previews the configured model and
provider using the normal profile, environment, runtime and automatic defaults;
a turn routed elsewhere uses its actual route. Reading it never pins it.
`set_harness_mode` requires the exact chat key and a lowercase value. It
rejects unknown chats and external ACP bindings. A selection overrides those
defaults for this chat starting at the next native prompt build, survives
model changes and resume, and changes neither permissions nor global settings.

Model, interaction-mode and harness selections use the same per-session write ordering.
For tasks with history, a successful `set_model`, `set_mode` or `set_harness_mode` response means
the choice is saved. A failed write leaves the previous model/provider pin,
mode/plan flag and context deltas intact; a later flush cannot persist a rejected
choice. The host mode callback runs only after the mode has been saved and
published. Storage errors explain that the previous choice is unchanged and
direct the user to check session storage and retry. Empty tasks retain the
existing no-phantom-history behavior.

Pasted slash-command arguments are not file-drop hints: model versions, search
terms and path arguments do not trigger the image-attachment suggestion. File
paths remain ordinary composer text; the hint neither attaches nor sends them.

### Desktop local-provider forwarding

The desktop workspace panel and Models & Providers settings expose the same
memory-only local provider authority as the TUI. One explicit review authorizes
up to 32 selected local profiles/configured models for the selected SSH session
and its delegated provider work. Local requests resolve saved same-route keys
on each new request.

The desktop also authorizes this without a review when the Mac's active
profile is a sign-in provider (`openai-codex`, `claude-code`), whose login
cannot be copied: it lives in the Mac's keychain or is replaced on every
refresh. Opening a conversation (`initialize`/`session.open`) or reconnecting
binds it to that profile, with the other shareable profiles as alternatives,
when it is new or already bound to the Mac; one already run on the host's own
providers is left alone. Access lasts eight hours, is renewed ten minutes
before it ends while the window stays connected, and ends with the transport.

Separately, on every SSH connect the desktop copies the Mac's key-based
profiles to the workspace host with `provider.import { profiles, active }`, so
they also work there as the host's own profiles. Each item is `{ name,
provider, base_url, api_key, model, sampling? }`; the reply is `{ ok, imported,
updated, skipped: [{ name, reason }], selected? }` and, when anything changed,
an `InitDone`. A name the host already has keeps its model and tuned limits:
on the same endpoint a rotated key replaces the old one (`updated`), on
another endpoint the host profile is kept (`host uses a different endpoint`).
A host that never chose a provider selects `active`, the Mac's active profile,
or else the first copied profile that works (`selected`); without this its
fallback was the built-in Claude Code profile and the model list stayed empty.
A host's own choice is never changed. Sign-in providers and keyless profiles
are not copied.
The keys are then stored in the host's `profiles.json` (mode 0600). A host
runtime without the method leaves the connection unaffected.

`session.status` additionally returns `provider_binding_session_guard_supported`
and `provider_binding_busy`. The latter includes admitted turns and session
operations that may not yet have an active turn ID. A desktop setup review
requires the guard capability. `provider.remote.bind` accepts an optional
`session_key` precondition; a mismatch with the physical connection's selected
session rejects before authority or model mutation. Existing callers omitting
this field retain their wire format. Binding also refuses admitted turns and
in-progress session operations.

With `for_model_selection:true`, `fetch_models` returns all approved local model
IDs when `profile_name` is omitted; a supplied name still restricts the result.
Ordinary provider management continues to refer to remote configuration.

Desktop private relay frames are intercepted in the main process before public
renderer events or diagnostics. There are at most 16 concurrent pulls and a
60-second deadline; replies are tied to the original physical socket. Closing
the workspace view or losing either daemon connection revokes local authority.
Reconnecting never silently renews it. A retained requirement reports unavailable
access until explicitly reviewed again; it never falls back to remote keys.

### Workflow runs

The `Workflow` tool runs a model-written JavaScript orchestration script in a
separate Bun process (scrubbed environment, no daemon access) that asks the
runtime for agents with `agent(prompt, opts)`, `parallel()`, `pipeline()` and
`phase()`. Each agent is an ordinary owned subagent: it emits `subagent_event`
and persists in `subagent_snapshots` like any other, tagged with
`group: {id, label, phase}`. The total number of agents is bounded only by the
optional `max_agents` runaway guard (default 10000); `concurrency` (1–64,
default 16) bounds how many run at once. The tool result is
`{workflow_id, name, status: completed|failed|cancelled, result?, error?, agents:
{started, completed, failed, cancelled}, tokens, duration_seconds, phases?,
failures?, logs?}`. Cancelling the turn kills the script and closes every agent
it started. Workflow is gated like `exec_command` and is not available to
subagents.

### Delegation preference

`initialize` and `status_update` carry `delegation_mode: "off" | "auto" |
"eager"` (default `auto`; older runtimes omit it, which clients read as `auto`).
`slash {command: "/delegate <mode>"}` sets it for the attached conversation and
replies `{ok, delegation_mode}`; a bare `/delegate` reports it. The mode is stored
as session metadata `delegation_mode` (absent means auto) and reaches the model as
a per-turn instruction; it does not add or remove tools.

The `Workflow` result also reports cost at published prices: `cost_usd` when every
agent's model has a published price, otherwise `cost_usd_known` (the priced part)
and `unpriced_agents`.

### History during a running turn

A session's stored messages catch up only when a turn ends. While a turn runs,
`initialize` (its replay and `session.messages`), `session.open` and
`session.history` serve the running turn's messages so far instead, so a client
that attaches mid-turn — after the app was closed and reopened during a long
goal round — shows everything the turn has already done. Nothing is persisted
differently; the runner's live state is read, and the stored transcript is
unchanged until the turn completes.

### Durable transport events (optional v35 capability)

`runtime.status` adds `runtime_id` (stable for the daemon state root),
`instance_id` (new for each daemon process), and `event_stream_supported`.
Call the following methods only after observing `event_stream_supported: true`.
It becomes `false` on a journal failure; legacy operation continues. None of
these methods attaches a session, registers an interaction owner, or grants
permission/question response authority. A subscription is scoped to the issuing
connection (and is removed on disconnect), not to a session or reconnect lease.
Existing clients receive exactly the existing public event envelopes, with no
identity fields added to their payloads; only subscribers receive the new wrappers.

```ts
// Requests (normal JSON-RPC calls)
events.subscribe {
  project_dirs: string[],          // 1–200 absolute, canonicalized project paths
  session_ids?: string[],          // optional additional session filter, up to 200
  detail: "summary" | "conversation",
  after_cursor?: string,
  max_batch_bytes?: number         // default 262144; 1024–1048576
}
// Result
{ ok: true, subscription_id: string, stream_id: string, watermark: string,
  oldest_cursor: string, reset_required: boolean }

events.read {
  subscription_id: string, after_cursor?: string,
  limit?: number,                  // default/max 500, minimum 1
  max_bytes?: number               // default 262144; 1024–1048576;
                                  // never exceeds subscription max_batch_bytes
}
// Result
{ ok: true, events: WireTransportEvent[], next_cursor: string, has_more: boolean,
  watermark: string, reset_required: boolean }

events.unsubscribe { subscription_id: string }
// Result
{ ok: true }
```

Events use the unchanged `{jsonrpc:"2.0", method:"event", params:{type,payload}}`
envelope. The additional event types are:

```ts
// type: "event_batch"
{ subscription_id: string, events: WireTransportEvent[], through_cursor: string }
// type: "event_gap"
{ subscription_id: string, requested_cursor?: string, oldest_cursor: string,
  watermark: string,
  reason: "retention" | "stream_replaced" | "journal_unavailable" }

interface TransportEvent {
  event_id: string;
  sequence: number;
  cursor: string;
  runtime_id: string;
  instance_id: string;
  project_dir: string;
  session_id?: string;
  type: string;
  payload: Record<string, unknown>;
  occurred_at: string;             // ISO-8601 daemon timestamp
}
// Only when metadata itself cannot fit the requested page budget:
interface CompactTransportEvent {
  event_id: string; sequence: number; cursor: string;
  runtime_id: string; instance_id: string; type: string;
  payload: {truncated:true, original_bytes:number, type:string};
  truncated: true; original_bytes: number;
}
type WireTransportEvent = TransportEvent | CompactTransportEvent;
```

Cursors are opaque to callers. Currently they encode `<stream_id>:<sequence>`;
sequence zero is the stream's initial position. A cursor is an **exclusive**
position: reading after it returns strictly newer events. `oldest_cursor` is the
exclusive position immediately before the earliest retained record (or the
watermark of an empty stream). Comparing cursors from different streams is invalid.
Identity is assigned once before observer/transport fan-out. Clients deduplicate
by `(runtime_id, stream_id, sequence)` / `event_id`, not arrival order across lanes.

The subscription is installed and its watermark captured in one synchronous
step before the RPC replies. With `after_cursor`, it automatically backfills
through that captured watermark and then delivers live commits in order, with
no duplicate at the boundary. Without `after_cursor`, it starts at the captured
watermark (live only). Start listening before issuing subscribe. `events.read`
is an explicit replay page, not an acknowledgement: applications using it alongside
automatic delivery must deduplicate. Its omitted cursor starts at the subscription's
last delivered position. A filtered page may be empty while advancing the cursor.
Summary detail excludes text/thinking deltas, including wrapped cron/subagent deltas;
conversation detail retains them. Project and session filters are intersections.

Batches and pages account for UTF-8 bytes, including framing overhead, with a
256 KiB target and 1 MiB hard ceiling. A single oversized event keeps its identity
and metadata but replaces `payload` with
`{truncated:true, original_bytes:number, type:string}`. If metadata itself cannot
fit, a `CompactTransportEvent` omits project/session/time metadata and bounds its
type name to 32 characters; cursor and identity still progress. The normal transcript/
artifact APIs remain the source for full oversized content. A per-subscription
1 MiB live backlog cap prevents a stalled subscriber blocking ingestion. Overflow
abandons that backlog, pauses automatic delivery, and emits `event_gap` with reason
`retention` (a live delivery gap; the disk records may still be retained).
An explicit successful `events.read` recovers that subscription after its returned
page, backfills any remaining records, and resumes live delivery. Physical transport
output queues remain independently bounded and can disconnect a slow client.

An expired or invalid supplied cursor gives `reset_required:true` and an `event_gap`. A cursor
from another stream (or an invalid/future position) uses `stream_replaced`; an
expired disk window uses `retention`. Refresh projections/snapshots before choosing
a new valid cursor. A journal failure uses `journal_unavailable`, pauses all live
subscriptions, and stops advertising resumability. No missing history is invented.

The append-only JSONL journal lives under `<daemon state root>/transport-events/`
(normally `<XERXES_HOME>/daemon/`, beside the daemon pid/socket; an embedding host
may supply `eventJournal.directory`). `identity.json` preserves stream/runtime ids
and the sequence high watermark across ordinary restarts; startup also recovers
complete records from segment tails. An incomplete final append is abandoned, and
new processes always open a new segment. Directory/file modes are 0700/0600.
Startup keeps the unbroken run of records that ends at the newest one. Records before
an unreadable line or a skipped sequence are dropped, and older cursors get a
`retention` gap. If the newest record itself is lost, the daemon keeps `runtime_id`
but starts a new `stream_id`, so older cursors get `stream_replaced`.
Defaults: 64 MiB total segments, 7 days, 1 MiB segments, 4 MiB pending ingestion.
The embedding options `maxBytes`, `maxAgeMs`, `segmentBytes`, `maxPendingBytes`
configure these quotas. Time-expired records are immediately unreadable; expired
segments are removed on startup, writes, and periodic maintenance (at most 60 s).
Rotation only removes journal-owned segments; it preserves the high watermark.

Writes batch within an event-loop tick, asynchronously append with Bun, and finish
before either legacy fan-out or resumable delivery. Default `fsync:"none"` means
OS write completion, not a power-loss guarantee; `fsync:"batch"` additionally
syncs every written segment and identity file before delivery. It is not a promise
of directory-entry durability during sudden power loss. Storage errors are logged,
not swallowed, and legacy delivery continues without a false replay guarantee.
Private `provider.remote.request` frames, relay credentials, and provider-editor
answer events (which can carry unlabelled keys) are never journaled. Public records
use credential-field and known-token-pattern redaction without changing legacy
payloads. Non-provider question-response records retain the id but redact all answers,
since arbitrary free-form replies may themselves contain credentials. Journal data is private state, not a substitute for Hub authentication or
project/session access checks.

### Hub identity, shared sessions and attributed steering (additive v35)

A Xerxes Hub forwards actions from several authenticated people (and the Xerxes
supervisor agent) to one daemon. Everything below is additive and capability-gated;
a request without `hub_auth` behaves exactly as before. `initialize` and
`runtime.status` advertise `principal_auth_v1_supported`,
`collaboration_v1_supported` and `attributed_steer_supported` (all `true`). A Hub
must not send collaborative mutations to a daemon that lacks them.

**Enrollment (explicit trust).** A daemon trusts a Hub only after its Ed25519 public
key is pinned in `<daemon state>/hub-enrollments.json` (mode 0600):
`{ version: 1, hubs: [{ hub_id, public_key_pem, fingerprint, workspace_ids, project_dirs, enrolled_at }] }`.
Enrollment happens only from a local, non-hub connection (these methods are refused
for a request that carries `hub_auth`) or through the CLI-usable functions
`enrollHub` / `revokeHub` / `listHubEnrollments` in `security/hubIdentityVerifier.ts`.
A changed key for an existing `hub_id` is refused unless `replace: true`; a corrupt
file is never overwritten.

| Method        | Params                                                                  | Result                    | Notes |
| ------------- | ----------------------------------------------------------------------- | ------------------------- | ----- |
| `hub.enroll`  | `{ hub_id, public_key_pem, project_dirs?, workspace_ids?, all_projects?, replace? }` | `{ ok, hub }` or `{ ok:false, error }` | Pins a Hub key. `project_dirs` defaults to the daemon project. `all_projects: true` pins the whole machine (stored as `project_dirs: ["/"]`, merged with any other dirs given); a non-boolean value is refused. Local only. `hub` carries `all_projects: boolean`. |
| `hub.list`    | `{}`                                                                    | `{ ok, hubs }`            | Pinned keys and fingerprints (compare with the Hub's pairing QR). Each row adds `all_projects: true` when `/` is pinned. |
| `hub.revoke`  | `{ hub_id }`                                                            | `{ ok, revoked }`         | Removes a pin. |

**Provider-account isolation (`provider_account_isolation_v1`).** `runtime.status`
and `initialize` advertise `provider_account_isolation_v1_supported: true`. Named
OAuth accounts use their own credential stores, and profiles marked
`isolated_auth: true` never borrow an ambient API key. Desktop account transfer
and activation on SSH require this capability, plus a confirmed transfer of the
exact credential in the current account-center session. A same-named profile is
not proof of account identity. Older runtimes must be updated explicitly; the
account center does not update or restart them automatically.

**Supervisor model access (`hub_models_v1`).** `runtime.status` and `initialize`
advertise `hub_models_v1_supported: true`. Three session-less methods let the Hub's
Xerxes supervisor use this machine's provider profiles without ever holding a
credential. Each is callable by a local unsigned client, or by a hub-signed request
whose claims carry the scope `supervisor.model` (an agent principal may hold it; it is
inside the agent ceiling). They never return an API key, token or base URL, and error
messages are scrubbed of both.

| Method               | Params | Result | Notes |
| -------------------- | ------ | ------ | ----- |
| `hub.models.catalog` | `{}` | `{ ok:true, hostname, profiles:[{ name, label, provider, default_model, signs_in }] }` | One row per stored provider profile. |
| `hub.models.options` | `{ profile, model? }` | `{ ok:true, profile, provider, models:[{ id, label? }], models_note?, model, efforts:[{ effort, description? }], default_effort: string \| null }` | `models` comes from the daemon's model discovery; when listing fails it falls back to the configured model (plus models cached on the profile) and sets `models_note`. `model` is the requested model or the profile's. `efforts` are the selectable reasoning levels, resolved as `reasoning_levels` does. Unknown profile: `{ ok:false, code:"unknown_profile", error }`. |
| `hub.model.complete` | `{ profile, model, effort?, system, messages, tools, max_tokens? }` | `{ ok:true, text, tool_calls:[{ id, name, arguments }], usage?:{ input_tokens, output_tokens, cache_read_tokens?, cache_write_tokens? }, finish_reason?, refusal?, answered_by? }` | One non-streaming completion through the profile's provider client. The two shared completion slots remain capped. An additional tool-free voice question slot is available only to the embedded local supervisor through its in-process stream callback. `messages` are chat messages (`system`/`user`/`assistant` with optional `tool_calls`/`tool` with `tool_call_id`), `tools` are `{ type:"function", function:{ name, description, parameters } }`; `arguments` in the result is a JSON string. `usage` is absent when the provider reported none; treat that as unknown, not zero. `finish_reason` is the provider's own stop reason (for example `stop`, `length`, `refusal`), absent when it gave none; `text` can be empty or partial, so callers must check it. `refusal` is the provider's explanation when it declined the request, and `answered_by` names the model that answered after the requested one declined. Bounds: request JSON at most 1 MiB, `max_tokens` 1–8192 (default 2048), at most 2 concurrent completions, no total time limit unless `XERXES_HUB_MODEL_TIMEOUT_MS` sets one (at least 15 s). A provider that sends nothing for 180 s is stopped and tried once more, then reported as `timeout`. The completion is aborted when it is cancelled or the connection closes. Failures: `{ ok:false, code, error }` with `code` one of `unknown_profile`, `invalid_request` (oversize, bad shape, unsupported `effort`, a model the profile cannot serve), `busy`, `provider_failed`, `timeout`. `effort` maps onto the same thinking request fields the turn loop uses (`off` sends none). |

**Shared lessons (`lessons_sync_v1`).** `runtime.status` and `initialize` advertise
`lessons_sync_v1_supported: true`. `lessons.shared.list` and `lessons.shared.apply`
(see the request table) are session-less and concurrent. Enrollment is checked
against the explicit `project_dir`, not the attached session's cwd. `list` needs
`session.read`; `apply` needs `lessons.sync`, which is inside the agent ceiling and
is **not** a human-only approval scope. This dedicated import path automatically
approves imported lessons by the owner's explicit choice; ordinary learning
review remains human-only. `XERXES_LESSON_SYNC=off` returns `code: "disabled"`.

`SharedLessonWire` is `{ id: "lesson-<uuid>", repo: "git:<32 hex>", status:
"active" | "retired", cue, lesson, confidence, evidence: string, supersedes:
string[], origin: { host, agent_id }, recorded_at, updated_at, retired_reason? }`.
Dates are canonical ISO timestamps. All approved IDs, including locally superseded
ones, remain represented for replica convergence. Pending and confidential/restricted
records are not exported. Tombstones are exported only for IDs previously shared
(imported, emitted active, or already present in the repo folder), not private
rejected/rolled-back text. Origin host is captured at record time; legacy export
fields are frozen persistently on first sharing. Content is immutable per id,
retired absorbs active, and the earliest retirement wins and is persisted.
Mismatched repositories and scanner-modified imports are refused/skipped; identical
known content may always be retired without a scanner veto. Original provenance
is retained on re-export. `Lesson.evidence` additionally accepts
`{ kind: "shared", host, source: "repo" | "hub", summary }`; that is provenance,
not evidence verified on this machine. `learning.list` may include `repo`, allowing
lessons with that repo key from another local clone's workspace path.

`/xerxes lessons share` creates `.xerxes/lessons/<id>.json` at the Git toplevel and
warns when Git ignores it. Both `share` and `sync` authorize file sharing locally,
persisted atomically in `<XERXES_HOME>/governed-memory/lesson-sharing.json` as
`{ repos: { "git:<key>": { enabled_at: "<ISO>" } } }`. **A fresh machine must run
`/xerxes lessons sync` once**: a cloned folder/PR branch never enables imports.
Hub list/apply do not require this local opt-in because Hub enrollment is their
trust decision. `sync` forces import/export; files are never deleted, invalid or
conflicting files are reported, replacements use temporary files + atomic rename,
and unchanged bytes are not rewritten. Normal turns skip busy queues, honor the
turn signal, and wait at most about 1.5 seconds (remaining work can finish in the
background). File sync is throttled for 30 seconds unless files/local lessons change;
`XERXES_LESSON_SYNC=off` is quiet during turns. The context walker excludes the folder.
List pages are ordered by ID and bounded by both count and bytes: pass the last
page's `next_after_id` as `after_id` until null. A malformed cursor is `invalid_request`;
apply validates the repo directly without generating an export snapshot.

**`/xerxes-sync [lessons|memory|skills]... [skill <name>]... [--dry-run]`** syncs what
Xerxes learned in a Git project through `<git toplevel>/.xerxes/`. With no part named it
does all three. The reply is `{ ok, root, repo, dryRun, ignored: string[], lessons?, memory?,
skills?, report }`.
- `lessons` runs `/xerxes lessons share`, which is also the local opt-in.
- `memory` three-way merges project agent memory (`<XERXES_HOME>/projects/<hash>/memory`,
  `journal/` excluded) with `.xerxes/memory/`. It uses per-file digests from the last sync,
  stored in `<XERXES_HOME>/project-sync/`. When both sides changed a markdown file without
  frontmatter, its blank-line separated entries are unioned. Any other file changed on both
  sides is reported and left alone.
- `skills` publishes skills from `<XERXES_HOME>/skills/` to `.xerxes/skills/`: those created
  or updated by an applied reflection proposal in this workspace, those named with
  `skill <name>`, and any published before. A bundle is copied whole or not at all, and
  never over a project copy that changed elsewhere. The exact published `SKILL.md` bytes are
  trusted on the publishing machine.

Nothing is deleted. Imports that the prompt scanner changes, or that match a credential
pattern, are refused. Exports are refused when they match a credential pattern. `--dry-run`
writes nothing, including the sync state. A folder without a Git identity returns `ok:false`.
`/xerxes lesson ...` is accepted as `/xerxes lessons ...`. An unknown `/xerxes` subcommand
now names itself in the error. The context walker excludes `.xerxes/memory/`.

**`hub_auth` envelope.** `params.hub_auth` is the signed envelope of
`security/hubAuthEnvelope.ts`. The daemon verifies, in order: structure and signature
against the pinned key, time window (lifetime at most 5 minutes), method, `params_hash`,
enrollment for the project and workspace id, that the signed `session_id` matches the
targeted session, and nonce replay (bounded LRU). On failure the request is answered
with JSON-RPC error code `-32001` and a message `hub_auth rejected (<reason>): ...`
(reasons: `malformed`, `bad_signature`, `expired`, `not_yet_valid`, `wrong_method`,
`params_mismatch`, `unknown_hub`, `hub_not_enrolled_for_project`,
`hub_not_enrolled_for_workspace`, `replayed_nonce`, `session_mismatch`,
`lifetime_too_long`, `enrollment_unavailable`). It never degrades to an anonymous
human. `permission_response`, `plan_response` and `question_response` bind the signed `session_id` to
the interaction's own session instead of the connection's.

**Scopes per method.** A verified request must hold the scope its method needs, else
the error `hub_auth refused: ...` (code `-32001`):
`turn.submit`/`prompt` → `session.submit`; `turn.steer`/`steer`/`subagent.steer` →
`session.steer`; `turn.cancel`/`cancel`/`subagent.interrupt` → `session.cancel`;
`acp.reconnect` → `session.submit` (reconnects/resumes only the session's existing saved external ACP binding; on Antigravity, Hub-owner human only);
`permission_response` → `permission.respond`; `question_response` → `question.respond`;
`plan_response` → `permission.delegated` for Xerxes only;
`set_model` → `session.configure`; `session.goal` mutations → `goal.write` (a bare
`/goal` or `milestone` read needs `session.read`); reads (`session.open`,
`session.history`, `session.active_list`, `session.list`, `goal.inspect`,
`learning.list`, `lessons.shared.list`, `runtime.status`, `subagent.inspect`, `events.*`) → `session.read`;
`hub.models.catalog`/`hub.models.options`/`hub.model.complete` → `supervisor.model`;
`lessons.shared.apply` → `lessons.sync`.
Everything else (slash and shell routes, permission-mode changes, plugin/provider
management, `goal.decision`, `learning.review`, enrollment) is refused for every hub
principal. A principal of kind `agent` can never use a human-only route
(`permission_response`, `learning.review`) and its claimed scopes are clamped to the
agent ceiling. The one exception is Xerxes Autopilot: an agent may call
`question_response` only when its claims carry `question.delegated` (a non-human-only
scope the Hub signs on a Hub owner's behalf, only for its Xerxes supervisor and only
from a per-dispatch grant; it can never be stored in a Hub grant); without it the route is human-only for
agents. Humans still need `question.respond`. There is no delegated counterpart for
`permission_response`: an agent is refused whatever it claims.

**Redaction for Autopilot.** A hub user without `permission.respond` sees approval and
question cards redacted. An agent holding `question.delegated` sees `question_request`
frames in full (in `pending_interactions`, `events.subscribe` batches and `events.read`
pages) while `approval_request` frames stay redacted; any other agent sees both redacted.
`events.read` applies the narrower of the reader's visibility and the visibility the
subscription was created with.

**Authorship.** The daemon records authorship only from the verified context, never
from params. A `VerifiedHubContext` is
`{ hub_id, workspace_id, principal_kind, principal_id, user_id?, device_id?, hub_owner?, display_name, requested_by?, confirmed_by?, scopes, human_action_id?, request_id, session_id? }`.
`hub_owner: true` is only ever set for a verified `principal_kind: "user"` envelope explicitly signed as the single Hub owner (never for `agent` principals). On Antigravity sessions, the verified Hub owner human may drive the session (`turn.submit`, `turn.steer`, `turn.cancel`, `permission_response`, `question_response`) just like local Desktop input, while non-owner Hub users and automated agents remain refused (`antigravity-local-only`).
User messages and steers it produces carry the provider-omitted transcript field

```ts
xerxes_actor: {
  principal_kind: "user" | "agent", principal_id: string,
  user_id?: string, device_id?: string, display_name: string,
  action_id: string,               // human_action_id when signed, else request_id
  submission_id?: string, interaction_id?: string,
  action_kind: "submit" | "steer" | "continuation" | "permission" | "question",
  recorded_at: string,             // ISO-8601
  requested_by?: string, confirmed_by?: string   // agent principals: attribution only
}
```

and the tool message that a permission/question decision unblocked carries
`xerxes_interaction: [{ interaction_id, kind, decision, decided_by: xerxes_actor, revision, recorded_at, tool_name?, tool_call_id? }]`.
Free-text question answers are never copied into the record. Both fields are
**stripped from every provider request** (`withoutXerxesAnnotations`) and survive save,
reload, compaction archive, fork and export. Turns submitted by an `agent` principal
use `origin: "agent"` (`TurnOrigin` and `HarnessOrigin` gain `agent`): `goal_turn_human`
is `false`, so the human-only guards (goal, lesson, reflection, `learning.review`,
monitor/process/schedule tools) refuse it. `turn_begin` additively carries
`author: { display_name, principal_kind, principal_id, user_id? }` for hub turns.

**Desktop chat voice.** `initialize` advertises `voice_chat_supported: true`.
Only with this capability may Desktop send `turn.submit` with `session_key`,
`submission_id`, plain `text`, and `voice_chat: { session_id, runtime }` where
`runtime` is `xerxes`, `claude-code` or `codex`. This restricts admission to
the already attached chat and runtime, checked again at launch. It grants no
human-input provenance. Hub and Superagent delegation, Antigravity, slash
commands, images, display aliases, personalization and `if_busy` are refused.
Success returns `{ ok: true, duplicate?: true }`. Only `turn-active` permits
waiting for a new turn. `interaction-pending` requires on-screen input and
`voice-unavailable` rejects a stale or unsupported target. No speech is
submitted as a steer or an interaction response.

An explicit voice stop uses `turn.cancel` with that same `session_key` and
`voice_chat: { session_id, runtime }`. The daemon checks the connection,
chat, runtime and active turn before cancellation, including when a card
is pending. It refuses `drop_pending_steers` on this path. An `ok: true`
acknowledges the request without confirming that the runner has exited.
No card response is issued.

**Admission.** `turn.submit` takes optional `if_busy: "refuse" | "steer"` (default
`refuse`, today's behavior, answering `{ ok:false, code:"turn-active" }`). Hub and
`if_busy` callers receive additive result fields:

```ts
{ ok: true, submission_id?, disposition: "started" }                       // idle
{ ok: true, submission_id?, disposition: "queued_steer",
  queue_sequence: number, steer_id: string, turn_id?: string }             // busy + if_busy:"steer"
{ ok: true, ..., duplicate: true }          // repeat of a recorded submission: the recorded outcome
{ ok: false, code: "submission-conflict", error: "submission-conflict" }   // same id, different content
{ ok: false, code: "steer-queue-full", error: "steer-queue-full" }
```

Idempotency is namespaced by session + principal + `submission_id` and stored in
`session.metadata.xerxes_collaboration` (saved with the session). `turn.steer` from a hub
principal takes the same optional `submission_id` and returns `disposition:"live_steer"`
(when an external ACP accepts concurrent live steering), `disposition:"queued_steer"` when
a turn is busy, `"appended"` when idle on a native session (an idle steer never starts
native work), or `"started"` on an idle connected external ACP session **only** when the
human caller also holds the `session.submit` scope.

**Durable steer queue.** Queued steers are a FIFO whose order (`queue_sequence`) the
daemon assigns, persisted in `session.metadata.xerxes_collaboration` so they survive a
daemon restart (images are not persisted; a recovered steer keeps its text). On native
Xerxes sessions they are applied at the next provider/tool boundary and rendered to the
model as `[steer from <display_name>]` (legacy unattributed steers keep `[steer from user]`).
On external ACP sessions (Antigravity, Claude Code, Codex, custom ACP), `turn.steer` uses
the same live-steer and queued continuation path as local Desktop input and forwards the
caller's verbatim text without `[steer from <display_name>]` wrapping or `@file` rewriting.
If the turn settles first, ONE serialized continuation runs with the waiting steers
(non-human if any author is an agent). An explicit `turn.cancel` marks the remaining
queued steers `cancelled` instead of restarting work, and adds
`cancelled_steers: number` to its result.

**Event `steer_status`** (journaled through the normal choke point and broadcast to
the session's observers):
`{ session_id, steer_id, submission_id?, status: "queued" | "applied" | "cancelled", queue_sequence, author: { display_name, principal_kind, principal_id, user_id? }, turn_id?, reason? }`.

**Interaction arbitration.** `permission_response` and `question_response` accept
optional `interaction_revision` (an integer; a pending card is revision `1`, a resolved
one `2`). The first answer wins atomically. A later answer from a hub principal (or a
caller that sent `interaction_revision`) gets

```ts
{ ok: false, code: "interaction-already-resolved", error: "interaction-already-resolved",
  resolution: { interaction_id, kind, decided_by: string, decision, interaction_revision,
                recorded_at, actor?: { display_name, principal_kind, principal_id, user_id? } } }
```

and a stale `interaction_revision` gets `code:"interaction-revision-mismatch"`. Legacy
callers keep the plain `{ ok:false }`. For hub answers, `approval_response` and
`question_response` additively carry `decision`, `resolved_by`, `decided_by` and
`interaction_revision`, so every observer sees who decided what.

**Viewer redaction.** A principal without `permission.respond` receives pending
`approval_request` / `question_request` frames (in `events.subscribe` / `events.read`
pages, `event_batch` and `pending_interactions`) in a redacted form,
`{ id, request_id?, tool_call_id?, session_id?, redacted: true, interaction_revision: 1 }`
(questions add `questions: []`): they can see something is pending but never the command,
inputs or question text.

The Hub's own metadata lane subscribes as a trusted local client (no `hub_auth`) with
`detail: "conversation"`, so it receives these frames in full, plus `text_part` /
`think_part` deltas and `subagent_event`s. The Hub then applies the same redaction per
phone recipient and per task (see `docs/hub-protocol.md`, "Interaction visibility per
recipient") and merges text/thinking deltas before journaling them.

**Shared sessions.** The first hub participant of a session is its owner (or the local
human when the session already had a conversation); any other participant marks the
session `shared`, permanently. In a shared session the remembered `ALWAYS` approvals of
`security/approvals.ts` never authorize a call (neither grants nor denials) and an
"always" answer is remembered only for that session; once/session grants made inside the
session are still honored.

### Per-task model usage (additive v35)

`session.usage` and the `session` object of `usage.report` carry which models
the task used, from the daemon's usage ledger (absent when the daemon keeps
none):

- `models[]`: one row per model, profile and role, most tokens first:
  `model`, `profile?`, `role?` (`worker`, `advisor` or `subagent`), `local`
  (true on this machine, false in the cloud, null when the profile is unknown
  or deleted), `calls`, `input_tokens`, `output_tokens`, `cache_read_tokens`,
  `cache_write_tokens`, `bytes_sent?` (measured for advisor calls), `cost_usd?`
  (only when a published price exists) and `cost_basis?`.
- `advisor`: `{ profile, max_calls, max_usd }`, the advisor's per-task limits
  as the runtime loaded them, present when an advisor is configured.

A subagent's rounds count toward the task that started it. Rounds recorded
before this field existed belong to no task and appear only in the machine
totals. Clients compute shares by tokens processed (input, output and cache).

### Run modes and local setup (additive v35)

Private, Hybrid and Cloud are combinations of existing settings, so these methods
add no new runtime state. A daemon started without the host ports answers each
with `{ ok: false, code: "unsupported" }`.

- `run_mode.get` `{}` → `{ ok, mode, worker, local_only, restart_pending,
  locked_by }`. `mode` is `private` (local main profile, fully local mode on),
  `hybrid` (cloud main profile leading, `data_boundary: hybrid`) or `cloud` (cloud
  main profile), and null until a main profile is chosen or when the settings
  match no mode. `worker` is the main profile `{ profile, model, local }`.
  `restart_pending` says the saved settings differ from the ones the daemon started
  with; `locked_by` lists environment variables that override them.
- `run_mode.set` `{ mode, worker_profile? }` → the same fields plus
  `restart_required`. Without `worker_profile` it keeps the current main profile
  when it fits the mode, else uses `bonsai-local` for Private; Hybrid and Cloud
  need a cloud profile. Private and Hybrid need `bonsai-local`. Refusals carry a
  `code`: `needs_local_setup`, `needs_cloud_profile`, `wrong_location`,
  `unknown_profile`, `invalid_request` or `worker_not_selected`. The main profile is
  selected as by `provider_select` (emitting `InitDone`); the settings are written to
  the `runtime` section of `daemon/config.json`, and the Agent intelligence tiers
  are saved as `agent.settings.save` would (all on local-model in Private; light and
  balanced on local-model with `reasoning_effort: off` and smart on the lead in Hybrid;
  none in Cloud).
- `local.status` `{}` → `{ ok, status, job }`: `xerxes local doctor --json` as one
  shape, `status: { ready, engine: { name, label, found, version, new_enough },
  model: { id, label, bytes, downloaded }, server: { running, port, context_length },
  memory_bytes, blocker }`, and the current or last setup job.
- `local.setup` `{ then_mode?, then_worker_profile? }` → `{ ok, job }` at once; the
  setup itself runs `xerxes local setup --json` in the daemon. `then_mode` (`private`
  or `hybrid`) is applied as `run_mode.set` when it succeeds. `then_worker_profile`,
  with `then_mode: "hybrid"` only, is the cloud lead picked before local-model existed; it
  is applied as that `run_mode.set`'s `worker_profile`. An unknown profile returns
  `unknown_profile`, a local one `wrong_location`. A second request while one runs
  returns `{ ok: false, code: "busy", job }`.
- `local.setup.cancel` `{}` → `{ ok, cancelled }`.

`local_setup` (event, broadcast) `{ job }` reports every change to the job:
`{ id, state, step, started_at }` with `percent` while `running`, and
`finished_at` once `done` (with `result`), `failed` (with `error: { code,
message }`) or `cancelled`.

`provider_list` adds `active_chosen` (false while only the built-in Claude Code
fallback is active, which nothing runs on) and a per-profile `local` flag (data
trust local: a Private or Hybrid worker).

### Xerxes Immortals (additive v35)

Session-scoped multi-agent coordination over a durable shared message board. Each
method accepts `{ session_id?, session_key? }` and bypasses the foreground turn
queue so UI clients can inspect, post to, or control Immortals while coordinator
and worker turns execute in flight. (Wire method names `swarm.*` and event name
`swarm_event` are preserved for backwards compatibility.)

- `swarm.status` `{ session_id?, session_key? }` → `SwarmStatusSnapshot`
  (`{ active, session_id, title, board: "local", open_board, head, overview,
  channels, members }`).
- `swarm.board` `{ session_id?, session_key?, since?, limit?, seqs?, channel? }`
  → `{ head, messages }`, chronological `SwarmBoardMessage` records (`{ seq,
  agent, channel, text, mentions, channel_mentions, broadcast, time }`).
- `swarm.add` `{ session_id?, session_key?, project_dir?, name, brief,
  workspace?, model? }` → `{ ok: true, status: "added", session_id, added,
  brief_seqs, channel, head, note }`. Activates the target native session's
  Immortals Swarm coordinator if needed and spawns a named worker (`workspace`
  in `"inherit" | "share" | "branch"`). Refused on external ACP / Antigravity
  sessions.
- `swarm.post` `{ session_id?, session_key?, text, channel?, as_feedback? }` →
  `{ status: "posted", seq, channel }`. When `as_feedback: true`, the daemon
  formats the post as `@narrator user feedback: <sanitized text>` (stripping `@`
  prefixes before roster/group names so workers are not woken directly).
- `swarm.kill` `{ session_id?, session_key?, name }` → `{ status: "killed",
  killed: string[] }`. Accepts a member name, sharded group base name, or `"all"`.
- `swarm.model` `{ session_id?, session_key?, name?, model?, reason? }` → `{ status:
  "switched", name, model }`. Switches a `waiting` or `stopped` member (or the
  coordinator) onto `model` while preserving its conversation history.
- `swarm.inspect` `{ session_id?, session_key?, name, limit? }` →
  `SwarmMemberInspectResult` (`{ session_id, member, conversation_id, activity,
  messages, total_messages }`). Read-only bounded snapshot of a member's live
  tool/stream activity and conversation turns.
- `swarm.activate` `{ session_id?, session_key?, enabled? }` → `{ ok: true,
  active, prompt_overlay }`. Enables or disables `immortals-coordinator` guidance for
  the target session prior to submitting `/immortals <task>` (legacy alias `/swarm <task>`).

`swarm_event` (event, broadcast) `{ session_id, kind, head, status?, message? }`
streams roster, channel, overview, and board updates live to attached clients.

### Ephemeral Side Question (additive v35)

Read-only, concurrent side-thread Q&A (`/btw` / `/side`) over a snapshot of the
session's conversation history. Bypasses the foreground turn queue so side
questions can run while a main turn or swarm is active without interrupting it
or mutating persisted session messages.

- `session.side_question` `{ session_id?: string, session_key?: string, request_id?: string, question: string, model?: string, history?: Array<{ role: "user" | "assistant"; content: string }> }`
  → `{ ok: boolean, request_id: string, session_id: string, question: string, answer: string, model: string, error?: string }`.
  Passing optional `model` selects an alternate model/profile solely for this
  side question without changing the foreground session's model. `/btw --model <id> <question>`
  (and `-m <id>`) parses the same override.

`btw_event` (event, broadcast) `{ session_id, request_id, kind: "begin" | "delta" | "tool" | "end" | "error", question?, delta?, answer?, model?, error?, tool?: { name: string, target?: string, status: "running" | "done" | "error" } }`
streams live ephemeral answer deltas and read-only tool badges to attached
clients without entering the foreground transcript.

### Desktop agent usage

`usage.acp` takes `agent_id` and an optional `refresh`. It returns
`{ok, plan}`. A plan uses the profile shape from `usage.report`, with
provider-reported windows, percentages used and optional reset times.
Only built-in companion readers are eligible. Unknown or custom commands
return a null plan. Codex and Claude Code use their CLI sign-ins separately
from named Xerxes accounts. Antigravity reads plan limits from the installed
`agy usage --json` in an empty working directory with the CLI's own sign-in.
Checks share a five-minute cache on the daemon host. A manual refresh or
successful login bypasses the cache. A failed quota request is independent
of authentication. Only a separate `agy login --status` result can set
`loginStatus` to `signed_in` or `signed_out`. The client offers sign-in only
for a confirmed signed-out CLI without a connected Antigravity session.
The daemon rejects Hub requests for agent plan limits.

`session.usage` can include `acp_usage` for the connected agent. Optional
`input`, `output`, `total`, `cached`, `cache_write` and `reasoning` count
tokens reported by the agent. The latest `context_used` and `context_max`
describe the conversation window. The optional `cost` carries an amount
and currency. Omitted values are unknown. Session tokens do not determine
subscription limits.

### External ACP Agents (additive v35)

Session-scoped external agent bridge supporting **Claude Code** (native ACP
bridge or official `claude` CLI `stream-json`), **Google Antigravity**
(`antigravity-acp`, `agy acp`, or `antigravity acp`), **OpenAI Codex**
(`codex-acp` / `@agentclientprotocol/codex-acp`, `XERXES_CODEX_ACP_CMD`, or
official `codex exec --json` / `codex exec resume`), and custom stdio ACP
agents (`~/.xerxes/acp-agents.json` or explicit command). All read-only and
lifecycle ACP RPCs bypass the foreground turn queue (`acp.agents`,
`acp.catalog`, `acp.sessions`, and `acp.importable_sessions` are read-only;
`acp.import_session` runs serialized).

Codex discovery checks `XERXES_CODEX_ACP_CMD`, the installed ACP binaries,
then the Codex adapter in Zed's user registry on macOS and Linux before
falling back to `codex exec --json`. Explicit custom agent entries still
override discovery. Automatically discovered adapters use the installed
Codex CLI for their model list and execution when available. An explicit
`CODEX_PATH` wins. On macOS, if the GUI path omits `~/.local/bin`, its standalone
Codex takes precedence over a system Homebrew copy. Without a local CLI the
adapter keeps its bundled default. When Codex echoes an unlisted configured
model alongside a separate live model/effort catalog, the ACP binding reports
`current_model_unavailable: true`. Sending waits for a valid selection.
A model without adjustable reasoning is not by itself unavailable.
The Codex adapter receives ACP v1 requests, including
during authentication. Model, reasoning effort and permission choices come
from the adapter. Reconnecting a CLI thread translates its saved mode and
effort to the advertised options. A rejected mode stops the connection.
Codex side questions select read-only mode in a separate session before
prompting, including when that session is a fork of a writable conversation.
Both transports accept validated turn images. The CLI uses private temporary
files for `--image` on new and resumed turns and removes them after the turn.

- `acp.agents` `{ session_id?, session_key?, include_models? }` → `{ ok: true, agents: AcpExternalAgentInfo[], active: AcpSessionBinding | null }`.
  With `include_models: true`, a local client may receive a built-in ACP agent's
  optional `models: { id: string, name: string }[]` from its latest loaded binding
  in the same workspace. These are display hints. Connecting still determines
  the available models. Listing never starts a session or changes the selection.
- `acp.catalog` `{ session_id?, session_key? }`
  → `{ ok: true, connected: boolean, binding?: AcpSessionBinding, commands: AcpAvailableCommand[], skills: AcpDiscoveredSkill[], capabilities?: AcpRuntimeCapabilities, config_options: AcpConfigOption[] }`.
  Returns the connected external ACP runtime's automatically discovered slash
  commands (`kind !== "skill"`), classified runtime-native skills
  (`discovered_skills`), full `capabilities` (`prompt`, `session`, `mcp`,
  `auth_methods`, `meta`), and all advertised `config_options` — strictly
  isolated from Xerxes's native bundled skills and daemon commands. Returns
  `connected: false` with empty arrays when native Xerxes is active.
- `acp.connect` `{ session_id?, session_key?, agent_id, cwd?, command?, args?, mode_id?, resume_session_id?, fresh? }`
  → `{ ok: true, binding: AcpSessionBinding }` or `{ ok: false, error: string, code?: "project-missing", install_hint?: string }`.
  `project-missing` means the folder to start in is gone, not the agent (see `workspace.relocate`).
  Passing `agent_id: "xerxes"` disconnects any active external agent and
  returns the native Xerxes binding. When `resume_session_id` is supplied (or a
  reopened session's `session.metadata.acp_binding` matches `agent_id` + `cwd`
  unless `fresh: true`), stdio ACP agents advertising `sessionCapabilities.resume`
  reattach via zero-replay `session/resume` before falling back to
  `session/load` → `session/new`, and automatically restore the persisted or
  requested `mode_id` (`auto`, `turbo`, `accept-edits`, `plan`) if the agent
  resets mode to `default` on resume. On stdio ACP agents, `initialize` populates
  `agent_version`, `agent_title`, and structured `capabilities`, while
  `session/new` / `session/resume` and `available_commands_update` populate
  `current_model`, `current_model_name`, `models`, `current_mode`,
  `current_mode_name`, `modes` (augmented with host-enforced `turbo` right after
  `auto` when the agent advertises modes without a native unrestricted mode),
  `model_config_id`, `mode_config_id`,
  `config_options` (all select/boolean/string options), `thought_level`,
  `thought_levels`, `thought_level_config_id`, `available_commands` (including
  `input_hint`, `kind`, `source`), and `discovered_skills` onto `binding`.
- `acp.disconnect` `{ session_id?, session_key? }` → `{ ok: true, disconnected: boolean, binding: null }`.
- `acp.reconnect` `{ session_id?, session_key? }` → reconnects/resumes the session's existing saved external ACP binding (no arbitrary command/args parameters; Hub-owner human only on Antigravity) → `{ ok: true, connected: true, agent_id, name, binding }` or `{ ok: false, error }`.
  Calls `session/close` (short timeout) when advertised before tearing down the
  external subprocess.
- `acp.cancel` `{ session_id?, session_key? }` → `{ ok: true, cancelled: boolean }`.
- `acp.set_model` `{ session_id?, session_key?, model_id }`
  → `{ ok: true, binding: AcpSessionBinding }` or `{ ok: false, error: string }`.
  Switches the connected external ACP agent's active model (using
  `session/set_config_option` / `session/set_model` fallback for stdio ACP, or
  `--model` for Claude Code `stream-json`), refreshes dynamic `config_options`
  and `thought_levels`, persists `session.metadata.acp_binding`, and broadcasts
  `acp_status`.
- `acp.set_mode` `{ session_id?, session_key?, mode_id }`
  → `{ ok: true, binding: AcpSessionBinding }` or `{ ok: false, error: string }`.
  Switches the connected external ACP agent's active mode (preferring
  `session/set_config_option` when a `mode` config option exists, with
  `session/set_mode` fallback), persists `session.metadata.acp_binding`, and
  broadcasts `acp_status`. Selecting `turbo` on an agent without native `turbo`
  switches the underlying ACP session to `auto` (or the nearest permissive
  native mode), selects one-time grants for ordinary tool permissions when available, and
  preserves `turbo` across agent `current_mode_update` / `config_option_update`
  frames until the user explicitly selects another mode. Questions, including
  `interaction_*` choices, and plan reviews still require an explicit decision.
  An empty ACP form asks for confirmation. A URL consent response must use the
  `url_consent` field. An agent completion event can only finish a URL request.
- `acp.set_config_option` `{ session_id?, session_key?, config_id, value }`
  → `{ ok: true, binding: AcpSessionBinding }` or `{ ok: false, error: string }`.
  Updates any ACP config option (select, boolean, or string — such as
  `thought_level`, `model`, `mode`, or agent-defined options) via
  `session/set_config_option`, refreshes dynamic `config_options`
  and `thought_levels`, persists `session.metadata.acp_binding`, and broadcasts
  `acp_status`.
- `acp.authenticate` `{ session_id?, session_key?, agent_id?, cwd?, method_id | id }`
  → `{ ok: true, mode: "agent" }` or `{ ok: true, mode: "terminal", command, args, env, label }` or `{ ok: false, error: string }`.
  Runs the ACP `authenticate` handshake for an advertised `authMethod` (or
  returns the terminal auth launch specification when the method is a terminal
  login flow such as `agy acp --login`).
- `acp.login` `{ action: "start" | "status" | "submit" | "cancel", login_id?, code?, agent_id?, cwd?, session_id?, session_key? }`
  → `{ ok, login_id, phase, needs_code, authorization_url?, error? }`.
  Drives the official interactive `agy acp --login` flow directly on the daemon
  host (local or remote SSH): captures the Google OAuth URL from stdout/stderr,
  accepts the user's pasted authorization code on stdin when headless, and
  reports completion without reading or transferring external OAuth tokens.
- `acp.sessions` `{ session_id?, session_key?, cursor?, cwd? }`
  → `{ ok: true, sessions: AcpListedSession[], next_cursor?: string }` or `{ ok: false, error: string }`.
  Lists resumable external ACP sessions via `session/list` when advertised by
  the connected agent.
- `acp.importable_sessions` `{ runtime?, cwd?, all_projects?, query?, limit? }`
  → `{ ok: true, cwd, sessions: ExternalImportableSession[], runtimes: Array<{ id, name, provider, available, count }> }`.
  Strictly read-only discovery of importable chat histories across external
  runtimes (Antigravity brain logs, Claude Code project transcripts, Codex
  SQLite/rollout transcripts, plus live ACP `session/list` when connected).
- `acp.import_session` `{ runtime_id, external_session_id, cwd?, title?, connect?, source?, command? }`
  → `{ ok: true, session_id, session_key, title, cwd, imported_messages, imported_turns, connected, warning?, session }` or `{ ok: false, error: string }`.
  Creates a fresh Xerxes session hydrated with the full chronological transcript
  from the chosen external runtime (via ACP `session/load` replay or read-only
  transcript import), pins `session.metadata.acp_binding` to that runtime and
  `external_session_id`, and optionally connects the live external runtime.
- `acp.fork` `{ session_id?, session_key?, cwd? }`
  → `{ ok: true, binding: AcpSessionBinding }` or `{ ok: false, error: string }`.
  Forks the connected external ACP session via `session/fork`, updates
  `session.metadata.acp_binding`, and broadcasts `acp_status`.

`acp_status` (event, broadcast) `{ session_id, binding: AcpSessionBinding | null, agents?: AcpExternalAgentInfo[] }`
notifies attached clients whenever a session switches between native Xerxes and
an external ACP runtime, receives `available_commands_update` or
`config_option_update`, updates its active external model/mode/thinking/config
options, or loses an unexpected external subprocess exit (`binding.connected: false`
with actionable `binding.error`). Session payloads (`initialize`, `session.open`,
`session.status`, `session.active_list`) carry live `acp_binding` when connected
and `saved_acp_binding` (`connected: false`) when a reopened session has a
persisted binding available for reconnect/resume.
When a session has a connected external ACP binding:
- `complete` enforces strict runtime isolation, returning only the connected
  ACP runtime's discovered commands and skills plus minimal non-colliding host
  controls (`/acp`, and `/new`, `/clear`, `/export` when not shadowed) — never
  Xerxes's native daemon commands or bundled skills.
- `slash` routes any `/<name>` matching the connected ACP runtime's
  `available_commands` or `discovered_skills` directly to the external ACP agent
  (keeping `/acp ...` on the Xerxes host) and never falls through to Xerxes's
  native skill registry. Disconnecting restores full native Xerxes completions
  and slash routing immediately.
- Ordinary `turn.submit` / `prompt` calls route transparently through the bridge
  (even without a configured native Xerxes LLM provider), supporting multimodal
  images, `@file` resources, mid-turn `turn.steer` follow-ups, rich
  `approval_request` frames (`inputs`, `cwd`, `diff`, `options`, accurate
  `allow_permanent`), structured `diff` + `locations` on `tool_call`/`tool_result`,
  live `usage_update` context telemetry, `session_info_update` titles, and `plan`
  todo snapshots, while persisting the completed exchange (`messages`,
  `tool_executions`, and `thinking_content`) onto the session transcript.
