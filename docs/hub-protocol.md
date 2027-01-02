# Xerxes Hub protocol (v1)

The Hub is a separate always-on process (`xerxes hub`) that aggregates every
workspace (the local daemon and remote runtimes over SSH) and serves phones and
the desktop supervisor tab. Its protocol is versioned on its own and is **not**
a passthrough of daemon protocol v35. Source of truth:
`xerxes/src/hub/protocol.ts`, `xerxes/src/hub/cursor.ts`,
`xerxes/src/security/principal.ts`, `xerxes/src/hub/supervisor/schemas.ts`,
`xerxes/src/client/bridge.ts`.

## Frames

Every frame is one JSON object with `v: 1`.

| Direction | Shape |
|---|---|
| client → Hub | `{v, kind:"request", id, method, params}` |
| Hub → client | `{v, kind:"response", id, ok:true, result}` or `{v, kind:"response", id, ok:false, error:{code, message}}` |
| Hub → client | `{v, kind:"event", type, payload}` |

- `id` is a non-empty string of at most 200 characters.
- `method` must be one of `HUB_METHODS`; anything else (including daemon method
  names) is refused with `invalid_request`.
- Frames over 1 MiB are refused in both directions (`frame_too_large`). Batches
  and pages target 256 KiB.
- Error codes: `unauthorized`, `forbidden`, `not_found`, `invalid_request`,
  `frame_too_large`, `unavailable`, `conflict`, `submission_conflict`,
  `interaction_already_resolved`, `gap`, `rate_limited`, `unsupported`,
  `unconfigured`, `internal`.

## On-phone voice models

These HTTP routes use the same signed-in cookie session as the identity API;
an absent, expired or revoked session returns **401**. They are independent of
the provider-backed voice WebSocket and need no voice provider credentials.
Normal Xerxes replies persist and emit `causal_message_id` in
`supervisor.thread_event.message`, naming the exact user message that queued the
turn (also when another person speaks in the shared thread). Hub-started wake
replies do not claim to answer an earlier user message.

`supervisor.thread.open` and activity updates on `supervisor.thread_event`
include `working_since`, the current turn's start in Unix milliseconds or
`null` when idle. Each thread keeps its own start across reconnects. Queueing
another message does not change it. Older hosts may omit this field.

- `GET|HEAD /voice-models/<repo>/resolve/<revision|main>/<path>` serves only files
  in `src/client/voiceModelManifest.ts`. URL-decoded paths are checked against
  that exact allowlist; traversal, backslashes, unknown revisions and unknown
  files return **404**. `main` is only an alias for the pinned revision: the
  upstream fetch always uses the exact commit, never the moving branch.
- **200** has exact verified bytes, `Content-Length`, `Content-Type:
  application/json` for `.json` (otherwise `application/octet-stream`),
  `Cache-Control: private, max-age=31536000, immutable`, `ETag: "<sha256>"`,
  and `X-Content-Type-Options: nosniff`. `HEAD` has the same headers and no body.
  A matching `If-None-Match` returns **304**, after authentication and verification.
- Disabled downloads/serving (`XERXES_HUB_VOICE_MODELS=off`), storage errors,
  timeouts or failed upstream verification return **503**:
  `{ "error": "voice_models_unavailable", "reason": "<public-safe reason>" }`.
  Reasons contain neither filesystem paths nor upstream URLs.
- `GET /api/hub/v1/voice/models` returns:

```json
{
  "enabled": true,
  "tiers": {
    "standard": { "bytes": 0, "ready": false },
    "light": { "bytes": 0, "ready": false }
  },
  "models": {
    "vad": { "bytes": 0, "ready": false },
    "tts": { "bytes": 0, "ready": false }
  }
}
```

Here `bytes` is the actual sum of the pinned file sizes (zero above is a shape
placeholder). `ready` means every file is on disk with the expected size. Status
never hashes or downloads; serving verifies SHA-256 once per process, and again
when cached file metadata changes. Status remains available with `enabled:false`
when model serving is disabled.

The Hub downloads through a bounded native streaming cache: two downloads at
once, five minutes per file **including time waiting for a slot**, size checked
while reading, SHA-256 checked before atomic publication. Requests for the same
file share a download. Native `Bun.file` responses are stat-checked inside cache
admission, with one retry if the file disappears before that check. Only an
authenticated, manifest-resolved file GET/HEAD disables the HTTP idle timeout;
the status endpoint and rejected requests keep the default timeout. Download
errors are reported with sanitized causes (for example `upstream status 503`,
`size exceeded`, `hash mismatch`), never raw upstream or filesystem errors. HTTPS is
required for the origin, optional mirror (`XERXES_HUB_VOICE_MODELS_URL`) and every
redirect. The phone never fetches models from a third-party origin.

### Speech recognition

`/api/hub/v1/voice/transcribe` turns one recording into text with Built-In ASR on the Hub's Mac.
Only the signed-in Hub owner can use it, and the relay refuses this path.

- `GET` returns `{ "available": true }`, or `{ "available": false, "message": "<reason>" }` when
  this Hub has no speech engine.
- `POST` takes up to 30 seconds (960,000 bytes) of 16 kHz mono signed 16-bit little-endian audio as
  `Content-Type: audio/pcm`, with an allowed `Origin` and `X-Xerxes-CSRF`. It returns
  `{ "text": "..." }`, which is empty when nothing was heard. The language is detected automatically.
- Errors are `{ "error": "<code>", "message": "<text for the owner>" }`: **400** `invalid_audio`,
  **401** `unauthorized`, **403** `forbidden` or `origin_not_allowed`, **413** `recording_too_long`,
  **415** `unsupported_audio`, **422** `speech_language`, **429** `rate_limited` (60 recordings a
  minute), **500** `speech_failed`, **503** `speech_unavailable` or `speech_busy` (two at once), and
  **504** `speech_timeout`.

Audio and recognized text stay in memory and are never logged.

The PWA response headers include `script-src 'self' 'wasm-unsafe-eval'`,
`worker-src 'self'` and `Permissions-Policy: microphone=(self)`. `connect-src`
stays same-origin plus the configured WebSocket origins. COOP stays `same-origin`;
COEP is not added (the phone uses single-threaded ONNX WebAssembly).

CLI equivalents, usable while the Hub is stopped:
`xerxes hub voice-models fetch [--tier standard|light|all] [--json]` (default
`standard`) and `xerxes hub voice-models status [--json]`. Fetch JSON adds
`{ok:true,tier,files}` to the status shape; a failed fetch returns the safe error
object above and a nonzero exit code. JSON stdout contains one object and fetch
progress goes only to stderr.

## Actors

The actor of every request is derived from the authenticated connection, never
from request parameters. Events carry `actor` (`HubActor`): principal kind
(`user` or `agent`), id, display name, device, and for agent actions
`requested_by` / `confirmed_by`, which are attribution only.

## Events and cursors

A `HubEvent` has `event_id`, `sequence`, opaque `cursor`, `workspace_id`,
optional `session_id`, `type`, `payload`, `occurred_at`, optional `actor`.

- Delivery is **at-least-once**. Clients dedupe by `event_id` and sequence
  (`EventCursorTracker`) and acknowledge only after applying an event.
- A cursor is bound to one Hub stream and one subscription scope (the sorted
  set of workspace and session ids). A cursor from a replaced stream yields a
  `hub.stream_gap` with reason `stream_replaced`; a cursor from another scope is
  refused.
- A sequence jump is a gap: the client resnapshots instead of guessing.
- `hub.stream_gap.reason`: `retention`, `stream_replaced`,
  `journal_unavailable`, `scope_changed`.

## Task history

`hub.history {workspace_id, session_id, limit?, before?}` requires `session.read`
and returns `{session_id, history:{actions, before, has_more, total_actions}}`.
`limit` is an integer from **1 to 40** (default 10). The Hub may halve the page
until it fits the 256 KiB frame target; even a single oversized action fails
with `frame_too_large`. Actions are chronological (newest last): one message /
reasoning entry or one tool call/result pair. `history.before` is an opaque,
exclusive cursor for the next older page; stop when `has_more` is false.

The phone opens with the latest 30 actions and follows only events after a
scoped live watermark, not the journal's entire replay. Near-top scrolling
prepends older pages with a visible-message scroll anchor and a fallback button.
The Hub subscribes to its daemons with `detail: "conversation"`, so the journal
and live batches carry `text_part {text}` and `think_part {think}`. Other
spellings (`thinking_part`, `text_delta`, `thinking_delta`) are normalized to
those two types before storage. The Hub
merges consecutive deltas of one session (same type and fields) for up to
150 ms, or 16 000 characters, into ONE stored event that carries the last
delta's sequence and cursor; any other event of the lane flushes the buffer
first, so upstream order is kept. Buffered deltas are never committed: after a
dropped connection the daemon replays them from the committed cursor. A merged
delta refreshes its task's projection timestamps at most once every 5 s; every
other event projects as before.
`subagent_event {agent_id, agent_name, title, …, event:{type, payload}}` is
forwarded as the daemon emits it. A subagent's nested `tool_call` also carries
`arguments_full` (the exact JSON input, clipped to 8000 characters at the
source), its `tool_result` carries `result_full` (clipped to 16 000), and its
`text_part` carries `text_full` (the whole burst, clipped to 8000). The older
`arguments`, `return_value` and `text` fields remain short previews.

An event larger than the read budget is read as a stub
`{truncated:true, original_bytes, id?, request_id?, tool_call_id?, session_id?, job_id?, event_type?}`.
For a question or permission request the stub also has `redacted:true` and
`details_hidden:true` (and `questions: []`), so it still becomes a pending card
and a large resolution still clears one. A `cron_event` stub keeps its nested
event's ids under `payload`. The phone still refetches latest history after
`turn_end` and coalesces tool activity into a refresh every four seconds while
work continues.

The latest page (no `before`) also carries `pending_interactions: [{type,
payload}]` (the questions and permission requests the task waits on, rebuilt
from the Hub journal; at most 20, newest kept within 64 KiB) and
`pending_complete: boolean`. It is true when the scan reached the journal
watermark and covers everything that may still wait: it saw a `turn_begin` or
`turn_end` of the task (both settle older cards), or it started at the
beginning of the journal, and no card was dropped for size. If the scan runs out
of page budget before reaching the watermark, no cards are returned
(`pending_interactions: []`, `pending_complete: false`), because they may
already be resolved; the next look continues the scan. Requests wrapped in a
`cron_event` count as well. The index keeps at most 8 MiB of cards in total
(one task at most a quarter of that), evicting the least recently viewed task
first. A `hub.snapshot` session that needs a person carries the same
`pending_interactions` (at most 5, 16 KiB).

### Interaction visibility per recipient

The Hub's daemon lane is a trusted local client, so the journal holds question
and permission requests in full. The Hub redacts them per recipient and per
task in live batches, `hub.events.read`, history and snapshot:

| Recipient holds on the task | Sees |
| --- | --- |
| `permission.respond` (owner, operator) | everything: question text and options, permission tool name, description, command, inputs |
| `question.respond` or `question.delegated` | questions in full; permission requests redacted |
| neither (viewer, agent) | `{id, request_id?, tool_call_id?, session_id?, redacted:true, interaction_revision}`; questions as `questions: []` |

A request wrapped in a `cron_event` (`{job_id, event_type, payload}`) is redacted
the same way: the wrapper stays and its inner `payload` is redacted.

## Agents

Both methods require `session.read` on the task and refuse unknown keys.

- `agents.list {workspace_id, session_id}` -> `{agents:[AgentRow], truncated?:true}`.
  `AgentRow = {id, name, title, status, model?, started_at?, updated_at?, tool_calls?, summary?, error?}`,
  built from the daemon's `subagent_snapshots` of the live session; `status` is
  the daemon's string (`running`, `completed`, `failed`, `cancelled`,
  `interrupted`, `queued`, …). An inactive or unknown session is `not_found`.
- `agents.inspect {workspace_id, session_id, agent_id, limit?}` (`limit` 1–200,
  default 60) -> `{agent: AgentRow, steps:[AgentStep], truncated}`.
  `AgentStep = {kind:'text'|'thinking'|'tool'|'notice', text?, name?, args?, output?, state?:'working'|'done'|'error'}`.
  Steps come from the agent's `subagent_event`s in the Hub journal (newest
  20 000 events): a tool call and its result are one step (`args` clipped to
  8000 characters, `output` to 16 000), consecutive text/thinking merges.
  Steps use `arguments_full`, `result_full` and `text_full` when the daemon sends
  them; older daemons only send previews, which are used as they are. The
  daemon's `subagent.inspect` adds the task prompt as the first notice and the
  agent's final output when the journal lacks it. The newest `limit` steps are
  returned; the Hub drops older steps until the frame fits 256 KiB. `truncated`
  is true when steps were dropped or the journal window did not reach the
  agent's start. An agent the task does not have is `not_found`. History action
IDs replace overlapping windows; tool call IDs reconcile covered live steps.
Uncovered newer live steps remain after history, and the view keeps at most 400
blocks, dropping oldest blocks. Consecutive tools share one collapsed group.
For a task already waiting on a person, a separate background metadata-only
replay recovers pending questions/approvals, without replaying any conversation
or tool blocks into the view; live resolutions take precedence.

## Task options & workspace diff

Both methods require `session.read` on the task and refuse unknown keys.

- `hub.task.options {workspace_id, session_id}` -> `{models, efforts, modes, effort_note?, effective, acp?}`.
  Returns the live selectable models, reasoning efforts, and modes for the task (either from its live/saved external ACP binding — Antigravity, Claude Code, Codex, custom ACP — or from the native daemon's `fetch_models` and `reasoning_levels`), along with current effective settings.
- `hub.workspace.diff {workspace_id, session_id, path?}` -> `{kind:'clean'}` | `{kind:'error', message}` | `{kind:'ok', diff:{files, insertions, deletions, lines, truncated, untracked, untracked_truncated}}`.
  Returns the task workspace's bounded git diff, shrinking `lines` if needed so it always fits inside the normal frame budget.

## Commands

`hub.command {workspace_id, session_id?, command_id, action, args, expected_revision?}`
runs one allowlisted action (`HUB_COMMAND_ACTIONS`: `session.open`, `turn.submit`, `turn.steer`, `turn.cancel`, `permission.respond`, `question.respond`, `question.answer`, `permission.answer`, `goal.set`, `model.set`, `effort.set`, `mode.set`, `subagent.message`, `subagent.interrupt`, `session.title`, `session.delete`, `acp.reconnect`). `mode.set` and `session.delete` are human-only on the daemon verifier (refused for agent principals). `command_id` is the
idempotency key: repeating it returns the recorded outcome. The result `state`
is `accepted`, `rejected`, `pending_confirmation` (supervisor intents), or
`unknown` when the outcome could not be established (for example SSH dropped
mid-call). `unknown` is resolved with `hub.command.status`, never by replaying.

## Scopes and roles

| Role | Scopes |
|---|---|
| viewer | `session.read`, `usage.read`, `presence.read` |
| steer | viewer + `session.steer` |
| operator | steer + `session.submit`, `session.cancel`, `session.configure`, `goal.write`, `permission.respond`, `question.respond` |
| owner | operator + `grants.manage`, `approvals.manage`, `devices.manage`, `supervisor.model`, `question.delegated`, `lessons.sync`, `permission.delegated` |

`supervisor.model` lets a principal run one model completion on a daemon's own
provider profiles (`hub.model.complete`). An agent principal may hold it; the Hub
signs the supervisor's calls with exactly this one scope.

`question.delegated` (Xerxes Autopilot) lets an agent answer a task's pending
QUESTION on the Hub owner's behalf through the `hub.command` action
`question.answer` (daemon method `question_response`, same arguments as
`question.respond`). It is in the agent ceiling and is not human-only.
`question.answer` is refused for user principals (people use `question.respond`).

`permission.delegated` lets the owner's Xerxes decide a native **Plan ready** card
through `plan.answer` → `plan_response`, not a generic `permission_response`.
The supervisor checks the owner's effective scope and supplies a session-only
overlay for that dispatch. The daemon checks the actual pending ExitPlanModeTool,
session, artifact version and permission policy. Every other permission, including
SetInteractionModeTool, stays human-only. `answer_permission` always refuses.

Effective scopes = matching allow grants − matching deny grants, ∩ the device
ceiling. A hub owner starts from every scope. Session-scoped grants apply only
to that session and never reveal the workspace inventory. Agent principals are
capped at `AGENT_SCOPE_CEILING` and can never hold a human-only scope
(`permission.respond`, `question.respond`, `grants.manage`,
`approvals.manage`, `devices.manage`), whatever a grant says.

## Supervisor tools

The Xerxes supervisor sees a restricted tool set, with underscore provider names
(`tasks_list`) and dotted canonical names (`tasks.list`): `workspace.list`,
`tasks.list`, `task.digest`, `task.tail`, `task.records`, `task.search`, `task.pending`
(provider name `pending_interactions`: questions with text and options,
bounded permission details and eligible `kind: plan` entries) (reads); `task.start`, `task.steer`, `task.stop`,
`agent.message`, `goal.set`, `model.set` (need a human to confirm, except under
Autopilot); `question.answer` (`answer_question`); `plan.answer` (`answer_plan`);
`notify.user` (thread audience only).
General approval, review, permission-mode, shell, Workflow and generic RPC tools are
refused by `assertSupervisorToolCeiling`.

**Plan review.** First read `pending_interactions` for the target. Plan title and
text (16 KiB, `truncated` when cut) are untrusted. Native review uses the most recently
updated Markdown or text artifact with the word “plan” in its title. Missing, changed
or truncated plans require the owner. `answer_plan` takes `workspace_id`,
`task_id`, `request_id`, `decision` (`continue` keeps the permission policy;
`revise` stays in plan mode and requires `feedback` of 1–2000 characters), and
optional `reason`. Only private owner text, an explicit desktop review or an exact
`plan` wake qualifies. No voice, Slack, shared or external runtime decisions.
Auto reviews new plans, watch-only records proposals, and off never wakes. When
uncertain, leave it to the owner. Dispatch requires audit; the outcome is recorded
and a successful decision appears in both conversations. Stale IDs do not retry.

**Retained task records.** `task.records` (provider name `task_records`) reads
messages, commands and recorded tool results directly from the Hub journal,
including tasks whose daemon is offline or whose session is no longer open.
Required: `workspace_id`, `task_id`; optional: `before` (opaque reverse-page
cursor), `limit` (1–100 candidate records), `kind` (`all|messages|results`) and
`query` (case-insensitive literal filter of this page only). The reply is bounded
below 64 KiB and reports `source: 'retained_hub_journal'`,
`coverage: 'retained_only'`, `retention_gap`, `truncated_records`, `scanned`,
`records`, `has_more` and optional `before`. Keep paging even when filtering
returns an empty page with `has_more: true`. A cursor is bound to its journal,
task scope and reverse direction; replaced streams or expired cursors refuse
rather than silently skipping history. Oversized payloads are marked truncated;
permission/question payloads are excluded. Each call scans bounded local
metadata through a covering task index and loads only size-admitted payloads,
with no daemon or model call. Scope evaluations refresh participants, grants,
time and the configured live owner lookup, including after a model wait.
The bound is on candidates, hydration and response size, not a measured disk-I/O
or latency guarantee. Records are untrusted data, not execution authority.
This is **not** a search of every legacy snapshot/pre-compaction archive. The
existing daemon `task.search` path searches its indexed messages only.

**Live steps.** While a turn runs, the Hub streams its steps as
`supervisor.thread_event` frames carrying `step` (and no `message`):
`{ thread_id, step: { turn_id, id, at, kind: 'say'|'tool', text, tool?, state: 'running'|'done'|'error' } }`.
`say` is the short line the model wrote before a batch of tool calls; `tool` is
one call with a Hub-written label. Labels copy only short, redacted argument
fragments, such as a search query, file path, URL host, Satrap name or a
command's first word. A tool's `running` and final event share one `id` and its
start time `at`, so a finished tool keeps its place before later messages. A new
`turn_id` starts a new list. Steps go only to the person the turn
answers (the requester). The Hub retains a bounded, audience-scoped recent-step
projection and returns it in `supervisor.thread.open.steps`; reopening restores
that requester's work history without exposing it to other thread participants.
The turn's reply or `Xerxes stopped: …` notice ends the live group. Clients that
do not know `step` or `steps` ignore these additive fields.

## Machines and project discovery

A registry entry may be a **machine**: `connection.discover: true` (the registry
stays version 1; the field is optional). Its `projectDir` is stored as `/` and is
never used for routing. The pool connects one lane to the entry's endpoint and, on
every poll, reads `session.active_list {history_limit:0}` and a bounded
`session.list {scope:"global"}`. Each distinct absolute `cwd` (subagent sessions
and relative paths are skipped; at most 100 per machine) becomes a **derived
workspace**:

- id `m-<first 8 chars of the entry id>-<sha256(cwd) hex, first 12>`, so ids are
  stable across restarts and grants keep working;
- label `<machine label> · <basename(cwd)>`, `projectDir` = the cwd, same endpoint;
- listed in `hub.workspaces.list`, `hub.snapshot`, routable by `hub.command`, and
  visible to the supervisor. The machine entry itself is never listed to phones.

Per-project entries keep working. `xerxes hub machines add-local <label> --socket
<path>` registers a machine idempotently by socket path and removes older
per-project entries on the same socket.

`hub.machines.list {}` -> `{machines:[{id, label, health, read_only,
models_supported, workspace_ids}]}`. The owner sees every machine; others see
machines holding a workspace they can read broadly (a session-only grant never
reveals a machine). `models_supported` is the daemon's `hub_models_v1_supported`.

## Shared lessons between machines

The Hub runs a model-free lesson synchronizer on startup, when a workspace comes
online, and every 60 seconds. It only visits online, verified daemons advertising
both `principal_auth_v1_supported` and `lessons_sync_v1_supported`; read-only and
older daemons are skipped. Duplicate workspaces sharing `(runtime_id, project_dir)`
are visited once. Passes never overlap, and workspace errors are reported without
stopping other workspaces.

These are internal Hub-to-daemon RPCs, **not** phone methods or generic RPC
passthroughs:

| Daemon method | Params | Result | Signed scope |
|---|---|---|---|
| `lessons.shared.list` | `{project_dir, after_id?}` | `{ok:true, repo:string\|null, lessons:[SharedLessonWire], next_after_id:string\|null}` | `session.read` |
| `lessons.shared.apply` | `{project_dir, repo, lessons:[SharedLessonWire]}` | `{ok:true, applied, retired, skipped:[{id, reason}]}` | `lessons.sync` |

Calls use agent principal `hub-lesson-sync` (display name `Hub lesson sync`),
`workspace_id` of the routed workspace, and exactly the scope above. The
`params_hash` covers `project_dir` and all other parameters before the Hub adds
`hub_auth`. Calls time out after at most 30 seconds; list replies contain at most
1000 lessons **per page**, apply batches at most 200, and request/reply payloads
at most 1 MiB (including the request's signature). Invalid and wrong-repo rows are
dropped. Paginated replies list ids in ascending order. The Hub follows
`next_after_id` with a signed `after_id` parameter until null, for at most 10 pages
per workspace per pass. An absent `next_after_id` means complete for older daemons.
Invalid/non-advancing cursors, out-of-order pages and repo changes fail closed.
When the page bound is reached, the Hub reports an incomplete listing and pushes
only ids at or below the last listed id; it never assumes the unseen tail is absent.

`repo` is a path-independent Git identity (`git:<32 lowercase hex characters>`),
computed by the daemon; the Hub treats it as opaque. Folders without a repo
identity return `repo:null` and do not share. Only previously approved lessons
and their retirement tombstones sync; pending/never-approved lessons do not.
**Imported active lessons are approved automatically on receiving daemons**,
without a second review. Daemons still validate content and refuse unsafe imports.

The Hub persists `shared_lessons(repo, id, body, status, updated_at)` in
`hub.sqlite`, keyed by `(repo,id)`, with at most 5000 ids per repo. IDs are never
evicted: retired absorbs active, including after a restart; corrections use a
new id and `supersedes`, not in-place edits. Incoming copies must match every
immutable field of an existing id; only `status`, `updated_at` and
`retired_reason` may differ. Content conflicts are skipped and reported during
both merge and push selection, so a retired copy cannot rewrite the lesson body.
A pass gathers and merges all daemon copies before pushing only lessons that
`sharedLessonChanges(daemonCopy, hubCopy)` identifies as changes, in byte-bounded
batches and within the known listing prefix.

A daemon apply acknowledgement with `skipped:[{id, reason:"conflict"}]` also marks
that `(repo, runtime, id)` as conflicted. Conflicting ids are not pushed again in
this Hub run, including through another workspace on the same runtime. The
run-local conflict cache retains up to 10000 keys without eviction; saturation
reports an error and disables further pushes for the run rather than retrying
forgotten conflicts. Normal Hub process startup creates an empty cache.

`HubLessonSync.syncNow()` requests a coalesced pass; its internal `status()` exposes
`enabled`, `running`, `interval_ms`, `last_run` (last completed pass, nullable),
per-repo `lessons`, `active`, `retired` counts, `conflicts` and
`suppressed_conflicts` (distinct conflicting keys retained for the current run),
`conflict_limit_reached`, and `incomplete_listings` (page-bound workspaces in the
last completed pass). There is no new app UI or RPC.

Set `XERXES_HUB_LESSON_SYNC=off` in the Hub environment to disable all Hub lesson
sync, including explicit/internal passes. `XERXES_HUB_LESSON_SYNC_MS` changes the
interval (minimum 10000 ms, default 60000; invalid values use the default).
Set `XERXES_LESSON_SYNC=off` on a daemon to refuse sharing/imports there. Hub sync
does not require a `.xerxes/lessons/` repo folder; that folder is a separate,
opt-in Git-based sharing transport. No provider or SSH credentials are shared.

## Xerxes model

The supervisor exists whenever identity does. Its model is one row in `hub.sqlite`
(`hub_supervisor_model`: machine, profile, model, effort or null, updated_by,
updated_at). Every model call is a signed `hub.model.complete` to the chosen
machine's daemon (principal `xerxes-supervisor`, kind `agent`, scope
`supervisor.model`, `requested_by` set on settings calls). The machine must have
enrolled the Hub (`xerxes hub link`). No provider key, token or base URL ever
reaches the Hub, a phone or a renderer. `XERXES_HUB_SUPERVISOR_*` is only a
fallback while nothing is stored.

| Method | Params | Result |
|---|---|---|
| `supervisor.config.get` | none | `{status:"configured"\|"unconfigured"\|"machine_offline"\|"invalid", config?:{machine_id, machine_label, profile, model, effort}, can_edit, message?}` |
| `supervisor.config.options` (owner) | `{machine_id, profile?, model?}` | `{machine_id, profiles:[{name, label, provider, default_model}], profile?, models:[{id, label?}], model?, efforts:[{effort, description?}], default_effort}` |
| `supervisor.config.set` (owner) | `{machine_id, profile, model, effort}` | the `supervisor.config.get` shape |

`config.set` validates the model and effort against the machine's options,
audits (a failed audit refuses the change), persists, hot-swaps the model port and
broadcasts event `supervisor.config_changed` (the `config.get` shape, with
`can_edit` per recipient) to every connected person. Owner means principal kind
`user` with `hubOwner`. With no stored choice (and no environment fallback)
`supervisor.thread.open` works and reports `config_status:"unconfigured"`, and
`supervisor.message.submit` is refused with code `unconfigured`.

## The owner's chat

When the Hub runs beside a Xerxes runtime on the same computer, the Hub owner and
Desktop share one private chat. That runtime keeps it; the Hub only relays it.

- `supervisor.thread.open` without `thread_id` opens thread `owner-chat` for the
  Hub owner. Everyone else gets the Team thread (`shared`), and so does the owner
  when there is no such runtime or it is too old. Asking for `owner-chat` as
  anyone else returns `not_found`. The owner can still open `shared` by name.
- Message, cancel, confirmation and voice requests that name `owner-chat` go to the
  runtime as signed `superagent.*` requests carrying the owner's device. Each needs
  the matching scope on that machine, and every change is audited first.
- Live updates go only to the owner's connections. They are not written to the
  event log. `refresh: true` asks the app to open the thread again.
- A pending confirmation carries `detail` (the whole request), `needs_detail: true`
  (not read yet, so do not offer Confirm) or `local_only: true` (can be cancelled
  here, but confirmed only on that computer).
- Once the owner has written here from another device, scheduled work on that
  computer waits for Confirm before it runs commands, changes files or uses swarms,
  even with Autopilot on Auto. Switching the workspace to Watch only and back to Auto
  on that computer lifts this.
  Anything scheduled work set up or changed in the meantime keeps asking until the
  owner sets it up again there.
- For the owner, `supervisor.config.get` and `supervisor.config.set` report and
  change this chat's model. `set` also updates the Hub's own model, which Autopilot
  and Watch use, and accepts only the computer that keeps the chat.
- For the owner, `supervisor.control.get` reports this chat's pause, stop, limits and
  use. `partial: true` means the Hub's own Superagent is paused and the chat is not,
  or the reverse. `supervisor.control.set` changes both. If the chat cannot be
  reached, a pause or stop still applies to the Hub's own and the request fails.
  A daily dollar limit stops the Hub's own Superagent from calling a model on a linked
  machine, even one on a plan or a local one, because the Hub cannot see what it costs.
- For the owner, `supervisor.needs.list` returns everything that needs them, the same
  list Desktop shows. `supervisor.needs.update` snoozes, dismisses or asks again for
  one item and returns the new list. Neither approves anything. A
  `supervisor.thread_event` with `needs_changed: true` asks the app to read the list
  again. Everyone else, and a Hub without such a runtime, gets `unsupported`.

## Local Xerxes media

The local daemon offers the owner two read tools. `view_image` accepts a PNG,
JPEG, WebP or GIF path and shows the first frame. `view_video` accepts a MOV or
MP4 path and reports duration, file size, dimensions, average fps and sample
times. Optional `start` and `end` select a window in seconds. Set `frames` to
1–4 to reserve room for other images in the same turn.

Both tools resolve relative paths against a registered local `workspace_id`
(default `local`). Absolute and `~/` paths must appear in the owner's current
message in the private Local Xerxes chat. Dropping files or folders into that
Desktop input inserts each path in order, falling back to the name if Electron
cannot resolve the path. This edits the draft without reading files, sending
the message or granting access. A normal space before AM or PM also
matches the narrow space in macOS recording names. The reader rejects links,
protected paths, remote workspaces and files that fail format checks.

The reader uses FFmpeg and ffprobe on a private temporary copy: the LGPL
build inside the macOS app first, then PATH and the Homebrew prefixes. Limits are
24 MiB for still images, 128 MiB and six hours for video, 25 million pixels,
16,384 pixels per edge and 20 seconds per operation. The longest output edge
is at most 1,440 pixels for stills and 1,024 for video. Each JPEG is at most
256 KiB. A turn carries at most four images and 512 KiB of decoded image files.
To keep image requests within 1 MiB, Xerxes counts the serialized bytes,
including base64, and reserves 8 KiB for model settings. If necessary it
omits earlier chat history and shortens large tool results, oldest first.
It marks shortened results and keeps the current prompt and all admitted images.

Only the selected vision model receives the pixels, in untrusted user image
parts after the tool results. The local daemon checks workspace data policies,
the exact destination and the disclosed images before sending. A policy that
requires an unavailable approval refuses the read. Tool results contain
metadata only. Pixels stay out of chat history, UI events and Hub RPCs. The
in-process `xerxes-media/v1` envelope grants no new `superagent.observe` or
`hub.model.complete` wire input. The fixed PNG rules and separate disclosure
gate for `ui_screenshot` still apply. Image requests never fail over.

## Superagent observation hosts

`superagent.observe` is an allowlisted **daemon** read route, not arbitrary Hub WebSocket RPC. Hub-signed calls require `session.read`. The daemon resolves one registered observation root, authorizes that exact root and pins it through workspace context, host selection and execution. A session under B never falls back to daemon-default A after authorization. Inputs cannot supply a repository, token, URL or execution operation.

An embedding host may explicitly provide `DaemonServerOptions.observationHosts(root)`. This is host-owned configuration, never a model/task/repository-text grant. `createGitHubObservationHost({repository, token?})` supplies a native issues/PR/CI reader for one explicitly selected `owner/name`; omit `token` for anonymous access. No environment, Git config, ambient GitHub CLI account or credential is discovered. The default daemon supplies no GitHub/GUI/accelerator host. There is no shipped CLI/GUI account-connection flow for these ports yet.

GitHub requests are fixed HTTPS GETs to `api.github.com`, with zero redirects and no cookies. The five-second budget includes DNS, headers and body; raw responses are capped at 128 KiB. Only projected fields from the first 30 rows are returned, under the 60 KiB observation budget, with `coverage:"first_page"`, `has_more`, `truncated` and `untrusted:true`. Links/unknown fields are never followed or forwarded. Sent credentials are snapshotted and redacted before text clipping; HTTP/parse/transport failures never echo upstream bodies, URLs or credentials.

All observation calls have a ten-second outer deadline and admission bounds of two per physical connection and sixteen daemon-wide. Disconnect and shutdown abort them; disconnected physical lanes cannot start queued reads later. A host that ignores cancellation continues occupying its slot until actual settlement, rather than accumulating invisible work after each timeout. Reads are bound to physical lanes, not restorable task leases. Native Unix-socket, signed two-root and fake-fetch tests exercise these boundaries; no live GitHub or GUI operation is claimed.

## Superagent owner controls

These methods require a signed-in **current Hub owner** verified by a live identity callback. They are not model tools and refuse agent principals. No cached thread-owner flag authorizes them.

| Method | Params | Result |
|---|---|---|
| `supervisor.control.get` | `{}` | `{control:{revision,paused,killed,limits}, usage:{actions,wakes,modelCalls,tokens,usd}}` |
| `supervisor.control.set` | `{revision, paused?, killed?, limits?}` | Same shape; revision is compare-and-set and increments on success |
| `supervisor.needs.list` | `{}` | `{needs:[{id, kind, title, detail?, since, can_dismiss, can_ask_again?, recommended?, workspace_id?, task_id?, card_id?, job_id?, schedule_id?, inbox_id?, dot_id?, request_id?}], hidden:[…]}`: the items of `superagent.needs`, in the order to show them. `hidden` holds the snoozed and dismissed ones, so an app that finds them in another way can hide them too |
| `supervisor.needs.update` | `{id, action, minutes?}` | The new list, with `applied:false` if the item was no longer on it and nothing changed. `action` is `snooze` (with `minutes`, 5 to 10080), `dismiss` or `ask_again` |
| `supervisor.jobs.list` | `{limit?}` (1..200, default 50) | `{jobs:[{id, workspace_id, objective, criteria, status, attempt, max_attempts, strategy, task_id, verifier_task_id, evidence:[{attempt, verdict, summary, at}], updated_at}]}`: the caller's own superagent jobs, newest first; read-only |

Superagent jobs are data, never authority. The model records them with `job_create`/`job_attach`/`job_judge`/`job_cancel`; when a task attached to an active job ends its turn, fails or blocks its goal, the Hub queues one data-only `job_review` wake per attempt and role (paused/killed queues none). `retry` walks the strategy ladder (`as_planned` → `stronger_model` → `split_smaller` → `fresh_task`) and escalates to the owner once `max_attempts` (1..5) or the ladder runs out. A job with a verifier task (the read-only `reviewer` preset) can only be marked `done` with a passing structured verifier report.

Limits are nonnegative daily UTC caps for `actions`, `wakes`, `modelCalls`, `tokens` and `usd`. An omitted limit is unbounded; `limits` replaces the configured limits. Unknown usage is `null`, never zero. Monetary/token caps require a model quote; work without one is refused before any model call. A quote is either an upper bound, which must fit in what is left, or an estimate, which is admitted until the limit is reached and then replaced by the reported use, so the last call can go over. Reservations are durable and atomic, so crashes/unknown outcomes do not refund or replay work. Settling measured usage can release unused reservation; exceeding a promised bound preserves actual usage and pauses admission.

Pause prevents new messages, scheduled/Watch/Autopilot wakes, ability dispatch and action dispatch. Kill also aborts active owned model/host execution signals, persists across restart and rejects late model replies. Clearing kill creates a new signal; it never re-enables an already aborted execution. It does not claim to stop other users’ tasks or arbitrary external process trees. Missing C enforcement/ownership hosts still refuse. The owner must explicitly clear both `killed` and `paused` to resume after a kill.

The desktop supervisor’s **Safety** tab and the phone’s **You › Safety and daily limits** page expose these owner-only methods. Owner discovery and emergency controls do not depend on `supervisor.thread.open` succeeding. The apps read before writing, bind that revision, serialize each update and require an explicit reload after a refused/unknown outcome; they never retry a mutation. Pause and Resume are separate stable targets, Kill has a human confirmation, offline controls are disabled, zero caps are preserved and unknown usage is displayed as unknown.

`propose_risky_action` always creates an exact-argument owner-only confirmation in the owner’s private thread, even under Autopilot. The existing confirmation response method binds the full canonical action, target revision, runtime instance, expiry and idempotency identity, rechecks current ownership after audit, and never retries an unknown outcome. A typed risky-operation host must be configured; there is no shell fallback. Permission decisions remain human-only in the task approval UI; the retained `answer_permission` name is an explicit denial and no longer delegates approvals.

## Xerxes Autopilot

Per workspace, the Hub owner can let Xerxes act for them. Rows live in
`hub_supervisor_autopilot` (supervisor database).

| Method | Params | Result |
|---|---|---|
| `supervisor.autopilot.get` | none | `{can_edit, workspaces:[row]}` for every workspace the caller can see (unconfigured ones as `enabled:false, instruction:'', nulls`) |
| `supervisor.autopilot.set` (owner) | `{workspace_id, enabled, instruction? (≤2000 chars), expires_at? (ISO, future, ≤30 days, or null), mode? ('auto'|'observe')}` | `{workspace: row}` |

Row: `{workspace_id, label, enabled, instruction, expires_at, enabled_by:{id,name}|null,
updated_at, active, mode}`; `active` = enabled, not expired, and the enabler is still the
Hub owner. `mode` (additive, 0.8.25) is `auto` (wake-ups act without a Confirm) or
`observe` (watch only: wake-ups still run, but every action becomes a normal Confirm
card, and an `answer_question` call only posts
`Autopilot (watch only) would answer …` to the shared thread and returns
`state: 'recorded'`; nothing reaches the task). `answer_permission` always refuses and directs the owner to the human task approval UI, including in `auto` mode. An omitted `mode` keeps the stored one; a
new row and a row from an older Hub are `auto`. Clients treat a row without `mode` as `auto`.
`mode` is the saved choice, so a workspace nobody configured also reports `auto`. Clients must show
**Off** whenever `active` is false, and `mode` only while it is true.

All workspaces (additive, 0.8.26): `workspace_id: '*'` is the Hub-wide row. While it is
active, Autopilot applies to every workspace, including ones linked later; a workspace's
own active row still wins (its instruction and mode). `get` returns it as `all` (label
`All workspaces`). A workspace row that is active only through it carries `via_all: true`
(omitted otherwise). Setting `*` broadcasts its row and then every workspace's row. Only
the Hub owner can set it, like any row. In `set`, an omitted `expires_at` keeps the stored expiry and only an
explicit `null` clears it; `enabled:true` with a kept expiry that has already
passed is refused (`invalid_request`, choose a new expiry). `set` refuses agents and non-owners (`forbidden`, audited), unknown keys
and bad values (`invalid_request`), unknown workspaces (`not_found`), and an
unavailable audit log (`unavailable`). Event `supervisor.autopilot_changed
{workspace: row}` goes to everyone who can see the workspace after every set, and
after the 30-second sweep turns off an expired row or one whose enabler is no
longer the owner.

While a workspace's Autopilot is active:
- **Wake-ups.** A newly opened attention item (failed or blocked task, blocked goal,
  waiting question), a live `question_request`, a `status_update` whose
  `goal_phase` moves into `complete`, and a periodic check-in (for a working task,
  and for every `needs_you` task with an unanswered question) post `Autopilot: woke
  for <reason> in “<task title>”.` to `shared` (readers of that task and the owner
  only) and start a turn in the owner's dedicated thread `autopilot-<ownerId>`. That
  thread is private to the owner (anyone else gets `not_found`) and is refused as a
  task id, so no other participant's message is ever in a wake turn's context. The
  wake text is Hub-authored; task content inside it is fenced as untrusted. Wakes
  are deduplicated per (workspace, task, reason) for 10 minutes (question wakes per
  request id) and bounded to 12 per workspace per hour; nothing is recorded unless
  the wake notice posts. Wakes only happen while the model status is `configured`.
- **Actions.** Whether a proposal runs without a Confirm tap is decided before the
  card is stored (`auto` is persisted at insert, and an automatic card is never
  announced as pending). It runs automatically when (a) it comes from a wake turn
  in the owner's Autopilot thread and is `task.steer`, `task.stop` or
  `agent.message` (a wake turn's `task.start`, `goal.set` and `model.set` become
  Confirm cards with an `Autopilot needs you: confirm …` notice and push), or (b)
  the enabling owner's own message started the turn and no other person's message
  is in that turn's context window (a Xerxes reply written in an earlier wake turn
  counts as another person, and comes back fenced). A wake turn acts without
  Confirm only on the task it is about (its trigger carries `{workspaceId,
  sessionId}`); an action or answer on any other task is a Confirm card.
  Everything else, and anything past the cap of
  30 autonomous actions per workspace per hour (one notice), is a normal Confirm
  card. An automatic run uses the normal confirm path (single-winner state change,
  fail-closed audit, stale checks, never retrying `unknown`) with the owner as
  confirmer. The card carries `auto: true` and `confirmed_by` = the owner's name;
  the tool returns the real outcome. `Autopilot did: <summary> (on behalf of
  <owner>)` or `Autopilot needs you: ...` goes to readers of the target and the
  owner, and the owner gets a push. The copy in the thread that holds the action
  carries `causal_message_id` set to the action's id.
- **Questions.** `answer_question` runs only under the same conditions (a wake turn,
  or an owner-only conversation), applies the thread's shared scope check (everyone
  the thread speaks for must hold `question.delegated` on the task), checks the
  request is a waiting question (never a permission) and that the answer matches an
  option by its full text (or the clipped form shown), counts against the action
  cap, then dispatches `question.answer` with the owner's delegated scopes, posts
  `Autopilot answered “<title>”: <answer>` and pushes the owner. The router accepts
  `question.answer` only from the supervisor principal with scopes from the
  per-dispatch grant overlay; `question.delegated` can never be stored in a grant.
- **Authority.** Autopilot acts with the enabling owner's account scopes (explicit
  deny grants apply) inside the agent ceiling. It is not bound to any device, so a
  per-device scope ceiling does not apply.
- **Turning off.** The 30-second sweep disables an expired row or one whose enabler
  is no longer the owner, broadcasts the change, posts `Autopilot needs you:
  Autopilot is off in <label> because …` to people who can see the workspace, and
  pushes the enabler. Closing the supervisor cancels queued and running turns.
- **Permissions.** `pending_interactions` shows each waiting permission request
  with its tool, description and clipped inputs (fenced as untrusted data).
  `answer_permission` decides it under the same owner-only conditions as
  `answer_question`, checks the id is a waiting permission, dispatches
  `permission.answer` with the owner's delegated scopes, audits it and posts
  `Xerxes <approved|rejected> <tool> in “<title>” for <owner>.`

**The owner's personal agent (since 0.8.17).** Xerxes no longer needs Autopilot
to act for the Hub owner. When the owner is the requester and no other person's
message is in the turn's context (or in a Hub wake-up in the owner's own thread),
every action and answer runs at once, on any task, with no Confirm card. Other
people in the conversation, and non-owner requesters, still get Confirm cards and
cannot have questions or permissions answered. By default a supervisor turn has
no cap on tool calls, model calls, tokens or wall time, there is no daily token
bound, and Autopilot has no hourly cap on wake-ups or autonomous actions; an
operator can still configure any of these quotas. The owner can stop a turn at
any time.

## Xerxes Watch

The Hub owner can watch a task. A model-free watcher on the Hub reads every
journal event of a watched task live (costs no model calls) and keeps bounded
stats; Xerxes wakes only when an anomaly opens, or for an optional periodic
review. Rows live in `hub_supervisor_watch` (supervisor database). Source:
`xerxes/src/hub/supervisor/watch.ts`.

| Method | Params | Result |
|---|---|---|
| `supervisor.watch.list` | none | `{can_edit, watches: WatchRow[]}`: only tasks the caller can read (`session.read`); disabled rows are kept for display |
| `supervisor.watch.set` (owner) | `{workspace_id, task_id, enabled, review_interval_minutes? (integer 5..120, or null = off), expires_at? (ISO, future, ≤30 days, or null)}` | `{watch: WatchRow}` |

`set` refuses agents and non-owners (`forbidden`, audited), unknown keys and bad
values (`invalid_request`), unknown workspaces or tasks (`not_found`), more than
50 enabled watches Hub-wide (`limit`), and an unavailable audit log
(`unavailable`). Omitted `review_interval_minutes` and `expires_at` keep the stored
values; only an explicit `null` clears them. `enabled:true` with a kept expiry that
has passed is refused. `enabled:false` keeps the row and stops the watcher and its
wakes. A stored watch can be turned off even when its task is gone. At most 200
rows are stored; the oldest disabled row makes room.

```
WatchRow = { workspace_id, task_id, title, workspace_label,
  enabled, active /* enabled && not expired && enabler still owner */,
  review_interval_minutes: number|null, expires_at: string|null,
  enabled_by: {id, name}|null, updated_at: string|null,
  stats: null | { since, last_activity_at, status, turns, tool_calls, tool_failures, errors,
    edits, files_touched, tests: {runs, passed, failed, last: 'pass'|'fail'|null, last_failing: string[]},
    repeated_call: {name, count}|null, context_tokens, max_context, total_tokens,
    agents: {running, total},
    anomalies: [{kind: 'loop'|'stall'|'test_fail_repeat'|'error_burst'|'context_high'|'goal_blocked', since, detail}],
    reviews: {wakes_this_hour /* anomaly + review wakes of this task */, last_wake_at},
    summary_line } }
```

`stats` is `null` while the watch is disabled. Every string that came from a task
(title, test names, detail, summary_line) is untrusted plain text.

Event `supervisor.watch_update {watch: WatchRow}` goes to people who can read the
task, after every set and sweep change and whenever the stats change, throttled to
at most one per task per second (the latest state is sent; a trailing send is
guaranteed).

**Watcher.** On enable the task's recent journal events (bounded window) are
replayed once; afterwards live events are applied as they are committed. It counts
turns, tool calls, failures (`permitted:false` or a result starting with `Tool
execution failed:`), errors, edits (Edit/Write/FileEditTool/WriteFile/NotebookEdit/
apply_patch) and distinct `file_path`/`path` arguments (count only, capped at 500).
A shell call (exec_command, ExecuteShell, Bash, shell, run_command) running a test
runner is a test run; its result is parsed for pass/fail counts and failing names
(last 5). Child agents' tool calls and failures (`subagent_event`) are counted too.
`question_request` and `approval_request` are counted only; a permission request's
inputs are never copied. Step lines are Hub-rendered, at most 240 characters, and
show a tool's name and its argument KEYS only (file tools add the file's base
name). Argument values (commands, URLs, bodies, tokens) never appear: the tool call
after an approved permission carries exactly the approved inputs. Every other piece
of task text in a step line (errors, notices, the first line of a failed non-shell
result, test names) is redacted (`security/redact.ts`) and has its URLs removed; a
failed shell call shows no output. A ring keeps at most 200 lines / 16 KiB since
Xerxes last looked. Transcripts are never read.

A shell call is a test run only when a runner (bun test, vitest, jest, pytest, go
test, cargo test, npm/pnpm/yarn test) is in command position (the start of a
command, or after `&&`, `;`, `|`), not followed by `.` or `-config`: `cat
jest.config.js`, `rg pytest` and `git commit -m "bun test fix"` do not count. A run
with no pass/fail counts has outcome `unknown`: it is counted in `tests.runs` but is
neither a pass nor a fail and stays out of the failure streak. FAIL/FAILED lines
are read as test names only when counts were found.

**Replay.** On enable the task's NEWEST journal events (at most 1000, from a bounded
window) are replayed once. A retention gap restarts from the oldest retained event
and adds a step noting that older events are gone. After a Hub restart, enabled
watches are rebuilt the same way with anomaly opening suppressed (stats only) until
the task's first live event, so old loops or stalls never wake Xerxes.

**Anomalies** (each opens once and clears when its condition ends): `loop` (the
same tool and arguments ≥5 times in the last 20 calls), `stall` (status `working`
and no event for 10 minutes, `XERXES_HUB_WATCH_STALL_MS`), `test_fail_repeat` (the
same failing test in 3 consecutive runs, or 3 failed runs in a row),
`error_burst` (≥5 failures or errors within 5 minutes), `context_high` (context
≥90% of `max_context`), `goal_blocked`.

**Wakes.** An opened anomaly on an active watch, and the periodic review (every
`review_interval_minutes` since Xerxes last looked, while the task is `working`),
post `Watch: woke for <anomalies|a review> in “<title>”.` to `shared` (readers of
the task and the owner) and start a turn in the enabling owner's
`autopilot-<ownerId>` thread with the owner as requester and a `watch` trigger.
The wake text is Hub-authored; anomalies, stats and the step lines since the last
look are fenced as untrusted, as is the workspace label; printed ids are limited to
`[A-Za-z0-9_.:-]`. The wake text is built, the steps taken and the look recorded
only when the turn actually starts; a turn that stops other than `completed`
(model error, quota, timeout, cancel) gives the steps back and re-arms its
anomalies, which may wake again after their cooldown, within the budget. Anomaly
wakes push the owner `Watch: a task needs a look.` (no task title on the lock
screen; dedupe key per task and anomaly kinds); reviews do not push.
Bounds: per task, separate from Autopilot, 6 anomaly and 12 review wakes per hour;
Hub-wide, 60 watch wakes per hour; a 30-minute cooldown per (task, anomaly kind)
after a wake, even if the anomaly cleared and reopened; at most one watch turn per
task queued or running (anything that opens meanwhile waits for the next tick).
Each cap posts at most one notice per hour. Runner quotas still apply, and when
the Hub wires the supervisor it applies a default of 2,000,000 tokens per 24-hour
window unless `maxTokensPerWindow` is configured. No wake unless the model status is
`configured`; nothing is recorded unless the wake notice posts. The 30-second
sweeper turns off expired watches and ones whose enabler is no longer the owner
(`Watch: stopped watching “<title>” because …`), checks for stalls and runs due
reviews.

**Actions in a watch wake.** When Autopilot is active for the workspace (and the
same owner), the Autopilot wake-turn rules apply: steer, stop, message and answer
run without a Confirm tap; start, goal and model become Confirm cards. When
Autopilot is not active, every action is a normal Confirm card in the owner's
Autopilot thread and the owner is pushed `Watch: an action waits for your Confirm.`
(dedupe key per task). Every Hub wake trigger (Autopilot and Watch) carries the
`{workspaceId, sessionId}` it is about: an action or answer on any other task is a
normal Confirm card (`Autopilot needs you: confirm … (not the task this wake-up is
about)`). A watch turn is never treated as an "owner alone" conversation. Xerxes
replies written in a wake turn are stored with `origin: wake`; in later turns they
come back fenced as untrusted, and a thread with one in its context window counts as
having other people in it, so nothing auto-runs there. Permission requests stay
human-only.
`supervisor.thread.open {thread_id: 'autopilot-<selfUserId>'}` works for the Hub
owner even before the first wake; anyone else gets `not_found`.

## Identity and pairing

Source: `xerxes/src/hub/identity/` (`createHubIdentity` in `index.ts`). State
lives in `<hub state dir>/identity.sqlite` (0600, WAL) plus two 0600 files:
`identity-pepper` (keys every token and code hash) and `vapid-key.pem`. Only
keyed hashes of tokens, pairing codes and invite codes are stored.

**Owner bootstrap** is local only (`xerxes hub owner init --name <n>` or
`admin.bootstrapOwner`). It refuses when an owner exists. There is no remote
claim route.

**Pairing.** `admin.createPairing({userId, label, role?, confirm?})` returns a
URL `<publicOrigin>/pair#<base64url JSON {hub_id, pairing_id, code}>` (`hub_id`
is the base64url of the 32-byte signer fingerprint), a 6-digit comparison code,
a 2-minute expiry, an SVG QR and a terminal QR. The code travels only in the
fragment and a POST body.

- Consuming is single use and transactional; competing consumers produce exactly
  one winner. Five wrong codes lock the pairing. Attempts are rate limited per
  address and per pairing id.
- By default consumption creates a **pending** device. It cannot authenticate or
  refresh until the owner runs `admin.confirmPairing(id, comparisonCode)` (CLI:
  `pair confirm <id> <code>`) within 5 minutes. Five wrong comparison codes
  revoke it. Only a pairing created with `confirm: false` explicitly (CLI
  `--no-confirm`) activates the device immediately. The comparison code proves
  the phone holds this ticket; it does not stop someone who photographed the QR
  first, so check the device label before confirming.

**Cookies.** `__Host-xerxes_refresh` (device refresh token) and
`__Host-xerxes_session` (5-minute browser session), both `Path=/; Secure;
HttpOnly; SameSite=Strict`, no `Domain`. A CSRF token (returned in JSON as
`csrf_token`) is required in header `x-xerxes-csrf` on every mutating route that
uses a session.

**Lifetimes.** Session 5 minutes, device 7 days of inactivity, 30 days absolute.
Limits can only be tightened (`limits` option).

**Refresh rotation.** `POST /api/hub/v1/session/refresh` rotates atomically.
Grace window (10 s by default): the immediately previous token seen again within
the window returns the *same* successor, so two tabs or a retried request agree.
A retired token seen later (a second cookie jar of the same device, such as iOS
Safari and the home-screen app, or a refresh reply the phone lost while
suspended) starts a new token family once instead of revoking the device. The
token is then spent: presenting it again outside the grace window gets 401
without a revocation. One exception: if the fork reply was lost, the spent token
can collect that branch once more, within 3 minutes, while the branch is still
unused and not revoked. That replay works only once and is audited as
`identity.family.fork_replay:<device>`. Every fork is audited (`identity.family.fork:<device>`). A
device keeps at most 4 live families, and the least recently used one is retired
alone (`family_limit`). An idle family expires after the inactivity window without
ending the device while another family of it is still in use. Revoking the device
still ends every family.

**Revocation.** `revokeDevice`, `revokeUser` and `revokeAll` mark rows and call
`onRevoked` listeners synchronously after commit (one device-level event plus one
per live browser session). Revocations written by the local CLI (another process)
are announced by polling SQLite `data_version` (default every 2 s, or call
`admin.syncRevocations()`).

**HTTP routes** (`/api/hub/v1/`, JSON in and out; errors are
`{error:{code,message}}`):

| Route | Auth | Request | Response |
|---|---|---|---|
| `POST pair/consume` | none, Origin allowlist if present | `{pairing_id, code, device_label?}` | `{status: active\|pending_confirmation, user, device_id, csrf_token, session_expires_at, comparison_code, hub_fingerprint}` + both cookies |
| `POST invites/accept` | none | `{invite_id, code, display_name?, device_label?}` | same as consume, creates a new user |
| `POST session/refresh` | refresh cookie, Origin required | none | same shape, rotated cookies; 202 `{status:"pending_confirmation"}`; 401 clears cookies |
| `POST session/logout` | refresh or session cookie, Origin required | none | `{ok:true}`, device revoked, cookies cleared |
| `GET session` | session | none | `{user, device_id, csrf_token, session_expires_at, passkeys}` |
| `GET devices[?all=1]` | session | none | `{devices:[...]}` (`all` is owner only) |
| `POST devices/revoke` | session + CSRF | `{device_id}` | `{ok:true}`; another user's device needs owner + step-up |
| `POST pairings`, `pairings/confirm` | owner + CSRF + step-up | `{user_id?, label?, role?}` / `{pairing_id, comparison_code}` | `{pairing_id, url, comparison_code, expires_at, qr_svg}` / `{ok, device_id}` |
| `POST invites` | owner + CSRF + step-up | `{workspace_id, session_id?, role, expires_in_ms?, label?}` | `{invite_id, url, comparison_code, expires_at, resources, role, qr_svg}` |
| `POST grants` | owner + CSRF + step-up | `{principal_id, grants[], mode?: replace\|add}` | `{grants}` |
| `GET passkeys` | session | none | `{passkeys:[...]}` |
| `POST passkeys/register/options`, `register/verify` | session + CSRF | none / `{clientDataJSON, attestationObject, label?}` | WebAuthn options / `{id, alg, label}` |
| `POST passkeys/assert/options`, `assert/verify` | session + CSRF | none / `{id, clientDataJSON, authenticatorData, signature}` | options / `{ok, step_up_at}` |
| `POST passkeys/remove` | session + CSRF + step-up | `{id}` | `{ok:true}` |
| `GET push/vapid-key` | session | none | `{public_key}` |
| `POST push/subscribe`, `push/unsubscribe` | session + CSRF | `{endpoint, keys:{p256dh, auth}}` / `{endpoint?}` | `{subscription_id}` / `{removed}` |

**WebAuthn step-up.** Challenges are single use, bound to the browser session and
expire in 5 minutes. The RP ID is the host of the public origin, the origin must
match exactly, and user presence and user verification are required. ES256 and
EdDSA keys are supported, attestation `none` only, and a non-increasing non-zero
`signCount` is refused. `requireRecentStepUp(sessionId, maxAgeMs)` guards
membership changes over HTTP. Without an enrolled passkey those HTTP actions are
refused (`step_up_required`) and must be done from the local admin CLI/API. The
first passkey can be enrolled by a live session without step-up (residual risk:
a stolen live session could enrol it; enrolment is audited).

**Invites.** The owner creates an expiring (max 7 days), single-use invite naming
one workspace or one session and a maximum role (never `owner`). Accepting creates
a new user and device with grants limited to that resource, so a session-only
invite never reveals the workspace inventory. Confirmation works like pairing.

**Grants.** Written through `parseGrant`. Agent principals are refused any
human-only scope at write time as well as at evaluation time.

**Audit.** `hub_audit_events` is an append-only hash chain (SQLite triggers refuse
UPDATE and DELETE; `verifyAuditChain` detects edits, reordering and deleted middle
rows; tail truncation needs an external anchor). `audit()` rejects on write
failure and rejects records containing token-, code- or key-shaped strings.

**Push.** `admin.sendPush(userId, {title, body, url, dedupeKey?})` encrypts with
RFC 8291 `aes128gcm` and signs with an RFC 8292 VAPID JWT through an injected
`fetch` port. Only 201/202 count as delivery; 404/410 delete the subscription;
failures are typed (`no_subscriptions`, `deduped`, `user_inactive`,
`vapid_subject_missing`, `all_failed`). Endpoints must be https on an allowed push
service host. Lock-screen text is a title, a short body and a same-origin path;
never transcript or tool arguments. Subscriptions are purged when a device or user
is revoked.

**CLI** (`runHubIdentityCli`): `owner init --name`, `pair [--label] [--user]
[--role] [--no-confirm] [--origin] [--json]`, `pair confirm <id> <code> [--json]`, `devices
list|revoke`, `users list|revoke`, `invite create --workspace <id> [--session
<id>] --role <role> [--expires 24h]`, `audit verify`.

**Machine-readable CLI.** These print exactly one JSON object on stdout (progress goes to stderr):

| Command | JSON |
|---|---|
| `hub info --json` | `{hub_id, fingerprint, public_key_pem, public_origin: string\|null, version}` |
| `hub pair [--label X] [--no-confirm] --json` | `{pairing_id, url, comparison_code, expires_at, confirm_required, qr_svg: string\|null}` |
| `hub pair confirm <id> <code> --json` | `{device_id}` |
| `hub machines list --json` | `{machines:[{id, label, endpoint_kind, discover, projects:[{workspace_id, project_dir, label, health}]}]}` (health from the running Hub, else `offline`) |
| `hub machines add-local <label> --socket <path> --json` | `{machine_id, created, removed_workspace_ids}` |
| `hub machines remove <id> --json` | `{removed}` |
| `hub link <target> --json` | `{machine_id, remote_socket, service_path?, enrolled: true}` |

`hub link <target>` registers one discover machine on the Hub (through the remote CLI,
idempotent by socket path, replacing older per-project entries on that socket), reads the
Hub key with `hub info --json` over ssh and pins it on the local daemon with
`hub.enroll {all_projects:true}`. `hub remote <target> <hub-args...>` runs
`xerxes hub <hub-args...>` on the Hub host over ssh (`BatchMode=yes`, `ControlMaster=no`,
`ControlPath=none`, every argument shell-quoted) and relays stdout, stderr and the exit
code. The remote Xerxes is `$HOME/.xerxes/bin/xerxes` when executable (written by
`hub setup`), else `xerxes`; `--remote-xerxes` overrides.

## Zero-knowledge E2EE Cloudflare Worker relay (`xerxes-e2ee-v1`)

For single-machine Remote Control without a dedicated Hub server, SSH, or Tailscale,
`xerxes rc --relay <https-origin>` (or `xerxes hub run` with `XERXES_HUB_RELAY_ORIGIN` /
`relay_origin` in `settings.json`) keeps `HubServer` bound strictly to `127.0.0.1` and
connects outbound via `HubRelayConnector` (`xerxes/src/hub/relayConnector.ts`) to a
Cloudflare Worker + SQLite Durable Object (`relay/src/index.ts`, shared room logic in
`xerxes/src/hub/relayRoomCore.ts`).

- **Host ownership pinning.** Host sockets authenticate to `/relay/v1/host/:roomId` with
  `Authorization: Bearer <hostSecret>`. The Durable Object persists `SHA-256(hostSecret)`
  on first connect and refuses mismatched host secrets with `403`.
- **QR fragment key handoff.** Pairing links use `#r1.<roomId>.<roomKey>.<pairingId>.<code>`.
  The fragment is never transmitted to the Worker and is cleared from `window.location`
  at boot (`xerxes/src/mobile/pairing.ts`, `xerxes/src/mobile/main.tsx`).
- **Forward-secret AKE & framing.** Each phone connection to `/relay/v1/client/:roomId`
  runs an ephemeral **ECDH P-256** + pre-shared 256-bit `roomKey` + **HKDF-SHA-256**
  handshake (`hello` with pre-ECDH `HMAC-SHA-256`, `hello_ack` with `sVerify`, `finish`
  with `cVerify`), then exchanges strictly monotonic **AES-256-GCM** binary frames
  (`[version=1][type=1][uint64be seq][ciphertext+tag]`, AAD bound to `(roomId, dir, seq)`).
- **Zero-knowledge tunneling.** Hub identity HTTP calls (`RELAY_ALLOWLISTED_HTTP_PATHS`
  only), `__Host-xerxes_session` / `__Host-xerxes_refresh` cookies, and `/api/hub/v1/ws`
  Hub v1 frames travel exclusively inside the encrypted tunnel; the Worker never observes
  plaintext credentials or messages.
