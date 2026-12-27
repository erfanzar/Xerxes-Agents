// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { parseWorktreeRef, parseWorktreeSource } from '../../agents/worktreeOptions.js'
import { AGENT_INTELLIGENCE_LEVELS, parseAgentIntelligence, parseAgentIntelligenceConfig, resolveAgentIntelligenceSettings, resolveAgentIntelligenceTier, type AgentIntelligence, type AgentIntelligenceConfig } from '../../agents/intelligence.js'
import { ValidationError } from '../../core/errors.js'
import { isRecord, stableJson } from '../../core/parse.js'
import { preflightWorkflow, workflowPreflightPlan, type WorkflowPreflightPorts } from '../../runtime/preflight.js'
import { mergePersistedSubagentSnapshots, persistedSubagentSnapshotValues, replacePersistedSubagentDeliveries, type PersistedSubagentDelivery } from '../../agents/subagentPersistence.js'
import { ToolRegistry, type ToolCapabilities, type ToolExecutionContext } from '../../executors/toolRegistry.js'
import { MAX_AGENT_TITLE_LENGTH, normalizeAgentTitle, type SpawnAgentOptions, type SpawnedAgentDescriptor, type SpawnedAgentManagerPort, type SpawnedAgentSnapshot } from '../../operators/subagents.js'
import type { JsonObject, JsonSchema, JsonValue, ToolDefinition } from '../../types/toolCalls.js'
import type { PermissionMode } from '../../streaming/permissions.js'
import type { DataTrust } from '../../security/boundaryTypes.js'
import { DEFAULT_BOUNDARY_AGENT, type DataBoundary } from '../../security/dataBoundary.js'
import { optionalBoolean, optionalInteger, optionalString, requiredString } from '../inputs.js'
import { sArr, sBool, sEnum, sInt, sNum, sObj, sStr, toolDef } from '../schemaKit.js'
import { SpawnBudgetExhaustedError, type RetryableSubagentManagerPort, type SubAgentGroup, type SubagentModelSelection } from '../../agents/subagentManager.js'
import { DEFAULT_WORKFLOW_CONCURRENCY, DEFAULT_WORKFLOW_MAX_AGENTS, MAX_WORKFLOW_CONCURRENCY, runWorkflowScript, schemaInstruction, type WorkflowAgentOutcome, type WorkflowAgentPort, type WorkflowAgentRequest, type WorkflowRunResult } from './workflowScript.js'

const DEFAULT_WAIT_SECONDS = 120, MANIFEST_HEARTBEAT_MS = 1_500, MAILBOX_EVENT_LIMIT = 1_000, MAX_INLINE_BATCH_RECEIPT_AGENTS = 8
const DEFAULT_TASK_LIST_PAGE_SIZE = 50, MAX_TASK_LIST_PAGE_SIZE = 50, POLL_INTERVAL_MS = 25, SPAWN_BUDGET_RETRY_MS = 250
const MAX_SPAWN_BATCH_SIZE = 32, DEFAULT_SPAWN_CONCURRENCY = 8, MAX_WIRE_OUTPUT_CHARS = 8_000, WORKFLOW_AGENT_TIMEOUT_MS = 6 * 60 * 60 * 1000, MAX_SAVED_WORKFLOW_RUNS = 20
const WORKFLOW_RUNS_METADATA_KEY = 'xerxes_workflow_runs_v1', ALL_MAILBOX_EVENTS = '\0all'
const WORKFLOW_RESUME_MESSAGE = 'Your previous run of this task stopped before you finished (it failed, timed out or was stopped). Continue from where you left off and complete the task you were given.'
const TERMINAL_STATUSES = new Set(['cancelled', 'closed', 'completed', 'error', 'interrupted'])
const VALID_ARCHIVED_STATUSES = new Set(['idle', 'running', 'completed', 'error', 'cancelled', 'interrupted', 'closed'])

export interface ClaudeAgentSpec {
  readonly group?: SubAgentGroup | undefined; readonly isolation?: 'worktree' | undefined; readonly worktreeRef?: string | undefined; readonly worktreeSource?: 'working-tree' | undefined
  readonly providerProfile?: string | undefined; readonly reasoningEffort?: string | undefined; readonly intelligence?: AgentIntelligence | undefined; readonly model?: string | undefined
  readonly name?: string; readonly prompt: string; readonly subagentType?: string; readonly title: string
}
export interface ClaudeAgentEvent {
  readonly agentId: string; readonly apiCalls?: number; readonly completionSummary?: string; readonly creatorAgentId?: string; readonly event: 'agent_output' | 'agent_spawned' | 'agent_status'
  readonly filesRead?: readonly string[]; readonly filesWritten?: readonly string[]; readonly inputTokens?: number; readonly model?: string; readonly name: string; readonly output?: string
  readonly outputTokens?: number; readonly parentAgentId?: string; readonly previousStatus?: string; readonly reasoningTokens?: number; readonly rules?: readonly string[]; readonly seq: number
  readonly sourceAgentId?: string; readonly status: string; readonly title: string; readonly toolCalls?: number; readonly toolsets?: readonly string[]
}

export class AgentEventMailbox {
  private readonly cursors = new Map<string, number>()
  private readonly events: ClaudeAgentEvent[] = []
  private readonly observed = new Map<string, SpawnedAgentSnapshot>()
  private floorCursor = 0
  private sequence = 0

  capture(snapshots: readonly SpawnedAgentSnapshot[]): void {
    for (const s of snapshots) {
      const prev = this.observed.get(s.id), meta = snapshotEventMetadata(s)
      if (prev === undefined) this.record({ agentId: s.id, event: 'agent_spawned', name: s.name, status: s.status, ...meta })
      else if (prev.status !== s.status) this.record({ agentId: s.id, event: 'agent_status', name: s.name, previousStatus: prev.status, status: s.status, ...meta })
      if (s.lastOutput !== undefined && s.lastOutput !== prev?.lastOutput) this.record({ agentId: s.id, event: 'agent_output', name: s.name, output: s.lastOutput, status: s.status, ...meta })
      this.observed.set(s.id, s)
    }
    const present = new Set(snapshots.map(s => s.id))
    for (const id of this.observed.keys()) if (!present.has(id)) this.observed.delete(id)
  }

  record(event: Omit<ClaudeAgentEvent, 'seq'>): ClaudeAgentEvent {
    const recorded = Object.freeze({ ...event, ...(event.output === undefined ? {} : { output: boundedOutput(event.output) }), ...(event.completionSummary === undefined ? {} : { completionSummary: boundedOutput(event.completionSummary) }), seq: ++this.sequence })
    this.events.push(recorded)
    if (this.events.length > MAILBOX_EVENT_LIMIT) {
      this.events.splice(0, this.events.length - MAILBOX_EVENT_LIMIT)
      this.floorCursor = Math.max(this.floorCursor, (this.events[0]?.seq ?? this.sequence) - 1)
    }
    return recorded
  }

  drain(sinceSeq?: number): readonly ClaudeAgentEvent[]
  drain(ownerId: string, sinceSeq?: number): readonly ClaudeAgentEvent[]
  drain(ownerOrSince: string | number = 0, scopedSince = 0): readonly ClaudeAgentEvent[] { return this.read(ownerOrSince, scopedSince, true) }

  peek(sinceSeq?: number): readonly ClaudeAgentEvent[]
  peek(ownerId: string, sinceSeq?: number): readonly ClaudeAgentEvent[]
  peek(ownerOrSince: string | number = 0, scopedSince = 0): readonly ClaudeAgentEvent[] { return this.read(ownerOrSince, scopedSince, false) }

  private read(ownerOrSince: string | number, scopedSince: number, advance: boolean): readonly ClaudeAgentEvent[] {
    const scope = mailboxScope(ownerOrSince), since = normalizeSequence(typeof ownerOrSince === 'number' ? ownerOrSince : scopedSince)
    const after = advance ? Math.max(this.floorCursor, this.cursors.get(scope) ?? 0, since) : since
    const events = this.events.filter(e => e.seq > after && eventMatchesScope(e, scope))
    if (advance) this.cursors.set(scope, this.sequence)
    return Object.freeze(events)
  }

  latestSeq(ownerId?: string): number {
    if (ownerId === undefined) return this.sequence
    const scope = normalizeOwnerId(ownerId)
    return this.events.reduce((latest, e) => eventMatchesScope(e, scope) ? Math.max(latest, e.seq) : latest, 0)
  }
}

export interface ClaudeAgentDataBoundary { readonly boundary: DataBoundary; trustOf(model: string, providerProfile?: string): DataTrust; parentTrust(): DataTrust }
export interface ClaudeAgentToolsOptions {
  readonly availableAgents?: readonly { readonly name: string; readonly description: string }[]; readonly intelligence?: AgentIntelligenceConfig
  readonly agentResolver?: (subagentType: string, model?: string) => SpawnedAgentDescriptor | undefined; readonly mailbox?: AgentEventMailbox
  readonly manager: RetryableSubagentManagerPort; readonly manifestHeartbeatMs?: number; readonly now?: () => number; readonly spawnConcurrency?: number
  readonly estimateCostUsd?: (model: string, usage: { readonly input: number; readonly output: number; readonly cacheRead: number; readonly cacheWrite: number }, providerProfile?: string) => number | undefined
  readonly workflowPreflight?: WorkflowPreflightPorts
  readonly backgroundAgents?: { consume(snapshots: readonly SpawnedAgentSnapshot[]): void; deliveredState?(): readonly PersistedSubagentDelivery[]; track(snapshots: readonly SpawnedAgentSnapshot[]): void; trackedIds?(sourceAgentId: string): readonly string[] }
  readonly dataBoundary?: ClaudeAgentDataBoundary; readonly privateWait?: PrivateWaitPort
}
/** Gives the person who waits on the model of their computer a choice, and tells what they chose. */
export interface PrivateWaitPort { begin(chatId: string): () => void; holds(chatId: string): boolean; decision(agentId: string): string | undefined }

const titleSchema = (d: string): JsonSchema => sStr(`${d} A few words; one longer than ${MAX_AGENT_TITLE_LENGTH} characters is shortened.`, { minLength: 1 })
const PROMPT_S = sStr('Complete brief for an agent that sees none of this conversation: goal, relevant paths, constraints, what is already known, and the result shape you want.')
const MODEL_S = sStr('Exact model id from list_available_models; pass the provider_profile it was listed under. Takes precedence over intelligence presets.')
const PROFILE_REQ_S = sStr('Profile the model was listed under in list_available_models. Requires explicit model.')
const EFFORT_REQ_S = sStr("One of that entry's reasoning_efforts from list_available_models; omit when it lists none. Requires explicit model.")
const INTEL_LONG_S = sEnum(AGENT_INTELLIGENCE_LEVELS, 'Choose light for simple tasks, balanced for normal work, smart for difficult reasoning. Uses user-configured model mappings; omit to use the configured default.')
const SUBAGENT_TYPE_S = sStr('Agent definition to run.'), TASK_ID_S = sStr('Subagent id or stable name.')

export const CLAUDE_AGENT_TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  toolDef('AgentTool', 'Run one subagent on a side task whose reading would flood your context (broad search, isolated review); you keep only its conclusion. For several independent tasks use one SpawnAgents call. status=running after the wait means still working, not failed: collect it with AwaitAgents instead of respawning. resume=<id> continues an existing agent with its saved conversation.', {
    prompt: PROMPT_S, title: titleSchema('Short human-readable title describing this delegated task.'), description: titleSchema('Short task description; accepted as an alternative to title.'),
    resume: sStr('Resume an existing subagent by its returned id, retaining its conversation. Terminal agents may change model, provider_profile or reasoning_effort; omitted selectors retain the saved settings. Running agents cannot be reconfigured.'),
    subagent_type: SUBAGENT_TYPE_S,
    worktree_source: sEnum(['working-tree'], 'Copy current tracked and untracked non-ignored files into the isolated checkout. Requires isolation=worktree; mutually exclusive with worktree_ref.'),
    worktree_ref: sStr('Optional Git revision for worktree isolation. Defaults to HEAD. Resolved at each allocation; use a commit ID for a fixed baseline.'),
    isolation: sEnum(['worktree'], 'Run in a separate Git checkout. Requires a configured native worktree adapter; starts at committed HEAD.'),
    name: sStr('Stable subagent name.'), model: MODEL_S,
    provider_profile: sStr('Profile the model was listed under in list_available_models. Requires explicit model for a new agent; resume retains the saved model when omitted.'),
    reasoning_effort: sStr("One of that entry's reasoning_efforts from list_available_models; omit when it lists none. Requires explicit model for a new agent; resume retains omitted selectors."),
    intelligence: INTEL_LONG_S, run_in_background: sBool('Return the agent id at once instead of waiting (same as wait=false).', { default: false }),
    wait: sBool('Wait for the subagent to finish.', { default: true }), timeout: sNum('Maximum seconds to wait.'),
  }, ['prompt']),
  toolDef('SendMessageTool', 'Send follow-up work to a subagent. Running agents queue it; finished, failed or interrupted agents (including ones from earlier turns or before a runtime restart) continue under the same id with their saved conversation and configuration, so a failed agent is retried this way rather than respawned. Returns after accepting input without waiting for completion. Explicitly closed agents must be resumed with AgentTool first. Prefer this over a new spawn when that agent already has the needed context.', {
    target: TASK_ID_S, message: sStr('Message for the subagent.'),
    model: sStr('New model for a terminal agent; keeps its id and saved conversation. Running agents cannot change settings.'),
    provider_profile: sStr('Provider profile for a terminal agent. Omit to retain the saved profile.'),
    reasoning_effort: sStr('Reasoning effort for a terminal agent. Omit to retain the saved effort.'),
  }, ['target', 'message']),
  toolDef('TaskCreateTool', 'Start a background subagent without waiting; same as AgentTool with run_in_background=true.', {
    isolation: sEnum(['worktree'], 'Run in a separate Git checkout using the native worktree adapter.'), worktree_ref: sStr('Git revision for worktree isolation. Defaults to HEAD.'),
    worktree_source: sEnum(['working-tree'], 'Copy current tracked and untracked non-ignored files. Requires isolation=worktree; omit worktree_ref or use HEAD.'),
    model: MODEL_S, provider_profile: PROFILE_REQ_S, reasoning_effort: EFFORT_REQ_S,
    intelligence: sEnum(AGENT_INTELLIGENCE_LEVELS, 'User-configured model capability tier.'), prompt: PROMPT_S,
    title: titleSchema('Short human-readable title describing this background task.'), name: sStr('Stable subagent name.'), subagent_type: SUBAGENT_TYPE_S,
  }, ['prompt', 'title']),
  toolDef('SpawnAgents', 'Run several independent subagents in one call instead of repeated AgentTool calls. Split by independent slice (per module or question), not by steps of one sequential chain; agents share no context with each other. Do not give two agents edits to the same files unless each uses isolation=worktree. Agents still running at the timeout are not failed: collect them with AwaitAgents.', {
    agents: sArr(sObj({
      title: titleSchema('Short human-readable title for this delegated task.'), worktree_source: sEnum(['working-tree'], 'Capture parent uncommitted files; mutually exclusive with worktree_ref.'),
      worktree_ref: sStr('Optional Git revision; requires isolation=worktree. Defaults to HEAD.'), isolation: sEnum(['worktree'], 'Separate Git checkout; requires a configured native worktree adapter.'),
      prompt: PROMPT_S, name: sStr('Optional stable subagent handle.'), subagent_type: SUBAGENT_TYPE_S, model: MODEL_S, provider_profile: PROFILE_REQ_S, reasoning_effort: EFFORT_REQ_S, intelligence: INTEL_LONG_S,
    }, ['title', 'prompt']), `JSON array of {title, prompt, name?, subagent_type?, provider_profile?, model?, reasoning_effort?, intelligence?}. Every agent needs a short title. One batch accepts at most ${MAX_SPAWN_BATCH_SIZE} agents; spawn registrations run through a bounded concurrency pool.`, { minItems: 1, maxItems: MAX_SPAWN_BATCH_SIZE }),
    wait: sBool('Default true. Wait for all spawned agents. If false, the parent runtime still joins required results before the turn ends.', { default: true }), timeout: sNum('Maximum seconds to wait for the batch.'),
  }, ['agents']),
  toolDef('TaskGetTool', 'Return one currently attached subagent status. Use only an exact id or name returned by the current TaskListTool result.', { task_id: sStr('Exact subagent id or stable name from the current TaskListTool result; do not retry stale targets.') }, ['task_id']),
  toolDef('TaskListTool', 'List a compact page of subagent tasks attached to the current runtime. Use offset pagination while a full page is returned. If the first page returns [], stale names and ids are not queryable; do not retry them.', {
    offset: sInt('Zero-based task offset.', { minimum: 0, default: 0 }), limit: sInt('Maximum compact task rows to return.', { minimum: 1, maximum: MAX_TASK_LIST_PAGE_SIZE, default: DEFAULT_TASK_LIST_PAGE_SIZE }),
  }),
  toolDef('TaskOutputTool', 'Read saved subagent output without rerunning it. Long outputs are paginated: follow the returned next offset until no continuation is shown. Completed agents retain their output.', {
    task_id: TASK_ID_S, offset: sInt('Character offset from the previous output page.', { minimum: 0, default: 0 }), limit: sInt('Maximum output characters in this page.', { minimum: 1, maximum: MAX_WIRE_OUTPUT_CHARS, default: MAX_WIRE_OUTPUT_CHARS }),
  }, ['task_id']),
  toolDef('TaskStopTool', 'Cancel and close one subagent this conversation owns: any in-flight turn is aborted and the agent stops taking work. Use it for irrelevant, stuck or runaway agents, not to pause one that is merely waiting (a waiting agent costs nothing). Read the output you still need with TaskOutputTool before stopping. A closed agent no longer accepts SendMessageTool/TaskUpdateTool follow-ups until it is resumed with AgentTool. task_id must be an exact id or name from the current TaskListTool result.', { task_id: TASK_ID_S }, ['task_id']),
  toolDef('TaskUpdateTool', 'Queue a follow-up message for one running subagent this conversation owns (NOT for session checklists/todos — use TodoWriteTool to track your plan or checklist). Same delivery as SendMessageTool. A running agent reads it at its next step; it does not interrupt the current step (use ResetAgent to replace the task outright). The call returns the agent snapshot as soon as the message is accepted, not when it has been acted on, so collect the result with AwaitAgents and TaskOutputTool. The message is all the agent sees from you: make it self-contained.', { task_id: TASK_ID_S, message: sStr('Update message.') }, ['task_id', 'message']),
  toolDef('AwaitAgents', 'Block until attached subagents finish; use this instead of polling TaskListTool or PeekAgent. Omit agent_ids to wait on the tracked cohort; explicit targets must come from the current TaskListTool result. wake_reason=timeout means still working, not failed: call again with a larger timeout_seconds instead of respawning. wake_reason=steer means the user just sent you a message: read it, then wait again if the agents are still needed. Finished is not succeeded: check each status (completed vs error, cancelled, interrupted) before relying on its output.', {
    agent_ids: sArr({ type: 'string' }, 'Optional array of exact subagent ids or names returned by the current TaskListTool result. Do not retry stale targets.'),
    wake_on: sEnum(['any', 'all', 'none'], 'all (default): return when every target has finished. any: return when the first finishes. none: wait out the full timeout.', { default: 'all' }),
    timeout_seconds: sNum('Maximum seconds to block (default 30).'),
  }),
  toolDef('CheckAgentMessages', 'Read lifecycle events (started, finished, failed, and similar) from the subagents this conversation owns. By default the read DRAINS the mailbox: returned events are consumed and will not come back on a later call, so pass peek=true to look without consuming. since_seq skips events at or below that sequence; the reply carries latest_seq to pass next time. To wait for agents to finish use AwaitAgents instead of calling this in a loop.', { since_seq: sInt(undefined, { minimum: 0, default: 0 }), peek: sBool('Do not advance the mailbox cursor.') }),
  toolDef('PeekAgent', 'Return one current managed-subagent snapshot. Use an exact id or name from the current TaskListTool result and do not retry stale targets.', { target: sStr('Exact subagent id or stable name from the current TaskListTool result; do not retry stale targets.') }, ['target']),
  toolDef('ResetAgent', 'Interrupt one subagent this conversation owns and restart it under the same id with a replacement task: whatever it was doing is cancelled, then new_prompt is sent as an interrupting message. Omitting new_prompt re-sends its last input, which is refused when the agent never had one. Use it to redirect an agent that went off course; to add information without cancelling its work use SendMessageTool instead. Collect the new result with AwaitAgents.', { target: TASK_ID_S, new_prompt: sStr('Replacement task; defaults to its last input.') }, ['target']),
  toolDef('Workflow', 'Run a JavaScript orchestration script that fans work out to many subagents and combines what they return: reviews, audits, migrations, broad searches, multi-angle verification, anything with independent parts or stages. Prefer it to a series of AgentTool/SpawnAgents calls once work splits into more than a few pieces or needs stages (find, then verify, then synthesize). There is no limit on how many agents a script starts; concurrency only bounds how many run at once. The script is the body of an async function. Globals: agent(prompt, opts) resolves to the agent\'s final text, or a parsed value when opts.schema is given, and rejects on failure; parallel([functions or promises]) waits for all and turns failures into null; pipeline(items, ...stages) sends each item through the stages independently, stage(previous, item, index), a throwing stage drops that item to null; phase(title) groups the agents that follow; log(...values); args; budget.spent() and budget.remaining(). return the value you want back. select(candidates, { judge, baseline: 0, score?, judgeOptions?, seed? }) blindly shuffles 1–26 values or { value, label? } candidates, commits one anonymous judge choice before scoring, and explicitly falls back to baseline on judge or chosen-score failure/regression; one candidate needs no judge. agent opts: label, phase, model, profile (provider profile), intelligence, effort, type (subagent type), isolation: "worktree", schema (JSON Schema for a structured reply), timeout_ms. A run that failed, timed out or was stopped can be resumed with resume=<workflow_id>; nothing it finished is redone. Set expect_agents for an exact run-count ledger (duplicate labels are reported before count mismatches); expect_agents or explicit max_agents above 10 triggers preflight before any agents start, with unavailable checks noted. Every agent starts with no context, so each prompt must stand alone. The script itself has no files, shell or network; agents do the work. Choose a model per agent: a fast, cheap model for mechanical reading, search and classification, a stronger one for judgement and synthesis.', {
    script: sStr('JavaScript body of an async function using agent, parallel, pipeline, phase, log, args and budget. return the result.'), name: sStr('Short name shown for this run, e.g. "Review vnext".'),
    args: { description: 'Any JSON value, available to the script as args.' },
    concurrency: sInt(`Agents running at once (default ${DEFAULT_WORKFLOW_CONCURRENCY}). Not a limit on the total.`, { minimum: 1, maximum: MAX_WORKFLOW_CONCURRENCY }),
    max_agents: sInt(`Runaway guard on agents started in total (default ${DEFAULT_WORKFLOW_MAX_AGENTS}).`, { minimum: 1 }),
    expect_agents: sInt('Exact number of agent() calls expected to start, including completed results reused on resume. Duplicate labels and mismatches are reported without discarding results.', { minimum: 1 }),
    token_budget: sInt('Stop starting agents once they have used this many tokens; also budget.total in the script.', { minimum: 1 }),
    timeout_minutes: sNum('Stop the whole run after this many minutes.'),
    resume: sStr('Resume an earlier run by its workflow_id instead of starting over: agents that finished return their saved results at once, agents that failed, were stopped or cut off continue in their own conversation, and only new work starts new agents. Omit script to rerun the saved one; pass it to rerun an edited script.'),
  }, []),
  toolDef('HandoffTool', "Hand work to a specialist agent type with a reason and context summary; it waits and returns the specialist's output to you, like AgentTool with subagent_type.", {
    target_agent: sStr('Agent type receiving the handoff.'), reason: sStr('Why the handoff is needed.'), context_summary: sStr('Compact context handed to the target.'),
    prompt: sStr('Specific task for the target.'), timeout: sNum('Maximum seconds to wait.'),
  }, ['target_agent', 'reason']),
]

const READ_ONLY_AGENT_TOOLS = new Set(['TaskListTool', 'TaskGetTool', 'TaskOutputTool', 'PeekAgent', 'CheckAgentMessages', 'AwaitAgents'])
const READ_ONLY_AGENT_CAPABILITIES: Partial<ToolCapabilities> = { concurrencySafe: true, defer: false, destructive: false, interruptBehavior: 'cancel', openWorld: false, readOnly: true }
const WORKFLOW_CAPABILITIES: Partial<ToolCapabilities> = { concurrencySafe: false, defer: false, destructive: true, interruptBehavior: 'cancel', openWorld: true, readOnly: false }
const WORKFLOW_GUIDANCE = 'Choose the shape by how the work splits; the user does not need to ask.\n- Work alone: one file or symbol, a single fact, a small edit, or steps where each depends on the last (debugging a hypothesis, then the next one). Agents start from zero and would re-read what you already know.\n- AgentTool: one self-contained side task whose reading would flood your context (map a subsystem, survey an unfamiliar library) while you continue.\n- SpawnAgents: a handful (2–8) of independent, similar-sized tasks with no later stage.\n- Workflow: many independent pieces, or any job with stages. Typical shapes:\n  · Review or audit: slice the diff or tree (by module, ~10–25 files each) → one reviewer per slice with a findings schema → one skeptic per finding told to refute it → return only survivors, most severe first.\n  · Find all X / sweep: one agent per directory or pattern → dedupe in the script → return the list.\n  · Migration or mechanical edit across many files: one agent per disjoint file group (isolation: "worktree" when groups could collide) → a verify agent runs the tests.\n  · Research: several angles in parallel (docs, code, issues, benchmarks) → one synthesis agent with the strongest model.\n  · Check a claim before relying on it: 3 independent skeptics; accept only if most cannot refute it.\n  · Debugging with competing theories: one agent per hypothesis, each told to prove or kill it with a concrete experiment.\n  · Benchmarks or test matrices: one agent per configuration → a table.\n  · Pick the best of several alternatives (competing fixes, designs, drafts, prompts): generate each candidate in its own agent (isolation: "worktree" for code), then call select(candidates, { judge, baseline: 0, score }) with the current/unchanged option as candidate 0. The judge sees them shuffled and anonymous, the choice is committed before scoring, and a regression falls back to the baseline. Use it instead of judging your own candidates by eye.\nWhenever you know how many agents the script should start (one per slice, file group or candidate), pass expect_agents with that number and give every agent a unique label. The result then reports started/completed/failed against it and flags duplicate labels, so a silently dropped or doubled slice is visible; above 10 it also runs preflight (worktree support, provider credentials, quota) before any agent spends money. Treat a reported mismatch as unfinished work, not success.\nShape: phase("Find"); const found = await parallel(slices.map(s => () => agent(prompt(s), { label: s.name, model: FAST, schema })));  then phase("Verify") over the flattened findings with a stronger model, then return a compact summary. pipeline() lets each item move to the next stage without waiting for the slowest one.\nSet model on every agent deliberately — agents without one inherit this conversation\'s model, often the most expensive. Use a fast, cheap model from the models list (or list_available_models) for mechanical reading, search, extraction and classification, and your strongest model for design decisions, verification of subtle claims, and the final synthesis.\nCosts to weigh: every agent re-reads its inputs and pays its own prompt, so total tokens rise even as your context stays small, and parallel agents drain plan quotas faster. Do not fan out work you could finish in a few tool calls. Give each agent a self-contained prompt with scope, paths, constraints and the exact output wanted.\nReturn only what you need from the script; agents\' full outputs stay in the agent panel. Read the returned failures, logs and cost before concluding, and report the cost when it is known.'

export function registerClaudeAgentTools(registry: ToolRegistry, options: ClaudeAgentToolsOptions, agentId = 'default'): readonly ToolDefinition[] {
  const adapter = new ClaudeAgentTools(options), config = parseAgentIntelligenceConfig(options.intelligence)
  const tiers = AGENT_INTELLIGENCE_LEVELS.filter(l => config[l]).map(l => `${l}=${typeof config[l] === 'string' ? config[l] : JSON.stringify(config[l])}`).join(', ')
  const catalog = options.availableAgents?.length ? '\nAvailable subagent types (choose by description, or use the exact type requested by the user):\n' + options.availableAgents.map(a => `- ${a.name}: ${a.description}`).join('\n') : ''
  const definitions = CLAUDE_AGENT_TOOL_DEFINITIONS.map(tool => ['AgentTool', 'TaskCreateTool', 'SpawnAgents', 'Workflow'].includes(tool.function.name)
    ? { ...tool, function: { ...tool.function, parameters: configuredIntelligenceSchema(tool.function.parameters, config), description: `${tool.function.description} Intelligence default: ${config.default ?? 'inherit'}. Configured tiers: ${tiers || 'none; omit intelligence and inherit, or specify model'}.${tool.function.name === 'AgentTool' ? catalog : ''}` } }
    : tool)
  for (const tool of definitions) {
    const wf = tool.function.name === 'Workflow'
    registry.replace(tool, (inputs, context, signal) => adapter.execute(tool.function.name, inputs, context, signal), agentId, wf ? WORKFLOW_CAPABILITIES : READ_ONLY_AGENT_TOOLS.has(tool.function.name) ? READ_ONLY_AGENT_CAPABILITIES : undefined, wf ? WORKFLOW_GUIDANCE : undefined)
  }
  return definitions
}

function configuredIntelligenceSchema(schema: Readonly<Record<string, unknown>>, config: AgentIntelligenceConfig): Record<string, unknown> {
  const tiers = AGENT_INTELLIGENCE_LEVELS.filter(l => config[l]), copy = structuredClone(schema)
  const visit = (v: unknown): void => {
    if (!isRecord(v)) return
    if (isRecord(v.properties) && 'intelligence' in v.properties) {
      if (!tiers.length) delete v.properties.intelligence
      else v.properties.intelligence = sEnum(tiers, 'Configured model tier. Omit to use the default. Ignored when an explicit model is supplied.')
    }
    for (const c of Object.values(v)) if (Array.isArray(c)) c.forEach(visit); else visit(c)
  }
  visit(copy)
  return copy
}

function resumeModelSelection(inputs: JsonObject): SubagentModelSelection | undefined {
  const sel: { model?: string; providerProfile?: string; reasoningEffort?: string } = {}
  for (const [field, key] of [['model', 'model'], ['provider_profile', 'providerProfile'], ['reasoning_effort', 'reasoningEffort']] as const) {
    const value = optionalString(inputs, field); if (value === undefined) continue
    if (!value.trim()) throw new ValidationError(field, 'must be a non-empty string', value)
    sel[key] = value.trim()
  }
  return Object.keys(sel).length ? sel : undefined
}

export class ClaudeAgentTools {
  private readonly intelligence: AgentIntelligenceConfig
  private readonly mailbox: AgentEventMailbox
  private readonly manifestHeartbeatMs: number
  private readonly now: () => number
  private readonly rolledBackIds = new Set<string>()
  private readonly spawnConcurrency: number
  private readonly options: ClaudeAgentToolsOptions
  private readonly resolvedSpecs = new WeakSet<ClaudeAgentSpec>()

  constructor(options: ClaudeAgentToolsOptions) {
    this.options = options.dataBoundary === undefined ? options : { ...options, manager: boundaryGuardedManager(options.manager, options.dataBoundary) }
    this.intelligence = parseAgentIntelligenceConfig(options.intelligence)
    this.mailbox = options.mailbox ?? new AgentEventMailbox()
    this.now = options.now ?? (() => Date.now())
    const heartbeat = options.manifestHeartbeatMs ?? MANIFEST_HEARTBEAT_MS
    if (!Number.isFinite(heartbeat) || heartbeat <= 0) throw new ValidationError('manifestHeartbeatMs', 'must be a positive number of milliseconds', heartbeat)
    this.manifestHeartbeatMs = heartbeat
    const concurrency = options.spawnConcurrency ?? DEFAULT_SPAWN_CONCURRENCY
    if (!Number.isInteger(concurrency) || concurrency < 1) throw new ValidationError('spawnConcurrency', 'must be a positive integer', concurrency)
    this.spawnConcurrency = concurrency
  }

  async execute(name: string, inputs: JsonObject, context: ToolExecutionContext, signal?: AbortSignal): Promise<unknown> {
    try {
      if (signal?.aborted && ['AgentTool', 'TaskCreateTool', 'SpawnAgents', 'HandoffTool'].includes(name)) throw signal.reason ?? new Error('Subagent spawn cancelled')
      switch (name) {
        case 'AgentTool': return await this.agentTool(inputs, context, signal)
        case 'SendMessageTool': return await this.sendMessage(inputs, context, signal)
        case 'TaskCreateTool': {
          const s = await this.spawnSpec(specFromInputs(inputs, requiredString(inputs, 'prompt'), normalizeAgentTitle(requiredString(inputs, 'title')), false), context, signal)
          this.observeBackgroundState([s]); return agentSnapshotWire(s)
        }
        case 'SpawnAgents': return await this.spawnAgents(inputs, context, signal)
        case 'TaskGetTool': case 'PeekAgent': {
          this.capture(); const field = name === 'TaskGetTool' ? 'task_id' : 'target'
          const s = this.requireSnapshot(requiredString(inputs, field), context, field)
          if (isTerminal(s)) this.options.backgroundAgents?.consume([s])
          return agentSnapshotWire(s)
        }
        case 'TaskListTool': {
          this.capture(); const offset = nonnegativeInteger(inputs, 'offset', 0), limit = nonnegativeInteger(inputs, 'limit', DEFAULT_TASK_LIST_PAGE_SIZE)
          if (limit < 1 || limit > MAX_TASK_LIST_PAGE_SIZE) throw new ValidationError('limit', `must be between 1 and ${MAX_TASK_LIST_PAGE_SIZE}`, limit)
          return this.ownedHandles(context).slice(offset, offset + limit).map(compactAgentSnapshotWire)
        }
        case 'TaskOutputTool': return this.taskOutput(requiredString(inputs, 'task_id'), context, inputs, 'task_id')
        case 'TaskStopTool': {
          const s = this.options.manager.close(this.requireSnapshot(requiredString(inputs, 'task_id'), context, 'task_id').id)
          this.capture(); this.options.backgroundAgents?.consume([s]); return agentSnapshotWire(s)
        }
        case 'TaskUpdateTool': {
          const s = await this.options.manager.sendInput(this.requireSnapshot(requiredString(inputs, 'task_id'), context, 'task_id').id, { message: requiredString(inputs, 'message') })
          this.capture(); return agentSnapshotWire(s)
        }
        case 'AwaitAgents': return await this.awaitAgents(inputs, context, signal)
        case 'CheckAgentMessages': {
          this.capture(); const since = nonnegativeInteger(inputs, 'since_seq', 0), owner = contextOwnerId(context)
          return { latest_seq: this.mailbox.latestSeq(owner), events: optionalBoolean(inputs, 'peek', false) ? this.mailbox.peek(owner, since) : this.mailbox.drain(owner, since) }
        }
        case 'ResetAgent': return await this.resetAgent(inputs, context)
        case 'HandoffTool': return await this.handoff(inputs, context, signal)
        case 'Workflow': return await this.workflow(inputs, context, signal)
        default: throw new ValidationError('tool', 'is not handled by ClaudeAgentTools', name)
      }
    } finally { this.persistContext(context) }
  }

  private async agentTool(inputs: JsonObject, context: ToolExecutionContext, signal?: AbortSignal): Promise<Record<string, unknown>> {
    const prompt = requiredString(inputs, 'prompt'), resume = optionalString(inputs, 'resume')?.trim()
    let snapshot: SpawnedAgentSnapshot
    if (resume) {
      for (const field of ['intelligence', 'isolation', 'worktree_ref', 'worktree_source']) {
        if (inputs[field] !== undefined) throw new ValidationError(field, 'cannot reconfigure an existing agent while resuming; spawn a new agent for different settings', inputs[field])
      }
      const previous = this.requireSnapshot(resume, context, 'resume'), requestedType = optionalString(inputs, 'subagent_type')?.trim()
      if (requestedType && requestedType !== previous.promptProfile) throw new ValidationError('subagent_type', 'cannot change the profile of a resumed agent', requestedType)
      const selection = resumeModelSelection(inputs); this.assertRetrySelection(previous, selection)
      snapshot = isTerminal(previous) && this.options.manager.retry
        ? await this.options.manager.retry(previous.id, { message: prompt, ...(context.sessionId ? { sourceAgentId: context.sessionId } : {}), ...(selection ? { selection } : {}), ...(signal ? { signal } : {}) })
        : await this.options.manager.sendInput(previous.id, { message: prompt })
      this.capture()
    } else {
      const title = normalizeAgentTitle(optionalString(inputs, 'title')?.trim() || optionalString(inputs, 'description')?.trim() || prompt.slice(0, MAX_AGENT_TITLE_LENGTH))
      snapshot = await this.spawnSpec(specFromInputs(inputs, prompt, title, true), context, signal)
    }
    if (snapshot.rules?.includes('background') || optionalBoolean(inputs, 'run_in_background', false) || !optionalBoolean(inputs, 'wait', true)) {
      this.observeBackgroundState([snapshot]); return agentSnapshotWire(snapshot)
    }
    const final = await this.waitSingle(snapshot, inputs, context, signal)
    return agentSnapshotWire(final)
  }

  private async waitSingle(snapshot: SpawnedAgentSnapshot, inputs: JsonObject, context: ToolExecutionContext, signal?: AbortSignal): Promise<SpawnedAgentSnapshot> {
    try {
      const final = (await this.waitFor([snapshot.id], timeoutMilliseconds(inputs, 'timeout', DEFAULT_WAIT_SECONDS), signal, context))[0] ?? snapshot
      this.observeBackgroundState([final]); return final
    } catch (error) { if (signal?.aborted) this.keepAfterAbort([snapshot.id], context); throw error }
  }

  private assertRetrySelection(previous: SpawnedAgentSnapshot, selection: SubagentModelSelection | undefined): void {
    if (!selection) return
    if (!isTerminal(previous)) throw new ValidationError('selection', 'cannot reconfigure a running agent; wait for it to finish or stop it first', previous.id)
    if (!this.options.manager.retry) throw new ValidationError('selection', 'this host cannot reconfigure a saved agent', previous.id)
  }

  private async sendMessage(inputs: JsonObject, context: ToolExecutionContext, signal?: AbortSignal): Promise<Record<string, unknown>> {
    const previous = this.requireSnapshot(requiredString(inputs, 'target'), context), message = requiredString(inputs, 'message'), selection = resumeModelSelection(inputs)
    this.assertRetrySelection(previous, selection)
    if (selection && previous.closed) throw new ValidationError('target', 'is closed; explicitly resume the agent before sending more work', previous.id)
    const snapshot = selection && this.options.manager.retry
      ? await this.options.manager.retry(previous.id, { message, ...(context.sessionId ? { sourceAgentId: context.sessionId } : {}), selection, ...(signal ? { signal } : {}) })
      : await this.options.manager.sendInput(previous.id, { message })
    this.capture(); this.observeBackgroundState([snapshot]); return agentSnapshotWire(snapshot)
  }

  private async spawnAgents(inputs: JsonObject, context: ToolExecutionContext, signal?: AbortSignal): Promise<readonly Record<string, unknown>[] | Record<string, unknown>> {
    const specs = parseAgentSpecs(inputs.agents).map(s => this.resolveSpec(s, context))
    if (!specs.length) throw new ValidationError('agents', 'must contain at least one agent specification', inputs.agents)
    if (specs.length > MAX_SPAWN_BATCH_SIZE) throw new ValidationError('agents', `must contain at most ${MAX_SPAWN_BATCH_SIZE} agent specifications per batch; split larger cohorts into multiple SpawnAgents calls`, specs.length)
    const reg = await settleWithConcurrency(specs, this.spawnConcurrency, s => this.spawnSpec(s, context, signal), signal)
    const failures = reg.results.filter((r): r is PromiseRejectedResult => r.status === 'rejected')
    const snapshots = reg.results.filter((r): r is PromiseFulfilledResult<SpawnedAgentSnapshot> => r.status === 'fulfilled').map(r => r.value)
    const failure = (reg.stopped ? reg.reason : failures[0]?.reason) ?? new Error('Subagent spawn registration failed')
    if (reg.stopped || failures.length) {
      const cleanupErrors: unknown[] = [], rolledBack: SpawnedAgentSnapshot[] = []
      for (const s of snapshots) { try { rolledBack.push(this.options.manager.close(s.id)) } catch (e) { cleanupErrors.push(e) } }
      if (rolledBack.length) { this.options.backgroundAgents?.consume(rolledBack); for (const s of rolledBack) this.rolledBackIds.add(s.id) }
      this.capture()
      if (cleanupErrors.length) throw new AggregateError([failure, ...cleanupErrors], 'Failed to spawn the complete subagent batch and clean up partial work')
      throw failure
    }
    this.persistContext(context)
    const observeBatch = (list: readonly SpawnedAgentSnapshot[]) => list.length > MAX_INLINE_BATCH_RECEIPT_AGENTS ? this.options.backgroundAgents?.track(list) : this.observeBackgroundState(list)
    const ids = optionalBoolean(inputs, 'wait', true) ? snapshots.filter(s => !s.rules?.includes('background')).map(s => s.id) : []
    if (!ids.length) { observeBatch(snapshots); return spawnBatchWire(snapshots) }
    try {
      const byId = new Map((await this.waitFor(ids, timeoutMilliseconds(inputs, 'timeout', DEFAULT_WAIT_SECONDS), signal, context)).map(s => [s.id, s]))
      const combined = snapshots.map(s => byId.get(s.id) ?? s)
      observeBatch(combined); return spawnBatchWire(combined)
    } catch (error) { if (signal?.aborted) this.keepAfterAbort(snapshots.map(s => s.id), context); throw error }
  }

  private taskOutput(target: string, context: ToolExecutionContext, inputs: JsonObject, inputField = 'target'): string {
    const offset = nonnegativeInteger(inputs, 'offset', 0), limit = nonnegativeInteger(inputs, 'limit', MAX_WIRE_OUTPUT_CHARS)
    if (limit < 1 || limit > MAX_WIRE_OUTPUT_CHARS) throw new ValidationError('limit', `must be between 1 and ${MAX_WIRE_OUTPUT_CHARS}`, limit)
    const snapshot = this.requireSnapshot(target, context, inputField)
    if (snapshot.lastOutput === undefined) return `No output for task '${target}' (may still be running).`
    this.options.backgroundAgents?.consume([snapshot])
    const output = snapshot.lastOutput, end = Math.min(offset + limit, output.length), page = output.slice(offset, end)
    return end < output.length ? `${page}… [truncated ${output.length - end} chars]\nContinue with TaskOutputTool task_id=${JSON.stringify(snapshot.id)} offset=${end} limit=${limit}. Saved output is retained; no agent restart is needed.` : page
  }

  private async awaitAgents(inputs: JsonObject, context: ToolExecutionContext, signal?: AbortSignal): Promise<Record<string, unknown>> {
    const requested = parseAgentIds(inputs.agent_ids), owned = this.ownedHandles(context), ownedById = new Map(owned.map(s => [s.id, s]))
    const tracked = this.options.backgroundAgents?.trackedIds?.(contextOwnerId(context)).filter(id => ownedById.has(id)) ?? []
    const targets = requested.length ? requested.map(t => this.requireSnapshot(t, context, 'agent_ids').id) : tracked.length ? tracked : owned.filter(s => !isTerminal(s)).map(s => s.id)
    const wakeOn = normalizeWakeOn(optionalString(inputs, 'wake_on')), timeout = timeoutMilliseconds(inputs, 'timeout_seconds', 30), started = this.now()
    const finish = (reason: AwaitWakeReason, snaps: readonly SpawnedAgentSnapshot[]) => {
      if (snaps.length <= MAX_INLINE_BATCH_RECEIPT_AGENTS) this.observeBackgroundState(snaps)
      else { const t = new Set(tracked), kept = snaps.filter(s => t.has(s.id)); if (kept.length) this.options.backgroundAgents?.track(kept) }
      return awaitResult(reason, wakeOn, started, this.now(), snaps.map(s => this.decided(s)))
    }
    if (!targets.length) return finish(wakeOn === 'none' ? 'timeout' : 'agents_done', [])
    const endWait = context.sessionId ? this.options.privateWait?.begin(context.sessionId) : undefined
    try { for (;;) {
      this.capture()
      const snaps = targets.map(t => this.requireSnapshot(t, context, 'agent_ids'))
      if (signal?.aborted) return finish('cancelled', snaps)
      if (agentsSatisfied(snaps, wakeOn)) return finish('agents_done', snaps)
      if (context.wakeSignal?.aborted) return finish('steer', snaps)
      const elapsed = this.now() - started
      const held = elapsed >= timeout && context.sessionId !== undefined && this.options.privateWait?.holds(context.sessionId) === true
      if (elapsed >= timeout && !held) return finish('timeout', snaps)
      await sleep(held ? POLL_INTERVAL_MS : Math.min(POLL_INTERVAL_MS, timeout - elapsed))
    } } finally { endWait?.() }
  }

  private async resetAgent(inputs: JsonObject, context: ToolExecutionContext): Promise<Record<string, unknown>> {
    const target = requiredString(inputs, 'target'), current = this.requireSnapshot(target, context)
    const replacement = optionalString(inputs, 'new_prompt')?.trim() || current.lastInput
    if (!replacement) throw new ValidationError('new_prompt', 'is required when the agent has no prior input')
    this.options.backgroundAgents?.consume([this.options.manager.close(current.id)])
    this.options.manager.resume(current.id)
    const snapshot = await this.options.manager.sendInput(current.id, { message: replacement, interrupt: true })
    if (snapshot.id !== current.id) this.rolledBackIds.add(current.id)
    this.capture(); this.observeBackgroundState([snapshot])
    return { reset_target: target, new_task: agentSnapshotWire(snapshot) }
  }

  private observeBackgroundState(snapshots: readonly SpawnedAgentSnapshot[]): void {
    const terminal = snapshots.filter(isTerminal), pending = snapshots.filter(s => !isTerminal(s))
    if (terminal.length) this.options.backgroundAgents?.consume(terminal)
    if (pending.length) this.options.backgroundAgents?.track(pending)
  }

  private async handoff(inputs: JsonObject, context: ToolExecutionContext, signal?: AbortSignal): Promise<unknown> {
    const targetAgent = requiredString(inputs, 'target_agent'), reason = requiredString(inputs, 'reason')
    const snapshot = await this.spawnSpec({
      subagentType: targetAgent, name: `handoff-${targetAgent}-${crypto.randomUUID().replaceAll('-', '').slice(0, 6)}`,
      title: normalizeAgentTitle(`Handoff to ${targetAgent}`),
      prompt: `## Handoff from parent agent\n\nReason: ${reason}\n\nContext: ${optionalString(inputs, 'context_summary')?.trim() || '(no context provided)'}\n\nYour task: ${optionalString(inputs, 'prompt')?.trim() || '(continue from where the previous agent left off)'}`,
    }, context, signal)
    const final = await this.waitSingle(snapshot, inputs, context, signal)
    return final.lastOutput === undefined ? agentSnapshotWire(final) : boundedOutput(final.lastOutput)
  }

  private async workflow(inputs: JsonObject, context: ToolExecutionContext, signal?: AbortSignal): Promise<Record<string, unknown>> {
    const resume = optionalString(inputs, 'resume')?.trim(), runs = savedWorkflowRuns(context.metadata), saved = resume ? runs[resume] : undefined
    const earlier = resume ? this.ownedHandles(context).filter(s => s.group?.id === resume) : []
    if (resume && !saved && !earlier.length) {
      const known = Object.keys(runs).slice(-10)
      throw new ValidationError('resume', `no earlier workflow run with this id in this task${known.length ? `; recent runs: ${known.join(', ')}` : ''}`, resume)
    }
    const script = optionalString(inputs, 'script') ?? saved?.script
    if (!script) throw new ValidationError('script', resume ? 'the earlier run saved no script; pass it again' : 'is required', undefined)
    if (inputs.args === undefined && saved?.args !== undefined) inputs = { ...inputs, args: saved.args }
    const name = optionalString(inputs, 'name')?.trim().slice(0, 120) || saved?.name || 'Workflow'
    const concurrency = optionalInteger(inputs, 'concurrency', DEFAULT_WORKFLOW_CONCURRENCY)
    if (concurrency < 1 || concurrency > MAX_WORKFLOW_CONCURRENCY) throw new ValidationError('concurrency', `must be between 1 and ${MAX_WORKFLOW_CONCURRENCY}`, concurrency)
    const maxAgents = optionalInteger(inputs, 'max_agents', DEFAULT_WORKFLOW_MAX_AGENTS)
    if (maxAgents < 1) throw new ValidationError('max_agents', 'must be a positive integer', maxAgents)
    const expectAgents = inputs.expect_agents === undefined ? saved?.expectAgents : optionalInteger(inputs, 'expect_agents', 0)
    if (expectAgents !== undefined && (!Number.isSafeInteger(expectAgents) || expectAgents < 1)) throw new ValidationError('expect_agents', 'must be a positive integer', expectAgents)
    const tokenBudget = inputs.token_budget === undefined ? undefined : optionalInteger(inputs, 'token_budget', 0)
    if (tokenBudget !== undefined && tokenBudget < 1) throw new ValidationError('token_budget', 'must be a positive integer', tokenBudget)
    const timeoutMinutes = inputs.timeout_minutes
    if (timeoutMinutes !== undefined && (typeof timeoutMinutes !== 'number' || !Number.isFinite(timeoutMinutes) || timeoutMinutes <= 0)) throw new ValidationError('timeout_minutes', 'must be a positive number', timeoutMinutes)
    const runId = resume ?? `wf_${crypto.randomUUID().replaceAll('-', '').slice(0, 12)}`
    const preflight = (expectAgents ?? 0) > 10 || (inputs.max_agents !== undefined && maxAgents > 10)
      ? await preflightWorkflow(workflowPreflightPlan({ script, ...(inputs.args === undefined ? {} : { args: inputs.args }), ...(expectAgents === undefined ? {} : { expected: expectAgents }) }), this.options.workflowPreflight ?? {})
      : undefined
    signal?.throwIfAborted()
    if (preflight && !preflight.ok) return {
      workflow_id: runId, name, status: 'failed', error_code: 'WORKFLOW_PREFLIGHT_FAILED',
      error: `Workflow preflight refused to start agents: ${preflight.problems.join(' ')}`, preflight,
      agents: { started: 0, completed: 0, failed: 0, cancelled: 0 }, tokens: 0,
      ledger: { ...(expectAgents === undefined ? {} : { expected: expectAgents }), started: 0, completed: 0, failed: 0, resumed: 0, duplicateLabels: [], ok: false, problems: preflight.problems },
    }
    const selectionSeed = saved?.selectionSeed ?? crypto.randomUUID()
    rememberWorkflowRun(context.metadata, runId, { name, script, selectionSeed, ...(inputs.args === undefined ? {} : { args: inputs.args }), ...(expectAgents === undefined ? {} : { expectAgents }) })
    try { this.persistContext(context) } catch { /* best-effort */ }
    const prior = new Map<string, SpawnedAgentSnapshot[]>()
    for (const s of [...earlier].sort((a, b) => a.createdAt.localeCompare(b.createdAt))) { const k = s.group?.key; if (k) prior.set(k, [...(prior.get(k) ?? []), s]) }
    let reused = 0, continued = 0
    const live = new Set<string>(), spawned = new Set<string>()
    const heartbeat = setInterval(() => { try { this.persistContext(context) } catch { /* best-effort */ } }, this.manifestHeartbeatMs)
    heartbeat.unref?.()
    const settle = async (id: string, timeoutMs: number, runSignal: AbortSignal): Promise<WorkflowAgentOutcome> => {
      const res = await abortable(this.options.manager.wait([id], timeoutMs), runSignal); this.capture()
      const snap = [...res.completed, ...res.pending].find(c => c.id === id); live.delete(id)
      if (!snap || res.pending.some(c => c.id === id)) {
        try { this.options.manager.close(id) } catch { /* gone */ }
        return { id, status: 'failed', output: '', error: `Agent timed out after ${Math.round(timeoutMs / 1000)}s`, tokens: snapshotTokens(snap) }
      }
      this.options.backgroundAgents?.consume([snap]); try { this.persistContext(context) } catch { /* best-effort */ }
      const outcome = workflowOutcome(snap)
      const costUsd = this.options.estimateCostUsd && snap.model ? this.options.estimateCostUsd(snap.model, { input: snap.inputTokens ?? 0, output: snap.outputTokens ?? 0, cacheRead: snap.cacheReadTokens ?? 0, cacheWrite: snap.cacheCreationTokens ?? 0 }, snap.providerProfile) : undefined
      return costUsd === undefined ? outcome : { ...outcome, costUsd }
    }
    const port: WorkflowAgentPort = {
      run: async (request, runSignal) => {
        const key = workflowRequestKey(request), previous = prior.get(key)?.shift()
        if (previous?.status === 'completed') { reused += 1; return { ...workflowOutcome(previous), cached: true } }
        if (previous) {
          try {
            const resumedSnap = await this.options.manager.sendInput(previous.id, { message: WORKFLOW_RESUME_MESSAGE })
            continued += 1; live.add(resumedSnap.id); spawned.add(resumedSnap.id)
            return settle(resumedSnap.id, request.timeoutMs ?? WORKFLOW_AGENT_TIMEOUT_MS, runSignal)
          } catch { /* closed/gone: restart below */ }
        }
        const snap = await this.spawnWhenBudgetAllows(workflowSpec(request, runId, name, this.intelligence, key), context, runSignal)
        live.add(snap.id); spawned.add(snap.id); return settle(snap.id, request.timeoutMs ?? WORKFLOW_AGENT_TIMEOUT_MS, runSignal)
      },
      correct: async (id, message, request, runSignal) => { const snap = await this.options.manager.sendInput(id, { message }); live.add(snap.id); return settle(snap.id, request.timeoutMs ?? WORKFLOW_AGENT_TIMEOUT_MS, runSignal) },
      closeAll: () => {
        if (signal?.aborted) { this.keepAfterAbort([...live], context); live.clear(); return }
        for (const id of live) { try { this.options.manager.close(id) } catch { /* terminal */ } }
        live.clear()
      },
    }
    try {
      const result = await runWorkflowScript({
        script, name, selectionSeed, concurrency, maxAgents, port,
        ...(inputs.args === undefined ? {} : { args: inputs.args }), ...(expectAgents === undefined ? {} : { expectAgents }),
        ...(tokenBudget === undefined ? {} : { tokenBudget }), ...(typeof timeoutMinutes === 'number' ? { timeoutMs: timeoutMinutes * 60_000 } : {}), ...(signal ? { signal } : {}),
      })
      return { ...workflowWire(runId, result), ...(preflight ? { preflight } : {}), ...(resume ? { resumed: { reused_results: reused, continued_agents: continued } } : {}) }
    } finally {
      clearInterval(heartbeat); this.capture()
      if (spawned.size) this.options.backgroundAgents?.consume(this.options.manager.listHandles().filter(s => spawned.has(s.id)))
    }
  }

  private resolveSpec(spec: ClaudeAgentSpec, context?: ToolExecutionContext): ClaudeAgentSpec {
    if (this.resolvedSpecs.has(spec)) return spec
    if ((spec.providerProfile || spec.reasoningEffort) && !spec.model?.trim()) throw new ValidationError('model', 'explicit provider/reasoning selectors require model', spec.model)
    if (spec.worktreeSource === 'working-tree' && spec.worktreeRef === 'HEAD') spec = { ...spec, worktreeRef: undefined }
    if (spec.worktreeSource && (spec.worktreeRef || spec.isolation !== 'worktree')) throw new ValidationError('worktree_source', 'requires isolation=worktree and no worktree_ref', spec.worktreeSource)
    if (spec.worktreeRef && spec.isolation !== 'worktree') throw new ValidationError('worktree_ref', 'requires isolation=worktree', spec.worktreeRef)
    const selected = resolveAgentIntelligenceSettings(this.intelligence, spec.intelligence, spec.model)
    const resolved: ClaudeAgentSpec = { ...spec, intelligence: undefined, model: selected?.model, providerProfile: selected?.provider_profile ?? spec.providerProfile, reasoningEffort: selected?.reasoning_effort ?? spec.reasoningEffort }
    const port = this.options.dataBoundary
    if (port?.boundary.enabled) {
      const parentTrust = port.parentTrust(), model = resolved.model?.trim()
      const tier = resolveAgentIntelligenceTier(this.intelligence, spec.intelligence)
      port.boundary.assertTierAllowed({ requestedTrust: model ? port.trustOf(model, resolved.providerProfile) : parentTrust, ...(tier === undefined ? {} : { tierTrust: port.trustOf(tier.model, tier.provider_profile) }), parentTrust, parentAgentId: context?.agentId ?? DEFAULT_BOUNDARY_AGENT })
    }
    this.resolvedSpecs.add(resolved); return resolved
  }

  private async spawnWhenBudgetAllows(spec: ClaudeAgentSpec, context: ToolExecutionContext, signal: AbortSignal): Promise<SpawnedAgentSnapshot> {
    for (;;) {
      try { return await this.spawnSpec(spec, context, signal) } catch (e) { if (!(e instanceof SpawnBudgetExhaustedError)) throw e }
      await abortable(sleep(SPAWN_BUDGET_RETRY_MS), signal)
    }
  }

  private async spawnSpec(spec: ClaudeAgentSpec, context: ToolExecutionContext, signal?: AbortSignal): Promise<SpawnedAgentSnapshot> {
    signal?.throwIfAborted()
    spec = this.resolveSpec(spec, context)
    const type = spec.subagentType?.trim() || 'general-purpose', parentPermissionMode = contextPermissionMode(context), resolved = this.options.agentResolver?.(type, spec.model)
    const agent: SpawnedAgentDescriptor = Object.freeze({
      id: resolved?.id ?? type, name: resolved?.name ?? type,
      ...(spec.providerProfile ? { providerProfile: spec.providerProfile } : {}), ...(spec.reasoningEffort ? { reasoningEffort: spec.reasoningEffort } : {}),
      ...(spec.model?.trim() ? { model: spec.model.trim() } : resolved?.model === undefined ? {} : { model: resolved.model }),
      systemPrompt: resolved?.systemPrompt ?? `You are a focused ${type} subagent. Complete the delegated task and return a self-contained result.`,
    })
    const request: SpawnAgentOptions = {
      ...(signal ? { signal } : {}), agent, message: spec.prompt, promptProfile: type, title: spec.title,
      ...(spec.isolation ? { isolation: spec.isolation } : {}), ...(spec.worktreeRef ? { worktreeRef: spec.worktreeRef } : {}), ...(spec.worktreeSource ? { worktreeSource: spec.worktreeSource } : {}),
      ...(typeof context.metadata.model === 'string' && context.metadata.model.trim() ? { parentModel: context.metadata.model.trim() } : {}),
      ...(parentPermissionMode === undefined ? {} : { permissionMode: parentPermissionMode }),
      ...(context.sessionId ? { sourceAgentId: context.sessionId } : context.agentId ? { sourceAgentId: context.agentId } : {}),
      ...(context.agentId ? { creatorAgentId: context.agentId, parentAgentId: context.agentId } : {}),
      ...(spec.name?.trim() ? { nickname: spec.name.trim() } : {}), ...(spec.group ? { group: spec.group } : {}),
    }
    const snapshot = await this.options.manager.spawn(request)
    if (signal?.aborted) {
      const errors: unknown[] = []
      try { this.options.manager.close(snapshot.id) } catch (e) { errors.push(e) }
      this.capture()
      if (errors.length) throw new AggregateError([signal.reason, ...errors], 'Subagent wait was cancelled but child cleanup failed')
      signal.throwIfAborted()
    }
    this.capture(); this.persistContext(context); return snapshot
  }

  private async waitFor(ids: readonly string[], timeout: number, signal?: AbortSignal, context?: ToolExecutionContext): Promise<SpawnedAgentSnapshot[]> {
    if (signal?.aborted) throw signal.reason ?? new Error('Subagent wait cancelled')
    const heartbeat = context === undefined ? undefined : setInterval(() => { try { this.persistContext(context) } catch { /* best-effort */ } }, this.manifestHeartbeatMs)
    heartbeat?.unref?.()
    const current = () => { const w = new Set(ids), s = this.options.manager.listHandles().filter(h => w.has(h.id)); return { completed: s.filter(isTerminal), pending: s.filter(h => !isTerminal(h)) } }
    let result: Awaited<ReturnType<SpawnedAgentManagerPort['wait']>>
    const chat = context?.sessionId ?? '', endWait = chat ? this.options.privateWait?.begin(chat) : undefined
    try {
      result = await abortable(wakeable(this.options.manager.wait(ids, timeout), context?.wakeSignal, current), signal)
      while (result.pending.length && !context?.wakeSignal?.aborted && this.options.privateWait?.holds(chat)) {
        result = await abortable(wakeable(this.options.manager.wait(ids, 1_000), context?.wakeSignal, current), signal)
      }
    } finally { endWait?.(); if (heartbeat !== undefined) clearInterval(heartbeat) }
    this.capture(); if (context !== undefined) this.persistContext(context)
    const snapshots = new Map([...result.completed, ...result.pending].map(s => [s.id, s]))
    return ids.map(id => snapshots.get(id)).filter((s): s is SpawnedAgentSnapshot => s !== undefined).map(s => this.decided(s))
  }

  /** An agent the person stopped, or took a file from, says so where the model looks for what went wrong. */
  private decided(s: SpawnedAgentSnapshot): SpawnedAgentSnapshot {
    const decision = s.status === 'cancelled' ? this.options.privateWait?.decision(s.id) : undefined
    return decision === undefined ? s : { ...s, error: decision }
  }

  private keepAfterAbort(ids: readonly string[], context: ToolExecutionContext): void {
    this.capture()
    const wanted = new Set(ids), kept = this.options.manager.listHandles().filter(s => wanted.has(s.id))
    if (kept.length) this.options.backgroundAgents?.track(kept)
    try { this.persistContext(context) } catch { /* turn stopping */ }
  }

  private requireSnapshot(target: string, context: ToolExecutionContext, inputField = 'target'): SpawnedAgentSnapshot {
    const normalized = target.trim(), available = this.ownedHandles(context)
    const snapshot = available.find(c => c.id === normalized || c.name === normalized)
    if (snapshot !== undefined) return snapshot
    if (!available.length) {
      const hint = inputField === 'task_id' ? ' (If you meant to update your session checklist/todos, use TodoWriteTool instead of TaskUpdateTool.)' : ''
      throw new ValidationError(inputField, `managed subagent not found; TaskListTool returned no tasks attached to the current runtime. Do not retry stale names or ids; respawn the required work if no persisted result is available${hint}`, target)
    }
    const targets = available.slice(0, 20).map(s => s.id === s.name ? s.id : `${s.name} (${s.id})`).join(', ')
    throw new ValidationError(inputField, `managed subagent not found; use an exact target from TaskListTool. Available targets: ${targets}`, target)
  }

  private ownedHandles(context: ToolExecutionContext): SpawnedAgentSnapshot[] {
    const owner = contextOwnerId(context)
    const byId = new Map(this.options.manager.listHandles().filter(s => normalizeOwnerId(s.sourceAgentId) === owner && !this.rolledBackIds.has(s.id)).map(s => [s.id, s]))
    for (const raw of persistedSubagentSnapshotValues(context.metadata)) {
      const p = snapshotFromArchivedRecord(raw)
      if (!p || byId.has(p.id) || this.rolledBackIds.has(p.id) || (p.sourceAgentId && normalizeOwnerId(p.sourceAgentId) !== owner)) continue
      byId.set(p.id, p)
    }
    return [...byId.values()]
  }

  private capture(): void { this.mailbox.capture(this.options.manager.listHandles().filter(s => !this.rolledBackIds.has(s.id))) }

  private persistContext(context: ToolExecutionContext): void {
    mergePersistedSubagentSnapshots(context.metadata, this.ownedHandles(context), this.rolledBackIds)
    const delivered = this.options.backgroundAgents?.deliveredState?.()
    if (delivered !== undefined) replacePersistedSubagentDeliveries(context.metadata, delivered)
  }
}

function specFromInputs(inputs: JsonObject, prompt: string, title: string, trimModel: boolean): ClaudeAgentSpec {
  const name = optionalString(inputs, 'name')?.trim(), subagentType = optionalString(inputs, 'subagent_type')?.trim(), rawModel = optionalString(inputs, 'model'), model = trimModel ? rawModel?.trim() : rawModel
  return {
    isolation: parseIsolation(inputs.isolation), worktreeRef: parseWorktreeRef(inputs.worktree_ref === '' || inputs.worktree_ref === null ? undefined : inputs.worktree_ref),
    worktreeSource: parseWorktreeSource(inputs.worktree_source), providerProfile: optionalString(inputs, 'provider_profile'), reasoningEffort: optionalString(inputs, 'reasoning_effort'),
    intelligence: parseAgentIntelligence(inputs.intelligence), prompt, title, ...(name ? { name } : {}), ...(subagentType ? { subagentType } : {}), ...(trimModel ? (model ? { model } : {}) : { model }),
  }
}

function snapshotFromArchivedRecord(r: Readonly<Record<string, unknown>>): SpawnedAgentSnapshot | undefined {
  const str = (k: string) => typeof r[k] === 'string' ? r[k] as string : undefined, num = (k: string) => typeof r[k] === 'number' ? r[k] as number : undefined
  const id = str('id')?.trim() ?? '', name = str('name')?.trim() ?? '', agentId = str('agent_id')?.trim() ?? ''
  const rawStatus = str('status')?.trim() ?? '', status = rawStatus === 'failed' ? 'error' : rawStatus
  if (!id || !name || !agentId || !VALID_ARCHIVED_STATUSES.has(status)) return undefined
  const rawGroup = isRecord(r.group) ? r.group : undefined
  const group: SubAgentGroup | undefined = rawGroup && typeof rawGroup.id === 'string' && typeof rawGroup.label === 'string'
    ? { id: rawGroup.id, label: rawGroup.label, ...(typeof rawGroup.phase === 'string' ? { phase: rawGroup.phase } : {}), ...(typeof rawGroup.key === 'string' ? { key: rawGroup.key } : {}) } : undefined
  const createdAt = str('created_at') ?? new Date(0).toISOString()
  return {
    id, name, title: str('title')?.trim() ? str('title')! : name, agentId, status: status as SpawnedAgentSnapshot['status'],
    promptProfile: r.prompt_profile === 'lean' ? 'lean' : 'default', createdAt, updatedAt: str('updated_at') ?? createdAt, queueSize: num('queue_size') ?? 0, closed: r.closed === true,
    ...(group ? { group } : {}), ...(str('creator_id') !== undefined ? { creatorAgentId: str('creator_id')! } : {}), ...(str('parent_id') !== undefined ? { parentAgentId: str('parent_id')! } : {}),
    ...(str('source_agent_id') !== undefined ? { sourceAgentId: str('source_agent_id')! } : {}), ...(str('model') !== undefined ? { model: str('model')! } : {}),
    ...(str('history_session_id') !== undefined ? { historySessionId: str('history_session_id')! } : {}), ...(str('last_input') !== undefined ? { lastInput: str('last_input')! } : {}),
    ...(str('last_output') !== undefined ? { lastOutput: str('last_output')! } : {}), ...(str('error') !== undefined ? { error: str('error')! } : {}),
    ...(str('summary') !== undefined ? { completionSummary: str('summary')! } : {}), ...(num('input_tokens') !== undefined ? { inputTokens: num('input_tokens')! } : {}),
    ...(num('output_tokens') !== undefined ? { outputTokens: num('output_tokens')! } : {}), ...(num('tool_count') !== undefined ? { toolCalls: num('tool_count')! } : {}),
  }
}

function parseAgentSpecs(value: JsonValue | undefined): ClaudeAgentSpec[] {
  return parseAgentPayload(value).map((item, i) => {
    if (!isRecord(item)) throw new ValidationError('agents', `entry ${i} must be an object`, item)
    const prompt = typeof item.prompt === 'string' ? item.prompt.trim() : ''
    if (!prompt) throw new ValidationError('agents', `entry ${i} requires a non-empty prompt`, item)
    const rawTitle = optionalRecordString(item, 'title'); if (!rawTitle) throw new ValidationError('agents', `entry ${i} requires a non-empty title`, item)
    const name = optionalRecordString(item, 'name'), subagentType = optionalRecordString(item, 'subagent_type'), model = optionalRecordString(item, 'model')
    return {
      isolation: parseIsolation(item.isolation), worktreeRef: parseWorktreeRef(item.worktree_ref === '' || item.worktree_ref === null ? undefined : item.worktree_ref),
      worktreeSource: parseWorktreeSource(item.worktree_source), providerProfile: optionalRecordString(item, 'provider_profile'), reasoningEffort: optionalRecordString(item, 'reasoning_effort'),
      intelligence: parseAgentIntelligence(item.intelligence), prompt, title: normalizeAgentTitle(rawTitle, `agents[${i}].title`),
      ...(name === undefined ? {} : { name }), ...(subagentType === undefined ? {} : { subagentType }), ...(model === undefined ? {} : { model }),
    }
  })
}

function parseAgentPayload(value: JsonValue | undefined): JsonValue[] {
  if (Array.isArray(value)) return value
  if (isRecord(value)) return [value as JsonValue]
  if (typeof value !== 'string') throw new ValidationError('agents', 'must be an array, object, or JSON-encoded array', value)
  const trimmed = value.trim(), fenced = /^```(?:json)?\s*\n?([\s\S]*?)\n?```$/iu.exec(trimmed)
  const normalized = (fenced?.[1]?.trim() ?? trimmed).replaceAll('\u201c', '"').replaceAll('\u201d', '"').replaceAll('\u2018', "'").replaceAll('\u2019', "'")
  const tryJson = (s: string) => { try { return JSON.parse(s) as unknown } catch { return undefined } }
  const parsed = tryJson(normalized) ?? tryJson(normalized.replaceAll("'", '"'))
  if (Array.isArray(parsed)) return parsed as JsonValue[]
  if (isRecord(parsed)) return [parsed as JsonValue]
  throw new ValidationError('agents', 'must be an array, object, or JSON-encoded array', value)
}

function parseAgentIds(value: JsonValue | undefined): string[] {
  if (value === undefined || value === null || value === '') return []
  if (typeof value === 'string') {
    const trimmed = value.trim(); if (!trimmed) return []
    try {
      const decoded = JSON.parse(trimmed) as unknown
      if (Array.isArray(decoded)) return decoded.filter((x): x is string => typeof x === 'string').map(s => s.trim()).filter(Boolean)
      if (typeof decoded === 'string') return decoded.trim() ? [decoded.trim()] : []
    } catch { return trimmed.split(',').map(s => s.trim()).filter(Boolean) }
    throw new ValidationError('agent_ids', 'must be an array, JSON array, or comma-separated string', value)
  }
  if (!Array.isArray(value) || value.some(item => typeof item !== 'string')) throw new ValidationError('agent_ids', 'must be an array of strings', value)
  return (value as string[]).map(s => s.trim()).filter(Boolean)
}

async function settleWithConcurrency<Input, Output>(
  inputs: readonly Input[], maxConcurrent: number, worker: (input: Input, index: number) => Promise<Output>, signal?: AbortSignal,
): Promise<{ readonly reason: unknown; readonly results: PromiseSettledResult<Output>[]; readonly stopped: true } | { readonly results: PromiseSettledResult<Output>[]; readonly stopped: false }> {
  const settled: Array<{ readonly index: number; readonly result: PromiseSettledResult<Output> }> = []
  let nextIndex = 0, stop: { readonly reason: unknown } | undefined = signal?.aborted ? { reason: signal.reason ?? new Error('Subagent spawn cancelled') } : undefined
  const stopWith = (reason: unknown) => { stop ??= { reason } }
  const run = async () => {
    for (;;) {
      if (signal?.aborted) stopWith(signal.reason ?? new Error('Subagent spawn cancelled'))
      if (stop !== undefined) return
      const index = nextIndex++; if (index >= inputs.length) return
      try { settled.push({ index, result: { status: 'fulfilled', value: await worker(inputs[index] as Input, index) } }) }
      catch (reason) { settled.push({ index, result: { status: 'rejected', reason } }); stopWith(reason); return }
    }
  }
  await Promise.all(Array.from({ length: Math.min(inputs.length, maxConcurrent) }, () => run()))
  if (signal?.aborted) stopWith(signal.reason ?? new Error('Subagent spawn cancelled'))
  const results = settled.sort((a, b) => a.index - b.index).map(e => e.result)
  return stop === undefined ? { results, stopped: false } : { reason: stop.reason, results, stopped: true }
}

function timeoutMilliseconds(inputs: JsonObject, name: string, defaultSeconds: number): number {
  const value = inputs[name], seconds = value === undefined ? defaultSeconds : value
  if (typeof seconds !== 'number' || !Number.isFinite(seconds) || seconds < 0) throw new ValidationError(name, 'must be a non-negative number of seconds', value)
  return Math.min(Math.round(seconds * 1_000), 86_400_000)
}
function abortable<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise
  if (signal.aborted) return Promise.reject(signal.reason ?? new Error('Subagent wait cancelled'))
  return new Promise<T>((resolve, reject) => {
    const abort = () => reject(signal.reason ?? new Error('Subagent wait cancelled'))
    signal.addEventListener('abort', abort, { once: true })
    void promise.then(v => { signal.removeEventListener('abort', abort); resolve(v) }, e => { signal.removeEventListener('abort', abort); reject(e) })
  })
}
function nonnegativeInteger(inputs: JsonObject, name: string, defaultValue: number): number {
  const value = inputs[name]
  if (value === undefined) return defaultValue
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) throw new ValidationError(name, 'must be a non-negative integer', value)
  return value
}
function normalizeWakeOn(value: string | undefined): 'all' | 'any' | 'none' {
  const n = value?.trim().toLowerCase() || 'all'
  if (n === 'all' || n === 'any' || n === 'none') return n
  throw new ValidationError('wake_on', 'must be any, all, or none', value)
}
const isTerminal = (s: SpawnedAgentSnapshot): boolean => TERMINAL_STATUSES.has(s.status)
const agentsSatisfied = (snaps: readonly SpawnedAgentSnapshot[], wakeOn: 'all' | 'any' | 'none'): boolean => snaps.length > 0 && wakeOn !== 'none' && (wakeOn === 'all' ? snaps.every(isTerminal) : snaps.some(isTerminal))
type AwaitWakeReason = 'agents_done' | 'cancelled' | 'steer' | 'timeout'

function awaitResult(wakeReason: AwaitWakeReason, wakeOn: 'all' | 'any' | 'none', started: number, ended: number, snapshots: readonly SpawnedAgentSnapshot[]): Record<string, unknown> {
  const compact = snapshots.length > MAX_INLINE_BATCH_RECEIPT_AGENTS
  return { wake_reason: wakeReason, wake_on: wakeOn, elapsed_seconds: Number(((ended - started) / 1_000).toFixed(3)), agents: compact ? snapshots.slice(0, MAX_INLINE_BATCH_RECEIPT_AGENTS).map(compactAgentSnapshotWire) : snapshots.map(agentSnapshotWire), ...(compact ? batchSummaryFields(snapshots) : {}) }
}
function spawnBatchWire(snapshots: readonly SpawnedAgentSnapshot[]): readonly Record<string, unknown>[] | Record<string, unknown> {
  if (snapshots.length <= MAX_INLINE_BATCH_RECEIPT_AGENTS) return snapshots.map(agentSnapshotWire)
  return { accepted_count: snapshots.length, agents: snapshots.slice(0, MAX_INLINE_BATCH_RECEIPT_AGENTS).map(compactAgentSnapshotWire), ...batchSummaryFields(snapshots), management_hint: 'AwaitAgents without agent_ids waits for the tracked cohort. Use paged TaskListTool plus TaskGetTool or TaskOutputTool for individual details.' }
}
function batchSummaryFields(snapshots: readonly SpawnedAgentSnapshot[]): Record<string, unknown> {
  const counts: Record<string, number> = {}; for (const s of snapshots) counts[s.status] = (counts[s.status] ?? 0) + 1
  return { agent_count: snapshots.length, shown_count: Math.min(snapshots.length, MAX_INLINE_BATCH_RECEIPT_AGENTS), omitted_count: Math.max(0, snapshots.length - MAX_INLINE_BATCH_RECEIPT_AGENTS), status_counts: counts }
}
function compactAgentSnapshotWire(s: SpawnedAgentSnapshot): Record<string, unknown> {
  const tokenCount = (s.inputTokens ?? 0) + (s.outputTokens ?? 0) + (s.reasoningTokens ?? 0)
  return {
    id: s.id, name: s.name, title: s.title, status: s.status, has_output: s.lastOutput !== undefined,
    ...(s.historySessionId === undefined ? {} : { history_session_id: s.historySessionId }), ...(s.toolCalls === undefined ? {} : { tool_count: s.toolCalls }),
    ...(s.apiCalls === undefined ? {} : { api_calls: s.apiCalls }), ...(tokenCount ? { token_count: tokenCount } : {}),
    ...(s.error ? { error: s.error.length <= 600 ? s.error : `${s.error.slice(0, 599)}…` } : {}),
  }
}
const boundedOutput = (value: string, limit = MAX_WIRE_OUTPUT_CHARS): string => value.length <= limit ? value : `${value.slice(0, limit)}… [truncated ${value.length - limit} chars]`

function boundaryGuardedManager(manager: SpawnedAgentManagerPort, port: ClaudeAgentDataBoundary): SpawnedAgentManagerPort {
  const guard = <S extends SpawnedAgentSnapshot>(s: S): S => guardSnapshot(s, port), { steer, retry } = manager
  return {
    close: id => guard(manager.close(id)), listHandles: () => manager.listHandles().map(guard), resume: id => guard(manager.resume(id)),
    sendInput: async (id, options) => guard(await manager.sendInput(id, options)), spawn: async options => guard(await manager.spawn(options)),
    wait: async (targets, timeoutMs) => { const r = await manager.wait(targets, timeoutMs); return { completed: r.completed.map(guard), pending: r.pending.map(guard) } },
    ...(steer === undefined ? {} : { steer: (id: string, message: string) => steer.call(manager, id, message) }),
    ...(retry === undefined ? {} : { retry: async (id: string, options: { readonly message?: string; readonly sourceAgentId?: string }) => guard(await retry.call(manager, id, options)) }),
  }
}
function guardSnapshot<S extends SpawnedAgentSnapshot>(s: S, port: ClaudeAgentDataBoundary): S {
  if (!port.boundary.enabled || (s.lastOutput === undefined && s.completionSummary === undefined)) return s
  const parentTrust = port.parentTrust(), childTrust = s.model?.trim() ? port.trustOf(s.model.trim(), s.providerProfile) : parentTrust
  const ctx = { childAgentId: s.id, childAliases: [s.agentId, s.historySessionId].filter((v): v is string => typeof v === 'string' && v.length > 0), childTrust, parentTrust, ...(s.parentAgentId ? { parentAgentId: s.parentAgentId } : {}) }
  let withheld = false
  const filter = (text: string): string => { const r = port.boundary.filterSubagentResult(text, ctx); if (r.withheld) withheld = true; return r.text }
  const lastOutput = s.lastOutput === undefined ? undefined : filter(s.lastOutput), completionSummary = s.completionSummary === undefined ? undefined : filter(s.completionSummary)
  return !withheld ? s : { ...s, ...(lastOutput === undefined ? {} : { lastOutput }), ...(completionSummary === undefined ? {} : { completionSummary }) }
}
function agentSnapshotWire(s: SpawnedAgentSnapshot): Record<string, unknown> {
  return {
    ...(s.workspace === undefined ? {} : { workspace: s.workspace }), ...(s.providerRoute === undefined ? {} : { provider_route: s.providerRoute }), ...(s.modelCallBindings === undefined ? {} : { model_call_bindings: s.modelCallBindings }),
    id: s.id, ...(s.attempt === undefined ? {} : { attempt: s.attempt }), name: s.name, title: s.title, ...(s.group ? { group: { ...s.group } } : {}),
    agent_id: s.agentId, creator_id: s.creatorAgentId ?? null, parent_id: s.parentAgentId ?? null, model: s.model ?? null, rules: s.rules ?? [], toolsets: s.toolsets ?? [],
    ...(s.apiCalls === undefined ? {} : { api_calls: s.apiCalls }), ...(s.toolCalls === undefined ? {} : { tool_count: s.toolCalls }), ...(s.inputTokens === undefined ? {} : { input_tokens: s.inputTokens }),
    ...(s.outputTokens === undefined ? {} : { output_tokens: s.outputTokens }), ...(s.reasoningTokens === undefined ? {} : { reasoning_tokens: s.reasoningTokens }),
    ...(s.filesRead === undefined ? {} : { files_read: s.filesRead }), ...(s.filesWritten === undefined ? {} : { files_written: s.filesWritten }),
    summary: s.completionSummary === undefined ? null : boundedOutput(s.completionSummary), status: s.status, history_session_id: s.historySessionId ?? null,
    created_at: s.createdAt, updated_at: s.updatedAt, prompt_profile: s.promptProfile, source_agent_id: s.sourceAgentId ?? null, last_input: s.lastInput ?? null,
    last_output: s.lastOutput === undefined ? null : boundedOutput(s.lastOutput), error: s.error === undefined ? null : boundedOutput(s.error), queue_size: s.queueSize, queued_preview: s.queuedPreview ?? null, closed: s.closed,
  }
}

interface SavedWorkflowRun { readonly name: string; readonly script: string; readonly selectionSeed?: string; readonly args?: JsonValue; readonly expectAgents?: number }
function savedWorkflowRuns(metadata: Record<string, unknown>): Record<string, SavedWorkflowRun> {
  const raw = metadata[WORKFLOW_RUNS_METADATA_KEY]; if (!isRecord(raw)) return {}
  const runs: Record<string, SavedWorkflowRun> = {}
  for (const [id, v] of Object.entries(raw)) {
    if (!isRecord(v) || typeof v.script !== 'string' || typeof v.name !== 'string') continue
    runs[id] = { name: v.name, script: v.script, ...(typeof v.selectionSeed === 'string' && v.selectionSeed.trim() ? { selectionSeed: v.selectionSeed.trim() } : {}), ...(v.args === undefined ? {} : { args: v.args as JsonValue }), ...(typeof v.expectAgents === 'number' && Number.isSafeInteger(v.expectAgents) && v.expectAgents > 0 ? { expectAgents: v.expectAgents } : {}) }
  }
  return runs
}
function rememberWorkflowRun(metadata: Record<string, unknown>, id: string, run: SavedWorkflowRun): void {
  const runs = savedWorkflowRuns(metadata); delete runs[id]; runs[id] = run
  const ids = Object.keys(runs); for (const old of ids.slice(0, Math.max(0, ids.length - MAX_SAVED_WORKFLOW_RUNS))) delete runs[old]
  metadata[WORKFLOW_RUNS_METADATA_KEY] = runs
}
export function workflowRequestKey(request: WorkflowAgentRequest): string {
  const { timeoutMs: _timeout, ...identity } = request
  return createHash('sha256').update(stableJson(identity)).digest('hex').slice(0, 24)
}
function workflowSpec(request: WorkflowAgentRequest, runId: string, name: string, intelligence: AgentIntelligenceConfig, key = workflowRequestKey(request)): ClaudeAgentSpec {
  const level = request.intelligence === undefined ? undefined : parseAgentIntelligence(request.intelligence)
  if (level && !request.model && !intelligence[level]) throw new ValidationError('intelligence', `tier ${level} is not configured; pass a model instead (list_available_models shows what your providers offer)`, request.intelligence)
  const title = normalizeAgentTitle((request.label ?? request.prompt.split('\n')[0] ?? '').trim().slice(0, MAX_AGENT_TITLE_LENGTH) || 'Workflow agent')
  return {
    prompt: request.schema ? request.prompt + schemaInstruction(request.schema) : request.prompt, title,
    ...(request.type ? { subagentType: request.type } : {}), ...(request.model ? { model: request.model } : {}), ...(level ? { intelligence: level } : {}),
    ...(request.profile ? { providerProfile: request.profile } : {}), ...(request.effort ? { reasoningEffort: request.effort } : {}), ...(request.isolation ? { isolation: request.isolation } : {}),
    group: { id: runId, label: name, ...(request.phase ? { phase: request.phase } : {}), key },
  }
}
const snapshotTokens = (s: SpawnedAgentSnapshot | undefined): number => s ? (s.inputTokens ?? 0) + (s.outputTokens ?? 0) + (s.cacheCreationTokens ?? 0) : 0
function workflowOutcome(s: SpawnedAgentSnapshot): WorkflowAgentOutcome {
  const status = s.status === 'completed' ? 'completed' : s.status === 'cancelled' || s.status === 'closed' ? 'cancelled' : 'failed'
  return { id: s.id, status, output: s.lastOutput ?? '', ...(s.error ? { error: s.error } : status === 'failed' ? { error: `Agent ended ${s.status}` } : {}), tokens: snapshotTokens(s) }
}
function workflowWire(runId: string, r: WorkflowRunResult): Record<string, unknown> {
  return {
    workflow_id: runId, name: r.name, status: r.status, agents: r.agents, ledger: r.ledger, tokens: r.tokens, duration_seconds: Math.round(r.durationMs / 100) / 10,
    ...(r.result === undefined ? {} : { result: r.result }), ...(r.error ? { error: r.error } : {}),
    ...(r.cost.unpriced === 0 && r.agents.started > 0 ? { cost_usd: Math.round(r.cost.usd * 10_000) / 10_000 } : {}),
    ...(r.cost.unpriced > 0 && r.cost.usd > 0 ? { cost_usd_known: Math.round(r.cost.usd * 10_000) / 10_000 } : {}),
    ...(r.cost.unpriced > 0 ? { unpriced_agents: r.cost.unpriced } : {}), ...(r.phases.length ? { phases: r.phases } : {}),
    ...(r.failures.length ? { failures: r.failures } : {}), ...(r.logs.length ? { logs: r.logs.slice(-60) } : {}),
  }
}
function snapshotEventMetadata(s: SpawnedAgentSnapshot): Omit<ClaudeAgentEvent, 'agentId' | 'event' | 'name' | 'output' | 'previousStatus' | 'seq' | 'status'> {
  return {
    title: s.title, ...(s.sourceAgentId === undefined ? {} : { sourceAgentId: s.sourceAgentId }), ...(s.creatorAgentId === undefined ? {} : { creatorAgentId: s.creatorAgentId }),
    ...(s.parentAgentId === undefined ? {} : { parentAgentId: s.parentAgentId }), ...(s.model === undefined ? {} : { model: s.model }), ...(s.rules === undefined ? {} : { rules: s.rules }),
    ...(s.toolsets === undefined ? {} : { toolsets: s.toolsets }), ...(s.apiCalls === undefined ? {} : { apiCalls: s.apiCalls }), ...(s.toolCalls === undefined ? {} : { toolCalls: s.toolCalls }),
    ...(s.inputTokens === undefined ? {} : { inputTokens: s.inputTokens }), ...(s.outputTokens === undefined ? {} : { outputTokens: s.outputTokens }),
    ...(s.reasoningTokens === undefined ? {} : { reasoningTokens: s.reasoningTokens }), ...(s.filesRead === undefined ? {} : { filesRead: s.filesRead }),
    ...(s.filesWritten === undefined ? {} : { filesWritten: s.filesWritten }), ...(s.completionSummary === undefined ? {} : { completionSummary: s.completionSummary }),
  }
}
function optionalRecordString(value: Record<string, unknown>, name: string): string | undefined {
  const f = value[name]; if (f === undefined) return undefined
  if (typeof f !== 'string') throw new ValidationError(name, 'must be a string', f as JsonValue)
  return f.trim() || undefined
}
const normalizeSequence = (v: number): number => Number.isInteger(v) && v >= 0 ? v : 0
const normalizeOwnerId = (v: string | undefined): string => v?.trim() ?? ''
const mailboxScope = (ownerOrSince: string | number): string => typeof ownerOrSince === 'number' ? ALL_MAILBOX_EVENTS : normalizeOwnerId(ownerOrSince)
const eventMatchesScope = (e: ClaudeAgentEvent, scope: string): boolean => scope === ALL_MAILBOX_EVENTS || normalizeOwnerId(e.sourceAgentId) === scope
const contextOwnerId = (c: ToolExecutionContext): string => normalizeOwnerId(c.sessionId) || normalizeOwnerId(c.agentId)
const contextPermissionMode = (c: ToolExecutionContext): PermissionMode | undefined => {
  const v = c.metadata.permission_mode ?? c.metadata.permissionMode
  return v === 'accept-all' || v === 'auto' || v === 'manual' || v === 'plan' ? v : undefined
}
function wakeable<T>(promise: Promise<T>, wake: AbortSignal | undefined, current: () => T): Promise<T> {
  if (!wake) return promise
  if (wake.aborted) { promise.catch(() => undefined); return Promise.resolve().then(current) }
  return new Promise<T>((resolve, reject) => {
    const woke = () => { promise.catch(() => undefined); try { resolve(current()) } catch (e) { reject(e) } }
    wake.addEventListener('abort', woke, { once: true })
    promise.then(v => { wake.removeEventListener('abort', woke); resolve(v) }, e => { wake.removeEventListener('abort', woke); reject(e) })
  })
}
const sleep = (ms: number): Promise<void> => new Promise(resolve => setTimeout(resolve, Math.max(0, ms)))
function parseIsolation(value: unknown): 'worktree' | undefined {
  if (value === undefined || value === '') return undefined
  if (value === 'worktree') return value
  throw new ValidationError('isolation', 'must be worktree when specified', value)
}
