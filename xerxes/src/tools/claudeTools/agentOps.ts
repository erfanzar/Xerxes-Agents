// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { parseWorktreeRef, parseWorktreeSource } from '../../agents/worktreeOptions.js'
import {
  AGENT_INTELLIGENCE_LEVELS,
  parseAgentIntelligence,
  parseAgentIntelligenceConfig,
  resolveAgentIntelligenceSettings,
  resolveAgentIntelligenceTier,
  type AgentIntelligence,
  type AgentIntelligenceConfig,
} from '../../agents/intelligence.js'
import { createHash } from 'node:crypto'
import { ValidationError } from '../../core/errors.js'
import { preflightWorkflow, workflowPreflightPlan, type WorkflowPreflightPorts } from '../../runtime/preflight.js'
import {
  mergePersistedSubagentSnapshots,
  persistedSubagentSnapshotValues,
  replacePersistedSubagentDeliveries,
  type PersistedSubagentDelivery,
} from '../../agents/subagentPersistence.js'
import { ToolRegistry, type ToolExecutionContext } from '../../executors/toolRegistry.js'
import {
  MAX_AGENT_TITLE_LENGTH,
  normalizeAgentTitle,
  type SpawnAgentOptions,
  type SpawnedAgentDescriptor,
  type SpawnedAgentManagerPort,
  type SpawnedAgentSnapshot,
} from '../../operators/subagents.js'
import type { JsonObject, JsonValue, ToolDefinition } from '../../types/toolCalls.js'
import type { PermissionMode } from '../../streaming/permissions.js'
import type { DataTrust } from '../../security/boundaryTypes.js'
import { DEFAULT_BOUNDARY_AGENT, type DataBoundary } from '../../security/dataBoundary.js'
import { optionalBoolean, optionalInteger, optionalString, requiredString } from '../inputs.js'
import { SpawnBudgetExhaustedError, type SubAgentGroup, type SubagentModelSelection, type RetryableSubagentManagerPort } from '../../agents/subagentManager.js'
import type { ToolCapabilities } from '../../executors/toolRegistry.js'
import {
  DEFAULT_WORKFLOW_CONCURRENCY,
  DEFAULT_WORKFLOW_MAX_AGENTS,
  MAX_WORKFLOW_CONCURRENCY,
  runWorkflowScript,
  schemaInstruction,
  type WorkflowAgentOutcome,
  type WorkflowAgentPort,
  type WorkflowAgentRequest,
  type WorkflowRunResult,
} from './workflowScript.js'

const DEFAULT_WAIT_SECONDS = 120

/**
 * How often a blocking wait rewrites the persisted subagent manifest.
 *
 * Bounds how stale the agent panel can be for a session reattached mid-wave;
 * slow on purpose, because the write is only worth anything to a client that
 * is not currently attached.
 */
const MANIFEST_HEARTBEAT_MS = 1_500
const MAILBOX_EVENT_LIMIT = 1_000
const MAX_INLINE_BATCH_RECEIPT_AGENTS = 8
const DEFAULT_TASK_LIST_PAGE_SIZE = 50
const MAX_TASK_LIST_PAGE_SIZE = 50
const POLL_INTERVAL_MS = 25
/** How often a workflow agent refused by a full live-agent cap asks again. */
const SPAWN_BUDGET_RETRY_MS = 250

/**
 * Hard cap on one SpawnAgents batch. Without it a single tool call could spawn
 * an unbounded number of concurrent subagents, each consuming provider API
 * budget and process memory (API-cost/memory denial of service).
 */
const MAX_SPAWN_BATCH_SIZE = 32
/**
 * Maximum concurrent spawn registrations inside one batch. Spawning is a
 * provider-adjacent, memory-heavy operation, so batches run through this
 * bounded pool instead of fully in parallel. Configurable per installation
 * via `ClaudeAgentToolsOptions.spawnConcurrency`.
 */
const DEFAULT_SPAWN_CONCURRENCY = 8
/**
 * Cap on subagent output/error text embedded in mailbox events and wire
 * payloads. MAILBOX_EVENT_LIMIT bounds event count, not bytes, so a runaway
 * child's full lastOutput would otherwise blow up the parent transcript and
 * context window.
 */
const MAX_WIRE_OUTPUT_CHARS = 8_000

const TERMINAL_STATUSES = new Set(['cancelled', 'closed', 'completed', 'error', 'interrupted'])

export interface ClaudeAgentSpec {
  /** Workflow run and phase this agent belongs to. */
  readonly group?: SubAgentGroup | undefined
  readonly isolation?: 'worktree' | undefined
  readonly worktreeRef?: string | undefined
  readonly worktreeSource?: 'working-tree' | undefined
  readonly providerProfile?: string | undefined
  readonly reasoningEffort?: string | undefined
  readonly intelligence?: AgentIntelligence | undefined
  readonly model?: string | undefined
  readonly name?: string
  readonly prompt: string
  readonly subagentType?: string
  readonly title: string
}

export interface ClaudeAgentEvent {
  readonly agentId: string
  readonly apiCalls?: number
  readonly completionSummary?: string
  readonly creatorAgentId?: string
  readonly event: 'agent_output' | 'agent_spawned' | 'agent_status'
  readonly filesRead?: readonly string[]
  readonly filesWritten?: readonly string[]
  readonly inputTokens?: number
  readonly model?: string
  readonly name: string
  readonly output?: string
  readonly outputTokens?: number
  readonly parentAgentId?: string
  readonly previousStatus?: string
  readonly reasoningTokens?: number
  readonly rules?: readonly string[]
  readonly seq: number
  readonly sourceAgentId?: string
  readonly status: string
  readonly title: string
  readonly toolCalls?: number
  readonly toolsets?: readonly string[]
}

/**
 * Captures observable sub-agent lifecycle changes for Claude-compatible
 * `CheckAgentMessages` calls. Hosts may also report their own events through
 * `record` when their runner has richer streamed progress than a snapshot.
 */
export class AgentEventMailbox {
  private readonly cursors = new Map<string, number>()
  private readonly events: ClaudeAgentEvent[] = []
  private floorCursor = 0
  private readonly observed = new Map<string, SpawnedAgentSnapshot>()
  private sequence = 0

  capture(snapshots: readonly SpawnedAgentSnapshot[]): void {
    for (const snapshot of snapshots) {
      const previous = this.observed.get(snapshot.id)
      if (previous === undefined) {
        this.record({
          agentId: snapshot.id,
          event: 'agent_spawned',
          name: snapshot.name,
          status: snapshot.status,
          ...snapshotEventMetadata(snapshot),
        })
      } else if (previous.status !== snapshot.status) {
        this.record({
          agentId: snapshot.id,
          event: 'agent_status',
          name: snapshot.name,
          previousStatus: previous.status,
          status: snapshot.status,
          ...snapshotEventMetadata(snapshot),
        })
      }
      if (snapshot.lastOutput !== undefined && snapshot.lastOutput !== previous?.lastOutput) {
        this.record({
          agentId: snapshot.id,
          event: 'agent_output',
          name: snapshot.name,
          output: snapshot.lastOutput,
          status: snapshot.status,
          ...snapshotEventMetadata(snapshot),
        })
      }
      this.observed.set(snapshot.id, snapshot)
    }
    // Callers pass the manager's complete current view. An agent missing from
    // it has been evicted, and its last snapshot (with unbounded output) would
    // otherwise stay here for the life of the runner.
    const present = new Set(snapshots.map(snapshot => snapshot.id))
    for (const id of this.observed.keys()) {
      if (!present.has(id)) this.observed.delete(id)
    }
  }

  record(event: Omit<ClaudeAgentEvent, 'seq'>): ClaudeAgentEvent {
    // Bound large free-text payloads per event; the event-count limit alone
    // cannot stop one runaway child output from flooding the parent context.
    const bounded = {
      ...event,
      ...(event.output === undefined ? {} : { output: boundedOutput(event.output) }),
      ...(event.completionSummary === undefined ? {} : { completionSummary: boundedOutput(event.completionSummary) }),
    }
    const recorded = Object.freeze({ ...bounded, seq: ++this.sequence })
    this.events.push(recorded)
    if (this.events.length > MAILBOX_EVENT_LIMIT) {
      this.events.splice(0, this.events.length - MAILBOX_EVENT_LIMIT)
      this.floorCursor = Math.max(this.floorCursor, (this.events[0]?.seq ?? this.sequence) - 1)
    }
    return recorded
  }

  drain(sinceSeq?: number): readonly ClaudeAgentEvent[]
  drain(ownerId: string, sinceSeq?: number): readonly ClaudeAgentEvent[]
  drain(ownerOrSince: string | number = 0, scopedSince = 0): readonly ClaudeAgentEvent[] {
    const scope = mailboxScope(ownerOrSince)
    const sinceSeq = typeof ownerOrSince === 'number' ? ownerOrSince : scopedSince
    const after = Math.max(this.floorCursor, this.cursors.get(scope) ?? 0, normalizeSequence(sinceSeq))
    const events = this.events.filter(event => event.seq > after && eventMatchesScope(event, scope))
    this.cursors.set(scope, this.sequence)
    return Object.freeze(events)
  }

  peek(sinceSeq?: number): readonly ClaudeAgentEvent[]
  peek(ownerId: string, sinceSeq?: number): readonly ClaudeAgentEvent[]
  peek(ownerOrSince: string | number = 0, scopedSince = 0): readonly ClaudeAgentEvent[] {
    const scope = mailboxScope(ownerOrSince)
    const sinceSeq = typeof ownerOrSince === 'number' ? ownerOrSince : scopedSince
    const after = normalizeSequence(sinceSeq)
    return Object.freeze(this.events.filter(event => event.seq > after && eventMatchesScope(event, scope)))
  }

  latestSeq(ownerId?: string): number {
    if (ownerId === undefined) return this.sequence
    const scope = normalizeOwnerId(ownerId)
    return this.events.reduce(
      (latest, event) => eventMatchesScope(event, scope) ? Math.max(latest, event.seq) : latest,
      0,
    )
  }
}

export interface ClaudeAgentToolsOptions {
  readonly availableAgents?: readonly { readonly name: string; readonly description: string }[]
  readonly intelligence?: AgentIntelligenceConfig
  /** Resolves an agent type to the runtime descriptor consumed by the manager. */
  readonly agentResolver?: (subagentType: string, model?: string) => SpawnedAgentDescriptor | undefined
  readonly mailbox?: AgentEventMailbox
  readonly manager: RetryableSubagentManagerPort
  /** Manifest-refresh cadence during a blocking wait; test seam for the 1.5s default. */
  readonly manifestHeartbeatMs?: number
  readonly now?: () => number
  /**
   * Maximum concurrent spawn registrations inside one SpawnAgents batch.
   * Defaults to 8; must be a positive integer. Batches themselves are always
   * capped at 32 agents regardless of this setting.
   */
  readonly spawnConcurrency?: number
  /**
   * Published-price cost of one agent's usage, for workflow totals. Undefined
   * when no price is published — reported as unpriced, never as $0.
   */
  readonly estimateCostUsd?: (model: string, usage: { readonly input: number; readonly output: number; readonly cacheRead: number; readonly cacheWrite: number }, providerProfile?: string) => number | undefined
  /** Workflow-only host observations; unavailable checks are explicitly reported as skipped. */
  readonly workflowPreflight?: WorkflowPreflightPorts
  /** Associates explicitly detached work with the active parent turn. */
  readonly backgroundAgents?: {
    consume(snapshots: readonly SpawnedAgentSnapshot[]): void
    deliveredState?(): readonly PersistedSubagentDelivery[]
    track(snapshots: readonly SpawnedAgentSnapshot[]): void
    trackedIds?(sourceAgentId: string): readonly string[]
  }
  /**
   * Local/cloud data boundary. When present and enabled, a tainted child's
   * result is withheld from a cloud-trust parent and a selection that would
   * move work from a local tier to a cloud-trust model is refused. Absent (or
   * mode off) = unchanged behavior.
   */
  readonly dataBoundary?: ClaudeAgentDataBoundary
}

export interface ClaudeAgentDataBoundary {
  readonly boundary: DataBoundary
  /** Trust of a model on a profile (the parent's profile when providerProfile is omitted). */
  trustOf(model: string, providerProfile?: string): DataTrust
  /** Trust of the model running the parent conversation. */
  parentTrust(): DataTrust
}

export const CLAUDE_AGENT_TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  definition('AgentTool', 'Delegate one self-contained task whose work would flood your context (broad search, parallel investigation, isolated review). The subagent does NOT see this conversation, so the prompt must stand alone. Do not delegate a single read or edit you can do yourself; for several independent tasks use one SpawnAgents call. status=running after the wait means still working, not failed: collect it with AwaitAgents instead of respawning.', {
    prompt: stringSchema('Complete brief for an agent that sees none of this conversation: goal, relevant paths, constraints, what is already known, and the result shape you want.'),
    title: titleSchema('Short human-readable title describing this delegated task.'),
    description: titleSchema('Short task description; accepted as an alternative to title.'),
    resume: stringSchema('Resume an existing subagent by its returned id, retaining its conversation. Terminal agents may change model, provider_profile or reasoning_effort; omitted selectors retain the saved settings. Running agents cannot be reconfigured.'),
    subagent_type: stringSchema('Agent definition to run.'),
    worktree_source: { type: 'string', enum: ['working-tree'], description: 'Copy current tracked and untracked non-ignored files into the isolated checkout. Requires isolation=worktree; mutually exclusive with worktree_ref.' },
    worktree_ref: stringSchema('Optional Git revision for worktree isolation. Defaults to HEAD. Resolved at each allocation; use a commit ID for a fixed baseline.'),
    isolation: { type: 'string', enum: ['worktree'], description: 'Run in a separate Git checkout. Requires a configured native worktree adapter; starts at committed HEAD.' },
    name: stringSchema('Stable subagent name.'),
    model: stringSchema('Exact model id from list_available_models; pass the provider_profile it was listed under. Takes precedence over intelligence presets.'),
    provider_profile: stringSchema('Profile the model was listed under in list_available_models. Requires explicit model for a new agent; resume retains the saved model when omitted.'),
    reasoning_effort: stringSchema('One of that entry\'s reasoning_efforts from list_available_models; omit when it lists none. Requires explicit model for a new agent; resume retains omitted selectors.'),
    intelligence: { type: 'string', enum: [...AGENT_INTELLIGENCE_LEVELS], description: 'Choose light for simple tasks, balanced for normal work, smart for difficult reasoning. Uses user-configured model mappings; omit to use the configured default.' },
    run_in_background: booleanSchema('Return the agent id at once instead of waiting (same as wait=false).', false),
    wait: booleanSchema('Wait for the subagent to finish.', true),
    timeout: numberSchema('Maximum seconds to wait.'),
  }, ['prompt']),
  definition('SendMessageTool', 'Send follow-up work to a subagent. Running agents queue it; finished, failed or interrupted agents (including ones from earlier turns or before a runtime restart) continue under the same id with their saved conversation and configuration, so a failed agent is retried this way rather than respawned. Returns after accepting input without waiting for completion. Explicitly closed agents must be resumed with AgentTool first. Prefer this over a new spawn when that agent already has the needed context.', {
    target: stringSchema('Subagent id or stable name.'),
    message: stringSchema('Message for the subagent.'),
    model: stringSchema('New model for a terminal agent; keeps its id and saved conversation. Running agents cannot change settings.'),
    provider_profile: stringSchema('Provider profile for a terminal agent. Omit to retain the saved profile.'),
    reasoning_effort: stringSchema('Reasoning effort for a terminal agent. Omit to retain the saved effort.'),
  }, ['target', 'message']),
  definition('TaskCreateTool', 'Start a background subagent without waiting; same as AgentTool with run_in_background=true.', {
    isolation: { type: 'string', enum: ['worktree'], description: 'Run in a separate Git checkout using the native worktree adapter.' },
    worktree_ref: stringSchema('Git revision for worktree isolation. Defaults to HEAD.'),
    worktree_source: { type: 'string', enum: ['working-tree'], description: 'Copy current tracked and untracked non-ignored files. Requires isolation=worktree; omit worktree_ref or use HEAD.' },
    model: stringSchema('Exact model id from list_available_models; pass the provider_profile it was listed under. Takes precedence over intelligence presets.'),
    provider_profile: stringSchema('Profile the model was listed under in list_available_models. Requires explicit model.'),
    reasoning_effort: stringSchema('One of that entry\'s reasoning_efforts from list_available_models; omit when it lists none. Requires explicit model.'),
    intelligence: { type: 'string', enum: [...AGENT_INTELLIGENCE_LEVELS], description: 'User-configured model capability tier.' },
    prompt: stringSchema('Complete brief for an agent that sees none of this conversation: goal, relevant paths, constraints, what is already known, and the result shape you want.'),
    title: titleSchema('Short human-readable title describing this background task.'),
    name: stringSchema('Stable subagent name.'),
    subagent_type: stringSchema('Agent definition to run.'),
  }, ['prompt', 'title']),
  definition('SpawnAgents', 'Run several independent subagents in one call instead of repeated AgentTool calls. Split by independent slice (per module or question), not by steps of one sequential chain. Agents share no context with you or each other, so each prompt must stand alone. Do not give two agents edits to the same files unless each uses isolation=worktree. Agents still running at the timeout are not failed: collect them with AwaitAgents. For more than 32 agents, or work in stages (find, then verify), use Workflow.', {
    agents: {
      description: `JSON array of {title, prompt, name?, subagent_type?, provider_profile?, model?, reasoning_effort?, intelligence?}. Every agent needs a short title. One batch accepts at most ${MAX_SPAWN_BATCH_SIZE} agents; spawn registrations run through a bounded concurrency pool.`,
      type: 'array',
      minItems: 1,
      maxItems: MAX_SPAWN_BATCH_SIZE,
      items: {
        type: 'object',
        additionalProperties: false,
        required: ['title', 'prompt'],
        properties: {
          title: titleSchema('Short human-readable title for this delegated task.'),
          worktree_source: { type: 'string', enum: ['working-tree'], description: 'Capture parent uncommitted files; mutually exclusive with worktree_ref.' },
          worktree_ref: stringSchema('Optional Git revision; requires isolation=worktree. Defaults to HEAD.'),
          isolation: { type: 'string', enum: ['worktree'], description: 'Separate Git checkout; requires a configured native worktree adapter.' },
          prompt: stringSchema('Complete brief for an agent that sees none of this conversation: goal, relevant paths, constraints, what is already known, and the result shape you want.'),
          name: stringSchema('Optional stable subagent handle.'),
          subagent_type: stringSchema('Agent definition to run.'),
          model: stringSchema('Exact model id from list_available_models; pass the provider_profile it was listed under. Takes precedence over intelligence presets.'),
    provider_profile: stringSchema('Profile the model was listed under in list_available_models. Requires explicit model.'),
    reasoning_effort: stringSchema('One of that entry\'s reasoning_efforts from list_available_models; omit when it lists none. Requires explicit model.'),
          intelligence: { type: 'string', enum: [...AGENT_INTELLIGENCE_LEVELS], description: 'Choose light for simple tasks, balanced for normal work, smart for difficult reasoning. Uses user-configured model mappings; omit to use the configured default.' },
        },
      },
    },
    wait: booleanSchema('Default true. Wait for all spawned agents. If false, the parent runtime still joins required results before the turn ends.', true),
    timeout: numberSchema('Maximum seconds to wait for the batch.'),
  }, ['agents']),
  definition('TaskGetTool', 'Return one currently attached subagent status. Use only an exact id or name returned by the current TaskListTool result.', {
    task_id: stringSchema('Exact subagent id or stable name from the current TaskListTool result; do not retry stale targets.'),
  }, ['task_id']),
  definition('TaskListTool', 'List a compact page of subagent tasks attached to the current runtime. Use offset pagination while a full page is returned. If the first page returns [], stale names and ids are not queryable; do not retry them.', {
    offset: { type: 'integer', minimum: 0, default: 0, description: 'Zero-based task offset.' },
    limit: { type: 'integer', minimum: 1, maximum: MAX_TASK_LIST_PAGE_SIZE, default: DEFAULT_TASK_LIST_PAGE_SIZE, description: 'Maximum compact task rows to return.' },
  }),
  definition('TaskOutputTool', 'Read saved subagent output without rerunning it. Long outputs are paginated: follow the returned next offset until no continuation is shown. Completed agents retain their output.', {
    task_id: stringSchema('Subagent id or stable name.'),
    offset: { type: 'integer', minimum: 0, default: 0, description: 'Character offset from the previous output page.' },
    limit: { type: 'integer', minimum: 1, maximum: MAX_WIRE_OUTPUT_CHARS, default: MAX_WIRE_OUTPUT_CHARS, description: 'Maximum output characters in this page.' },
  }, ['task_id']),
  definition('TaskStopTool', 'Cancel and close one subagent this conversation owns: any in-flight turn is aborted and the agent '
    + 'stops taking work. Use it for irrelevant, stuck or runaway agents, not to pause one that is merely waiting (a '
    + 'waiting agent costs nothing). Read the output you still need with TaskOutputTool before stopping. A closed '
    + 'agent no longer accepts SendMessageTool/TaskUpdateTool follow-ups until it is resumed with AgentTool. task_id '
    + 'must be an exact id or name from the current TaskListTool result.', {
    task_id: stringSchema('Subagent id or stable name.'),
  }, ['task_id']),
  definition('TaskUpdateTool', 'Queue a follow-up message for one running subagent this conversation owns (NOT for session checklists/todos — use TodoWriteTool to track your plan or checklist). Same delivery as '
    + 'SendMessageTool. A running agent reads it at its next step; it does not interrupt the current step (use '
    + 'ResetAgent to replace the task outright). The call returns the agent snapshot as soon as the message is '
    + 'accepted, not when it has been acted on, so collect the result with AwaitAgents and TaskOutputTool. The '
    + 'message is all the agent sees from you: make it self-contained.', {
    task_id: stringSchema('Subagent id or stable name.'),
    message: stringSchema('Update message.'),
  }, ['task_id', 'message']),
  definition('AwaitAgents', 'Block until attached subagents finish; use this instead of polling TaskListTool or PeekAgent. Omit agent_ids to wait on the tracked cohort; explicit targets must come from the current TaskListTool result. wake_reason=timeout means still working, not failed: call again with a larger timeout_seconds instead of respawning. wake_reason=steer means the user just sent you a message: read it, then wait again if the agents are still needed. Finished is not succeeded: check each status (completed vs error, cancelled, interrupted) before relying on its output.', {
    agent_ids: {
      description: 'Optional array of exact subagent ids or names returned by the current TaskListTool result. Do not retry stale targets.',
      type: 'array',
      items: { type: 'string' },
    },
    wake_on: { type: 'string', enum: ['any', 'all', 'none'], default: 'all', description: 'all (default): return when every target has finished. any: return when the first finishes. none: wait out the full timeout.' },
    timeout_seconds: numberSchema('Maximum seconds to block (default 30).'),
  }),
  definition('CheckAgentMessages', 'Read lifecycle events (started, finished, failed, and similar) from the subagents this '
    + 'conversation owns. By default the read DRAINS the mailbox: returned events are consumed and will not come '
    + 'back on a later call, so pass peek=true to look without consuming. since_seq skips events at or below that '
    + 'sequence; the reply carries latest_seq to pass next time. To wait for agents to finish use AwaitAgents '
    + 'instead of calling this in a loop.', {
    since_seq: { type: 'integer', minimum: 0, default: 0 },
    peek: booleanSchema('Do not advance the mailbox cursor.'),
  }),
  definition('PeekAgent', 'Return one current managed-subagent snapshot. Use an exact id or name from the current TaskListTool result and do not retry stale targets.', {
    target: stringSchema('Exact subagent id or stable name from the current TaskListTool result; do not retry stale targets.'),
  }, ['target']),
  definition('ResetAgent', 'Interrupt one subagent this conversation owns and restart it under the same id with a '
    + 'replacement task: whatever it was doing is cancelled, then new_prompt is sent as an interrupting message. '
    + 'Omitting new_prompt re-sends its last input, which is refused when the agent never had one. Use it to '
    + 'redirect an agent that went off course; to add information without cancelling its work use SendMessageTool '
    + 'instead. Collect the new result with AwaitAgents.', {
    target: stringSchema('Subagent id or stable name.'),
    new_prompt: stringSchema('Replacement task; defaults to its last input.'),
  }, ['target']),
  definition('Workflow', [
    'Run a JavaScript orchestration script that fans work out to many subagents and combines what they return: reviews, audits, migrations, broad searches, multi-angle verification, anything with independent parts or stages.',
    'Prefer it to a series of AgentTool/SpawnAgents calls once work splits into more than a few pieces or needs stages (find, then verify, then synthesize). There is no limit on how many agents a script starts; concurrency only bounds how many run at once.',
    'The script is the body of an async function. Globals: agent(prompt, opts) resolves to the agent\'s final text, or a parsed value when opts.schema is given, and rejects on failure; parallel([functions or promises]) waits for all and turns failures into null; pipeline(items, ...stages) sends each item through the stages independently, stage(previous, item, index), a throwing stage drops that item to null; phase(title) groups the agents that follow; log(...values); args; budget.spent() and budget.remaining(). return the value you want back.',
    'select(candidates, { judge, baseline: 0, score?, judgeOptions?, seed? }) blindly shuffles 1–26 values or { value, label? } candidates, commits one anonymous judge choice before scoring, and explicitly falls back to baseline on judge or chosen-score failure/regression; one candidate needs no judge.',
    'agent opts: label, phase, model, profile (provider profile), intelligence, effort, type (subagent type), isolation: "worktree", schema (JSON Schema for a structured reply), timeout_ms.',
    'A run that failed, timed out or was stopped can be resumed with resume=<workflow_id>; nothing it finished is redone.',
    'Set expect_agents for an exact run-count ledger (duplicate labels are reported before count mismatches); expect_agents or explicit max_agents above 10 triggers preflight before any agents start, with unavailable checks noted.',
    'Every agent starts with no context, so each prompt must stand alone. The script itself has no files, shell or network; agents do the work. Choose a model per agent: a fast, cheap model for mechanical reading, search and classification, a stronger one for judgement and synthesis.',
  ].join(' '), {
    script: stringSchema('JavaScript body of an async function using agent, parallel, pipeline, phase, log, args and budget. return the result.'),
    name: stringSchema('Short name shown for this run, e.g. "Review vnext".'),
    args: { description: 'Any JSON value, available to the script as args.' },
    concurrency: { type: 'integer', minimum: 1, maximum: MAX_WORKFLOW_CONCURRENCY, description: `Agents running at once (default ${DEFAULT_WORKFLOW_CONCURRENCY}). Not a limit on the total.` },
    max_agents: { type: 'integer', minimum: 1, description: `Runaway guard on agents started in total (default ${DEFAULT_WORKFLOW_MAX_AGENTS}).` },
    expect_agents: { type: 'integer', minimum: 1, description: 'Exact number of agent() calls expected to start, including completed results reused on resume. Duplicate labels and mismatches are reported without discarding results.' },
    token_budget: { type: 'integer', minimum: 1, description: 'Stop starting agents once they have used this many tokens; also budget.total in the script.' },
    timeout_minutes: numberSchema('Stop the whole run after this many minutes.'),
    resume: stringSchema('Resume an earlier run by its workflow_id instead of starting over: agents that finished return their saved results at once, agents that failed, were stopped or cut off continue in their own conversation, and only new work starts new agents. Omit script to rerun the saved one; pass it to rerun an edited script.'),
  }, []),
  definition('HandoffTool', 'Hand work to a specialist agent type with a reason and context summary; it waits and returns the specialist\'s output to you, like AgentTool with subagent_type.', {
    target_agent: stringSchema('Agent type receiving the handoff.'),
    reason: stringSchema('Why the handoff is needed.'),
    context_summary: stringSchema('Compact context handed to the target.'),
    prompt: stringSchema('Specific task for the target.'),
    timeout: numberSchema('Maximum seconds to wait.'),
  }, ['target_agent', 'reason']),
]

/** Register the non-duplicative Claude-Code-compatible subagent surface. */
export function registerClaudeAgentTools(
  registry: ToolRegistry,
  options: ClaudeAgentToolsOptions,
  agentId = 'default',
): readonly ToolDefinition[] {
  const adapter = new ClaudeAgentTools(options)
  const config = parseAgentIntelligenceConfig(options.intelligence)
  const tiers = AGENT_INTELLIGENCE_LEVELS.filter(level => config[level]).map(level => `${level}=${typeof config[level] === 'string' ? config[level] : JSON.stringify(config[level])}`).join(', ')
  const catalog = options.availableAgents?.length
    ? '\nAvailable subagent types (choose by description, or use the exact type requested by the user):\n' + options.availableAgents.map(agent => `- ${agent.name}: ${agent.description}`).join('\n')
    : ''
  const definitions = CLAUDE_AGENT_TOOL_DEFINITIONS.map(tool => ['AgentTool', 'TaskCreateTool', 'SpawnAgents', 'Workflow'].includes(tool.function.name)
    ? { ...tool, function: { ...tool.function, parameters: configuredIntelligenceSchema(tool.function.parameters, config), description: `${tool.function.description} Intelligence default: ${config.default ?? 'inherit'}. Configured tiers: ${tiers || 'none; omit intelligence and inherit, or specify model'}.${catalog}` } }
    : tool)
  for (const tool of definitions) {
    const workflow = tool.function.name === 'Workflow'
    const capabilities = workflow
      ? WORKFLOW_CAPABILITIES
      : READ_ONLY_AGENT_TOOLS.has(tool.function.name)
        ? READ_ONLY_AGENT_CAPABILITIES
        : undefined
    registry.replace(
      tool,
      (inputs, context, signal) => adapter.execute(tool.function.name, inputs, context, signal),
      agentId,
      capabilities,
      workflow ? WORKFLOW_GUIDANCE : undefined,
    )
  }
  return definitions
}

const READ_ONLY_AGENT_TOOLS = new Set([
  'TaskListTool',
  'TaskGetTool',
  'TaskOutputTool',
  'PeekAgent',
  'CheckAgentMessages',
  'AwaitAgents',
])

const READ_ONLY_AGENT_CAPABILITIES: Partial<ToolCapabilities> = {
  concurrencySafe: true,
  defer: false,
  destructive: false,
  interruptBehavior: 'cancel',
  openWorld: false,
  readOnly: true,
}

/**
 * The script runs as the user in its own process, so the tool is gated like
 * `exec_command`; stopping the turn stops the script and every agent it started.
 */
const WORKFLOW_CAPABILITIES: Partial<ToolCapabilities> = {
  concurrencySafe: false,
  defer: false,
  destructive: true,
  interruptBehavior: 'cancel',
  openWorld: true,
  readOnly: false,
}

const WORKFLOW_GUIDANCE = [
  'Choose the shape by how the work splits; the user does not need to ask.',
  '- Work alone: one file or symbol, a single fact, a small edit, or steps where each depends on the last (debugging a hypothesis, then the next one). Agents start from zero and would re-read what you already know.',
  '- AgentTool: one self-contained side task whose reading would flood your context (map a subsystem, survey an unfamiliar library) while you continue.',
  '- SpawnAgents: a handful (2–8) of independent, similar-sized tasks with no later stage.',
  '- Workflow: many independent pieces, or any job with stages. Typical shapes:',
  '  · Review or audit: slice the diff or tree (by module, ~10–25 files each) → one reviewer per slice with a findings schema → one skeptic per finding told to refute it → return only survivors, most severe first.',
  '  · Find all X / sweep: one agent per directory or pattern → dedupe in the script → return the list.',
  '  · Migration or mechanical edit across many files: one agent per disjoint file group (isolation: "worktree" when groups could collide) → a verify agent runs the tests.',
  '  · Research: several angles in parallel (docs, code, issues, benchmarks) → one synthesis agent with the strongest model.',
  '  · Check a claim before relying on it: 3 independent skeptics; accept only if most cannot refute it.',
  '  · Debugging with competing theories: one agent per hypothesis, each told to prove or kill it with a concrete experiment.',
  '  · Benchmarks or test matrices: one agent per configuration → a table.',
  '  · Pick the best of several alternatives (competing fixes, designs, drafts, prompts): generate each candidate in its own agent (isolation: "worktree" for code), then call select(candidates, { judge, baseline: 0, score }) with the current/unchanged option as candidate 0. The judge sees them shuffled and anonymous, the choice is committed before scoring, and a regression falls back to the baseline. Use it instead of judging your own candidates by eye.',
  'Whenever you know how many agents the script should start (one per slice, file group or candidate), pass expect_agents with that number and give every agent a unique label. The result then reports started/completed/failed against it and flags duplicate labels, so a silently dropped or doubled slice is visible; above 10 it also runs preflight (worktree support, provider credentials, quota) before any agent spends money. Treat a reported mismatch as unfinished work, not success.',
  'Shape: phase("Find"); const found = await parallel(slices.map(s => () => agent(prompt(s), { label: s.name, model: FAST, schema })));  then phase("Verify") over the flattened findings with a stronger model, then return a compact summary. pipeline() lets each item move to the next stage without waiting for the slowest one.',
  'Set model on every agent deliberately — agents without one inherit this conversation\'s model, often the most expensive. Use a fast, cheap model from the models list (or list_available_models) for mechanical reading, search, extraction and classification, and your strongest model for design decisions, verification of subtle claims, and the final synthesis.',
  'Costs to weigh: every agent re-reads its inputs and pays its own prompt, so total tokens rise even as your context stays small, and parallel agents drain plan quotas faster. Do not fan out work you could finish in a few tool calls. Give each agent a self-contained prompt with scope, paths, constraints and the exact output wanted.',
  'Return only what you need from the script; agents\' full outputs stay in the agent panel. Read the returned failures, logs and cost before concluding, and report the cost when it is known.',
].join('\n')

/** Advertise only configured choices, including the nested swarm item schema. */
function configuredIntelligenceSchema(schema: Readonly<Record<string, unknown>>, config: AgentIntelligenceConfig): Record<string, unknown> {
  const tiers = AGENT_INTELLIGENCE_LEVELS.filter(level => config[level])
  const copy = structuredClone(schema)
  const visit = (input: unknown): void => {
    if (!input || typeof input !== 'object' || Array.isArray(input)) return
    const value = input as Record<string, unknown>
    const properties = value.properties as Record<string, unknown> | undefined
    if (properties && typeof properties === 'object' && !Array.isArray(properties) && 'intelligence' in properties) {
      if (!tiers.length) delete properties.intelligence
      else properties.intelligence = { type: 'string', enum: [...tiers], description: 'Configured model tier. Omit to use the default. Ignored when an explicit model is supplied.' }
    }
    for (const child of Object.values(value)) {
      if (Array.isArray(child)) child.forEach(visit)
      else visit(child)
    }
  }
  visit(copy)
  return copy
}

function resumeModelSelection(inputs: JsonObject): SubagentModelSelection | undefined {
  const selection: { model?: string; providerProfile?: string; reasoningEffort?: string } = {}
  for (const [field, key] of [['model', 'model'], ['provider_profile', 'providerProfile'], ['reasoning_effort', 'reasoningEffort']] as const) {
    const value = optionalString(inputs, field)
    if (value === undefined) continue
    if (!value.trim()) throw new ValidationError(field, 'must be a non-empty string', value)
    selection[key] = value.trim()
  }
  return Object.keys(selection).length ? selection : undefined
}

/** Adapter that maps Claude-style task calls onto the Bun `SpawnedAgentManager`. */
export class ClaudeAgentTools {
  private readonly intelligence: AgentIntelligenceConfig
  private readonly mailbox: AgentEventMailbox
  private readonly manifestHeartbeatMs: number
  private readonly now: () => number
  private readonly rolledBackIds = new Set<string>()
  private readonly spawnConcurrency: number
  private readonly options: ClaudeAgentToolsOptions
  /** Specs already resolved (and boundary-checked); a second resolve must not re-apply the default tier. */
  private readonly resolvedSpecs = new WeakSet<ClaudeAgentSpec>()

  constructor(options: ClaudeAgentToolsOptions) {
    // Every snapshot the tools read passes through the boundary once, so no
    // result path (wire, TaskOutput, handoff, workflow, mailbox, background
    // delivery, manifest) can forward a withheld result. No boundary: the
    // caller's manager is used as is.
    this.options = options.dataBoundary === undefined
      ? options
      : { ...options, manager: boundaryGuardedManager(options.manager, options.dataBoundary) }
    this.intelligence = parseAgentIntelligenceConfig(options.intelligence)
    this.mailbox = options.mailbox ?? new AgentEventMailbox()
    this.now = options.now ?? (() => Date.now())
    const heartbeat = options.manifestHeartbeatMs ?? MANIFEST_HEARTBEAT_MS
    if (!Number.isFinite(heartbeat) || heartbeat <= 0) {
      throw new ValidationError('manifestHeartbeatMs', 'must be a positive number of milliseconds', heartbeat)
    }
    this.manifestHeartbeatMs = heartbeat
    const concurrency = options.spawnConcurrency ?? DEFAULT_SPAWN_CONCURRENCY
    if (!Number.isInteger(concurrency) || concurrency < 1) {
      throw new ValidationError('spawnConcurrency', 'must be a positive integer', concurrency)
    }
    this.spawnConcurrency = concurrency
  }

  async execute(
    name: string,
    inputs: JsonObject,
    context: ToolExecutionContext,
    signal?: AbortSignal,
  ): Promise<unknown> {
    try {
      if (signal?.aborted && ['AgentTool', 'TaskCreateTool', 'SpawnAgents', 'HandoffTool'].includes(name)) {
        throw signal.reason ?? new Error('Subagent spawn cancelled')
      }
      switch (name) {
        case 'AgentTool': return await this.agentTool(inputs, context, signal)
        case 'SendMessageTool': return await this.sendMessage(inputs, context, signal)
        case 'TaskCreateTool': return await this.taskCreate(inputs, context, signal)
        case 'SpawnAgents': return await this.spawnAgents(inputs, context, signal)
        case 'TaskGetTool': return this.taskGet(requiredString(inputs, 'task_id'), context, 'task_id')
        case 'TaskListTool': return this.taskList(inputs, context)
        case 'TaskOutputTool': return this.taskOutput(requiredString(inputs, 'task_id'), context, inputs, 'task_id')
        case 'TaskStopTool': return this.taskStop(requiredString(inputs, 'task_id'), context, 'task_id')
        case 'TaskUpdateTool': return await this.taskUpdate(inputs, context)
        case 'AwaitAgents': return await this.awaitAgents(inputs, context, signal)
        case 'CheckAgentMessages': return this.checkMessages(inputs, context)
        case 'PeekAgent': return this.taskGet(requiredString(inputs, 'target'), context)
        case 'ResetAgent': return await this.resetAgent(inputs, context)
        case 'HandoffTool': return await this.handoff(inputs, context, signal)
        case 'Workflow': return await this.workflow(inputs, context, signal)
        default: throw new ValidationError('tool', 'is not handled by ClaudeAgentTools', name)
      }
    } finally {
      this.persistContext(context)
    }
  }

  private async agentTool(
    inputs: JsonObject,
    context: ToolExecutionContext,
    signal?: AbortSignal,
  ): Promise<Record<string, unknown>> {
    const prompt = requiredString(inputs, 'prompt')
    const resume = optionalString(inputs, 'resume')?.trim()
    if (resume) {
      for (const field of ['intelligence', 'isolation', 'worktree_ref', 'worktree_source']) {
        if (inputs[field] !== undefined) throw new ValidationError(field, 'cannot reconfigure an existing agent while resuming; spawn a new agent for different settings', inputs[field])
      }
      const previous = this.requireSnapshot(resume, context, 'resume')
      const requestedType = optionalString(inputs, 'subagent_type')?.trim()
      if (requestedType && requestedType !== previous.promptProfile) throw new ValidationError('subagent_type', 'cannot change the profile of a resumed agent', requestedType)
      const selection = resumeModelSelection(inputs)
      this.assertRetrySelection(previous, selection)
      const snapshot = isTerminal(previous) && this.options.manager.retry
        ? await this.options.manager.retry(previous.id, { message: prompt, ...(context.sessionId ? { sourceAgentId: context.sessionId } : {}), ...(selection ? { selection } : {}), ...(signal ? { signal } : {}) })
        : await this.options.manager.sendInput(previous.id, { message: prompt })
      this.capture()
      if (snapshot.rules?.includes('background') || optionalBoolean(inputs, 'run_in_background', false) || !optionalBoolean(inputs, 'wait', true)) {
        this.observeBackgroundState([snapshot])
        return agentSnapshotWire(snapshot)
      }
      try {
        const settled = await this.waitFor([snapshot.id], timeoutMilliseconds(inputs, 'timeout', DEFAULT_WAIT_SECONDS), signal, context)
        const final = settled[0] ?? snapshot
        this.observeBackgroundState([final])
        return agentSnapshotWire(final)
      } catch (error) {
        if (signal?.aborted) this.keepAfterAbort([snapshot.id], context)
        throw error
      }
    }
    const isolation = parseIsolation(inputs.isolation)
    const name = optionalString(inputs, 'name')?.trim()
    const subagentType = optionalString(inputs, 'subagent_type')?.trim()
    const model = optionalString(inputs, 'model')?.trim()
    const spec: ClaudeAgentSpec = {
      isolation,
      worktreeRef: parseWorktreeRef(inputs.worktree_ref === '' || inputs.worktree_ref === null ? undefined : inputs.worktree_ref),
      worktreeSource: parseWorktreeSource(inputs.worktree_source),
      providerProfile: optionalString(inputs, 'provider_profile'),
      reasoningEffort: optionalString(inputs, 'reasoning_effort'),
      intelligence: parseAgentIntelligence(inputs.intelligence),
      prompt,
      title: normalizeAgentTitle(optionalString(inputs, 'title')?.trim() || optionalString(inputs, 'description')?.trim() || prompt.slice(0, MAX_AGENT_TITLE_LENGTH)),
      ...(name ? { name } : {}),
      ...(subagentType ? { subagentType } : {}),
      ...(model ? { model } : {}),
    }
    const snapshot = await this.spawnSpec(spec, context, signal)
    const background = snapshot.rules?.includes('background') || optionalBoolean(inputs, 'run_in_background', false)
    if (background || !optionalBoolean(inputs, 'wait', true)) {
      this.observeBackgroundState([snapshot])
      return agentSnapshotWire(snapshot)
    }
    try {
      const settled = await this.waitFor([snapshot.id], timeoutMilliseconds(inputs, 'timeout', DEFAULT_WAIT_SECONDS), signal, context)
      const final = settled[0] ?? snapshot
      this.observeBackgroundState([final])
      return agentSnapshotWire(final)
    } catch (error) {
      if (signal?.aborted) this.keepAfterAbort([snapshot.id], context)
      throw error
    }
  }

  private assertRetrySelection(previous: SpawnedAgentSnapshot, selection: SubagentModelSelection | undefined): void {
    if (!selection) return
    if (!isTerminal(previous)) throw new ValidationError('selection', 'cannot reconfigure a running agent; wait for it to finish or stop it first', previous.id)
    if (!this.options.manager.retry) throw new ValidationError('selection', 'this host cannot reconfigure a saved agent', previous.id)
  }

  private async sendMessage(inputs: JsonObject, context: ToolExecutionContext, signal?: AbortSignal): Promise<Record<string, unknown>> {
    const previous = this.requireSnapshot(requiredString(inputs, 'target'), context)
    const message = requiredString(inputs, 'message')
    const selection = resumeModelSelection(inputs)
    this.assertRetrySelection(previous, selection)
    if (selection && previous.closed) throw new ValidationError('target', 'is closed; explicitly resume the agent before sending more work', previous.id)
    const snapshot = selection && this.options.manager.retry
      ? await this.options.manager.retry(previous.id, { message, ...(context.sessionId ? { sourceAgentId: context.sessionId } : {}), selection, ...(signal ? { signal } : {}) })
      : await this.options.manager.sendInput(previous.id, { message })
    this.capture()
    this.observeBackgroundState([snapshot])
    return agentSnapshotWire(snapshot)
  }

  private async taskCreate(inputs: JsonObject, context: ToolExecutionContext, signal?: AbortSignal): Promise<Record<string, unknown>> {
    const name = optionalString(inputs, 'name')?.trim()
    const subagentType = optionalString(inputs, 'subagent_type')?.trim()
    const spec: ClaudeAgentSpec = {
      isolation: parseIsolation(inputs.isolation),
      worktreeRef: parseWorktreeRef(inputs.worktree_ref === '' || inputs.worktree_ref === null ? undefined : inputs.worktree_ref),
      worktreeSource: parseWorktreeSource(inputs.worktree_source),
      providerProfile: optionalString(inputs, 'provider_profile'),
      reasoningEffort: optionalString(inputs, 'reasoning_effort'),
      intelligence: parseAgentIntelligence(inputs.intelligence),
      model: optionalString(inputs, 'model'),
      prompt: requiredString(inputs, 'prompt'),
      title: normalizeAgentTitle(requiredString(inputs, 'title')),
      ...(name ? { name } : {}),
      ...(subagentType ? { subagentType } : {}),
    }
    const snapshot = await this.spawnSpec(spec, context, signal)
    this.observeBackgroundState([snapshot])
    return agentSnapshotWire(snapshot)
  }

  private async spawnAgents(
    inputs: JsonObject,
    context: ToolExecutionContext,
    signal?: AbortSignal,
  ): Promise<readonly Record<string, unknown>[] | Record<string, unknown>> {
    const specs = parseAgentSpecs(inputs.agents).map(spec => this.resolveSpec(spec, context))
    if (!specs.length) throw new ValidationError('agents', 'must contain at least one agent specification', inputs.agents)
    if (specs.length > MAX_SPAWN_BATCH_SIZE) {
      throw new ValidationError(
        'agents',
        `must contain at most ${MAX_SPAWN_BATCH_SIZE} agent specifications per batch; split larger cohorts into multiple SpawnAgents calls`,
        specs.length,
      )
    }
    const registration = await settleWithConcurrency(
      specs,
      this.spawnConcurrency,
      spec => this.spawnSpec(spec, context, signal),
      signal,
    )
    const results = registration.results
    const failures = results.filter((result): result is PromiseRejectedResult => result.status === 'rejected')
    const snapshots = results
      .filter((result): result is PromiseFulfilledResult<SpawnedAgentSnapshot> => result.status === 'fulfilled')
      .map(result => result.value)
    const registrationFailure = (registration.stopped
      ? registration.reason
      : failures[0]?.reason) ?? new Error('Subagent spawn registration failed')
    if (registration.stopped || failures.length) {
      const cleanupErrors: unknown[] = []
      const rolledBack: SpawnedAgentSnapshot[] = []
      for (const snapshot of snapshots) {
        try {
          rolledBack.push(this.options.manager.close(snapshot.id))
        } catch (error) {
          cleanupErrors.push(error)
        }
      }
      // These handles were successfully registered but their batch receipt is
      // being rolled back. Consume their closed generations so the coordinator
      // cannot resurrect them as detached ghosts on this or a resumed turn.
      if (rolledBack.length) {
        this.options.backgroundAgents?.consume(rolledBack)
        for (const snapshot of rolledBack) this.rolledBackIds.add(snapshot.id)
      }
      this.capture()
      if (cleanupErrors.length) {
        throw new AggregateError(
          [registrationFailure, ...cleanupErrors],
          'Failed to spawn the complete subagent batch and clean up partial work',
        )
      }
      throw registrationFailure
    }
    // Persist the complete manifest before a foreground wait so a daemon crash
    // cannot reduce a large bounded receipt to only its inline preview rows.
    this.persistContext(context)
    if (!optionalBoolean(inputs, 'wait', true)) {
      this.observeSpawnBatchState(snapshots)
      return spawnBatchWire(snapshots)
    }
    const ids = snapshots.filter(snapshot => !snapshot.rules?.includes('background')).map(snapshot => snapshot.id)
    if (!ids.length) {
      this.observeSpawnBatchState(snapshots)
      return spawnBatchWire(snapshots)
    }
    try {
      const settled = await this.waitFor(ids, timeoutMilliseconds(inputs, 'timeout', DEFAULT_WAIT_SECONDS), signal, context)
      const byId = new Map(settled.map(snapshot => [snapshot.id, snapshot]))
      const combined = snapshots.map(snapshot => byId.get(snapshot.id) ?? snapshot)
      this.observeSpawnBatchState(combined)
      return spawnBatchWire(combined)
    } catch (error) {
      if (signal?.aborted) this.keepAfterAbort(snapshots.map(snapshot => snapshot.id), context)
      throw error
    }
  }

  private taskGet(
    target: string,
    context: ToolExecutionContext,
    inputField = 'target',
  ): Record<string, unknown> {
    this.capture()
    const snapshot = this.requireSnapshot(target, context, inputField)
    if (isTerminal(snapshot)) this.options.backgroundAgents?.consume([snapshot])
    return agentSnapshotWire(snapshot)
  }

  private taskList(inputs: JsonObject, context: ToolExecutionContext): readonly Record<string, unknown>[] {
    this.capture()
    const snapshots = this.ownedHandles(context)
    const offset = nonnegativeInteger(inputs, 'offset', 0)
    const limit = nonnegativeInteger(inputs, 'limit', DEFAULT_TASK_LIST_PAGE_SIZE)
    if (limit < 1 || limit > MAX_TASK_LIST_PAGE_SIZE) {
      throw new ValidationError('limit', `must be between 1 and ${MAX_TASK_LIST_PAGE_SIZE}`, limit)
    }
    const page = snapshots.slice(offset, offset + limit)
    return page.map(compactAgentSnapshotWire)
  }

  private taskOutput(target: string, context: ToolExecutionContext, inputs: JsonObject, inputField = 'target'): string {
    const offset = nonnegativeInteger(inputs, 'offset', 0)
    const limit = nonnegativeInteger(inputs, 'limit', MAX_WIRE_OUTPUT_CHARS)
    if (limit < 1 || limit > MAX_WIRE_OUTPUT_CHARS) {
      throw new ValidationError('limit', `must be between 1 and ${MAX_WIRE_OUTPUT_CHARS}`, limit)
    }
    const snapshot = this.requireSnapshot(target, context, inputField)
    if (snapshot.lastOutput !== undefined) {
      this.options.backgroundAgents?.consume([snapshot])
      const output = snapshot.lastOutput
      const end = Math.min(offset + limit, output.length)
      const page = output.slice(offset, end)
      return end < output.length
        ? `${page}… [truncated ${output.length - end} chars]\nContinue with TaskOutputTool task_id=${JSON.stringify(snapshot.id)} offset=${end} limit=${limit}. Saved output is retained; no agent restart is needed.`
        : page
    }
    return `No output for task '${target}' (may still be running).`
  }

  private taskStop(
    target: string,
    context: ToolExecutionContext,
    inputField = 'target',
  ): Record<string, unknown> {
    const snapshot = this.options.manager.close(this.resolveId(target, context, inputField))
    this.capture()
    this.options.backgroundAgents?.consume([snapshot])
    return agentSnapshotWire(snapshot)
  }

  private async taskUpdate(inputs: JsonObject, context: ToolExecutionContext): Promise<Record<string, unknown>> {
    const snapshot = await this.options.manager.sendInput(this.resolveId(requiredString(inputs, 'task_id'), context, 'task_id'), {
      message: requiredString(inputs, 'message'),
    })
    this.capture()
    return agentSnapshotWire(snapshot)
  }

  private async awaitAgents(
    inputs: JsonObject,
    context: ToolExecutionContext,
    signal?: AbortSignal,
  ): Promise<Record<string, unknown>> {
    const requested = parseAgentIds(inputs.agent_ids)
    const owned = this.ownedHandles(context)
    const ownedById = new Map(owned.map(snapshot => [snapshot.id, snapshot]))
    const tracked = this.options.backgroundAgents
      ?.trackedIds?.(contextOwnerId(context))
      .filter(id => ownedById.has(id)) ?? []
    const targets = requested.length
      ? requested.map(target => this.resolveId(target, context, 'agent_ids'))
      : tracked.length
        ? tracked
        : owned.filter(snapshot => !isTerminal(snapshot)).map(snapshot => snapshot.id)
    const wakeOn = normalizeWakeOn(optionalString(inputs, 'wake_on'))
    const timeout = timeoutMilliseconds(inputs, 'timeout_seconds', 30)
    const started = this.now()
    let wakeReason: AwaitWakeReason = 'timeout'
    if (!targets.length) {
      return this.observedAwaitResult(
        wakeOn === 'none' ? 'timeout' : 'agents_done',
        wakeOn,
        started,
        [],
        tracked,
      )
    }
    while (true) {
      this.capture()
      const snapshots = targets.map(target => this.requireSnapshot(target, context, 'agent_ids'))
      if (signal?.aborted) {
        wakeReason = 'cancelled'
        return this.observedAwaitResult(wakeReason, wakeOn, started, snapshots, tracked)
      }
      if (agentsSatisfied(snapshots, wakeOn)) {
        wakeReason = 'agents_done'
        return this.observedAwaitResult(wakeReason, wakeOn, started, snapshots, tracked)
      }
      // The user steered: hand back control so the loop delivers the message
      // in this turn. The agents keep running and stay tracked.
      if (context.wakeSignal?.aborted) {
        wakeReason = 'steer'
        return this.observedAwaitResult(wakeReason, wakeOn, started, snapshots, tracked)
      }
      const elapsed = this.now() - started
      if (elapsed >= timeout) return this.observedAwaitResult(wakeReason, wakeOn, started, snapshots, tracked)
      await sleep(Math.min(POLL_INTERVAL_MS, timeout - elapsed))
    }
  }

  private checkMessages(inputs: JsonObject, context: ToolExecutionContext): Record<string, unknown> {
    this.capture()
    const sinceSeq = nonnegativeInteger(inputs, 'since_seq', 0)
    const peek = optionalBoolean(inputs, 'peek', false)
    const owner = contextOwnerId(context)
    const events = peek ? this.mailbox.peek(owner, sinceSeq) : this.mailbox.drain(owner, sinceSeq)
    return { latest_seq: this.mailbox.latestSeq(owner), events }
  }

  private async resetAgent(inputs: JsonObject, context: ToolExecutionContext): Promise<Record<string, unknown>> {
    const target = requiredString(inputs, 'target')
    const current = this.requireSnapshot(target, context)
    const replacement = optionalString(inputs, 'new_prompt')?.trim() || current.lastInput
    if (!replacement) throw new ValidationError('new_prompt', 'is required when the agent has no prior input')
    const closed = this.options.manager.close(current.id)
    this.options.backgroundAgents?.consume([closed])
    this.options.manager.resume(current.id)
    const snapshot = await this.options.manager.sendInput(current.id, { message: replacement, interrupt: true })
    if (snapshot.id !== current.id) {
      this.rolledBackIds.add(current.id)
    }
    this.capture()
    this.observeBackgroundState([snapshot])
    return { reset_target: target, new_task: agentSnapshotWire(snapshot) }
  }

  private observedAwaitResult(
    wakeReason: AwaitWakeReason,
    wakeOn: 'all' | 'any' | 'none',
    started: number,
    snapshots: readonly SpawnedAgentSnapshot[],
    trackedIds: readonly string[],
  ): Record<string, unknown> {
    // Large await receipts contain only compact status rows, so they have not
    // delivered terminal outputs and must not consume those results from the
    // exact parent-turn cohort. Already-tracked work remains available for the
    // coordinator's single bounded result continuation.
    if (snapshots.length <= MAX_INLINE_BATCH_RECEIPT_AGENTS) {
      this.observeBackgroundState(snapshots)
    } else {
      const tracked = new Set(trackedIds)
      const retained = snapshots.filter(snapshot => tracked.has(snapshot.id))
      if (retained.length) this.options.backgroundAgents?.track(retained)
    }
    return awaitResult(wakeReason, wakeOn, started, this.now(), snapshots)
  }

  private observeSpawnBatchState(snapshots: readonly SpawnedAgentSnapshot[]): void {
    if (snapshots.length > MAX_INLINE_BATCH_RECEIPT_AGENTS) {
      // The compact batch receipt deliberately omits every output body. Track
      // the complete exact batch, including agents that finished during the
      // foreground wait, so the turn coordinator delivers their bounded
      // results once before the parent can finish.
      this.options.backgroundAgents?.track(snapshots)
      return
    }
    this.observeBackgroundState(snapshots)
  }

  private observeBackgroundState(snapshots: readonly SpawnedAgentSnapshot[]): void {
    const terminal = snapshots.filter(isTerminal)
    const pending = snapshots.filter(snapshot => !isTerminal(snapshot))
    if (terminal.length) this.options.backgroundAgents?.consume(terminal)
    if (pending.length) this.options.backgroundAgents?.track(pending)
  }

  private async handoff(
    inputs: JsonObject,
    context: ToolExecutionContext,
    signal?: AbortSignal,
  ): Promise<unknown> {
    const targetAgent = requiredString(inputs, 'target_agent')
    const reason = requiredString(inputs, 'reason')
    const contextSummary = optionalString(inputs, 'context_summary')?.trim() || '(no context provided)'
    const prompt = optionalString(inputs, 'prompt')?.trim() || '(continue from where the previous agent left off)'
    const snapshot = await this.spawnSpec({
      subagentType: targetAgent,
      name: `handoff-${targetAgent}-${crypto.randomUUID().replaceAll('-', '').slice(0, 6)}`,
      title: normalizeAgentTitle(`Handoff to ${targetAgent}`),
      prompt: `## Handoff from parent agent\n\nReason: ${reason}\n\nContext: ${contextSummary}\n\nYour task: ${prompt}`,
    }, context, signal)
    try {
      const settled = await this.waitFor([snapshot.id], timeoutMilliseconds(inputs, 'timeout', DEFAULT_WAIT_SECONDS), signal, context)
      const final = settled[0] ?? snapshot
      this.observeBackgroundState([final])
      return final.lastOutput === undefined ? agentSnapshotWire(final) : boundedOutput(final.lastOutput)
    } catch (error) {
      if (signal?.aborted) this.keepAfterAbort([snapshot.id], context)
      throw error
    }
  }

  /**
   * Run a workflow script. Its agents are ordinary owned subagents — same
   * spawn path, models, permissions, manifest and events — tagged with the
   * run's group so clients can draw them together by phase.
   */
  private async workflow(inputs: JsonObject, context: ToolExecutionContext, signal?: AbortSignal): Promise<Record<string, unknown>> {
    const resume = optionalString(inputs, 'resume')?.trim()
    const runs = savedWorkflowRuns(context.metadata)
    const saved = resume ? runs[resume] : undefined
    const earlier = resume ? this.ownedHandles(context).filter(snapshot => snapshot.group?.id === resume) : []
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
    if (timeoutMinutes !== undefined && (typeof timeoutMinutes !== 'number' || !Number.isFinite(timeoutMinutes) || timeoutMinutes <= 0)) {
      throw new ValidationError('timeout_minutes', 'must be a positive number', timeoutMinutes)
    }
    const runId = resume ?? `wf_${crypto.randomUUID().replaceAll('-', '').slice(0, 12)}`
    // The generic manager/agentResolver ports do not expose worktree ownership,
    // provider credentials or quota. Only explicit host observations can verify
    // those checks; missing observations are returned as skipped, not guessed.
    const preflight = (expectAgents ?? 0) > 10 || (inputs.max_agents !== undefined && maxAgents > 10)
      ? await preflightWorkflow(workflowPreflightPlan({ script, ...(inputs.args === undefined ? {} : { args: inputs.args }), ...(expectAgents === undefined ? {} : { expected: expectAgents }) }), this.options.workflowPreflight ?? {})
      : undefined
    signal?.throwIfAborted()
    if (preflight && !preflight.ok) return {
      workflow_id: runId, name, status: 'failed', error_code: 'WORKFLOW_PREFLIGHT_FAILED',
      error: `Workflow preflight refused to start agents: ${preflight.problems.join(' ')}`,
      preflight, agents: { started: 0, completed: 0, failed: 0, cancelled: 0 }, tokens: 0,
      ledger: { ...(expectAgents === undefined ? {} : { expected: expectAgents }), started: 0, completed: 0, failed: 0, resumed: 0, duplicateLabels: [], ok: false, problems: preflight.problems },
    }
    const selectionSeed = saved?.selectionSeed ?? crypto.randomUUID()
    rememberWorkflowRun(context.metadata, runId, {
      name,
      script,
      selectionSeed,
      ...(inputs.args === undefined ? {} : { args: inputs.args }),
      ...(expectAgents === undefined ? {} : { expectAgents }),
    })
    try { this.persistContext(context) } catch { /* best-effort */ }
    // An earlier run's agents, oldest first, by request: the same call in the
    // rerun takes its result (finished) or its conversation (interrupted).
    const prior = new Map<string, SpawnedAgentSnapshot[]>()
    for (const snapshot of [...earlier].sort((left, right) => left.createdAt.localeCompare(right.createdAt))) {
      const key = snapshot.group?.key
      if (key) prior.set(key, [...(prior.get(key) ?? []), snapshot])
    }
    let reused = 0
    let continued = 0
    const live = new Set<string>()
    const spawned = new Set<string>()
    // One manifest refresh for the whole run instead of one timer per agent.
    const heartbeat = setInterval(() => { try { this.persistContext(context) } catch { /* best-effort */ } }, this.manifestHeartbeatMs)
    const settle = async (id: string, timeoutMs: number, runSignal: AbortSignal): Promise<WorkflowAgentOutcome> => {
      const result = await abortable(this.options.manager.wait([id], timeoutMs), runSignal)
      this.capture()
      const snapshot = [...result.completed, ...result.pending].find(candidate => candidate.id === id)
      if (!snapshot || result.pending.some(candidate => candidate.id === id)) {
        try { this.options.manager.close(id) } catch { /* already gone */ }
        live.delete(id)
        return { id, status: 'failed', output: '', error: `Agent timed out after ${Math.round(timeoutMs / 1000)}s`, tokens: snapshotTokens(snapshot) }
      }
      live.delete(id)
      // The script received this result; the parent sees it in the Workflow
      // result. Without a delivery marker the next turn's cohort reattaches
      // every finished workflow agent and replays it as a new agent result.
      this.options.backgroundAgents?.consume([snapshot])
      try { this.persistContext(context) } catch { /* best-effort */ }
      return this.priced(workflowOutcome(snapshot), snapshot)
    }
    const port: WorkflowAgentPort = {
      run: async (request, runSignal) => {
        const key = workflowRequestKey(request)
        const previous = prior.get(key)?.shift()
        if (previous?.status === 'completed') {
          reused += 1
          return { ...workflowOutcome(previous), cached: true }
        }
        if (previous) {
          try {
            const resumed = await this.options.manager.sendInput(previous.id, { message: WORKFLOW_RESUME_MESSAGE })
            continued += 1
            live.add(resumed.id)
            spawned.add(resumed.id)
            return settle(resumed.id, request.timeoutMs ?? WORKFLOW_AGENT_TIMEOUT_MS, runSignal)
          } catch {
            // Closed or gone: the request starts over below.
          }
        }
        const snapshot = await this.spawnWhenBudgetAllows(workflowSpec(request, runId, name, this.intelligence, key), context, runSignal)
        live.add(snapshot.id)
        spawned.add(snapshot.id)
        return settle(snapshot.id, request.timeoutMs ?? WORKFLOW_AGENT_TIMEOUT_MS, runSignal)
      },
      correct: async (id, message, request, runSignal) => {
        const snapshot = await this.options.manager.sendInput(id, { message })
        live.add(snapshot.id)
        return settle(snapshot.id, request.timeoutMs ?? WORKFLOW_AGENT_TIMEOUT_MS, runSignal)
      },
      closeAll: () => {
        // The parent turn was interrupted: the run's orchestration ends, but
        // its agents keep running as background agents and report to the next
        // turn. A timeout, budget stop or failed script still closes them.
        if (signal?.aborted) {
          this.keepAfterAbort([...live], context)
          live.clear()
          return
        }
        for (const id of live) {
          try { this.options.manager.close(id) } catch { /* already terminal */ }
        }
        live.clear()
      },
    }
    try {
      const result = await runWorkflowScript({
        script,
        name,
        selectionSeed,
        ...(inputs.args === undefined ? {} : { args: inputs.args }),
        concurrency,
        maxAgents,
        ...(expectAgents === undefined ? {} : { expectAgents }),
        ...(tokenBudget === undefined ? {} : { tokenBudget }),
        ...(typeof timeoutMinutes === 'number' ? { timeoutMs: timeoutMinutes * 60_000 } : {}),
        port,
        ...(signal ? { signal } : {}),
      })
      return { ...workflowWire(runId, result), ...(preflight ? { preflight } : {}), ...(resume ? { resumed: { reused_results: reused, continued_agents: continued } } : {}) }
    } finally {
      clearInterval(heartbeat)
      this.capture()
      // Timed-out, failed and cancelled agents were reported in the run's
      // result too (counts and failures); none is news for a later turn.
      if (spawned.size) this.options.backgroundAgents?.consume(this.options.manager.listHandles().filter(snapshot => spawned.has(snapshot.id)))
    }
  }

  private priced(outcome: WorkflowAgentOutcome, snapshot: SpawnedAgentSnapshot): WorkflowAgentOutcome {
    if (!this.options.estimateCostUsd || !snapshot.model) return outcome
    const costUsd = this.options.estimateCostUsd(snapshot.model, {
      input: snapshot.inputTokens ?? 0,
      output: snapshot.outputTokens ?? 0,
      cacheRead: snapshot.cacheReadTokens ?? 0,
      cacheWrite: snapshot.cacheCreationTokens ?? 0,
    }, snapshot.providerProfile)
    return costUsd === undefined ? outcome : { ...outcome, costUsd }
  }

  private resolveSpec(spec: ClaudeAgentSpec, context?: ToolExecutionContext): ClaudeAgentSpec {
    if (this.resolvedSpecs.has(spec)) return spec
    if ((spec.providerProfile || spec.reasoningEffort) && !spec.model?.trim()) throw new ValidationError('model', 'explicit provider/reasoning selectors require model', spec.model)
    if (spec.worktreeSource === 'working-tree' && spec.worktreeRef === 'HEAD') spec = { ...spec, worktreeRef: undefined }
    if (spec.worktreeSource && (spec.worktreeRef || spec.isolation !== 'worktree')) throw new ValidationError('worktree_source', 'requires isolation=worktree and no worktree_ref', spec.worktreeSource)
    if (spec.worktreeRef && spec.isolation !== 'worktree') throw new ValidationError('worktree_ref', 'requires isolation=worktree', spec.worktreeRef)
    const selected = resolveAgentIntelligenceSettings(this.intelligence, spec.intelligence, spec.model)
    const resolved: ClaudeAgentSpec = { ...spec, intelligence: undefined, model: selected?.model, providerProfile: selected?.provider_profile ?? spec.providerProfile, reasoningEffort: selected?.reasoning_effort ?? spec.reasoningEffort }
    this.assertBoundaryTier(spec, resolved, context)
    this.resolvedSpecs.add(resolved)
    return resolved
  }

  /** Data boundary tier lock: an explicit cloud model may not override a local tier. */
  private assertBoundaryTier(requested: ClaudeAgentSpec, resolved: ClaudeAgentSpec, context?: ToolExecutionContext): void {
    const port = this.options.dataBoundary
    if (!port?.boundary.enabled) return
    const parentTrust = port.parentTrust()
    const model = resolved.model?.trim()
    // No model means the child inherits the parent's model and profile.
    const requestedTrust = model ? port.trustOf(model, resolved.providerProfile) : parentTrust
    const tier = resolveAgentIntelligenceTier(this.intelligence, requested.intelligence)
    port.boundary.assertTierAllowed({
      requestedTrust,
      ...(tier === undefined ? {} : { tierTrust: port.trustOf(tier.model, tier.provider_profile) }),
      parentTrust,
      parentAgentId: context?.agentId ?? DEFAULT_BOUNDARY_AGENT,
    })
  }

  /**
   * The live-agent cap is shared by every session in the workspace, so a
   * workflow can be refused while another run holds the slots. Its agents are
   * already queued work: wait for a slot (until the run is stopped) instead of
   * recording a failure for an agent that would have run moments later.
   */
  private async spawnWhenBudgetAllows(spec: ClaudeAgentSpec, context: ToolExecutionContext, signal: AbortSignal): Promise<SpawnedAgentSnapshot> {
    for (;;) {
      try {
        return await this.spawnSpec(spec, context, signal)
      } catch (error) {
        if (!(error instanceof SpawnBudgetExhaustedError)) throw error
      }
      await abortable(sleep(SPAWN_BUDGET_RETRY_MS), signal)
    }
  }

  private async spawnSpec(spec: ClaudeAgentSpec, context: ToolExecutionContext, signal?: AbortSignal): Promise<SpawnedAgentSnapshot> {
    signal?.throwIfAborted()
    spec = this.resolveSpec(spec, context)
    const type = spec.subagentType?.trim() || 'general-purpose'
    const parentPermissionMode = contextPermissionMode(context)
    const resolved = this.options.agentResolver?.(type, spec.model)
    const agent: SpawnedAgentDescriptor = Object.freeze({
      id: resolved?.id ?? type,
      ...(spec.providerProfile ? { providerProfile: spec.providerProfile } : {}),
      ...(spec.reasoningEffort ? { reasoningEffort: spec.reasoningEffort } : {}),
      ...(spec.model?.trim() ? { model: spec.model.trim() } : resolved?.model === undefined ? {} : { model: resolved.model }),
      systemPrompt: resolved?.systemPrompt ?? `You are a focused ${type} subagent. Complete the delegated task and return a self-contained result.`,
      ...(resolved?.name === undefined ? { name: type } : { name: resolved.name }),
    })
    const request: SpawnAgentOptions = {
      ...(signal ? { signal } : {}),
      agent,
      ...(spec.isolation ? { isolation: spec.isolation } : {}),
      ...(spec.worktreeRef ? { worktreeRef: spec.worktreeRef } : {}),
      ...(spec.worktreeSource ? { worktreeSource: spec.worktreeSource } : {}),
      message: spec.prompt,
      promptProfile: type,
      title: spec.title,
      ...(typeof context.metadata.model === 'string' && context.metadata.model.trim()
        ? { parentModel: context.metadata.model.trim() }
        : {}),
      ...(parentPermissionMode === undefined ? {} : { permissionMode: parentPermissionMode }),
      ...(context.sessionId ? { sourceAgentId: context.sessionId } : context.agentId ? { sourceAgentId: context.agentId } : {}),
      ...(context.agentId ? { creatorAgentId: context.agentId, parentAgentId: context.agentId } : {}),
      ...(spec.name?.trim() ? { nickname: spec.name.trim() } : {}),
      ...(spec.group ? { group: spec.group } : {}),
    }
    const snapshot = await this.options.manager.spawn(request)
    if (signal?.aborted) { this.closeAfterAbort([snapshot.id], signal.reason); signal.throwIfAborted() }
    this.capture()
    // Persist the manifest at the spawn, not at the tool boundary.
    //
    // `execute`'s finally-block persist only fires once the call RETURNS, and
    // AgentTool/HandoffTool block for the whole life of the child. A session
    // reattached mid-agent therefore found no record that the child existed:
    // `subagent_snapshots` came back empty, the F6 rail rebuilt as blank, and
    // running work looked dead. Rewriting the metadata array is in-memory, so
    // paying it per spawn is cheap next to losing the whole fan-out.
    this.persistContext(context)
    return snapshot
  }

  private async waitFor(
    ids: readonly string[],
    timeout: number,
    signal?: AbortSignal,
    context?: ToolExecutionContext,
  ): Promise<SpawnedAgentSnapshot[]> {
    if (signal?.aborted) throw signal.reason ?? new Error('Subagent wait cancelled')
    // Keep the durable manifest tracking the children WHILE they run.
    //
    // No tool code executes during a foreground wait, so without this the
    // manifest stays frozen at spawn state for the entire life of the batch: a
    // session reattached midway showed every child as still working even when
    // they had all finished, which is precisely the state the agent panel
    // exists to report. The rewrite is an in-memory array rebuild, so a slow
    // heartbeat costs nothing next to a whole fan-out reading as stuck.
    const heartbeat = context === undefined
      ? undefined
      // Swallowed deliberately: a refresh runs on a timer, outside any
      // caller's try/catch, so a manager that throws here would surface as an
      // uncaught exception and take the daemon down. The wait itself, and the
      // authoritative persist after it, still report failures normally.
      : setInterval(() => { try { this.persistContext(context) } catch { /* best-effort */ } },
        this.manifestHeartbeatMs)
    let result: Awaited<ReturnType<SpawnedAgentManagerPort['wait']>>
    try {
      // A steer ends a foreground wait early with the agents' current state;
      // still-running agents stay tracked and report to the parent later.
      result = await abortable(wakeable(this.options.manager.wait(ids, timeout), context?.wakeSignal, () => this.currentWaitResult(ids)), signal)
    } finally {
      if (heartbeat !== undefined) clearInterval(heartbeat)
    }
    this.capture()
    if (context !== undefined) this.persistContext(context)
    const snapshots = new Map(
      [...result.completed, ...result.pending].map(snapshot => [snapshot.id, snapshot]),
    )
    return ids
      .map(id => snapshots.get(id))
      .filter((snapshot): snapshot is SpawnedAgentSnapshot => snapshot !== undefined)
  }

  /** The agents' state right now, in the shape of a manager wait result. */
  private currentWaitResult(ids: readonly string[]): Awaited<ReturnType<SpawnedAgentManagerPort['wait']>> {
    const wanted = new Set(ids)
    const snapshots = this.options.manager.listHandles().filter(snapshot => wanted.has(snapshot.id))
    return { completed: snapshots.filter(isTerminal), pending: snapshots.filter(snapshot => !isTerminal(snapshot)) }
  }

  /**
   * The turn that was waiting on these agents was interrupted. The interrupt
   * stops the turn only: the agents keep running as background agents, and
   * every one whose result the parent has not seen is tracked so the next
   * turn receives it. Nothing is consumed here.
   */
  private keepAfterAbort(ids: readonly string[], context: ToolExecutionContext): void {
    this.capture()
    const wanted = new Set(ids)
    const kept = this.options.manager.listHandles().filter(snapshot => wanted.has(snapshot.id))
    if (kept.length) this.options.backgroundAgents?.track(kept)
    try { this.persistContext(context) } catch { /* the turn is already stopping; the next persist records them */ }
  }

  private closeAfterAbort(ids: readonly string[], cause: unknown): void {
    const errors: unknown[] = []
    for (const id of ids) {
      try {
        this.options.manager.close(id)
      } catch (error) {
        errors.push(error)
      }
    }
    this.capture()
    if (errors.length) {
      throw new AggregateError([cause, ...errors], 'Subagent wait was cancelled but child cleanup failed')
    }
  }

  private requireSnapshot(
    target: string,
    context: ToolExecutionContext,
    inputField = 'target',
  ): SpawnedAgentSnapshot {
    const id = this.resolveId(target, context, inputField)
    const snapshot = this.ownedHandles(context).find(candidate => candidate.id === id)
    if (snapshot === undefined) this.throwMissingTarget(target, context, inputField)
    return snapshot
  }

  private resolveId(target: string, context: ToolExecutionContext, inputField = 'target'): string {
    const normalized = target.trim()
    const snapshot = this.ownedHandles(context).find(candidate => candidate.id === normalized || candidate.name === normalized)
    if (snapshot === undefined) this.throwMissingTarget(target, context, inputField)
    return snapshot.id
  }

  private throwMissingTarget(target: string, context: ToolExecutionContext, inputField: string): never {
    const available = this.ownedHandles(context)
    if (!available.length) {
      const todoHint = inputField === 'task_id'
        ? ' (If you meant to update your session checklist/todos, use TodoWriteTool instead of TaskUpdateTool.)'
        : ''
      throw new ValidationError(
        inputField,
        `managed subagent not found; TaskListTool returned no tasks attached to the current runtime. Do not retry stale names or ids; respawn the required work if no persisted result is available${todoHint}`,
        target,
      )
    }
    const targets = available
      .slice(0, 20)
      .map(snapshot => snapshot.id === snapshot.name ? snapshot.id : `${snapshot.name} (${snapshot.id})`)
      .join(', ')
    throw new ValidationError(
      inputField,
      `managed subagent not found; use an exact target from TaskListTool. Available targets: ${targets}`,
      target,
    )
  }

  private ownedHandles(context: ToolExecutionContext): SpawnedAgentSnapshot[] {
    const owner = contextOwnerId(context)
    const live = this.options.manager.listHandles().filter(snapshot => (
      normalizeOwnerId(snapshot.sourceAgentId) === owner && !this.rolledBackIds.has(snapshot.id)
    ))
    const byId = new Map<string, SpawnedAgentSnapshot>(live.map(snapshot => [snapshot.id, snapshot]))
    for (const raw of persistedSubagentSnapshotValues(context.metadata)) {
      const persisted = snapshotFromArchivedRecord(raw)
      if (!persisted || byId.has(persisted.id) || this.rolledBackIds.has(persisted.id)) continue
      if (persisted.sourceAgentId && normalizeOwnerId(persisted.sourceAgentId) !== owner) continue
      byId.set(persisted.id, persisted)
    }
    return [...byId.values()]
  }

  private capture(): void {
    this.mailbox.capture(this.options.manager.listHandles().filter(snapshot => !this.rolledBackIds.has(snapshot.id)))
  }

  private persistContext(context: ToolExecutionContext): void {
    // Merge, never replace: the manager retains only a bounded number of
    // terminal tasks and a restart restores only the agents it can, so the
    // live view is partial and a replace erased every agent it had dropped.
    mergePersistedSubagentSnapshots(context.metadata, this.ownedHandles(context), this.rolledBackIds)
    const delivered = this.options.backgroundAgents?.deliveredState?.()
    if (delivered !== undefined) replacePersistedSubagentDeliveries(context.metadata, delivered)
  }
}

function snapshotFromArchivedRecord(record: Readonly<Record<string, unknown>>): SpawnedAgentSnapshot | undefined {
  const id = typeof record.id === 'string' ? record.id.trim() : ''
  const name = typeof record.name === 'string' ? record.name.trim() : ''
  const agentId = typeof record.agent_id === 'string' ? record.agent_id.trim() : ''
  const rawStatus = typeof record.status === 'string' ? record.status.trim() : ''
  const normalizedStatus = rawStatus === 'failed' ? 'error' : rawStatus
  if (!id || !name || !agentId || !normalizedStatus) return undefined
  if (
    normalizedStatus !== 'idle' && normalizedStatus !== 'running' && normalizedStatus !== 'completed'
    && normalizedStatus !== 'error' && normalizedStatus !== 'cancelled'
    && normalizedStatus !== 'interrupted' && normalizedStatus !== 'closed'
  ) {
    return undefined
  }
  const rawGroup = record.group && typeof record.group === 'object' && !Array.isArray(record.group)
    ? (record.group as Readonly<Record<string, unknown>>)
    : undefined
  const group: SubAgentGroup | undefined = rawGroup && typeof rawGroup.id === 'string' && typeof rawGroup.label === 'string'
    ? {
        id: rawGroup.id,
        label: rawGroup.label,
        ...(typeof rawGroup.phase === 'string' ? { phase: rawGroup.phase } : {}),
        ...(typeof rawGroup.key === 'string' ? { key: rawGroup.key } : {}),
      }
    : undefined
  const createdAt = typeof record.created_at === 'string' ? record.created_at : new Date(0).toISOString()
  const updatedAt = typeof record.updated_at === 'string' ? record.updated_at : createdAt
  const promptProfile = record.prompt_profile === 'lean' ? 'lean' : 'default'
  return {
    id,
    name,
    title: typeof record.title === 'string' && record.title.trim() ? record.title : name,
    ...(group ? { group } : {}),
    agentId,
    ...(typeof record.creator_id === 'string' ? { creatorAgentId: record.creator_id } : {}),
    ...(typeof record.parent_id === 'string' ? { parentAgentId: record.parent_id } : {}),
    ...(typeof record.source_agent_id === 'string' ? { sourceAgentId: record.source_agent_id } : {}),
    ...(typeof record.model === 'string' ? { model: record.model } : {}),
    ...(typeof record.history_session_id === 'string' ? { historySessionId: record.history_session_id } : {}),
    ...(typeof record.last_input === 'string' ? { lastInput: record.last_input } : {}),
    ...(typeof record.last_output === 'string' ? { lastOutput: record.last_output } : {}),
    ...(typeof record.error === 'string' ? { error: record.error } : {}),
    ...(typeof record.summary === 'string' ? { completionSummary: record.summary } : {}),
    ...(typeof record.input_tokens === 'number' ? { inputTokens: record.input_tokens } : {}),
    ...(typeof record.output_tokens === 'number' ? { outputTokens: record.output_tokens } : {}),
    ...(typeof record.tool_count === 'number' ? { toolCalls: record.tool_count } : {}),
    status: normalizedStatus,
    promptProfile,
    createdAt,
    updatedAt,
    queueSize: typeof record.queue_size === 'number' ? record.queue_size : 0,
    closed: record.closed === true,
  }
}

function definition(
  name: string,
  description: string,
  properties: Record<string, unknown>,
  required: readonly string[] = [],
): ToolDefinition {
  return {
    type: 'function',
    function: {
      name,
      description,
      parameters: { type: 'object', additionalProperties: false, properties, ...(required.length ? { required } : {}) },
    },
  }
}

function stringSchema(description: string): Record<string, unknown> {
  return { type: 'string', description }
}

function titleSchema(description: string): Record<string, unknown> {
  return { type: 'string', description: `${description} A few words; one longer than ${MAX_AGENT_TITLE_LENGTH} characters is shortened.`, minLength: 1 }
}

function booleanSchema(description: string, defaultValue?: boolean): Record<string, unknown> {
  return {
    type: 'boolean',
    description,
    ...(defaultValue === undefined ? {} : { default: defaultValue }),
  }
}

function numberSchema(description: string): Record<string, unknown> {
  return { type: 'number', description }
}

function parseAgentSpecs(value: JsonValue | undefined): ClaudeAgentSpec[] {
  const parsed = parseAgentPayload(value)
  const specs: ClaudeAgentSpec[] = []
  for (const [index, item] of parsed.entries()) {
    if (!isRecord(item)) throw new ValidationError('agents', `entry ${index} must be an object`, item)
    const prompt = stringField(item, 'prompt')
    if (!prompt) throw new ValidationError('agents', `entry ${index} requires a non-empty prompt`, item)
    const rawTitle = optionalRecordString(item, 'title')
    if (!rawTitle) throw new ValidationError('agents', `entry ${index} requires a non-empty title`, item)
    const title = normalizeAgentTitle(rawTitle, `agents[${index}].title`)
    const name = optionalRecordString(item, 'name')
    const subagentType = optionalRecordString(item, 'subagent_type')
    const model = optionalRecordString(item, 'model')
    specs.push({
      isolation: parseIsolation(item.isolation),
      worktreeRef: parseWorktreeRef(item.worktree_ref === '' || item.worktree_ref === null ? undefined : item.worktree_ref),
      worktreeSource: parseWorktreeSource(item.worktree_source),
      providerProfile: optionalRecordString(item, 'provider_profile'),
      reasoningEffort: optionalRecordString(item, 'reasoning_effort'),
      intelligence: parseAgentIntelligence(item.intelligence),
      prompt,
      title,
      ...(name === undefined ? {} : { name }),
      ...(subagentType === undefined ? {} : { subagentType }),
      ...(model === undefined ? {} : { model }),
    })
  }
  return specs
}

/**
 * Parse the common JSON-adjacent formats models emit for SpawnAgents without
 * ever evaluating source text. Strict JSON is always attempted first; the
 * narrow retry only accepts fenced payloads, smart quotes, and basic
 * single-quoted object notation from older provider adapters.
 */
function parseAgentPayload(value: JsonValue | undefined): JsonValue[] {
  if (Array.isArray(value)) return value
  if (isRecord(value)) return [value as JsonValue]
  if (typeof value !== 'string') {
    throw new ValidationError('agents', 'must be an array, object, or JSON-encoded array', value)
  }

  const normalized = normalizeAgentPayload(value)
  const parsed = parseJsonPayload(normalized) ?? parseJsonPayload(normalized.replaceAll("'", '"'))
  if (Array.isArray(parsed)) return parsed as JsonValue[]
  if (isRecord(parsed)) return [parsed as JsonValue]
  throw new ValidationError('agents', 'must be an array, object, or JSON-encoded array', value)
}

function normalizeAgentPayload(value: string): string {
  const trimmed = value.trim()
  const fenced = /^```(?:json)?\s*\n?([\s\S]*?)\n?```$/iu.exec(trimmed)
  const body = fenced?.[1]?.trim() ?? trimmed
  return body
    .replaceAll('\u201c', '"')
    .replaceAll('\u201d', '"')
    .replaceAll('\u2018', "'")
    .replaceAll('\u2019', "'")
}

function parseJsonPayload(value: string): unknown | undefined {
  try {
    return JSON.parse(value) as unknown
  } catch {
    return undefined
  }
}

function parseAgentIds(value: JsonValue | undefined): string[] {
  if (value === undefined || value === null || value === '') return []
  if (typeof value === 'string') {
    const trimmed = value.trim()
    if (!trimmed) return []
    try {
      const decoded = JSON.parse(trimmed) as unknown
      if (Array.isArray(decoded)) return decoded.filter(isString).map(item => item.trim()).filter(Boolean)
      if (typeof decoded === 'string') return decoded.trim() ? [decoded.trim()] : []
    } catch {
      return trimmed.split(',').map(item => item.trim()).filter(Boolean)
    }
    throw new ValidationError('agent_ids', 'must be an array, JSON array, or comma-separated string', value)
  }
  if (!Array.isArray(value) || value.some(item => typeof item !== 'string')) {
    throw new ValidationError('agent_ids', 'must be an array of strings', value)
  }
  const ids: string[] = []
  for (const item of value) {
    if (typeof item === 'string' && item.trim()) ids.push(item.trim())
  }
  return ids
}

function parseArrayValue(value: JsonValue | undefined, name: string): JsonValue[] {
  if (Array.isArray(value)) return value
  if (typeof value === 'string') {
    try {
      const parsed = JSON.parse(value) as unknown
      if (Array.isArray(parsed)) return parsed as JsonValue[]
    } catch {
      // Report the same structured validation error below.
    }
  }
  throw new ValidationError(name, 'must be an array or a JSON-encoded array', value)
}

async function settleWithConcurrency<Input, Output>(
  inputs: readonly Input[],
  maxConcurrent: number,
  worker: (input: Input, index: number) => Promise<Output>,
  signal?: AbortSignal,
): Promise<
  | { readonly reason: unknown; readonly results: PromiseSettledResult<Output>[]; readonly stopped: true }
  | { readonly results: PromiseSettledResult<Output>[]; readonly stopped: false }
> {
  const settled: Array<{ readonly index: number; readonly result: PromiseSettledResult<Output> }> = []
  let nextIndex = 0
  let stop: { readonly reason: unknown } | undefined = signal?.aborted
    ? { reason: signal.reason ?? new Error('Subagent spawn cancelled') }
    : undefined
  const stopWith = (reason: unknown): void => {
    stop ??= { reason }
  }
  const run = async (): Promise<void> => {
    while (true) {
      if (signal?.aborted) stopWith(signal.reason ?? new Error('Subagent spawn cancelled'))
      if (stop !== undefined) return
      const index = nextIndex
      nextIndex += 1
      if (index >= inputs.length) return
      const input = inputs[index] as Input
      try {
        settled.push({ index, result: { status: 'fulfilled', value: await worker(input, index) } })
      } catch (reason) {
        settled.push({ index, result: { status: 'rejected', reason } })
        stopWith(reason)
        return
      }
    }
  }
  const workers = Math.min(inputs.length, maxConcurrent)
  await Promise.all(Array.from({ length: workers }, () => run()))
  if (signal?.aborted) stopWith(signal.reason ?? new Error('Subagent spawn cancelled'))
  const results = settled.sort((left, right) => left.index - right.index).map(entry => entry.result)
  return stop === undefined
    ? { results, stopped: false }
    : { reason: stop.reason, results, stopped: true }
}

function timeoutMilliseconds(inputs: JsonObject, name: string, defaultSeconds: number): number {
  const value = inputs[name]
  const seconds = value === undefined ? defaultSeconds : value
  if (typeof seconds !== 'number' || !Number.isFinite(seconds) || seconds < 0) {
    throw new ValidationError(name, 'must be a non-negative number of seconds', value)
  }
  return Math.min(Math.round(seconds * 1_000), 86_400_000)
}

function abortable<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise
  if (signal.aborted) return Promise.reject(signal.reason ?? new Error('Subagent wait cancelled'))
  return new Promise<T>((resolve, reject) => {
    const abort = () => reject(signal.reason ?? new Error('Subagent wait cancelled'))
    signal.addEventListener('abort', abort, { once: true })
    void promise.then(
      value => {
        signal.removeEventListener('abort', abort)
        resolve(value)
      },
      error => {
        signal.removeEventListener('abort', abort)
        reject(error)
      },
    )
  })
}

function nonnegativeInteger(inputs: JsonObject, name: string, defaultValue: number): number {
  const value = inputs[name]
  if (value === undefined) return defaultValue
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) {
    throw new ValidationError(name, 'must be a non-negative integer', value)
  }
  return value
}

function normalizeWakeOn(value: string | undefined): 'all' | 'any' | 'none' {
  const normalized = value?.trim().toLowerCase() || 'all'
  if (normalized === 'all' || normalized === 'any' || normalized === 'none') return normalized
  throw new ValidationError('wake_on', 'must be any, all, or none', value)
}

function isTerminal(snapshot: SpawnedAgentSnapshot): boolean {
  return TERMINAL_STATUSES.has(snapshot.status)
}

function agentsSatisfied(snapshots: readonly SpawnedAgentSnapshot[], wakeOn: 'all' | 'any' | 'none'): boolean {
  if (!snapshots.length || wakeOn === 'none') return false
  return wakeOn === 'all' ? snapshots.every(isTerminal) : snapshots.some(isTerminal)
}

/** Why AwaitAgents returned. `steer`: the user sent a message; the agents are still running. */
type AwaitWakeReason = 'agents_done' | 'cancelled' | 'steer' | 'timeout'

function awaitResult(
  wakeReason: AwaitWakeReason,
  wakeOn: 'all' | 'any' | 'none',
  started: number,
  ended: number,
  snapshots: readonly SpawnedAgentSnapshot[],
): Record<string, unknown> {
  const compact = snapshots.length > MAX_INLINE_BATCH_RECEIPT_AGENTS
  return {
    wake_reason: wakeReason,
    wake_on: wakeOn,
    elapsed_seconds: Number(((ended - started) / 1_000).toFixed(3)),
    agents: compact
      ? snapshots.slice(0, MAX_INLINE_BATCH_RECEIPT_AGENTS).map(compactAgentSnapshotWire)
      : snapshots.map(agentSnapshotWire),
    ...(compact ? batchSummaryFields(snapshots) : {}),
  }
}

function spawnBatchWire(
  snapshots: readonly SpawnedAgentSnapshot[],
): readonly Record<string, unknown>[] | Record<string, unknown> {
  if (snapshots.length <= MAX_INLINE_BATCH_RECEIPT_AGENTS) return snapshots.map(agentSnapshotWire)
  return {
    accepted_count: snapshots.length,
    agents: snapshots.slice(0, MAX_INLINE_BATCH_RECEIPT_AGENTS).map(compactAgentSnapshotWire),
    ...batchSummaryFields(snapshots),
    management_hint: 'AwaitAgents without agent_ids waits for the tracked cohort. Use paged TaskListTool plus TaskGetTool or TaskOutputTool for individual details.',
  }
}

function batchSummaryFields(snapshots: readonly SpawnedAgentSnapshot[]): Record<string, unknown> {
  return {
    agent_count: snapshots.length,
    shown_count: Math.min(snapshots.length, MAX_INLINE_BATCH_RECEIPT_AGENTS),
    omitted_count: Math.max(0, snapshots.length - MAX_INLINE_BATCH_RECEIPT_AGENTS),
    status_counts: statusCounts(snapshots),
  }
}

function statusCounts(snapshots: readonly SpawnedAgentSnapshot[]): Record<string, number> {
  const counts: Record<string, number> = {}
  for (const snapshot of snapshots) counts[snapshot.status] = (counts[snapshot.status] ?? 0) + 1
  return counts
}

function compactAgentSnapshotWire(snapshot: SpawnedAgentSnapshot): Record<string, unknown> {
  const tokenCount = [snapshot.inputTokens, snapshot.outputTokens, snapshot.reasoningTokens]
    .filter((value): value is number => value !== undefined)
    .reduce((total, value) => total + value, 0)
  return {
    id: snapshot.id,
    name: snapshot.name,
    title: snapshot.title,
    status: snapshot.status,
    ...(snapshot.historySessionId === undefined ? {} : { history_session_id: snapshot.historySessionId }),
    ...(snapshot.toolCalls === undefined ? {} : { tool_count: snapshot.toolCalls }),
    ...(snapshot.apiCalls === undefined ? {} : { api_calls: snapshot.apiCalls }),
    ...(tokenCount ? { token_count: tokenCount } : {}),
    has_output: snapshot.lastOutput !== undefined,
    ...(snapshot.error ? { error: boundedWireText(snapshot.error, 240) } : {}),
  }
}

function boundedWireText(value: string, limit: number): string {
  return value.length <= limit ? value : `${value.slice(0, limit - 1)}…`
}

/**
 * Truncate subagent output/error text crossing the parent boundary with an
 * explicit marker. Unbounded lastOutput bodies would otherwise let a runaway
 * child flood the parent transcript and context window.
 */
function boundedOutput(value: string, limit = MAX_WIRE_OUTPUT_CHARS): string {
  return value.length <= limit ? value : `${value.slice(0, limit)}… [truncated ${value.length - limit} chars]`
}

/**
 * Wrap a manager so every snapshot it returns has passed the data boundary.
 * A withheld result is replaced in `lastOutput` and `completionSummary`
 * before any tool, mailbox, delivery or manifest code can read it.
 */
function boundaryGuardedManager(manager: SpawnedAgentManagerPort, port: ClaudeAgentDataBoundary): SpawnedAgentManagerPort {
  const guard = <S extends SpawnedAgentSnapshot>(snapshot: S): S => guardSnapshot(snapshot, port)
  const steer = manager.steer
  const retry = manager.retry
  return {
    close: id => guard(manager.close(id)),
    listHandles: () => manager.listHandles().map(guard),
    resume: id => guard(manager.resume(id)),
    sendInput: async (id, options) => guard(await manager.sendInput(id, options)),
    spawn: async options => guard(await manager.spawn(options)),
    wait: async (targets, timeoutMs) => {
      const result = await manager.wait(targets, timeoutMs)
      return { completed: result.completed.map(guard), pending: result.pending.map(guard) }
    },
    ...(steer === undefined ? {} : { steer: (id: string, message: string) => steer.call(manager, id, message) }),
    ...(retry === undefined ? {} : {
      retry: async (id: string, options: { readonly message?: string; readonly sourceAgentId?: string }) => guard(await retry.call(manager, id, options)),
    }),
  }
}

function guardSnapshot<S extends SpawnedAgentSnapshot>(snapshot: S, port: ClaudeAgentDataBoundary): S {
  const boundary = port.boundary
  if (!boundary.enabled || (snapshot.lastOutput === undefined && snapshot.completionSummary === undefined)) return snapshot
  const parentTrust = port.parentTrust()
  // A child without its own model runs on the parent's model and profile.
  const childTrust = snapshot.model?.trim() ? port.trustOf(snapshot.model.trim(), snapshot.providerProfile) : parentTrust
  const aliases = [snapshot.agentId, snapshot.historySessionId].filter((value): value is string => typeof value === 'string' && value.length > 0)
  const context = {
    childAgentId: snapshot.id,
    childAliases: aliases,
    childTrust,
    parentTrust,
    ...(snapshot.parentAgentId ? { parentAgentId: snapshot.parentAgentId } : {}),
  }
  let withheld = false
  const filter = (text: string): string => {
    const result = boundary.filterSubagentResult(text, context)
    if (result.withheld) withheld = true
    return result.text
  }
  const lastOutput = snapshot.lastOutput === undefined ? undefined : filter(snapshot.lastOutput)
  const completionSummary = snapshot.completionSummary === undefined ? undefined : filter(snapshot.completionSummary)
  if (!withheld) return snapshot
  return {
    ...snapshot,
    ...(lastOutput === undefined ? {} : { lastOutput }),
    ...(completionSummary === undefined ? {} : { completionSummary }),
  }
}

function agentSnapshotWire(snapshot: SpawnedAgentSnapshot): Record<string, unknown> {
  return {
    ...(snapshot.workspace === undefined ? {} : { workspace: snapshot.workspace }),
    ...(snapshot.providerRoute === undefined ? {} : { provider_route: snapshot.providerRoute }),
    ...(snapshot.modelCallBindings === undefined ? {} : { model_call_bindings: snapshot.modelCallBindings }),
    id: snapshot.id,
    ...(snapshot.attempt === undefined ? {} : { attempt: snapshot.attempt }),
    name: snapshot.name,
    title: snapshot.title,
    ...(snapshot.group ? { group: { ...snapshot.group } } : {}),
    agent_id: snapshot.agentId,
    creator_id: snapshot.creatorAgentId ?? null,
    parent_id: snapshot.parentAgentId ?? null,
    model: snapshot.model ?? null,
    rules: snapshot.rules ?? [],
    toolsets: snapshot.toolsets ?? [],
    ...(snapshot.apiCalls === undefined ? {} : { api_calls: snapshot.apiCalls }),
    ...(snapshot.toolCalls === undefined ? {} : { tool_count: snapshot.toolCalls }),
    ...(snapshot.inputTokens === undefined ? {} : { input_tokens: snapshot.inputTokens }),
    ...(snapshot.outputTokens === undefined ? {} : { output_tokens: snapshot.outputTokens }),
    ...(snapshot.reasoningTokens === undefined ? {} : { reasoning_tokens: snapshot.reasoningTokens }),
    ...(snapshot.filesRead === undefined ? {} : { files_read: snapshot.filesRead }),
    ...(snapshot.filesWritten === undefined ? {} : { files_written: snapshot.filesWritten }),
    summary: snapshot.completionSummary === undefined ? null : boundedOutput(snapshot.completionSummary),
    status: snapshot.status,
    history_session_id: snapshot.historySessionId ?? null,
    created_at: snapshot.createdAt,
    updated_at: snapshot.updatedAt,
    prompt_profile: snapshot.promptProfile,
    source_agent_id: snapshot.sourceAgentId ?? null,
    last_input: snapshot.lastInput ?? null,
    last_output: snapshot.lastOutput === undefined ? null : boundedOutput(snapshot.lastOutput),
    error: snapshot.error === undefined ? null : boundedOutput(snapshot.error),
    queue_size: snapshot.queueSize,
    queued_preview: snapshot.queuedPreview ?? null,
    closed: snapshot.closed,
  }
}

/** A workflow agent without its own timeout gets this long before it is stopped. */
const WORKFLOW_AGENT_TIMEOUT_MS = 6 * 60 * 60 * 1000

/** What a resumed workflow agent is told: its conversation is intact, the work is not. */
const WORKFLOW_RESUME_MESSAGE = 'Your previous run of this task stopped before you finished (it failed, timed out or was stopped). Continue from where you left off and complete the task you were given.'

/** Session metadata key holding recent workflow runs' scripts, for resume. */
const WORKFLOW_RUNS_METADATA_KEY = 'xerxes_workflow_runs_v1'
/** Runs whose scripts a session keeps; older ones can still resume by passing the script. */
const MAX_SAVED_WORKFLOW_RUNS = 20

interface SavedWorkflowRun { readonly name: string; readonly script: string; readonly selectionSeed?: string; readonly args?: JsonValue; readonly expectAgents?: number }

function savedWorkflowRuns(metadata: Record<string, unknown>): Record<string, SavedWorkflowRun> {
  const raw = metadata[WORKFLOW_RUNS_METADATA_KEY]
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {}
  const runs: Record<string, SavedWorkflowRun> = {}
  for (const [id, value] of Object.entries(raw as Record<string, unknown>)) {
    if (!value || typeof value !== 'object') continue
    const run = value as Record<string, unknown>
    if (typeof run.script !== 'string' || typeof run.name !== 'string') continue
    runs[id] = {
      name: run.name,
      script: run.script,
      ...(typeof run.selectionSeed === 'string' && run.selectionSeed.trim() ? { selectionSeed: run.selectionSeed.trim() } : {}),
      ...(run.args === undefined ? {} : { args: run.args as JsonValue }),
      ...(typeof run.expectAgents === 'number' && Number.isSafeInteger(run.expectAgents) && run.expectAgents > 0 ? { expectAgents: run.expectAgents } : {}),
    }
  }
  return runs
}

function rememberWorkflowRun(metadata: Record<string, unknown>, id: string, run: SavedWorkflowRun): void {
  const runs = savedWorkflowRuns(metadata)
  delete runs[id]
  runs[id] = run
  const ids = Object.keys(runs)
  for (const old of ids.slice(0, Math.max(0, ids.length - MAX_SAVED_WORKFLOW_RUNS))) delete runs[old]
  metadata[WORKFLOW_RUNS_METADATA_KEY] = runs
}

/** The fingerprint of one agent() call: the same call in a rerun has the same key. */
export function workflowRequestKey(request: WorkflowAgentRequest): string {
  const { timeoutMs: _timeout, ...identity } = request
  return createHash('sha256').update(stableJson(identity)).digest('hex').slice(0, 24)
}

/** JSON with object keys sorted at every depth, so equal values always serialize alike. */
function stableJson(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(stableJson).join(',')}]`
  if (value && typeof value === 'object') {
    return `{${Object.keys(value).sort().filter(key => (value as Record<string, unknown>)[key] !== undefined).map(key => `${JSON.stringify(key)}:${stableJson((value as Record<string, unknown>)[key])}`).join(',')}}`
  }
  return JSON.stringify(value) ?? 'null'
}

function workflowSpec(request: WorkflowAgentRequest, runId: string, name: string, intelligence: AgentIntelligenceConfig, key = workflowRequestKey(request)): ClaudeAgentSpec {
  const level = request.intelligence === undefined ? undefined : parseAgentIntelligence(request.intelligence)
  if (level && !request.model && !intelligence[level]) {
    throw new ValidationError('intelligence', `tier ${level} is not configured; pass a model instead (list_available_models shows what your providers offer)`, request.intelligence)
  }
  const title = normalizeAgentTitle((request.label ?? request.prompt.split('\n')[0] ?? '').trim().slice(0, MAX_AGENT_TITLE_LENGTH) || 'Workflow agent')
  return {
    prompt: request.schema ? request.prompt + schemaInstruction(request.schema) : request.prompt,
    title,
    ...(request.type ? { subagentType: request.type } : {}),
    ...(request.model ? { model: request.model } : {}),
    ...(level ? { intelligence: level } : {}),
    ...(request.profile ? { providerProfile: request.profile } : {}),
    ...(request.effort ? { reasoningEffort: request.effort } : {}),
    ...(request.isolation ? { isolation: request.isolation } : {}),
    group: { id: runId, label: name, ...(request.phase ? { phase: request.phase } : {}), key },
  }
}

function snapshotTokens(snapshot: SpawnedAgentSnapshot | undefined): number {
  if (!snapshot) return 0
  // Fresh work only: cache reads are cheap re-reads of a prompt already paid for.
  return (snapshot.inputTokens ?? 0) + (snapshot.outputTokens ?? 0) + (snapshot.cacheCreationTokens ?? 0)
}

function workflowOutcome(snapshot: SpawnedAgentSnapshot): WorkflowAgentOutcome {
  const status = snapshot.status === 'completed' ? 'completed' : snapshot.status === 'cancelled' || snapshot.status === 'closed' ? 'cancelled' : 'failed'
  return {
    id: snapshot.id,
    status,
    output: snapshot.lastOutput ?? '',
    ...(snapshot.error ? { error: snapshot.error } : status === 'failed' ? { error: `Agent ended ${snapshot.status}` } : {}),
    tokens: snapshotTokens(snapshot),
  }
}

function workflowWire(runId: string, result: WorkflowRunResult): Record<string, unknown> {
  return {
    workflow_id: runId,
    name: result.name,
    status: result.status,
    ...(result.result === undefined ? {} : { result: result.result }),
    ...(result.error ? { error: result.error } : {}),
    agents: result.agents,
    ledger: result.ledger,
    tokens: result.tokens,
    ...(result.cost.unpriced === 0 && result.agents.started > 0 ? { cost_usd: Math.round(result.cost.usd * 10_000) / 10_000 } : {}),
    ...(result.cost.unpriced > 0 && result.cost.usd > 0 ? { cost_usd_known: Math.round(result.cost.usd * 10_000) / 10_000 } : {}),
    ...(result.cost.unpriced > 0 ? { unpriced_agents: result.cost.unpriced } : {}),
    duration_seconds: Math.round(result.durationMs / 100) / 10,
    ...(result.phases.length ? { phases: result.phases } : {}),
    ...(result.failures.length ? { failures: result.failures } : {}),
    ...(result.logs.length ? { logs: result.logs.slice(-60) } : {}),
  }
}

function snapshotEventMetadata(snapshot: SpawnedAgentSnapshot): Omit<ClaudeAgentEvent, 'agentId' | 'event' | 'name' | 'output' | 'previousStatus' | 'seq' | 'status'> {
  return {
    title: snapshot.title,
    ...(snapshot.sourceAgentId === undefined ? {} : { sourceAgentId: snapshot.sourceAgentId }),
    ...(snapshot.creatorAgentId === undefined ? {} : { creatorAgentId: snapshot.creatorAgentId }),
    ...(snapshot.parentAgentId === undefined ? {} : { parentAgentId: snapshot.parentAgentId }),
    ...(snapshot.model === undefined ? {} : { model: snapshot.model }),
    ...(snapshot.rules === undefined ? {} : { rules: snapshot.rules }),
    ...(snapshot.toolsets === undefined ? {} : { toolsets: snapshot.toolsets }),
    ...(snapshot.apiCalls === undefined ? {} : { apiCalls: snapshot.apiCalls }),
    ...(snapshot.toolCalls === undefined ? {} : { toolCalls: snapshot.toolCalls }),
    ...(snapshot.inputTokens === undefined ? {} : { inputTokens: snapshot.inputTokens }),
    ...(snapshot.outputTokens === undefined ? {} : { outputTokens: snapshot.outputTokens }),
    ...(snapshot.reasoningTokens === undefined ? {} : { reasoningTokens: snapshot.reasoningTokens }),
    ...(snapshot.filesRead === undefined ? {} : { filesRead: snapshot.filesRead }),
    ...(snapshot.filesWritten === undefined ? {} : { filesWritten: snapshot.filesWritten }),
    ...(snapshot.completionSummary === undefined ? {} : { completionSummary: snapshot.completionSummary }),
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function stringField(value: Record<string, unknown>, name: string): string {
  const field = value[name]
  return typeof field === 'string' ? field.trim() : ''
}

function optionalRecordString(value: Record<string, unknown>, name: string): string | undefined {
  const field = value[name]
  if (field === undefined) return undefined
  if (typeof field !== 'string') throw new ValidationError(name, 'must be a string', field as JsonValue)
  const trimmed = field.trim()
  return trimmed || undefined
}

function isString(value: unknown): value is string {
  return typeof value === 'string'
}

function normalizeSequence(value: number): number {
  return Number.isInteger(value) && value >= 0 ? value : 0
}

const ALL_MAILBOX_EVENTS = '\0all'

function mailboxScope(ownerOrSince: string | number): string {
  return typeof ownerOrSince === 'number' ? ALL_MAILBOX_EVENTS : normalizeOwnerId(ownerOrSince)
}

function eventMatchesScope(event: ClaudeAgentEvent, scope: string): boolean {
  return scope === ALL_MAILBOX_EVENTS || normalizeOwnerId(event.sourceAgentId) === scope
}

function contextOwnerId(context: ToolExecutionContext): string {
  return normalizeOwnerId(context.sessionId) || normalizeOwnerId(context.agentId)
}

function normalizeOwnerId(value: string | undefined): string {
  return value?.trim() ?? ''
}

function contextPermissionMode(context: ToolExecutionContext): PermissionMode | undefined {
  const value = context.metadata.permission_mode ?? context.metadata.permissionMode
  return value === 'accept-all' || value === 'auto' || value === 'manual' || value === 'plan'
    ? value
    : undefined
}

/** Resolve with `current()` as soon as `wake` fires; otherwise with `promise`. */
function wakeable<T>(promise: Promise<T>, wake: AbortSignal | undefined, current: () => T): Promise<T> {
  if (!wake) return promise
  if (wake.aborted) {
    promise.catch(() => undefined)
    return Promise.resolve().then(current)
  }
  return new Promise<T>((resolve, reject) => {
    const woke = () => {
      promise.catch(() => undefined)
      try { resolve(current()) } catch (error) { reject(error) }
    }
    wake.addEventListener('abort', woke, { once: true })
    promise.then(
      value => { wake.removeEventListener('abort', woke); resolve(value) },
      error => { wake.removeEventListener('abort', woke); reject(error) },
    )
  })
}

function sleep(milliseconds: number): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, Math.max(0, milliseconds)))
}

function parseIsolation(value: unknown): 'worktree' | undefined {
  if (value === undefined || value === '') return undefined
  if (value === 'worktree') return value
  throw new ValidationError('isolation', 'must be worktree when specified', value)
}
