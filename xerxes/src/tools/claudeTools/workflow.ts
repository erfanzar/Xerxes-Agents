// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { ClientError, ValidationError } from '../../core/errors.js'
import {
  DEFAULT_MAX_TOOL_RESULT_BYTES,
  TOOL_SEARCH_LOADED_KEY,
  ToolRegistry,
  type ToolCapabilities,
  type ToolExecutionContext,
} from '../../executors/toolRegistry.js'
import { skillActivationPrompt, skillMetadataIndexLine, type SkillRegistry } from '../../extensions/skills.js'
import { expandSkillInstructions } from '../../extensions/skillInjection.js'
import { completeLlm, type LlmClient } from '../../llms/client.js'
import {
  SpawnedAgentManager,
  type SpawnedAgentManagerPort,
  type SpawnedAgentDescriptor,
  type SpawnedAgentSnapshot,
} from '../../operators/subagents.js'
import { UserPromptManager } from '../../operators/userPrompt.js'
import { resolveInteractionMode, type InteractionMode } from '../../runtime/interactionModes.js'
import { ARTIFACT_KINDS, ArtifactStore, isArtifactKind, type ArtifactKind } from '../../session/artifacts.js'
import type { AgentDefinition } from '../../agents/definitions.js'
import type { JsonObject, JsonValue, ToolDefinition } from '../../types/toolCalls.js'
import { optionalBoolean, optionalString, optionalStringArray, requiredString } from '../inputs.js'
import { collectChildOutput } from '../processOutput.js'
import { ASK_USER_OPTIONS_SCHEMA, ASK_USER_POLICY } from '../askUserPolicy.js'

export type { InteractionMode } from '../../runtime/interactionModes.js'

const DEFAULT_PLAN_TIMEOUT_MS = 120_000
const DEFAULT_GIT_TIMEOUT_MS = 30_000
const MAX_TOOL_SEARCH_RESULTS = 10
/** Only this many matches come back with their full schema; the rest are listed by name. */
const MAX_TOOL_SEARCH_LOADED = 5
const TOOL_SEARCH_RESULT_BYTES = 65_536
const MAX_SKILL_SEARCH_RESULTS = 20
const MAX_SKILL_SEARCH_QUERY_CHARACTERS = 240
const MAX_SKILL_SEARCH_TAGS = 12

export interface WorkflowTodo {
  readonly content: string
  readonly status: string
}

/** Session-scoped state backing the lightweight Claude workflow tools. */
export class WorkflowState {
  private interaction: InteractionMode = 'code'
  private planMode = false
  private todos: WorkflowTodo[] = []

  get interactionMode(): InteractionMode {
    return this.interaction
  }

  get isPlanMode(): boolean {
    return this.planMode
  }

  todoItems(): readonly WorkflowTodo[] {
    return Object.freeze(this.todos.map(todo => Object.freeze({ ...todo })))
  }

  replaceTodos(todos: readonly WorkflowTodo[]): string {
    this.todos = todos.map(todo => Object.freeze({ content: todo.content, status: todo.status }))
    return todoText(this.todos)
  }

  enterPlanMode(): void {
    this.planMode = true
    this.interaction = 'plan'
  }

  exitPlanMode(): void {
    this.planMode = false
    if (this.interaction === 'plan') this.interaction = 'code'
  }

  setInteractionMode(mode: InteractionMode): void {
    this.interaction = mode
    this.planMode = mode === 'plan'
  }
}

export interface WorktreeCreated {
  readonly base: string
  readonly branch: string
  readonly path: string
}

/** Host port for worktree lifecycle. An integration can replace the native implementation. */
export interface WorktreeManager {
  create(branchName?: string): Promise<WorktreeCreated>
  remove(worktreePath: string, force: boolean): Promise<void>
}

/**
 * Native Bun implementation for ephemeral worktrees created during this process.
 * It deliberately only removes paths it created, avoiding arbitrary `git worktree remove`
 * calls from a model tool invocation.
 */
export class NativeWorktreeManager implements WorktreeManager {
  private readonly created = new Set<string>()

  constructor(private readonly cwd = process.cwd()) {
    registerWorktreeExitSweep(this)
  }

  async create(branchName?: string): Promise<WorktreeCreated> {
    const base = (await runGit(['rev-parse', '--show-toplevel'], this.cwd)).trim()
    if (!base) throw new ValidationError('worktree', 'could not resolve the current git repository')
    const branch = branchName?.trim() || `xerxes-worktree-${crypto.randomUUID().replaceAll('-', '').slice(0, 8)}`
    const path = await mkdtemp(join(tmpdir(), 'xerxes-wt-'))
    await rm(path, { force: true, recursive: true })
    try {
      await runGit(['worktree', 'add', '-b', branch, path], base)
    } catch (error) {
      await rm(path, { force: true, recursive: true })
      throw error
    }
    this.created.add(path)
    return Object.freeze({ base, branch, path })
  }

  async remove(worktreePath: string, force: boolean): Promise<void> {
    if (!this.created.has(worktreePath)) {
      throw new ValidationError(
        'worktree_path',
        'was not created by this Bun runtime process and cannot be removed through this manager',
        worktreePath,
      )
    }
    await runGit(['worktree', 'remove', ...(force ? ['--force'] : []), worktreePath], this.cwd)
    this.created.delete(worktreePath)
  }

  /**
   * Best-effort synchronous sweep of worktrees this process created but never removed
   * through ExitWorktreeTool. Wired to process exit so os.tmpdir() is not littered.
   */
  sweepCreated(): void {
    for (const path of this.created) {
      try {
        Bun.spawnSync(['git', 'worktree', 'remove', '--force', path], { cwd: this.cwd })
      } catch {
        // Best effort only: leaving one temporary worktree behind must never fail the exit path.
      }
    }
    this.created.clear()
  }
}

const worktreeExitManagers = new Set<NativeWorktreeManager>()
let worktreeExitSweepRegistered = false

function registerWorktreeExitSweep(manager: NativeWorktreeManager): void {
  worktreeExitManagers.add(manager)
  if (worktreeExitSweepRegistered) return
  worktreeExitSweepRegistered = true
  process.once('exit', () => {
    for (const registered of worktreeExitManagers) {
      registered.sweepCreated()
    }
  })
}

export interface WorkflowPlanStep {
  readonly agent: string
  readonly depends: readonly string[]
  readonly description: string
  readonly id: string
}

export interface WorkflowPlanRequest {
  readonly agents: readonly Pick<AgentDefinition, 'description' | 'name'>[]
  readonly objective: string
}

/** Port that turns an objective into a structured plan. The LLM integration owns this policy. */
export interface WorkflowPlanGenerator {
  generate(request: WorkflowPlanRequest, signal?: AbortSignal): Promise<readonly WorkflowPlanStep[] | string>
}

/**
 * LLM-backed plan generation over the runtime's own client.
 *
 * The planner prompt demands the exact `<step id agent depends>` XML shape
 * {@link parsePlanXml} consumes — the same shape the legacy Python planner
 * emitted — so generated plans flow through the identical normalization,
 * cycle/deadlock handling, and per-step result truncation as any other source.
 * A model that answers prose instead of steps yields zero usable steps, which
 * PlanTool already reports as a validation error rather than executing garbage.
 */
export function createLlmPlanGenerator(
  client: LlmClient,
  options: { readonly maxSteps?: number; readonly model: string },
): WorkflowPlanGenerator {
  const maxSteps = options.maxSteps ?? 8
  return {
    async generate(request, signal) {
      const agentLines = request.agents.length
        ? request.agents.map(agent => `- ${agent.name}: ${agent.description}`).join('\n')
        : '- generic: a capable general-purpose subagent'
      const completion = await completeLlm(client, {
        maxTokens: 2_000,
        messages: [{
          role: 'user',
          content: `Objective: ${request.objective}\n\nAvailable agents:\n${agentLines}\n\n`
            + `Decompose this objective into at most ${maxSteps} concrete steps. Respond with ONLY the plan as XML:\n`
            + `<step id="s1" agent="agent-name" depends=""><description>do the first thing</description></step>\n`
            + `<step id="s2" agent="other-agent" depends="s1"><description>do the next thing</description></step>\n`
            + `Rules: every step needs id, agent (from the list above), depends (comma-separated prior ids, empty for independent steps), and its instruction inside <description>. `
            + `Independent steps should run in parallel; dependent steps must name every step whose output they need.`,
        }],
        model: options.model,
      }, signal)
      return completion.content
    },
  }
}

/** Anything that can spawn subagents and wait for them — the class or a host port. */
type PlanSubagentManager = SpawnedAgentManager | SpawnedAgentManagerPort

/** Where one PlanTool step runs, as decided by the host's hybrid planner. */
export interface WorkflowStepPlacement {
  readonly placement: 'local' | 'cloud' | 'either'
  readonly kind: string
}

export interface WorkflowHybridPlacement {
  readonly placements: ReadonlyMap<string, WorkflowStepPlacement>
  readonly notes: readonly string[]
  /** The model `local` steps are pinned to. */
  readonly localAgent?: { readonly providerProfile: string; readonly model: string }
  /** Set when the plan must not run; execution is refused with this reason. */
  readonly refusal?: string
}

export interface ClaudeWorkflowToolsOptions {
  readonly agentDefinitions?: readonly AgentDefinition[]
  /** Where ArtifactTool keeps session artifacts; defaults to `<xerxes home>/artifacts`. */
  readonly artifactStore?: ArtifactStore
  readonly agentResolver?: (name: string) => SpawnedAgentDescriptor | undefined
  /**
   * Hybrid placement of generated steps (M3.1). Absent, or returning
   * undefined (hybrid plans off), keeps PlanTool exactly as it was.
   */
  readonly hybridPlacement?: (objective: string, steps: readonly WorkflowPlanStep[]) => WorkflowHybridPlacement | undefined
  readonly planGenerator?: WorkflowPlanGenerator
  readonly skillRegistry?: SkillRegistry
  readonly state?: WorkflowState
  /** Structural port: the daemon's recoverable manager satisfies it without owning the class. */
  readonly subagentManager?: PlanSubagentManager
  readonly userPromptManager?: UserPromptManager
  readonly workspaceRoot?: string
  readonly worktreeManager?: WorktreeManager
}

export const SKILL_TOOL_DEFINITION: ToolDefinition = definition(
  'SkillTool',
  'Activate an installed skill by exact skill_name as your first step when one matches the task, then follow its instructions; search by query or tags only when unsure which fits.',
  {
    skill_name: stringSchema('Exact installed skill name to activate. Omit to search or list skills.'),
    query: stringSchema('Optional name/description search. Omit or use an empty string to list installed skills.'),
    tags: {
      type: 'array',
      description: 'Optional skill tags to match while searching.',
      items: { type: 'string' },
    },
    args: stringSchema('Optional user request appended only when activating skill_name.'),
  },
)

export const CLAUDE_WORKFLOW_TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  definition('TodoWriteTool', 'Track multi-step work (3+ steps) so the user can see progress; skip it for single-step or conversational tasks. Each call REPLACES the whole list, so resend every item.', {
    todos: {
      description: 'Array of {content, status} todo objects.',
      type: 'array',
      items: {
        type: 'object',
        additionalProperties: false,
        required: ['content'],
        properties: {
          content: { type: 'string', description: 'The step, in a few words.' },
          status: { type: 'string', enum: ['pending', 'in_progress', 'completed'] },
        },
      },
    },
  }, ['todos']),
  definition(
    'ArtifactTool',
    'Save a document or interactive HTML/3D widget for the user (a plan before non-trivial work, explanation, analysis, review, report, spec, or self-contained HTML visualization) '
    + 'as a titled artifact kept with this session and shown in the Artifacts panel. Not for one-line answers or files '
    + 'that belong in the repository (use the file tools for those). To revise, call action "update" with the same id '
    + 'instead of creating a duplicate.',
    {
      action: { type: 'string', enum: ['create', 'update'], description: 'create a new artifact, or update (replace) an existing one by id.' },
      id: stringSchema('Artifact id returned by create. Required for update.'),
      title: stringSchema('Short descriptive title. Required for create; on update it renames the artifact.'),
      kind: { type: 'string', enum: [...ARTIFACT_KINDS], description: 'Content format (markdown, html, code, text). Default markdown.' },
      language: stringSchema('Programming language when kind is code (e.g. typescript).'),
      embed: booleanSchema('When kind is "html", true hints the chat UI to expand an inline interactive preview immediately.'),
      content: stringSchema('The complete document. Update replaces the whole content, so send all of it.'),
    },
    ['action', 'content'],
  ),
  definition('AskUserQuestionTool', ASK_USER_POLICY + ' The turn blocks until they answer.', {
    question: stringSchema('Question shown to the user.'),
    options: ASK_USER_OPTIONS_SCHEMA,
  }, ['question']),
  definition('EnterPlanModeTool', 'Enter plan mode; hosts can use this state to gate mutations.', {}),
  definition('ExitPlanModeTool', 'Leave plan mode and resume normal execution.', {}),
  definition('SetInteractionModeTool', 'Set the current code, researcher, plan, or objective interaction mode.', {
    mode: stringSchema('code, researcher, plan, or objective.'),
    reason: stringSchema('Optional reason for the transition.'),
  }, ['mode']),
  definition('EnterWorktreeTool', 'Create an isolated ephemeral git worktree.', {
    branch_name: stringSchema('Optional new branch name.'),
  }),
  definition('ExitWorktreeTool', 'Remove a worktree created by this runtime process.', {
    worktree_path: stringSchema('Worktree path returned by EnterWorktreeTool.'),
    force: booleanSchema('Permit removal with uncommitted changes.'),
  }, ['worktree_path']),
  definition(
    'ToolSearchTool',
    'Load deferred tool schemas so you can call them. Load everything the task needs in ONE call: list exact '
    + 'tool names separated by spaces (e.g. "AgentTool AwaitAgents TaskOutputTool"), or capability words if you do '
    + `not know the names. Up to ${MAX_TOOL_SEARCH_LOADED} schemas load per call; further matches return loaded:false `
    + '(name only), so query those by name. Tools already in this request need no search.',
    { query: stringSchema('Exact tool names and/or capability words, space-separated; each term is matched separately.') },
    ['query'],
  ),
  SKILL_TOOL_DEFINITION,
  definition('PlanTool', 'Generate and optionally execute a structured multi-agent plan through an attached planner.', {
    objective: stringSchema('High-level objective.'),
    execute: booleanSchema('Run the generated steps through the subagent manager.'),
  }, ['objective']),
]

/**
 * Explicit capability record for every tool this file registers. Nothing here may
 * fall back to the registry defaults: an undeclared tool would be treated as
 * unsafe and deferrable, which for TodoWriteTool or ToolSearchTool itself would
 * quietly break the core loop. The test in test/toolRegistry.test.ts fails when a
 * tool is added to CLAUDE_WORKFLOW_TOOL_DEFINITIONS without a record here.
 */
export const CLAUDE_WORKFLOW_TOOL_CAPABILITIES: Readonly<Record<string, ToolCapabilities>> = Object.freeze({
  // Writes only this session's artifact folder under the Xerxes home; an update
  // keeps the record's id and bumps its version. Mutations are serialized per session.
  ArtifactTool: capabilityRecord({
    concurrencySafe: true, defer: true, destructive: false, openWorld: false, readOnly: false,
  }),
  AskUserQuestionTool: capabilityRecord({
    concurrencySafe: false, defer: true, destructive: false, openWorld: true, readOnly: true,
  }),
  EnterPlanModeTool: capabilityRecord({
    concurrencySafe: false, defer: true, destructive: false, openWorld: false, readOnly: false,
  }),
  // git worktree add takes the repository index lock, so overlapping calls can fail each other.
  EnterWorktreeTool: capabilityRecord({
    concurrencySafe: false, defer: true, destructive: false, openWorld: true, readOnly: false,
  }),
  ExitPlanModeTool: capabilityRecord({
    concurrencySafe: false, defer: true, destructive: false, openWorld: false, readOnly: false,
  }),
  // force removal discards uncommitted work inside the worktree.
  ExitWorktreeTool: capabilityRecord({
    concurrencySafe: false, defer: true, destructive: true, openWorld: true, readOnly: false,
  }),
  // Runs arbitrary subagents, which can do anything the parent could.
  PlanTool: capabilityRecord({
    concurrencySafe: false, defer: true, destructive: true, openWorld: true, readOnly: false,
  }),
  SetInteractionModeTool: capabilityRecord({
    concurrencySafe: false, defer: true, destructive: false, openWorld: false, readOnly: false,
  }),
  // Renders untrusted third-party skill metadata and instructions from outside the workspace.
  SkillTool: capabilityRecord({
    concurrencySafe: true, defer: true, destructive: false, openWorld: true, readOnly: true,
  }),
  TodoWriteTool: capabilityRecord({
    concurrencySafe: false, defer: false, destructive: false, openWorld: false, readOnly: false,
  }),
  ToolSearchTool: capabilityRecord({
    concurrencySafe: true,
    defer: false,
    destructive: false,
    maxResultBytes: TOOL_SEARCH_RESULT_BYTES,
    openWorld: false,
    readOnly: true,
  }),
})

/**
 * Register Claude-compatible workflow tools without duplicating core file/process tools.
 *
 * Only the definitions whose host port is actually attached are registered and
 * returned: AskUserQuestionTool requires `userPromptManager`, SkillTool requires
 * `skillRegistry`, and PlanTool requires `planGenerator`. Advertising a tool
 * whose port is absent invites a call that can only end in an error — and, worse,
 * a host that answers questions through its own board gets its tool shadowed by
 * one that always fails. The self-contained tools (todos, plan-mode state,
 * interaction mode, worktrees, ToolSearchTool) register unconditionally.
 */
export function registerClaudeWorkflowTools(
  registry: ToolRegistry,
  options: ClaudeWorkflowToolsOptions = {},
  agentId = 'default',
): readonly ToolDefinition[] {
  const adapter = new ClaudeWorkflowTools(options, registry)
  const registered = CLAUDE_WORKFLOW_TOOL_DEFINITIONS.filter(tool =>
    workflowToolHasHostPort(tool.function.name, options)
    && registry.get(tool.function.name, agentId) === undefined,
  )
  for (const tool of registered) {
    const name = tool.function.name
    registry.replace(
      tool,
      (inputs, context, signal) => adapter.execute(name, inputs, context, signal),
      agentId,
      CLAUDE_WORKFLOW_TOOL_CAPABILITIES[name],
      CLAUDE_WORKFLOW_TOOL_GUIDANCE[name],
    )
  }
  return registered
}

/** Whether every host port this named tool depends on was supplied. */
function workflowToolHasHostPort(name: string, options: ClaudeWorkflowToolsOptions): boolean {
  switch (name) {
    case 'AskUserQuestionTool': return options.userPromptManager !== undefined
    case 'PlanTool': return options.planGenerator !== undefined
    case 'SkillTool': return options.skillRegistry !== undefined
    default: return true
  }
}

/**
 * Co-located usage policies for the orchestration surface. Guidance rides with
 * the visible schema (registry guidanceForTools), so a host that hides PlanTool
 * loses its "only when explicitly requested" contract in the same stroke.
 */
export const CLAUDE_WORKFLOW_TOOL_GUIDANCE: Readonly<Record<string, string>> = Object.freeze({
  ArtifactTool:
    'Use ArtifactTool by default for anything the user will read more than once; it lives with this session in the '
      + 'Artifacts panel, apart from the chat. Plan first: before non-trivial work (a multi-step change, refactor, '
      + 'migration, debugging or investigation) write the plan as an artifact, then work against it and update it as '
      + 'steps finish or the plan changes. When the user asks you to explain, compare, review, analyse or teach '
      + 'something, write the explanation as an artifact (headings, tables, code, mermaid diagrams) and keep the chat '
      + 'reply to a short summary. Reports, specs, findings, reviews and decision records belong there too. Skip it only '
      + 'for one-line answers, greetings and quick status replies, and for code or files that belong in the repository '
      + '(write those with the file tools). When revising, call action "update" with the id you got back instead of '
      + 'creating a duplicate. After creating or updating, mention the artifact in one sentence in your reply rather '
      + 'than repeating its content.',
  PlanTool:
    'Use ONLY when the user explicitly asks for a multi-agent plan or decomposition; ordinary work '
      + 'belongs to your own tools. Steps execute as parallel subagents joined before this turn ends, '
      + 'so every step must be self-contained and must not assume another step saw its output unless '
      + 'it declares that dependency.',
  TodoWriteTool:
    'Keep the todo list current: mark items in_progress when starting and completed the moment they '
      + 'finish, so the user can audit progress mid-turn. Keep one item in_progress at a time, mark '
      + 'an item completed only after it is verified, and when the final step finishes call TodoWriteTool '
      + 'one last time with every finished step marked completed BEFORE writing your final reply.',
})

/** Register only the safe, read-only skill activation surface for a live registry. */
export function registerClaudeSkillTool(
  registry: ToolRegistry,
  skillRegistry: SkillRegistry,
  agentId = 'default',
  defaultCwd: () => string = () => process.cwd(),
): ToolDefinition {
  registry.replace(
    SKILL_TOOL_DEFINITION,
    (inputs, context) => renderSkill(skillRegistry, inputs, skillCommandCwd(context, defaultCwd)),
    agentId,
    CLAUDE_WORKFLOW_TOOL_CAPABILITIES.SkillTool,
  )
  return SKILL_TOOL_DEFINITION
}

function capabilityRecord(axes: {
  readonly concurrencySafe: boolean
  readonly defer: boolean
  readonly destructive: boolean
  readonly interruptBehavior?: 'block' | 'cancel'
  readonly maxResultBytes?: number
  readonly openWorld: boolean
  readonly readOnly: boolean
}): ToolCapabilities {
  return Object.freeze({
    concurrencySafe: axes.concurrencySafe,
    defer: axes.defer,
    destructive: axes.destructive,
    interruptBehavior: axes.interruptBehavior ?? 'cancel',
    maxResultBytes: axes.maxResultBytes ?? DEFAULT_MAX_TOOL_RESULT_BYTES,
    openWorld: axes.openWorld,
    readOnly: axes.readOnly,
  })
}

/** Adapter that owns Claude workflow state and host ports (todos isolated per session). */
export class ClaudeWorkflowTools {
  readonly state: WorkflowState
  private readonly todosBySession = new Map<string, WorkflowState>()
  private readonly sharedState: boolean
  private readonly worktrees: WorktreeManager
  private artifactStore: ArtifactStore | undefined

  constructor(private readonly options: ClaudeWorkflowToolsOptions, private readonly registry: ToolRegistry) {
    this.sharedState = options.state !== undefined
    this.state = options.state ?? new WorkflowState()
    this.artifactStore = options.artifactStore
    this.worktrees = options.worktreeManager ?? new NativeWorktreeManager(options.workspaceRoot ?? process.cwd())
  }

  private stateForSession(sessionId?: string): WorkflowState {
    if (this.sharedState || !sessionId?.trim()) return this.state
    const key = sessionId.trim()
    let sessionState = this.todosBySession.get(key)
    if (!sessionState) {
      if (this.todosBySession.size >= 256) {
        const oldest = this.todosBySession.keys().next().value
        if (oldest !== undefined) this.todosBySession.delete(oldest)
      }
      sessionState = new WorkflowState()
      this.todosBySession.set(key, sessionState)
    }
    return sessionState
  }

  async execute(
    name: string,
    inputs: JsonObject,
    context: ToolExecutionContext,
    signal?: AbortSignal,
  ): Promise<unknown> {
    switch (name) {
      case 'TodoWriteTool': return this.todoWrite(inputs, context)
      case 'ArtifactTool': return this.artifact(inputs, context)
      case 'AskUserQuestionTool': return this.askUser(inputs, signal)
      case 'EnterPlanModeTool': return this.enterPlanMode()
      case 'ExitPlanModeTool': return this.exitPlanMode()
      case 'SetInteractionModeTool': return this.setInteractionMode(inputs)
      case 'EnterWorktreeTool': return this.enterWorktree(inputs)
      case 'ExitWorktreeTool': return this.exitWorktree(inputs)
      case 'ToolSearchTool': return this.searchTools(inputs, context)
      case 'SkillTool': return this.skill(inputs, context)
      case 'PlanTool': return this.plan(inputs, context, signal)
      default: throw new ValidationError('tool', 'is not handled by ClaudeWorkflowTools', name)
    }
  }

  private todoWrite(inputs: JsonObject, context: ToolExecutionContext): string {
    return this.stateForSession(context.sessionId).replaceTodos(parseTodos(inputs.todos))
  }

  /** Create or revise one artifact of the calling session. */
  private async artifact(inputs: JsonObject, context: ToolExecutionContext): Promise<string> {
    const sessionId = context.sessionId?.trim()
    if (!sessionId) {
      throw new ClientError('artifact', 'no session is attached to this call, so there is nowhere to keep an artifact; put the document in your reply or write it to a file instead')
    }
    const action = requiredString(inputs, 'action')
    const kindInput = optionalString(inputs, 'kind')?.trim()
    let kind: ArtifactKind | undefined
    if (kindInput) {
      if (!isArtifactKind(kindInput)) throw new ValidationError('kind', `must be one of ${ARTIFACT_KINDS.join(', ')}`, kindInput)
      kind = kindInput
    }
    const language = optionalString(inputs, 'language')
    const embed = optionalBoolean(inputs, 'embed', false)
    const title = optionalString(inputs, 'title')
    const content = requiredString(inputs, 'content')
    const store = this.artifactStore ??= new ArtifactStore()
    if (action === 'create') {
      if (title === undefined || !title.trim()) throw new ValidationError('title', 'is required to create an artifact', title)
      if (optionalString(inputs, 'id')?.trim()) {
        throw new ValidationError('id', 'is only used with action "update"; omit it to create a new artifact')
      }
      const created = await store.create(sessionId, {
        title, content, ...(kind === undefined ? {} : { kind }), ...(language === undefined ? {} : { language }),
      })
      const embedHint = created.kind === 'html' && embed
        ? ` Include <xerxes-embed artifact="${created.id}"></xerxes-embed> on its own line in your reply to render it inline.`
        : ''
      return `Created artifact "${created.title}" (id ${created.id}, version ${created.version}). `
        + `It is in the Artifacts panel; mention it briefly instead of repeating its content.${embedHint} Use action "update" with id ${created.id} to revise it.`
    }
    if (action === 'update') {
      const id = optionalString(inputs, 'id')?.trim()
      if (!id) throw new ValidationError('id', 'is required to update an artifact')
      const updated = await store.update(sessionId, id, {
        content,
        ...(title === undefined || !title.trim() ? {} : { title }),
        ...(kind === undefined ? {} : { kind }),
        ...(language === undefined ? {} : { language }),
      })
      return `Updated artifact "${updated.title}" (id ${updated.id}, version ${updated.version}).`
    }
    throw new ValidationError('action', 'must be create or update', action)
  }

  private async askUser(inputs: JsonObject, signal?: AbortSignal): Promise<string> {
    const manager = this.options.userPromptManager
    if (manager === undefined) {
      throw new ClientError('user_prompt', 'no UserPromptManager is attached to this Claude workflow session')
    }
    const options = Array.isArray(inputs.options)
      ? inputs.options.filter((option): option is string => typeof option === 'string' && option.trim() !== '').map(option => option.trim())
      : []
    const answer = await manager.request({ question: requiredString(inputs, 'question'), ...(options.length ? { options } : {}) }, signal)
    return answer.answer
  }

  private enterPlanMode(): Record<string, unknown> {
    this.state.enterPlanMode()
    return { mode: this.state.interactionMode, plan_mode: true, message: 'Entered plan mode. Describe the plan without executing actions.' }
  }

  private exitPlanMode(): Record<string, unknown> {
    this.state.exitPlanMode()
    return { mode: this.state.interactionMode, plan_mode: false, message: 'Exited plan mode. Resuming normal execution.' }
  }

  private setInteractionMode(inputs: JsonObject): Record<string, unknown> {
    const mode = requiredInteractionMode(requiredString(inputs, 'mode'))
    const reason = optionalString(inputs, 'reason')?.trim()
    this.state.setInteractionMode(mode)
    return {
      mode,
      plan_mode: this.state.isPlanMode,
      ...(reason ? { reason } : {}),
      message: `Interaction mode switched to ${mode}.${reason ? ` Reason: ${reason}` : ''}`,
    }
  }

  private async enterWorktree(inputs: JsonObject): Promise<Record<string, unknown>> {
    const branchName = optionalString(inputs, 'branch_name')?.trim()
    const created = await this.worktrees.create(branchName)
    return { path: created.path, branch: created.branch, base: created.base }
  }

  private async exitWorktree(inputs: JsonObject): Promise<Record<string, unknown>> {
    const path = requiredString(inputs, 'worktree_path')
    const force = optionalBoolean(inputs, 'force', false)
    await this.worktrees.remove(path, force)
    return { path, removed: true }
  }

  /**
   * Return the FULL schema for the best matches, not just their names.
   *
   * The schema in the result is the whole point: with deferred loading enabled a
   * deferred tool's schema is absent from the request until a search puts it in
   * the transcript, and the transcript is what the registry replays to decide
   * which schemas to send next turn. Returning names alone made this tool pure
   * added cost, since it only ever described tools already inlined in context.
   */
  private searchTools(inputs: JsonObject, context: ToolExecutionContext): readonly Record<string, unknown>[] {
    const terms = requiredString(inputs, 'query').toLowerCase().trim().split(/\s+/).filter(Boolean)
    const ranked = this.registry.definitions(context.agentId).map(tool => {
      const name = tool.function.name
      const description = tool.function.description
      const haystack = `${name} ${description}`.toLowerCase()
      const score = terms.reduce(
        (total, term) => total + (name.toLowerCase().includes(term) ? 3 : haystack.includes(term) ? 1 : 0),
        0,
      )
      return { definition: tool, description, name, score }
    }).filter(match => match.score > 0)
      .sort((left, right) => right.score - left.score || left.name.localeCompare(right.name))
      .slice(0, MAX_TOOL_SEARCH_RESULTS)
    return ranked.map((match, index) => {
      // Overflow matches stay name-only so one broad query cannot flood the turn
      // with schemas; a narrower query loads them.
      if (index >= MAX_TOOL_SEARCH_LOADED) {
        return Object.freeze({ description: match.description, loaded: false, name: match.name })
      }
      return Object.freeze({
        description: match.description,
        loaded: true,
        // Marker scanned out of the transcript to rebuild the live schema set.
        [TOOL_SEARCH_LOADED_KEY]: match.name,
        name: match.name,
        parameters: match.definition.function.parameters,
      })
    })
  }

  private skill(inputs: JsonObject, context: ToolExecutionContext): Promise<string> {
    const registry = this.options.skillRegistry
    if (registry === undefined) {
      throw new ClientError('skills', 'no SkillRegistry is attached to this Claude workflow session')
    }
    return renderSkill(registry, inputs, skillCommandCwd(context, () => this.options.workspaceRoot ?? process.cwd()))
  }

  private async plan(inputs: JsonObject, context: ToolExecutionContext, signal?: AbortSignal): Promise<Record<string, unknown>> {
    const generator = this.options.planGenerator
    if (generator === undefined) {
      throw new ClientError(
        'planner',
        'no WorkflowPlanGenerator is attached; connect an LLM planner before invoking PlanTool',
      )
    }
    const objective = requiredString(inputs, 'objective')
    const generated = await generator.generate({
      objective,
      agents: (this.options.agentDefinitions ?? []).map(agent => ({ name: agent.name, description: agent.description })),
    }, signal)
    const steps = typeof generated === 'string' ? parsePlanXml(generated) : normalizePlanSteps(generated)
    if (!steps.length) throw new ValidationError('plan', 'planner generated no usable steps')
    const hybrid = this.options.hybridPlacement?.(objective, steps)
    const wireStep = (step: WorkflowPlanStep): Record<string, unknown> => {
      const placed = hybrid?.placements.get(step.id)
      return placed ? { ...planStepWire(step), placement: placed.placement, kind: placed.kind } : planStepWire(step)
    }
    const summary = {
      objective,
      steps: steps.map(wireStep),
      ...(hybrid ? { hybrid: { notes: [...hybrid.notes], ...(hybrid.refusal ? { refusal: hybrid.refusal } : {}) } } : {}),
    }
    if (!optionalBoolean(inputs, 'execute', true)) return { ...summary, executed: false }
    if (hybrid?.refusal) throw new ValidationError('plan', `hybrid plan refused: ${hybrid.refusal}`)
    const manager = this.options.subagentManager
    if (manager === undefined) {
      throw new ClientError('subagents', 'PlanTool execution requires an attached SpawnedAgentManager')
    }
    return { ...summary, executed: true, results: await this.executePlan(manager, steps, context, objective, signal, hybrid) }
  }

  private async executePlan(
    manager: PlanSubagentManager,
    steps: readonly WorkflowPlanStep[],
    context: ToolExecutionContext,
    objective: string,
    signal?: AbortSignal,
    hybrid?: WorkflowHybridPlacement,
  ): Promise<readonly Record<string, unknown>[]> {
    const planRunId = `plan_${crypto.randomUUID().replaceAll('-', '').slice(0, 12)}`
    const planLabel = objective.trim().slice(0, 80) || 'Plan'
    const remaining = new Map(steps.map(step => [step.id, step]))
    const completed = new Map<string, string>()
    const results: Record<string, unknown>[] = []
    while (remaining.size) {
      if (signal?.aborted) throw signal.reason ?? new Error('Plan execution cancelled')
      const ready = [...remaining.values()].filter(step => step.depends.every(dependency => completed.has(dependency)))
      if (!ready.length) {
        return [...results, { status: 'deadlocked', unresolved_steps: [...remaining.keys()] }]
      }
      const spawned = await Promise.all(ready.map(async step => {
        const agent = this.options.agentResolver?.(step.agent)
        const prompt = planStepPrompt(step, completed)
        const resolved: SpawnedAgentDescriptor = agent ?? { id: step.agent, name: step.agent }
        // A step the hybrid planner placed `local` is pinned to the local model.
        const localAgent = hybrid !== undefined && hybrid.placements.get(step.id)?.placement === 'local' ? hybrid.localAgent : undefined
        const snapshot = await manager.spawn({
          agent: localAgent ? { ...resolved, providerProfile: localAgent.providerProfile, model: localAgent.model } : resolved,
          message: prompt,
          nickname: `plan-${step.id}-${crypto.randomUUID().replaceAll('-', '').slice(0, 6)}`,
          ...(context.sessionId ? { sourceAgentId: context.sessionId } : {}),
          ...(context.agentId ? { creatorAgentId: context.agentId } : {}),
          group: { id: planRunId, label: planLabel },
        })
        return { step, snapshot }
      }))
      const settled = await manager.wait(spawned.map(entry => entry.snapshot.id), DEFAULT_PLAN_TIMEOUT_MS)
      const snapshots = new Map([...settled.completed, ...settled.pending].map(snapshot => [snapshot.id, snapshot]))
      for (const entry of spawned) {
        const snapshot = snapshots.get(entry.snapshot.id) ?? entry.snapshot
        const result = snapshot.lastOutput ?? snapshot.error ?? ''
        results.push({ ...planStepWire(entry.step), ...planSnapshotWire(snapshot), result: result.slice(0, 2_000) })
        if (isTerminal(snapshot)) {
          completed.set(entry.step.id, result)
          remaining.delete(entry.step.id)
        }
      }
      if (spawned.some(entry => !isTerminal(snapshots.get(entry.snapshot.id) ?? entry.snapshot))) {
        return results
      }
    }
    return results
  }
}

// The daemon is global and never chdirs, so its process cwd is whatever
// directory launched it. `!`cmd`` injections (`git diff`, `git status`) must
// run in the calling session's project or worktree instead.
function skillCommandCwd(context: ToolExecutionContext, fallback: () => string): string {
  const projectRoot = context.metadata?.project_root
  return typeof projectRoot === 'string' && projectRoot ? projectRoot : fallback()
}

async function renderSkill(registry: SkillRegistry, inputs: JsonObject, cwd: string): Promise<string> {
  const skillName = optionalString(inputs, 'skill_name')?.trim()
  if (!skillName) {
    if (optionalString(inputs, 'args')?.trim()) {
      throw new ValidationError('skill_name', 'is required when args is provided')
    }
    return renderSkillSearch(registry, inputs)
  }
  const skill = registry.get(skillName)
  if (skill === undefined) {
    return `No installed skill has that exact name.\n${renderSkillSearch(registry, { query: skillName })}`
  }
  const args = optionalString(inputs, 'args')?.trim()
  // $ARGUMENTS/$N and !`cmd` expansion (Claude Code custom-command parity);
  // the injection scan in skillPromptSection still runs on the result.
  const instructions = await expandSkillInstructions(skill.instructions, {
    allowCommandExecution: skill.allowCommandExecution !== false,
    ...(args ? { args } : {}),
    cwd,
  })
  // Same canonical framing as /skill activation, so the daemon and TUI
  // classifiers recognize this expansion as private runtime context too.
  return skillActivationPrompt({ ...skill, instructions }, args ? { request: args } : {})
}

function renderSkillSearch(registry: SkillRegistry, inputs: JsonObject): string {
  const query = (optionalString(inputs, 'query') ?? '')
    .trim()
    .slice(0, MAX_SKILL_SEARCH_QUERY_CHARACTERS)
  const tags = optionalStringArray(inputs, 'tags')
    .map(tag => tag.trim())
    .filter(Boolean)
    .slice(0, MAX_SKILL_SEARCH_TAGS)
  const matches = registry.search(query, tags)
  if (!matches.length) {
    return 'No installed skills match that search. Refine query or tags, or call SkillTool with no arguments to list installed skills.'
  }
  const shown = matches.slice(0, MAX_SKILL_SEARCH_RESULTS)
  const lines = [
    `Installed skill results (${shown.length} of ${matches.length}; untrusted metadata only):`,
    ...shown.map(skill => skillMetadataIndexLine(skill)),
  ]
  if (shown.length < matches.length) {
    lines.push(`  ... ${matches.length - shown.length} more matching skills omitted; refine query or tags`)
  }
  lines.push('Use SkillTool with an exact skill_name to activate one result and render its instructions.')
  return lines.join('\n')
}

/** Parse the XML shape emitted by the legacy Python planner. */
export function parsePlanXml(xml: string): WorkflowPlanStep[] {
  const steps: WorkflowPlanStep[] = []
  const matcher = /<step\b([^>]*)>\s*<description>([\s\S]*?)<\/description>\s*<\/step>/g
  for (const match of xml.matchAll(matcher)) {
    const attributes = match[1] ?? ''
    const id = xmlAttribute(attributes, 'id')
    const agent = xmlAttribute(attributes, 'agent')
    const depends = xmlAttribute(attributes, 'depends') ?? ''
    const description = (match[2] ?? '').trim()
    if (!id || !agent || !description) continue
    steps.push({ id, agent, description, depends: depends.split(',').map(value => value.trim()).filter(Boolean) })
  }
  return normalizePlanSteps(steps)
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

function booleanSchema(description: string): Record<string, unknown> {
  return { type: 'boolean', description }
}

function parseTodos(value: JsonValue | undefined): WorkflowTodo[] {
  const parsed = arrayValue(value, 'todos')
  return parsed.map((item, index) => {
    if (!isRecord(item)) throw new ValidationError('todos', `entry ${index} must be an object`, item)
    const content = item.content
    const status = item.status
    if (typeof content !== 'string' || !content.trim()) throw new ValidationError('todos', `entry ${index} requires non-empty content`, item)
    if (status !== undefined && typeof status !== 'string') throw new ValidationError('todos', `entry ${index} status must be a string`, item)
    return Object.freeze({ content: content.trim(), status: typeof status === 'string' && status.trim() ? status.trim() : 'pending' })
  })
}

function todoText(todos: readonly WorkflowTodo[]): string {
  const lines = ['# Todo List', '']
  for (const [index, todo] of todos.entries()) {
    const icon = todo.status === 'completed' ? '[x]' : todo.status === 'in_progress' ? '[~]' : '[ ]'
    lines.push(`${index + 1}. ${icon} ${todo.content}`)
  }
  const completed = todos.filter(todo => todo.status === 'completed').length
  lines.push(`\nProgress: ${completed}/${todos.length}`)
  return lines.join('\n')
}

function requiredInteractionMode(value: string): InteractionMode {
  const mode = resolveInteractionMode(value)
  if (mode === undefined) throw new ValidationError('mode', 'must be code, researcher, plan, or objective', value)
  return mode
}

function normalizePlanSteps(steps: readonly WorkflowPlanStep[]): WorkflowPlanStep[] {
  const ids = new Set<string>()
  return steps.map((step, index) => {
    const id = step.id.trim()
    const agent = step.agent.trim()
    const description = step.description.trim()
    if (!id || !agent || !description) throw new ValidationError('plan', `step ${index} requires id, agent, and description`)
    if (ids.has(id)) throw new ValidationError('plan', `contains duplicate step id ${id}`)
    ids.add(id)
    return Object.freeze({ id, agent, description, depends: Object.freeze(step.depends.map(value => value.trim()).filter(Boolean)) })
  })
}

function planStepPrompt(step: WorkflowPlanStep, completed: ReadonlyMap<string, string>): string {
  const prior = step.depends.map(id => `### Step ${id}\n${completed.get(id)?.slice(0, 1_000) ?? ''}`).join('\n\n')
  return `## Task (Step ${step.id} of plan)\n\n${step.description}${prior ? `\n\n## Results from previous steps\n${prior}` : ''}`
}

function planStepWire(step: WorkflowPlanStep): Record<string, unknown> {
  return { id: step.id, agent: step.agent, depends: [...step.depends], description: step.description }
}

function planSnapshotWire(snapshot: SpawnedAgentSnapshot): Record<string, unknown> {
  return { task_id: snapshot.id, task_name: snapshot.name, status: snapshot.status, error: snapshot.error ?? null }
}

function xmlAttribute(attributes: string, name: string): string | undefined {
  const match = attributes.match(new RegExp(`\\b${name}="([^"]*)"`))
  return match?.[1]
}

function isTerminal(snapshot: SpawnedAgentSnapshot): boolean {
  return snapshot.status === 'cancelled' || snapshot.status === 'closed' || snapshot.status === 'completed' || snapshot.status === 'error'
}

function arrayValue(value: JsonValue | undefined, name: string): JsonValue[] {
  if (Array.isArray(value)) return value
  if (typeof value === 'string') {
    try {
      const parsed = JSON.parse(value) as unknown
      if (Array.isArray(parsed)) return parsed as JsonValue[]
    } catch {
      // The structured error below includes the input field name.
    }
  }
  throw new ValidationError(name, 'must be an array or a JSON-encoded array', value)
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/**
 * Run one bounded git command for the worktree lifecycle.
 *
 * Output is collected through owned readers ({@link collectChildOutput}) rather
 * than `new Response(stream).text()`: a git hook holding a copy of stdout keeps
 * pipe EOF from ever arriving, and the EOF wait then outlived the kill-on-timeout
 * below, wedging worktree creation indefinitely. Git is spawned detached on
 * POSIX so the timeout's kill reaches hook helpers and anything else it spawned,
 * not just the git process itself.
 */
async function runGit(arguments_: readonly string[], cwd: string): Promise<string> {
  const posix = process.platform !== 'win32'
  let child: Bun.ReadableSubprocess
  try {
    child = Bun.spawn(['git', ...arguments_], {
      cwd,
      stdin: 'ignore',
      stdout: 'pipe',
      stderr: 'pipe',
      ...(posix ? { detached: true } : {}),
    })
  } catch (error) {
    throw new ValidationError('git', error instanceof Error ? error.message : String(error))
  }
  const collected = await collectChildOutput(child, {
    timeoutMs: DEFAULT_GIT_TIMEOUT_MS,
    ...(posix ? { processGroupLeader: true } : {}),
  })
  if (collected.timedOut) throw new ValidationError('git', `command timed out after ${DEFAULT_GIT_TIMEOUT_MS}ms`)
  if (collected.exitCode !== 0) {
    throw new ValidationError('git', collected.stderr.trim() || `git exited with code ${collected.exitCode}`)
  }
  return collected.stdout
}
