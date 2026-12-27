// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isUserQuestionTool } from '../tools/askUserPolicy.js'
import { isReadOnlyInvocation, isReadOnlyShellCommand } from '../security/shellAnalysis.js'
import type { JsonObject, ToolCall } from '../types/toolCalls.js'
import type { PermissionRequest } from './events.js'

export type PermissionDecision = 'approve' | 'approve_for_session' | 'reject'
export type PermissionMode = 'accept-all' | 'auto' | 'manual' | 'plan'
export type PolicyAction = 'allow' | 'deny'
export type PermissionDisposition = 'allow' | 'deny' | 'prompt'
export type DenialSource = 'user' | 'policy' | 'hook' | 'reviewer'

export const DEFAULT_PERMISSION_MODE: PermissionMode = 'accept-all'
/** These calls must reach their broker, never a generic bypass, reviewer or remembered grant. */
export const PER_INVOCATION_APPROVAL_TOOLS: ReadonlySet<string> = new Set([
  'computer_use', 'gmail_draft', 'gmail_send', 'calendar_create', 'calendar_update', 'calendar_delete',
])
export const ALWAYS_APPROVAL_TOOLS = new Set(['send_message', 'RemoteTriggerTool', 'ScheduleCronTool'])

export interface PermissionGateOptions {
  readonly bypassAlwaysApprove?: boolean
  readonly blockPlanDelegation?: boolean
  readonly planAcceptAll?: boolean
  readonly boundary?: { toolDisposition(call: Pick<ToolCall, 'function'>, agentId?: string): PermissionDisposition | undefined }
  /** Asked in `auto` mode. Passed under `accept-all` only in Private mode, where a file tool's write to a locked input asks. */
  readonly runSafety?: { toolDisposition(call: Pick<ToolCall, 'function'>): 'allow' | undefined; writesLockedPath?(call: Pick<ToolCall, 'function'>): boolean }
}

export interface ToolPolicy { check(toolName: string, agentId?: string): PolicyAction }
export interface PermissionBroker {
  request(request: PermissionRequest, signal?: AbortSignal, onPlanRevision?: (feedback: string) => void): Promise<PermissionDecision>
  /** Brokers registering synchronously can suppress prompts for already resolved grants. */
  isPending?(requestId: string): boolean
}

interface ScreenConsent { readonly enabled: boolean; readonly autonomous: boolean; readonly epoch: number }

function watchScreenConsent(poll: () => void): () => void {
  const timer = setInterval(poll, 250)
  timer.unref?.()
  return () => clearInterval(timer)
}

/** Bind the board decision to the exact effective arguments, never a model-supplied call ID. */
export class ComputerUseGate {
  private readonly grants = new WeakMap<JsonObject, { sessionId: string; epoch: number; current: () => boolean; localConfirmAt?: number }>()
  private readonly pending = new Map<AbortController, (live: ScreenConsent) => boolean>()
  private stopWatching: (() => void) | undefined
  constructor(private readonly read: () => ScreenConsent, private readonly watch = watchScreenConsent) {}

  /** One disk read per tick across all pending cards, including child requests. */
  private poll(): void {
    let live: ScreenConsent
    try { live = this.read() } catch (error) {
      for (const controller of this.pending.keys()) controller.abort(error)
      return
    }
    for (const [controller, current] of this.pending) {
      try { if (!current(live)) controller.abort() }
      catch (error) { controller.abort(error) }
    }
  }

  broker(board: PermissionBroker, sessionId: string, disposition: (call: ToolCall) => PermissionDisposition): PermissionBroker {
    return {
      ...(board.isPending ? { isPending: (id: string) => board.isPending?.(id) === true } : {}),
      request: async (request, signal, revise) => {
        const call = request.toolCall
        // Whether a cloud model may see something private is never answered by a grant to use the screen.
        if (call.function.name !== 'computer_use' || request.sensitive) return board.request(request, signal, revise)
        const inputs = call.function.arguments
        this.grants.delete(inputs)
        const { enabled, epoch, autonomous } = this.read()
        if (!enabled || signal?.aborted || !Number.isSafeInteger(epoch)) return 'reject'
        const exact = JSON.stringify(inputs)
        const policy = disposition(call)
        if (policy === 'deny') return 'reject'
        const automatic = autonomous && policy === 'allow'
        const current = (live = this.read()) => {
          const now = disposition(call)
          return !signal?.aborted && live.enabled && live.epoch === epoch && live.autonomous === autonomous
            && JSON.stringify(inputs) === exact && now !== 'deny' && (!automatic || now === 'allow')
        }
        if (!automatic) {
          // Abort only this board entry, not its parent turn. Keep registration
          // synchronous so the stream can check isPending before emitting a card.
          const revoked = new AbortController()
          const pendingSignal = signal ? AbortSignal.any([signal, revoked.signal]) : revoked.signal
          this.pending.set(revoked, current)
          try {
            this.stopWatching ??= this.watch(() => this.poll())
            if (await board.request(request, pendingSignal, revise) !== 'approve' || pendingSignal.aborted) return 'reject'
          } catch (error) {
            // A child card can fail to emit after the board has registered it.
            revoked.abort(error)
            throw error
          } finally {
            this.pending.delete(revoked)
            if (!this.pending.size) { this.stopWatching?.(); this.stopWatching = undefined }
          }
        }
        if (!current()) return 'reject'
        this.grants.set(inputs, { sessionId, epoch, current, ...(automatic ? {} : { localConfirmAt: performance.now() }) })
        return 'approve'
      },
    }
  }

  consume(inputs: JsonObject, sessionId: string | undefined) {
    const grant = this.grants.get(inputs)
    this.grants.delete(inputs)
    if (!grant || grant.sessionId !== sessionId || !grant.current()) throw new Error('Screen control needs current consent and a fresh approval')
    return grant
  }
}

export const SAFE_TOOLS = new Set([
  'ReadFile', 'FileOutlineTool', 'LSPTool', 'XlsxReader', 'GlobTool', 'GrepTool', 'ListDir', 'APIClient', 'RSSReader',
  'URLAnalyzer', 'DuckDuckGoSearch', 'GoogleSearch', 'SystemInfo', 'skills_list', 'skill_view', 'SkillTool',
  // AskAdvisor changes nothing here; what it sends to a cloud advisor is asked
  // for by its own escalation card (escalation.ask_before_cloud) instead of a tool card first.
  'AskAdvisor',
  'TodoWriteTool', 'session_search', 'search_memory', 'get_memory_statistics', 'consolidate_agent_memories',
  'agent_memory_read', 'agent_memory_list', 'agent_memory_search', 'agent_memory_status', 'TaskListTool', 'TaskGetTool',
  'TaskOutputTool', 'AwaitAgents', 'CheckAgentMessages', 'PeekAgent', 'ToolSearchTool', 'AskUserQuestionTool',
  'get_goal', 'lesson_list', 'lesson_recall', 'list_available_models', 'list_schedules', 'list_monitors',
  'list_monitor_sources', 'pty_list', 'read_terminal_output', 'SetInteractionModeTool', 'EnterPlanModeTool',
  'ArtifactTool', 'JSONProcessor', 'CSVProcessor', 'TextProcessor', 'Calculator', 'StatisticalAnalyzer',
  'MathematicalFunctions', 'UnitConverter', 'DateTimeProcessor', 'DataConverter', 'read_file', 'list_directory',
  'git_status', 'git_diff', 'git_log', 'create_diff', 'apply_diff', 'analyze_code_structure', 'check_command',
  'list_commands',
])

const WRITING_TOOLS = new Set([
  'Write', 'WriteFile', 'write_file', 'Edit', 'FileEditTool', 'MultiEdit', 'AppendFile', 'ApplyPatchTool',
  'NotebookEdit', 'NotebookEditTool', 'XlsxWriter', 'XlsxConvert', 'PdfWriter', 'PdfEditor', 'DocxWriter', 'SlidesWriter', 'OfficeEditor',
])

export const PLAN_ACCEPT_ALL_TOOLS = new Set([
  'LSPTool', 'SkillTool', 'TodoWriteTool', 'lesson_list', 'lesson_recall', 'lesson_record',
  'get_goal', 'create_goal', 'update_goal', 'session_search', 'list_available_models',
  'agent_memory_write', 'agent_memory_append', 'agent_memory_journal',
  'WebScraper', 'RSSReader', 'check_command', 'list_commands', 'pty_list', 'read_terminal_output',
])

const AUTO_ALLOWED_TOOLS = new Set(['Agent', 'AgentTool', 'SendMessage', 'SendMessageTool', 'TaskStopTool', 'MemorySave'])
const SCHEDULE_MUTATING_ACTIONS = new Set(['create', 'update', 'resume', 'run'])
const DATA_PROCESSOR_WRITE_OPERATIONS: Readonly<Record<string, string>> = { CSVProcessor: 'write', JSONProcessor: 'save' }
const READ_ONLY_HTTP_METHODS: ReadonlySet<string> = new Set(['GET', 'HEAD', 'OPTIONS'])

interface DirectCommand { readonly args: readonly string[]; readonly command: string; readonly workdir: string | undefined }
type CommandInput =
  | { readonly kind: 'argv'; readonly value: DirectCommand; readonly stdin?: string }
  | { readonly kind: 'shell'; readonly value: string; readonly stdin?: string }

export function isSafeShellCommand(command: string): boolean {
  return isReadOnlyShellCommand(command)
}

export function permissionDisposition(
  call: Pick<ToolCall, 'function'>,
  mode: PermissionMode = DEFAULT_PERMISSION_MODE,
  policy?: ToolPolicy,
  agentId?: string,
  options?: PermissionGateOptions,
): PermissionDisposition {
  const name = call.function.name
  const inputs = call.function.arguments
  if (policy?.check(name, agentId) === 'deny') return 'deny'
  // Plan writes remain forbidden even if a data boundary would otherwise prompt.
  if (mode === 'plan' && PER_INVOCATION_APPROVAL_TOOLS.has(name)) return 'deny'
  const boundary = options?.boundary?.toolDisposition(call, agentId)
  if (boundary === 'deny' || boundary === 'prompt') return boundary
  if (PER_INVOCATION_APPROVAL_TOOLS.has(name)) return 'prompt'

  const bypass = options?.bypassAlwaysApprove === true
  if (isUserQuestionTool(name)) return 'allow'
  if (name === 'ExitPlanModeTool'
    || (mode === 'plan' && name === 'SetInteractionModeTool' && stringInput(inputs, 'mode').trim().toLowerCase() !== 'plan')) {
    return 'prompt'
  }
  const action = stringInput(inputs, 'action')
  const isCreatorMutation = name === 'CreatorForgeTool' && (action === 'define' || action === 'undefine')
  const isAlwaysApprovalBypassable = ALWAYS_APPROVAL_TOOLS.has(name)
    || (name === 'manage_schedule' && SCHEDULE_MUTATING_ACTIONS.has(action))
    || (name === 'PluginManageTool' && action !== 'list' && action !== 'inspect')
  if (mode === 'plan' && options?.planAcceptAll && (isAlwaysApprovalBypassable || isCreatorMutation)) return 'deny'
  if (isCreatorMutation || (!bypass && isAlwaysApprovalBypassable)) return 'prompt'

  // Accept all still never overwrites a Private run's inputs unseen: the
  // sandbox already refuses a command that would, and a file tool asks.
  if (mode === 'accept-all') return options?.runSafety?.writesLockedPath?.(call) === true ? 'prompt' : 'allow'
  if (mode === 'manual') return 'prompt'
  if (mode === 'auto' && options?.runSafety?.toolDisposition(call) === 'allow') return 'allow'
  if (SAFE_TOOLS.has(name) && !isDataProcessorWrite(name, inputs) && !isMutatingApiRequest(name, inputs)) return 'allow'

  const command = commandInput(name, inputs)
  if (mode === 'plan') {
    if (options?.blockPlanDelegation) return 'deny'
    if (command && isSafeCommandInput(command)) return 'allow'
    if (!command && PLAN_ACCEPT_ALL_TOOLS.has(name)) return 'allow'
    return options?.planAcceptAll ? 'deny' : 'prompt'
  }
  if (command) return isSafeCommandInput(command) ? 'allow' : 'prompt'
  return AUTO_ALLOWED_TOOLS.has(name) ? 'allow' : 'prompt'
}

export function checkPermission(
  call: Pick<ToolCall, 'function'>,
  mode: PermissionMode = DEFAULT_PERMISSION_MODE,
  policy?: ToolPolicy,
  agentId?: string,
  options?: PermissionGateOptions,
): boolean {
  return permissionDisposition(call, mode, policy, agentId, options) === 'allow'
}

/** The TUI shows the description; clients with structured argument fields show the reason. */
export function screenDeliveryNotice(call: Pick<ToolCall, 'function'>): string | undefined {
  if (call.function.name !== 'computer_use') return undefined
  const action = stringInput(call.function.arguments, 'action')
  if (action === 'focus_app') return 'Open or bring the requested app to the foreground.'
  if (['click', 'double_click', 'triple_click', 'right_click', 'middle_click', 'drag', 'scroll', 'type', 'key'].includes(action)) {
    return 'May bring the target window to the foreground if needed.'
  }
  return undefined
}

export function permissionDescription(call: Pick<ToolCall, 'function'>): string {
  const name = call.function.name
  const inputs = call.function.arguments
  if (PER_INVOCATION_APPROVAL_TOOLS.has(name)) {
    const notice = screenDeliveryNotice(call)
    return `Approve this invocation only: ${name}\n${notice ? `${notice}\n` : ''}${JSON.stringify(inputs, null, 2)}`
  }
  const command = commandInput(name, inputs)
  if (command) {
    const run = `Run: ${command.kind === 'argv' ? formatDirectCommand(command.value) : command.value}`
    if (command.stdin === undefined) return run
    const lines = command.stdin.split('\n').length
    return `${run} with ${lines} line${lines === 1 ? '' : 's'} on stdin:\n${command.stdin}`
  }
  if (name === 'Write' || name === 'WriteFile') return `Write to: ${stringInput(inputs, 'file_path')}`
  if (name === 'Edit' || name === 'FileEditTool') return `Edit: ${stringInput(inputs, 'file_path')}`
  if (name === 'AppendFile') return `Append to: ${stringInput(inputs, 'file_path')}`
  if (name === 'SpawnAgents') {
    const labels = spawnAgentLabels(inputs.agents)
    if (!labels.length) return 'Spawn agents in parallel'
    return `Spawn ${labels.length} agents in parallel: ${labels.slice(0, 4).join(', ')}${labels.length > 4 ? ` +${labels.length - 4} more` : ''}`
  }
  if (name === 'Agent' || name === 'AgentTool') {
    const label = stringInput(inputs, 'name') || stringInput(inputs, 'subagent_type') || 'subagent'
    const prompt = stringInput(inputs, 'prompt').trim()
    return prompt ? `Spawn agent ${label}: ${prompt.slice(0, 60)}` : `Spawn agent ${label}`
  }
  if (name === 'SendMessage' || name === 'SendMessageTool') {
    const target = stringInput(inputs, 'target').trim() || 'subagent'
    const message = stringInput(inputs, 'message').trim()
    return message ? `Message ${target}: ${message.slice(0, 60)}` : `Message ${target}`
  }
  if (name === 'PluginManageTool') {
    const action = stringInput(inputs, 'action') || 'action'
    if (action === 'install') {
      const scope = stringInput(inputs, 'scope') === 'permanent' ? 'permanently (saved for every future session)' : 'for this run of Xerxes only'
      const tests = inputs.skip_tests === true ? ' WITHOUT TESTS (skip_tests requested).' : ' Its Bun tests run first and must pass.'
      return `Install plugin ${stringInput(inputs, 'path')} ${scope}.${tests} It runs in its own process with your user privileges (not a sandbox); its declared permissions are shown after install.`
    }
    return `Plugin ${action}: ${stringInput(inputs, 'plugin')}`
  }
  return `${name}(${String(Object.values(inputs)[0] ?? '').slice(0, 60)})`
}

export function deniedResult(call: ToolCall, source: DenialSource = 'policy', detail?: string): string {
  const name = call.function.name
  const reason = detail?.trim() ? ` Reason: ${detail.trim()}` : ''
  if (source === 'user') {
    return name === 'ExitPlanModeTool'
      ? `Plan approval was declined: stay in plan mode, revise the plan based on the user's feedback, and call ExitPlanModeTool again when ready.${reason}`
      : `Permission denied for ${name}: approval was declined. Do not repeat it; adjust your approach or ask the user.${reason}`
  }
  if (source === 'hook') return `Permission denied for ${name} by a configured hook.${reason} Do not retry it unchanged; follow the reason or report the blocker.`
  if (source === 'reviewer') return `Permission denied for ${name} by the automatic approval reviewer.${reason} Do not pursue the same outcome through a workaround, indirect execution or a reworded call. Continue only with a materially safer alternative, otherwise stop and ask the user.`
  return `Permission denied for ${name} by policy. Do not retry it unchanged; use a permitted alternative or report the blocker.${reason}`
}

export function isWritingTool(name: string): boolean {
  return WRITING_TOOLS.has(name)
}

function commandInput(name: string, inputs: JsonObject): CommandInput | undefined {
  if (name === 'Bash') {
    const command = stringInput(inputs, 'command')
    return command ? { kind: 'shell', value: command } : undefined
  }
  if (name !== 'exec_command') return undefined
  const command = stringInput(inputs, 'cmd').trim()
  if (!command) return undefined
  const stdinVal = optionalStringInput(inputs, 'stdin')
  const stdin = stdinVal === undefined ? {} : { stdin: stdinVal }
  if (inputs.args !== undefined) {
    if (!Array.isArray(inputs.args) || !inputs.args.every(v => typeof v === 'string')) return undefined
    return { kind: 'argv', value: { command, args: inputs.args, workdir: optionalStringInput(inputs, 'workdir') }, ...stdin }
  }
  if (/\s|[;&|`$()<>]/.test(command)) return { kind: 'shell', value: command, ...stdin }
  return { kind: 'argv', value: { command, args: [], workdir: optionalStringInput(inputs, 'workdir') }, ...stdin }
}

function isSafeCommandInput(input: CommandInput): boolean {
  if (input.stdin !== undefined) return false
  if (input.kind === 'shell') return isSafeShellCommand(input.value)
  const { command, args, workdir } = input.value
  if (!/^[A-Za-z0-9._+-]+$/.test(command)) return false
  if (workdir !== undefined && isOutsideWorkspaceReference(workdir)) return false
  if (args.some(arg => /[\u0000-\u001f\u007f]/.test(arg) || isOutsideWorkspaceReference(arg))) return false
  return isReadOnlyInvocation(command, args)
}

function isOutsideWorkspaceReference(value: string): boolean {
  const candidates = [value.trim()]
  const eq = value.indexOf('=')
  if (eq >= 0) candidates.push(value.slice(eq + 1).trim())
  return candidates.some(c => {
    if (!c) return false
    const norm = c.replaceAll('\\', '/')
    return norm.startsWith('/') || norm.startsWith('~/') || /^[A-Za-z]:\//.test(norm) || norm.split('/').includes('..')
  })
}

const formatDirectCommand = (input: DirectCommand): string =>
  [input.command, ...input.args].map(v => /^[A-Za-z0-9_./:=+@%,-]+$/.test(v) ? v : JSON.stringify(v)).join(' ')

function spawnAgentLabels(value: unknown): string[] {
  let agents = value
  if (typeof agents === 'string') { try { agents = JSON.parse(agents) } catch { return [] } }
  if (!Array.isArray(agents)) return []
  return agents.map((agent, i) => {
    if (!agent || typeof agent !== 'object' || Array.isArray(agent)) return `agent ${i + 1}`
    const rec = agent as Record<string, unknown>
    return (typeof rec.name === 'string' && rec.name.trim())
      || (typeof rec.subagent_type === 'string' && rec.subagent_type.trim())
      || `agent ${i + 1}`
  })
}

const stringInput = (inputs: JsonObject, key: string): string => typeof inputs[key] === 'string' ? inputs[key] : ''
const optionalStringInput = (inputs: JsonObject, key: string): string | undefined => typeof inputs[key] === 'string' ? inputs[key] : undefined
const isDataProcessorWrite = (name: string, inputs: JsonObject): boolean => DATA_PROCESSOR_WRITE_OPERATIONS[name] !== undefined && stringInput(inputs, 'operation') === DATA_PROCESSOR_WRITE_OPERATIONS[name]
const isMutatingApiRequest = (name: string, inputs: JsonObject): boolean => name === 'APIClient' && !READ_ONLY_HTTP_METHODS.has((stringInput(inputs, 'method') || 'GET').toUpperCase())
