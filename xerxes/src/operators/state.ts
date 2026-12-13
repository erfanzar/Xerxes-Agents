// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import { isRecord } from '../core/parse.js'
import { ToolRegistry, type ToolExecutionContext, type ToolHandler } from '../executors/toolRegistry.js'
import type { TerminalRegistry } from '../runtime/terminalRegistry.js'
import { ASK_USER_POLICY } from '../tools/askUserPolicy.js'
import type { UserMessage } from '../types/messages.js'
import type { JsonObject, JsonValue, ToolDefinition } from '../types/toolCalls.js'
import { BrowserManager } from './browser.js'
import { createOperatorRuntimeConfig, HIGH_POWER_OPERATOR_TOOLS, type OperatorRuntimeConfig } from './config.js'
import {
  offsetTime, requireImageInspector, requirePatchApplier, requireWebPort, runParallelReadonlyCalls, validateUnifiedPatch,
  type OperatorClock, type OperatorImageInspection, type OperatorImageInspector, type OperatorPatchApplier,
  type OperatorPatchResult, type OperatorWebPort, type ParallelReadonlyToolPort,
} from './operatorPorts.js'
import { PlanStateManager } from './plans.js'
import { PtySessionManager } from './pty.js'
import { SpawnedAgentManager, type SpawnedAgentDescriptor, type SpawnedAgentSnapshot } from './subagents.js'
import { UserPromptManager } from './userPrompt.js'

export interface OperatorStateOptions {
  readonly agentResolver?: (agentId: string | undefined) => SpawnedAgentDescriptor | undefined
  readonly browserManager?: BrowserManager
  readonly clock?: OperatorClock
  readonly config?: OperatorRuntimeConfig
  readonly imageInspector?: OperatorImageInspector
  readonly parallelReadonlyToolPort?: ParallelReadonlyToolPort
  readonly patchApplier?: OperatorPatchApplier
  readonly planManager?: PlanStateManager
  readonly ptyManager?: PtySessionManager
  readonly subagentManager?: SpawnedAgentManager
  readonly terminals?: TerminalRegistry
  readonly userPromptManager?: UserPromptManager
  readonly webPort?: OperatorWebPort
}

export interface OperatorToolRegistrationOptions { readonly agentId?: string }

interface OperatorToolEntry { readonly definition: ToolDefinition; readonly handler: ToolHandler }
interface OperatorToolRegistration { readonly agentId: string; readonly registry: ToolRegistry; names: Set<string> }

export class OperatorState {
  readonly browserManager: BrowserManager
  readonly config: OperatorRuntimeConfig
  readonly planManager: PlanStateManager
  readonly ptyManager: PtySessionManager
  readonly userPromptManager: UserPromptManager
  private readonly agentResolver: (agentId: string | undefined) => SpawnedAgentDescriptor | undefined
  private readonly clock: OperatorClock
  private readonly imageInspector: OperatorImageInspector | undefined
  private readonly parallelReadonlyToolPort: ParallelReadonlyToolPort | undefined
  private readonly patchApplier: OperatorPatchApplier | undefined
  private powerToolsEnabled: boolean
  private readonly registrations: OperatorToolRegistration[] = []
  private subagentManager: SpawnedAgentManager | undefined
  private readonly webPort: OperatorWebPort | undefined

  constructor(options: OperatorStateOptions = {}) {
    this.config = options.config ?? createOperatorRuntimeConfig()
    this.ptyManager = options.ptyManager ?? new PtySessionManager({
      ...(this.config.shellDefaultWorkdir === undefined ? {} : { workspaceRoot: this.config.shellDefaultWorkdir }),
      ...(options.terminals === undefined ? {} : { terminals: options.terminals }),
    })
    this.browserManager = options.browserManager ?? new BrowserManager()
    this.planManager = options.planManager ?? new PlanStateManager()
    this.userPromptManager = options.userPromptManager ?? new UserPromptManager()
    this.subagentManager = options.subagentManager
    this.agentResolver = options.agentResolver ?? (() => undefined)
    this.clock = options.clock ?? { now: () => new Date() }
    this.imageInspector = options.imageInspector
    this.parallelReadonlyToolPort = options.parallelReadonlyToolPort
    this.patchApplier = options.patchApplier
    this.webPort = options.webPort
    this.powerToolsEnabled = this.config.powerToolsEnabled
  }

  setSubagentManager(manager: SpawnedAgentManager | undefined): void { this.subagentManager = manager; this.refreshRegistrations() }

  setPowerToolsEnabled(enabled: boolean): void {
    if (this.powerToolsEnabled === enabled) return
    this.powerToolsEnabled = enabled
    this.refreshRegistrations()
  }

  listOperatorState(): Record<string, unknown> {
    const pending = this.userPromptManager.getPending()
    return Object.freeze({
      power_tools_enabled: this.powerToolsEnabled,
      pty_sessions: this.ptyManager.listSessions().map(ptyWire),
      browser_pages: this.browserManager.listPages().map(p => ({ ref_id: p.refId, url: p.url, title: p.title })),
      spawned_agents: this.subagentManager?.listHandles().map(spawnedAgentWire) ?? [],
      plan: planWire(this.planManager.state),
      pending_user_prompt: pending === undefined ? null : Object.freeze({
        request_id: pending.requestId, question: pending.question,
        options: pending.options.map(o => ({ label: o.label, value: o.value })),
        allow_freeform: pending.allowFreeform, placeholder: pending.placeholder ?? null, created_at: pending.createdAt,
      }),
    })
  }

  createReinvokeMessage(result: unknown): UserMessage | undefined {
    if (!isImageInspection(result) || !result.imageDataUrl?.startsWith('data:')) return undefined
    const message: UserMessage = {
      role: 'user',
      content: [
        { type: 'text', text: `[TOOL IMAGE RESULT] ${result.format ? `${result.format} ` : ''}${result.width}x${result.height} ${result.mode} image at ${result.path}` },
        { type: 'image_url', image_url: { url: result.imageDataUrl, detail: result.detail === 'original' ? 'high' : result.detail } },
      ],
    }
    return Object.freeze(message)
  }

  registerTools(registry: ToolRegistry, options: OperatorToolRegistrationOptions = {}): ToolDefinition[] {
    const tools = this.availableToolEntries()
    this.synchronizeRegistration(registry, options.agentId ?? 'default', tools)
    return tools.map(t => t.definition)
  }

  toolDefinitions(): ToolDefinition[] { return this.availableToolEntries().map(e => e.definition) }

  private availableToolEntries(): OperatorToolEntry[] {
    if (!this.config.enabled) return []
    return this.toolEntries().filter(e =>
      this.config.allowedToolNames.has(e.definition.function.name)
      && (this.powerToolsEnabled || !HIGH_POWER_OPERATOR_TOOLS.has(e.definition.function.name)))
  }

  async close(): Promise<void> {
    this.userPromptManager.cancel('Operator session closed')
    await Promise.all([this.ptyManager.closeAll(), this.browserManager.close()])
  }

  private toolEntries(): OperatorToolEntry[] {
    const entries: OperatorToolEntry[] = [
      entry('exec_command', 'Start a persistent PTY-backed shell session: an interactive terminal session that stays alive across calls.', {
        cmd: s('Shell command to launch in a persistent terminal.'), workdir: s('Workspace-relative directory for the terminal.'),
        yield_time_ms: i('Soft output deadline in milliseconds.'), max_output_chars: i('Maximum output characters returned.'), login: b('Use login shell semantics where available.'),
      }, ['cmd'], async (inp, ctx) => {
        const workdir = optStr(inp, 'workdir') ?? this.config.shellDefaultWorkdir
        const ownerSessionId = ctx.sessionId?.trim() || undefined
        return ptyWire(await this.ptyManager.createSession(reqStr(inp, 'cmd'), {
          ...(workdir === undefined ? {} : { workdir }), ...(ownerSessionId === undefined ? {} : { ownerSessionId }),
          yieldTimeMs: optInt(inp, 'yield_time_ms') ?? this.config.shellDefaultYieldMs,
          maxOutputChars: optInt(inp, 'max_output_chars') ?? this.config.shellDefaultMaxOutputChars,
          login: optBool(inp, 'login') ?? true,
        }))
      }),
      entry('write_stdin', 'Send text, EOF, or an interrupt to a persistent terminal session.', {
        session_id: s('Session id returned by exec_command.'), chars: s('Characters to send; leave empty to poll.'),
        yield_time_ms: i('Soft output deadline in milliseconds.'), max_output_chars: i('Maximum output characters returned.'),
        close_stdin: b('Send EOF after writing.'), interrupt: b('Send SIGINT before writing.'),
      }, ['session_id'], async inp => {
        const chars = optStr(inp, 'chars')
        return ptyWire(await this.ptyManager.write(reqStr(inp, 'session_id'), {
          ...(chars === undefined ? {} : { chars }),
          yieldTimeMs: optInt(inp, 'yield_time_ms') ?? this.config.shellDefaultYieldMs,
          maxOutputChars: optInt(inp, 'max_output_chars') ?? this.config.shellDefaultMaxOutputChars,
          closeStdin: optBool(inp, 'close_stdin') ?? false, interrupt: optBool(inp, 'interrupt') ?? false,
        }))
      }),
      entry('list_terminal_sessions', 'List persistent terminal sessions for this Xerxes session.', {}, [], () => this.ptyManager.listSessions().map(ptyWire)),
      entry('close_terminal_session', 'Terminate and forget a persistent terminal session.', { session_id: s('Session id returned by exec_command.') }, ['session_id'], async inp => {
        const v = await this.ptyManager.close(reqStr(inp, 'session_id'))
        return Object.freeze({ session_id: v.sessionId, closed: v.closed, exit_code: v.exitCode })
      }),
      entry('apply_patch', 'Apply a validated unified diff through an explicitly configured workspace patch host.', {
        patch: s('Unified diff with ---/+++ headers and @@ hunks.'), check: b('Validate the patch without modifying the workspace.'), workdir: s('Host-approved workspace directory for the patch.'),
      }, ['patch'], async (inp, _ctx, sig) => {
        const workdir = optStr(inp, 'workdir')
        const r: OperatorPatchResult = await requirePatchApplier(this.patchApplier).applyPatch({ patch: validateUnifiedPatch(reqStr(inp, 'patch')), check: optBool(inp, 'check') ?? false, ...(workdir === undefined ? {} : { workdir }) }, sig)
        return Object.freeze({ applied: r.applied, checked: r.checked, ...(r.workdir === undefined ? {} : { workdir: r.workdir }), ...(r.stdout === undefined ? {} : { stdout: r.stdout }) })
      }),
      entry('parallel_tools', 'Run independent read-only Xerxes tool calls concurrently through an injected safe dispatcher.', {
        calls: { type: 'array', items: { type: 'object', properties: { name: s('Registered read-only tool name.'), input: { type: 'object', description: 'JSON object passed to the named tool.' }, arguments: { type: 'object', description: 'Alias for input.' } } } },
        max_workers: i('Maximum concurrent calls, clamped from 1 through 16.'),
      }, ['calls'], async (inp, _ctx, sig) => {
        if (!Array.isArray(inp.calls)) throw new ValidationError('calls', 'must be an array of call objects', inp.calls)
        const r = await runParallelReadonlyCalls(inp.calls, optInt(inp, 'max_workers') ?? 4, this.parallelReadonlyToolPort, sig)
        return Object.freeze({ max_workers: r.maxWorkers, results: r.results })
      }),
      entry('ask_user', `${ASK_USER_POLICY} Pauses the run until they answer.`, {
        question: s('Question shown to the user.'), options: sa('Optional selectable choices.'), allow_freeform: b('Whether custom text answers are allowed.'), placeholder: s('Optional input placeholder.'),
      }, ['question'], async (inp, _ctx, sig) => {
        const options = optStrArr(inp, 'options'), placeholder = optStr(inp, 'placeholder')
        const v = await this.userPromptManager.request({ question: reqStr(inp, 'question'), ...(options === undefined ? {} : { options }), allowFreeform: optBool(inp, 'allow_freeform') ?? true, ...(placeholder === undefined ? {} : { placeholder }) }, sig)
        return Object.freeze({
          request_id: v.requestId, question: v.question, answer: v.answer, raw_input: v.rawInput,
          selected_option: v.selectedOption === undefined ? null : { label: v.selectedOption.label, value: v.selectedOption.value }, used_freeform: v.usedFreeform,
        })
      }),
      entry('view_image', 'Inspect a local image through an explicitly configured image host.', {
        path: s('Host-approved local image path.'), detail: s('Requested inspection detail: auto, low, high, or original.'),
      }, ['path'], async (inp, _ctx, sig) => {
        const detail = oneOf(optStr(inp, 'detail'), 'auto', ['auto', 'high', 'low', 'original'] as const, 'detail', 'must be auto, low, high, or original')
        const v = await requireImageInspector(this.imageInspector).inspectImage({ path: reqStr(inp, 'path'), detail }, sig)
        return Object.freeze({ path: v.path, detail: v.detail, width: v.width, height: v.height, mode: v.mode, ...(v.format === undefined ? {} : { format: v.format }) })
      }),
      entry('update_plan', 'Replace this session’s structured execution plan.', {
        explanation: s('Optional plan preamble.'),
        plan: { type: 'array', items: { type: 'object', properties: { step: s('Imperative plan step.'), status: s('Step status.') }, required: ['step'] } },
      }, [], inp => planWire(this.planManager.update(optStr(inp, 'explanation'), planSteps(inp.plan)))),
      entry('web.open', 'Open or revisit a browser page through the configured browser adapter.', {
        url: s('Public http(s) URL.'), ref_id: s('Existing browser page id.'), wait_ms: i('Wait after navigation in milliseconds.'),
      }, [], async inp => {
        const url = optStr(inp, 'url'), refId = optStr(inp, 'ref_id'), waitMs = optInt(inp, 'wait_ms')
        return browserOpenWire(await this.browserManager.open({ ...(url === undefined ? {} : { url }), ...(refId === undefined ? {} : { refId }), ...(waitMs === undefined ? {} : { waitMs }) }))
      }),
      entry('web.click', 'Click a discovered browser link, selector, or text target.', {
        ref_id: s('Browser page id.'), link_id: i('Numeric link id from web.open.'), selector: s('CSS selector.'), text: s('Visible text target.'), wait_ms: i('Wait after interaction in milliseconds.'),
      }, ['ref_id'], async inp => {
        const linkId = optInt(inp, 'link_id'), selector = optStr(inp, 'selector'), text = optStr(inp, 'text'), waitMs = optInt(inp, 'wait_ms')
        return browserOpenWire(await this.browserManager.click(reqStr(inp, 'ref_id'), { ...(linkId === undefined ? {} : { linkId }), ...(selector === undefined ? {} : { selector }), ...(text === undefined ? {} : { text }), ...(waitMs === undefined ? {} : { waitMs }) }))
      }),
      entry('web.find', 'Find a regex pattern in a browser page.', { ref_id: s('Browser page id.'), pattern: s('Case-insensitive regular expression.') }, ['ref_id', 'pattern'], async inp => {
        const v = await this.browserManager.find(reqStr(inp, 'ref_id'), reqStr(inp, 'pattern'))
        return Object.freeze({ ref_id: v.refId, pattern: v.pattern, match_count: v.matchCount, matches: [...v.matches] })
      }),
      entry('web.screenshot', 'Save a browser-page screenshot through the configured browser adapter.', {
        ref_id: s('Browser page id.'), path: s('Optional output path.'), full_page: b('Capture the entire page.'),
      }, ['ref_id'], async inp => {
        const path = optStr(inp, 'path'), fullPage = optBool(inp, 'full_page')
        const v = await this.browserManager.screenshot(reqStr(inp, 'ref_id'), { ...(path === undefined ? {} : { path }), ...(fullPage === undefined ? {} : { fullPage }) })
        return Object.freeze({ ref_id: v.refId, path: v.path, full_page: v.fullPage })
      }),
      entry('web.search_query', 'Search the public web through an explicitly configured search host.', {
        q: s('Public-web search query.'), search_type: s('Search mode: text or news.'), n_results: i('Maximum number of result records.'), domains: sa('Optional public-domain restrictions.'),
      }, ['q'], async (inp, _ctx, sig) => {
        const query = reqStr(inp, 'q')
        const searchType = oneOf(optStr(inp, 'search_type'), 'text', ['text', 'news'] as const, 'search_type', 'must be text or news')
        const r = await requireWebPort(this.webPort).search({ kind: 'text', query, maxResults: posInt('n_results', optInt(inp, 'n_results') ?? 5, 50), domains: normDomains(optStrArr(inp, 'domains')), recency: searchType === 'news' ? 'day' : undefined }, sig)
        return Object.freeze({ query, search_type: searchType, results: r.results, engine: r.engine ?? 'host' })
      }),
      entry('web.image_query', 'Search public image references through an explicitly configured search host.', {
        q: s('Public image-search query.'), n_results: i('Maximum number of result records.'), domains: sa('Optional public-domain restrictions.'),
      }, ['q'], async (inp, _ctx, sig) => {
        const query = reqStr(inp, 'q')
        const r = await requireWebPort(this.webPort).search({ kind: 'image', query, maxResults: posInt('n_results', optInt(inp, 'n_results') ?? 5, 50), domains: normDomains(optStrArr(inp, 'domains')), recency: undefined }, sig)
        return Object.freeze({ query, results: r.results, engine: r.engine ?? 'host' })
      }),
      entry('web.weather', 'Fetch a weather report through an explicitly configured public-data host.', { location: s('Location name or host-supported location identifier.') }, ['location'],
        (inp, _ctx, sig) => requireWebPort(this.webPort).weather({ location: reqStr(inp, 'location') }, sig)),
      entry('web.finance', 'Fetch a current market quote through an explicitly configured public-data host.', {
        ticker: s('Ticker or symbol.'), market: s('Optional market suffix.'), kind: s('Asset kind, such as equity, fund, crypto, or index.'),
      }, ['ticker'], (inp, _ctx, sig) => {
        const market = optStr(inp, 'market')?.trim()
        return requireWebPort(this.webPort).finance({ ticker: reqStr(inp, 'ticker'), kind: optStr(inp, 'kind')?.trim() || 'equity', ...(market ? { market } : {}) }, sig)
      }),
      entry('web.sports', 'Fetch a sports schedule or standings report through an explicitly configured public-data host.', {
        league: s('League identifier accepted by the configured host.'), fn: s('Requested operation: schedule or standings.'), team: s('Optional team identifier.'),
        opponent: s('Optional opponent identifier.'), date_from: s('Optional ISO date lower bound.'), date_to: s('Optional ISO date upper bound.'), num_games: i('Optional maximum number of games.'),
      }, ['league'], (inp, _ctx, sig) => {
        const team = optStr(inp, 'team')?.trim(), opponent = optStr(inp, 'opponent')?.trim(), dateFrom = optStr(inp, 'date_from')?.trim(), dateTo = optStr(inp, 'date_to')?.trim(), numGames = optInt(inp, 'num_games')
        return requireWebPort(this.webPort).sports({
          league: reqStr(inp, 'league'), fn: oneOf(optStr(inp, 'fn'), 'schedule', ['schedule', 'standings'] as const, 'fn', 'must be schedule or standings'),
          ...(team ? { team } : {}), ...(opponent ? { opponent } : {}), ...(dateFrom ? { dateFrom } : {}), ...(dateTo ? { dateTo } : {}),
          ...(numGames === undefined ? {} : { numGames: posInt('num_games', numGames) }),
        }, sig)
      }),
      entry('web.time', 'Return the current wall time for a UTC offset without using the network.', { utc_offset: s('UTC offset in +HH:MM or -HH:MM form.') }, ['utc_offset'],
        inp => offsetTime(reqStr(inp, 'utc_offset'), this.clock)),
    ]
    if (this.subagentManager) entries.push(...this.subagentEntries(this.subagentManager))
    return entries
  }

  private subagentEntries(manager: SpawnedAgentManager): OperatorToolEntry[] {
    return [
      entry('spawn_agent', 'Create a managed background subagent and optionally give it work.', {
        message: s('Initial task for the subagent.'), task_description: s('Legacy alias for message.'), agent_id: s('Parent agent to clone.'),
        prompt_profile: s('Prompt profile for the subagent.'), nickname: s('Stable subagent handle.'), permission_mode: s('Permission mode for the subagent.'),
      }, [], async inp => {
        const message = optStr(inp, 'message'), taskDescription = optStr(inp, 'task_description'), agentId = optStr(inp, 'agent_id')
        const agent = this.agentResolver(agentId), promptProfile = optStr(inp, 'prompt_profile'), nickname = optStr(inp, 'nickname'), permissionMode = optStr(inp, 'permission_mode')
        return spawnedAgentWire(await manager.spawn({
          ...(message === undefined ? {} : { message }), ...(taskDescription === undefined ? {} : { taskDescription }),
          ...(agentId === undefined ? {} : { agentId }), ...(agent === undefined ? {} : { agent }),
          ...(promptProfile === undefined ? {} : { promptProfile }), ...(nickname === undefined ? {} : { nickname }),
          ...(permissionMode === undefined ? {} : { permissionMode }),
        }))
      }),
      entry('resume_agent', 'Reopen a closed spawned-agent handle.', { agent_id: s('Spawned-agent handle id.') }, ['agent_id'], inp => spawnedAgentWire(manager.resume(reqStr(inp, 'agent_id')))),
      entry('send_input', 'Send queued or interrupting work to a spawned agent.', {
        target: s('Target spawned-agent handle.'), id: s('Alias for target.'), agent_id: s('Alias for target.'), handle_id: s('Alias for target.'),
        message: s('Input sent to the subagent.'), task_description: s('Legacy alias for message.'), interrupt: b('Interrupt active work before sending input.'),
      }, [], async inp => {
        const message = optStr(inp, 'message'), taskDescription = optStr(inp, 'task_description')
        const target = ['target', 'id', 'agent_id', 'handle_id'].map(f => optStr(inp, f)).find(v => Boolean(v?.trim()))
        return spawnedAgentWire(await manager.sendInput(target, { ...(message === undefined ? {} : { message }), ...(taskDescription === undefined ? {} : { taskDescription }), interrupt: optBool(inp, 'interrupt') ?? false }))
      }),
      entry('wait_agent', 'Wait for spawned agents to settle or a timeout to elapse.', { targets: sa('Spawned-agent handle ids.'), timeout_ms: i('Maximum wait time in milliseconds.') }, ['targets'], async inp => {
        const targets = optStrArr(inp, 'targets')
        if (!targets?.length || targets.some(t => !t.trim())) throw new ValidationError('targets', 'must be a non-empty array of non-empty strings', inp.targets)
        const r = await manager.wait(targets, optInt(inp, 'timeout_ms') ?? 30_000)
        return { completed: r.completed.map(spawnedAgentWire), pending: r.pending.map(spawnedAgentWire) }
      }),
      entry('close_agent', 'Cancel and close a spawned-agent handle.', { target: s('Spawned-agent handle id.') }, ['target'], inp => spawnedAgentWire(manager.close(reqStr(inp, 'target')))),
    ]
  }

  private refreshRegistrations(): void {
    const entries = this.availableToolEntries()
    for (const reg of this.registrations) this.synchronizeRegistration(reg.registry, reg.agentId, entries)
  }

  private synchronizeRegistration(registry: ToolRegistry, agentId: string, entries: readonly OperatorToolEntry[]): void {
    const reg = this.registrations.find(c => c.registry === registry && c.agentId === agentId)
    const next = new Set(entries.map(e => e.definition.function.name))
    for (const name of reg?.names ?? []) if (!next.has(name)) registry.unregister(name, agentId)
    for (const e of entries) registry.replace(e.definition, e.handler, agentId)
    if (reg) reg.names = next
    else this.registrations.push({ registry, agentId, names: next })
  }
}

const s = (description: string) => ({ type: 'string', description })
const i = (description: string) => ({ type: 'integer', description })
const b = (description: string) => ({ type: 'boolean', description })
const sa = (description: string) => ({ type: 'array', description, items: { type: 'string' } })
const entry = (name: string, description: string, properties: Record<string, unknown>, required: readonly string[], handler: ToolHandler): OperatorToolEntry => ({
  definition: Object.freeze({ type: 'function', function: Object.freeze({ name, description, parameters: Object.freeze({ type: 'object', additionalProperties: false, properties, ...(required.length ? { required } : {}) }) }) }),
  handler,
})

function reqStr(inp: JsonObject, f: string): string {
  const v = inp[f]; if (typeof v !== 'string' || !v.trim()) throw new ValidationError(f, 'must be a non-empty string', v); return v
}
function optStr(inp: JsonObject, f: string): string | undefined {
  const v = inp[f]; if (v === undefined || v === null) return undefined
  if (typeof v !== 'string') throw new ValidationError(f, 'must be a string', v); return v
}
function optInt(inp: JsonObject, f: string): number | undefined {
  const v = inp[f]; if (v === undefined || v === null) return undefined
  if (typeof v !== 'number' || !Number.isInteger(v)) throw new ValidationError(f, 'must be an integer', v); return v
}
function optBool(inp: JsonObject, f: string): boolean | undefined {
  const v = inp[f]; if (v === undefined || v === null) return undefined
  if (typeof v !== 'boolean') throw new ValidationError(f, 'must be a boolean', v); return v
}
function optStrArr(inp: JsonObject, f: string): string[] | undefined {
  const v = inp[f]; if (v === undefined || v === null) return undefined
  if (!Array.isArray(v) || v.some(item => typeof item !== 'string')) throw new ValidationError(f, 'must be an array of strings', v)
  return v.map(String)
}

function oneOf<T extends string>(value: string | undefined, fallback: T, allowed: readonly T[], field: string, msg: string): T {
  const norm = (value?.trim() || fallback) as T
  if (allowed.includes(norm)) return norm
  throw new ValidationError(field, msg, value)
}

function posInt(field: string, value: number, max = Number.MAX_SAFE_INTEGER): number {
  if (!Number.isInteger(value) || value < 1 || value > max) throw new ValidationError(field, `must be an integer from 1 through ${max}`, value)
  return value
}

function normDomains(value: readonly string[] | undefined): readonly string[] {
  if (value === undefined) return Object.freeze([])
  const out = value.map(d => d.trim())
  if (out.some(d => !d)) throw new ValidationError('domains', 'must not include empty values', value)
  return Object.freeze(out)
}

function planSteps(value: JsonValue | undefined): Array<{ readonly status: string; readonly step: string }> {
  if (value === undefined || value === null) return []
  if (!Array.isArray(value)) throw new ValidationError('plan', 'must be an array', value)
  return value.map((item, idx) => {
    if (!isRecord(item)) throw new ValidationError(`plan[${idx}]`, 'must be an object', item)
    if (typeof item.step !== 'string' || !item.step.trim()) throw new ValidationError(`plan[${idx}].step`, 'must be a non-empty string', item.step)
    if (item.status !== undefined && item.status !== null && typeof item.status !== 'string') throw new ValidationError(`plan[${idx}].status`, 'must be a string', item.status)
    return { step: item.step, status: typeof item.status === 'string' ? item.status : 'pending' }
  })
}

const ptyWire = (v: { readonly command: string; readonly exitCode: number | null; readonly maxOutputChars?: number; readonly note?: string; readonly outputTruncated?: boolean; readonly running: boolean; readonly sessionId: string; readonly stdout?: string; readonly workdir: string; readonly yieldTimeMs?: number }): Record<string, unknown> => Object.freeze({
  session_id: v.sessionId, command: v.command, workdir: v.workdir,
  ...(v.stdout === undefined ? {} : { stdout: v.stdout }), ...(v.outputTruncated === undefined ? {} : { output_truncated: v.outputTruncated }),
  ...(v.yieldTimeMs === undefined ? {} : { yield_time_ms: v.yieldTimeMs }), ...(v.maxOutputChars === undefined ? {} : { max_output_chars: v.maxOutputChars }),
  ...(v.note === undefined ? {} : { note: v.note }), running: v.running, exit_code: v.exitCode,
})

const planWire = (v: { readonly explanation?: string; readonly revision: number; readonly steps: readonly { readonly status: string; readonly step: string }[]; readonly updatedAt: string }): Record<string, unknown> =>
  Object.freeze({ explanation: v.explanation ?? null, revision: v.revision, updated_at: v.updatedAt, steps: v.steps.map(st => ({ step: st.step, status: st.status })) })

const isImageInspection = (v: unknown): v is OperatorImageInspection =>
  isRecord(v) && typeof v.path === 'string' && typeof v.width === 'number' && typeof v.height === 'number' && typeof v.mode === 'string'
  && (v.detail === 'auto' || v.detail === 'high' || v.detail === 'low' || v.detail === 'original')
  && (v.imageDataUrl === undefined || typeof v.imageDataUrl === 'string')

const spawnedAgentWire = (v: SpawnedAgentSnapshot & { readonly previousStatus?: string }): Record<string, unknown> => Object.freeze({
  id: v.id, name: v.name, agent_id: v.agentId, source_agent_id: v.sourceAgentId ?? null, status: v.status,
  created_at: v.createdAt, updated_at: v.updatedAt, prompt_profile: v.promptProfile,
  last_input: v.lastInput ?? null, last_output: v.lastOutput ?? null, error: v.error ?? null,
  queue_size: v.queueSize, queued_preview: v.queuedPreview ?? null, closed: v.closed,
  ...(v.previousStatus === undefined ? {} : { previous_status: v.previousStatus }),
})

const browserOpenWire = (v: { readonly contentPreview?: string; readonly links: readonly { readonly id?: number; readonly url: string }[]; readonly refId: string; readonly title: string; readonly url: string }): Record<string, unknown> =>
  Object.freeze({ ref_id: v.refId, url: v.url, title: v.title, content_preview: v.contentPreview ?? '', links: v.links.map(l => ({ id: l.id, url: l.url })) })
