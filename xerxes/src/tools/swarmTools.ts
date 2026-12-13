// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import { ToolRegistry, type ToolCapabilities, type ToolExecutionContext } from '../executors/toolRegistry.js'
import { isNarratorName } from '../swarm/roster.js'
import {
  COORDINATOR_NAME,
  type SwarmAddInput, type SwarmAddResult, type SwarmChannelActionInput, type SwarmChannelActionResult, type SwarmChannelOp,
  type SwarmKillInput, type SwarmKillResult, type SwarmLifecycleEvent, type SwarmModelInfo,
  type SwarmOverviewUpdateInput, type SwarmOverviewUpdateResult, type SwarmPostMessageInput, type SwarmPostMessageResult,
  type SwarmReadBoardInput, type SwarmReadBoardResult, type SwarmStatusSnapshot, type SwarmSwitchModelInput, type SwarmSwitchModelResult,
  type SwarmTitleInput, type SwarmTitleResult, type SwarmWaitInput, type SwarmWaitResult, type SwarmWorkspaceMode,
} from '../swarm/types.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { optionalBoolean, optionalInteger, optionalString, optionalStringArray, requiredString } from './inputs.js'
import { sArr, sBool, sEnum, sInt, sStr, toolDef } from './schemaKit.js'

export interface SwarmToolHost {
  readonly sessionId: string
  isActive(): boolean
  isCoordinatorActivated?(): boolean
  status(): SwarmStatusSnapshot
  getMember(name: string): unknown
  listModels(options?: { readonly all?: boolean }): Promise<{ readonly models: SwarmModelInfo[]; readonly default_model: string }>
  setTitle(input: SwarmTitleInput): Promise<SwarmTitleResult>
  add(input: SwarmAddInput): Promise<SwarmAddResult>
  switchModel(input: SwarmSwitchModelInput): Promise<SwarmSwitchModelResult>
  kill(input: SwarmKillInput): Promise<SwarmKillResult>
  channelAction(input: SwarmChannelActionInput): Promise<SwarmChannelActionResult>
  postMessage(input: SwarmPostMessageInput): Promise<SwarmPostMessageResult>
  readBoard(input?: SwarmReadBoardInput): Promise<SwarmReadBoardResult>
  waitForBoard(input: SwarmWaitInput): Promise<SwarmWaitResult>
  updateOverview(input: SwarmOverviewUpdateInput): Promise<SwarmOverviewUpdateResult>
  onEvent(listener: (event: SwarmLifecycleEvent) => void): () => void
}

export const SWARM_TOOL_NAME = 'swarm'
export const POST_MESSAGE_TOOL_NAME = 'post_message'
export const READ_BOARD_TOOL_NAME = 'read_board'
export const SWARM_WAIT_TOOL_NAME = 'swarm_wait'
export const SWARM_OVERVIEW_TOOL_NAME = 'swarm_overview'

export const SWARM_TOOL_DEFINITION: ToolDefinition = toolDef(
  SWARM_TOOL_NAME,
  'Manage the multi-agent Xerxes Immortals force collaborating on the shared message board. Actions: `status` inspects the roster, channels, and overview; `models` lists selectable models; `add` spawns one worker or a sharded group (`n` homogeneous copies or `tasks` per-slice briefs) and posts their public assignment; `model` switches a waiting/stopped member (or yourself) to another model while keeping conversation history; `kill` permanently stops a worker (or group) you added and removes any isolated `share`/`branch` workspace; `title` sets the Immortals title (coordinator only); `channel` creates, lists, subscribes, unsubscribes, or archives board channels.',
  {
    action: sEnum(['status', 'models', 'add', 'model', 'kill', 'title', 'channel'], 'Immortals management operation to perform.'),
    name: sStr('Worker or group base name (`^[a-z0-9][a-z0-9_-]{0,23}$`, excluding `all` and `coordinator*`).'),
    brief: sStr('Public assignment posted on the board when `action` is `add`.'),
    model: sStr('Optional model identifier or display name from `models` for `add` or `model`.'),
    reason: sStr('For `model`: optional concise reason for switching models (for example, quota exhaustion or user request); recorded and shown to the resumed worker.'),
    all: sBool('For `models`: include every selectable model rather than only suggested defaults.'),
    n: sInt('For `add`: spawn `<name>-1`..`<name>-<n>` homogeneous copies when greater than 1.', { minimum: 1 }),
    tasks: sArr(sStr(), 'For `add`: per-worker slice descriptions spawning `<name>-1`..`<name>-<len(tasks)>`.'),
    fork: sStr('For `add`: `"coordinator"` or an existing member name whose conversation history to clone.'),
    workspace: sEnum(['inherit', 'share', 'branch'], 'For `add`: `"inherit"` shares the caller workspace, `"share"` allocates a Git worktree, `"branch"` clones an isolated copy.'),
    channels: sArr(sStr(), 'For `add`: initial channels for the new worker(s); brief posts in `channels[0] ?? "main"`.'),
    title: sStr('Short Immortals title when `action` is `title` (coordinator only).'),
    op: sEnum(['create', 'subscribe', 'unsubscribe', 'list', 'archive'], 'Channel sub-operation when `action` is `channel`.'),
    channel: sStr('Target channel name for `channel` operations.'),
    topic: sStr('Optional topic description when creating a channel.'),
  },
  ['action'],
)

export const POST_MESSAGE_TOOL_DEFINITION: ToolDefinition = toolDef(
  POST_MESSAGE_TOOL_NAME,
  'Post a message to a shared Immortals board channel, tagged with your member name. @mentions wake named members.',
  { text: sStr('Message body to post on the board. Prefix `[done]` after `@<recipient>` when reporting final completion.'), channel: sStr('Target board channel (defaults to `"main"`).') },
  ['text'],
)

export const READ_BOARD_TOOL_DEFINITION: ToolDefinition = toolDef(
  READ_BOARD_TOOL_NAME,
  'Read messages from the shared Immortals board in chronological order, or inspect live member status when `status` is true.',
  {
    since: sInt('Return oldest visible messages strictly after this sequence number.', { minimum: 0 }),
    limit: sInt('Maximum number of messages to return (default 20).', { minimum: 1, maximum: 500 }),
    seqs: sArr(sInt(undefined, { minimum: 1 }), 'Fetch exact messages by sequence number, ignoring `since` and `limit`.'),
    channel: sStr('Optional channel name filter (or `"*"` for all channels visible to you).'),
    status: sBool('Return the Immortals member roster and parked cursors instead of board messages.'),
  },
)

export const SWARM_WAIT_TOOL_DEFINITION: ToolDefinition = toolDef(
  SWARM_WAIT_TOOL_NAME,
  'Park until a new board message after `since` arrives from another Immortals member, ending worker turns cleanly with zero polling.',
  { since: sInt('Highest board sequence number you have already read; wakes on matching posts with `seq > since`.', { minimum: 0 }), mentions_only: sBool('When true (default), wake only for `@<your-name>`, `@<your-group>`, `@all`, or `@#<subscribed-channel>`. Pass false to wake on any visible post.') },
  ['since'],
)

export const SWARM_OVERVIEW_TOOL_DEFINITION: ToolDefinition = toolDef(
  SWARM_OVERVIEW_TOOL_NAME,
  'Update the live Markdown overview card displayed at the top of the Immortals Board (narrator role only).',
  { markdown: sStr('Structured Markdown overview of current Immortals goals, active slices, and completed work.'), summary: sStr('Optional concise one-line status headline.') },
  ['markdown'],
)

const WRITE_OPEN_CAPS: Partial<ToolCapabilities> = Object.freeze({ concurrencySafe: false, defer: false, destructive: false, interruptBehavior: 'block', openWorld: true, readOnly: false })
const READ_BOARD_CAPS: Partial<ToolCapabilities> = Object.freeze({ concurrencySafe: true, defer: false, destructive: false, interruptBehavior: 'cancel', openWorld: false, readOnly: true })
const SWARM_WAIT_CAPS: Partial<ToolCapabilities> = Object.freeze({ concurrencySafe: false, defer: false, destructive: false, interruptBehavior: 'cancel', openWorld: true, readOnly: true })
const OVERVIEW_CAPS: Partial<ToolCapabilities> = Object.freeze({ concurrencySafe: false, defer: false, destructive: false, interruptBehavior: 'block', openWorld: false, readOnly: false })

const MISDIRECTED: Readonly<Record<string, readonly [string, string]>> = {
  wait: ['swarm_wait', 'since'], swarm_wait: ['swarm_wait', 'since'], sleep: ['swarm_wait', 'since'],
  read: ['read_board', 'since'], read_board: ['read_board', 'since'], board: ['read_board', 'since'],
  post: ['post_message', 'text'], post_message: ['post_message', 'text'], message: ['post_message', 'text'],
}
const CORE_SWARM_DEFS: readonly ToolDefinition[] = [SWARM_TOOL_DEFINITION, POST_MESSAGE_TOOL_DEFINITION, READ_BOARD_TOOL_DEFINITION, SWARM_WAIT_TOOL_DEFINITION]
const MAX_POLL_TRACK = 256

export interface SwarmBoundTool {
  readonly definition: ToolDefinition
  readonly capabilities: Partial<ToolCapabilities>
  readonly handler: (inputs: JsonObject, context: ToolExecutionContext, signal?: AbortSignal) => Promise<unknown>
}
export interface CreateSwarmToolsOptions { readonly swarm: SwarmToolHost; readonly caller?: string }
export interface SwarmToolSuite { readonly allTools: readonly SwarmBoundTool[]; visibleDefinitions(options?: { readonly caller?: string; readonly turnStartedActive?: boolean }): ToolDefinition[] }
export interface RegisterSwarmToolsOptions extends CreateSwarmToolsOptions { readonly agentId?: string }
export interface SwarmToolRegistration { readonly suite: SwarmToolSuite; visibleDefinitions(options?: { readonly turnStartedActive?: boolean }): ToolDefinition[]; sync(): void; dispose(): void }

function resolveCallerName(explicitCaller: string | undefined, context: ToolExecutionContext, swarm: SwarmToolHost): string {
  const fromMeta = context.metadata.swarmMember
  if (typeof fromMeta === 'string' && fromMeta.trim()) return fromMeta.trim()
  if (explicitCaller?.trim()) return explicitCaller.trim()
  if (context.agentId && context.agentId !== 'default' && swarm.getMember(context.agentId) !== undefined) return context.agentId
  return COORDINATOR_NAME
}

function parseOptionalIntArray(inputs: JsonObject, field: string): number[] | undefined {
  const raw = inputs[field]
  if (raw === undefined) return undefined
  if (!Array.isArray(raw)) throw new ValidationError(field, 'must be an array of positive integers', raw)
  return raw.map(item => {
    const num = typeof item === 'string' && /^\d+$/.test(item) ? Number(item) : item
    if (typeof num !== 'number' || !Number.isInteger(num) || num < 1) throw new ValidationError(field, 'must contain positive integers', raw)
    return num
  })
}

const parseWorkspaceMode = (raw: string | undefined): SwarmWorkspaceMode | undefined => {
  if (raw === undefined || raw === 'inherit' || raw === 'share' || raw === 'branch') return raw
  throw new ValidationError('workspace', 'must be one of "inherit", "share", or "branch"', raw)
}
const parseChannelOp = (raw: string | undefined): SwarmChannelOp => {
  if (raw === 'create' || raw === 'subscribe' || raw === 'unsubscribe' || raw === 'list' || raw === 'archive') return raw
  throw new ValidationError('op', 'must be one of "create", "subscribe", "unsubscribe", "list", or "archive"', raw)
}

export function visibleSwarmToolDefinitions(
  swarm: Pick<SwarmToolHost, 'isActive' | 'isCoordinatorActivated'>, caller = COORDINATOR_NAME, options: { readonly turnStartedActive?: boolean } = {},
): ToolDefinition[] {
  if (caller === COORDINATOR_NAME) return (options.turnStartedActive ?? (swarm.isActive() || Boolean(swarm.isCoordinatorActivated?.()))) ? [...CORE_SWARM_DEFS] : [SWARM_TOOL_DEFINITION]
  return isNarratorName(caller) ? [...CORE_SWARM_DEFS, SWARM_OVERVIEW_TOOL_DEFINITION] : [...CORE_SWARM_DEFS]
}

export function createSwarmTools(options: CreateSwarmToolsOptions): SwarmToolSuite {
  const { swarm, caller: boundCaller } = options
  const statusPolls = new Map<string, { lastHead: number; unchangedCount: number }>()
  const setPoll = (caller: string, lastHead: number, unchangedCount: number): void => {
    statusPolls.set(caller, { lastHead, unchangedCount })
    if (statusPolls.size > MAX_POLL_TRACK) { const oldest = statusPolls.keys().next().value; if (oldest !== undefined) statusPolls.delete(oldest) }
  }
  const tool = (definition: ToolDefinition, capabilities: Partial<ToolCapabilities>, fn: (caller: string, inputs: JsonObject, ctx: ToolExecutionContext, signal?: AbortSignal) => Promise<unknown>, keepPoll = false): SwarmBoundTool => ({
    definition, capabilities,
    handler: (inputs, ctx, signal) => { const caller = resolveCallerName(boundCaller, ctx, swarm); if (!keepPoll) statusPolls.delete(caller); return fn(caller, inputs, ctx, signal) },
  })

  const swarmTool = tool(SWARM_TOOL_DEFINITION, WRITE_OPEN_CAPS, async (caller, inputs, context, signal) => {
    const action = requiredString(inputs, 'action')
    if (action !== 'status') statusPolls.delete(caller)
    switch (action) {
      case 'status': {
        let snap = swarm.status()
        const hasWorking = (s: SwarmStatusSnapshot) => s.members.some(m => m.name !== COORDINATOR_NAME && m.state === 'working')
        const prev = statusPolls.get(caller), consecutivePolls = prev && prev.lastHead === snap.head ? prev.unchangedCount + 1 : 1
        setPoll(caller, snap.head, consecutivePolls)
        if (caller === COORDINATOR_NAME && hasWorking(snap) && consecutivePolls >= 2) {
          const stopWait = new AbortController(), onOuterAbort = () => stopWait.abort(signal?.reason)
          if (signal?.aborted) stopWait.abort(signal.reason)
          else signal?.addEventListener('abort', onOuterAbort, { once: true })
          const unsubscribe = swarm.onEvent(() => { if (!hasWorking(swarm.status()) && !stopWait.signal.aborted) stopWait.abort(new Error('workers_settled')) })
          try { await swarm.waitForBoard({ caller, since: snap.head, mentions_only: false, signal: stopWait.signal, ...(context.wakeSignal === undefined ? {} : { wakeSignal: context.wakeSignal }) }) }
          catch (error) { if (signal?.aborted) throw error }
          finally { unsubscribe(); signal?.removeEventListener('abort', onOuterAbort) }
          snap = swarm.status()
          setPoll(caller, snap.head, 1)
          return { ...snap, hint: `Waited for board activity (head is now #${snap.head}). Use read_board{since: ...} to read new worker posts and swarm_wait{since: ${snap.head}} instead of polling swarm{action:"status"}.` }
        }
        return snap
      }
      case 'models': return swarm.listModels({ all: optionalBoolean(inputs, 'all', false) })
      case 'title': return swarm.setTitle({ caller, title: requiredString(inputs, 'title') })
      case 'add': {
        const model = optionalString(inputs, 'model'), fork = optionalString(inputs, 'fork'), workspace = parseWorkspaceMode(optionalString(inputs, 'workspace'))
        const n = inputs.n === undefined ? undefined : optionalInteger(inputs, 'n', 1)
        const tasks = inputs.tasks === undefined ? undefined : optionalStringArray(inputs, 'tasks')
        const channels = inputs.channels === undefined ? undefined : optionalStringArray(inputs, 'channels')
        return swarm.add({ caller, name: requiredString(inputs, 'name'), brief: requiredString(inputs, 'brief'), ...(model === undefined ? {} : { model }), ...(n === undefined ? {} : { n }), ...(tasks === undefined ? {} : { tasks }), ...(fork === undefined ? {} : { fork }), ...(workspace === undefined ? {} : { workspace }), ...(channels === undefined ? {} : { channels }) })
      }
      case 'model': {
        const name = optionalString(inputs, 'name'), model = optionalString(inputs, 'model'), reason = optionalString(inputs, 'reason')
        return swarm.switchModel({ caller, ...(name === undefined ? {} : { name }), ...(model === undefined ? {} : { model }), ...(reason === undefined ? {} : { reason }) })
      }
      case 'kill': { const name = requiredString(inputs, 'name'); statusPolls.delete(name); return swarm.kill({ caller, name }) }
      case 'channel': {
        const op = parseChannelOp(optionalString(inputs, 'op')), channel = optionalString(inputs, 'channel'), topic = optionalString(inputs, 'topic'), name = optionalString(inputs, 'name')
        return swarm.channelAction({ caller, op, ...(channel === undefined ? {} : { channel }), ...(topic === undefined ? {} : { topic }), ...(name === undefined ? {} : { name }) })
      }
      default: {
        const hint = MISDIRECTED[action]
        if (hint) throw new ValidationError('action', `unsupported swarm action "${action}". Use the top-level \`${hint[0]}\` tool (with { ${hint[1]} }) instead of swarm{action:"${action}"}.`, action)
        throw new ValidationError('action', `unsupported swarm action "${action}" (supported actions: status, models, add, model, kill, title, channel; use top-level read_board, post_message, and swarm_wait for board operations)`, action)
      }
    }
  }, true)

  const postMessageTool = tool(POST_MESSAGE_TOOL_DEFINITION, WRITE_OPEN_CAPS, async (caller, inputs) => {
    const channel = optionalString(inputs, 'channel')
    const p = await swarm.postMessage({ caller, text: requiredString(inputs, 'text'), ...(channel === undefined ? {} : { channel }) })
    return { status: p.status, seq: p.seq, channel: p.channel, mentions: p.mentions, channel_mentions: p.channel_mentions, broadcast: p.broadcast, woken: p.woken }
  })

  const readBoardTool = tool(READ_BOARD_TOOL_DEFINITION, READ_BOARD_CAPS, (caller, inputs) => {
    const since = inputs.since === undefined ? undefined : optionalInteger(inputs, 'since', 0)
    if (since !== undefined && since < 0) throw new ValidationError('since', 'must be >= 0', since)
    const limit = inputs.limit === undefined ? undefined : optionalInteger(inputs, 'limit', 20)
    if (limit !== undefined && (limit < 1 || limit > 500)) throw new ValidationError('limit', 'must be between 1 and 500', limit)
    const seqs = parseOptionalIntArray(inputs, 'seqs'), channel = optionalString(inputs, 'channel'), status = optionalBoolean(inputs, 'status', false)
    return swarm.readBoard({ caller, ...(since === undefined ? {} : { since }), ...(limit === undefined ? {} : { limit }), ...(seqs === undefined ? {} : { seqs }), ...(channel === undefined ? {} : { channel }), ...(status ? { status: true } : {}) })
  })

  const swarmWaitTool = tool(SWARM_WAIT_TOOL_DEFINITION, SWARM_WAIT_CAPS, (caller, inputs, context, signal) => {
    const since = optionalInteger(inputs, 'since', -1)
    if (since < 0 || inputs.since === undefined) throw new ValidationError('since', 'must be a non-negative integer', inputs.since)
    return swarm.waitForBoard({ caller, since, mentions_only: optionalBoolean(inputs, 'mentions_only', true), ...(signal === undefined ? {} : { signal }), ...(context.wakeSignal === undefined ? {} : { wakeSignal: context.wakeSignal }) })
  })

  const swarmOverviewTool = tool(SWARM_OVERVIEW_TOOL_DEFINITION, OVERVIEW_CAPS, (caller, inputs) => {
    const summary = optionalString(inputs, 'summary')
    return swarm.updateOverview({ caller, markdown: requiredString(inputs, 'markdown'), ...(summary === undefined ? {} : { summary }) })
  })

  return {
    allTools: [swarmTool, postMessageTool, readBoardTool, swarmWaitTool, swarmOverviewTool],
    visibleDefinitions: (o = {}) => visibleSwarmToolDefinitions(swarm, o.caller ?? boundCaller ?? COORDINATOR_NAME, { ...(o.turnStartedActive === undefined ? {} : { turnStartedActive: o.turnStartedActive }) }),
  }
}

/** Register Swarm tools on a `ToolRegistry` with dynamic coordinator unlocking. */
export function registerSwarmTools(registry: ToolRegistry, options: RegisterSwarmToolsOptions): SwarmToolRegistration {
  const caller = options.caller ?? COORDINATOR_NAME, agentId = options.agentId ?? (caller === COORDINATOR_NAME ? 'default' : caller)
  const suite = createSwarmTools({ swarm: options.swarm, caller }), byName = new Map(suite.allTools.map(t => [t.definition.function.name, t])), registered = new Set<string>()
  const sync = (): void => {
    for (const def of visibleSwarmToolDefinitions(options.swarm, caller)) {
      const name = def.function.name, entry = registered.has(name) ? undefined : byName.get(name)
      if (entry) { registry.replace(entry.definition, entry.handler, agentId, entry.capabilities); registered.add(name) }
    }
  }
  sync()
  const unsubscribe = caller === COORDINATOR_NAME ? options.swarm.onEvent(() => { if (options.swarm.isActive() || options.swarm.isCoordinatorActivated?.()) sync() }) : () => undefined
  return {
    suite, sync,
    visibleDefinitions: (o = {}) => suite.visibleDefinitions({ caller, ...(o.turnStartedActive === undefined ? {} : { turnStartedActive: o.turnStartedActive }) }),
    dispose() { unsubscribe(); for (const name of registered) registry.unregister(name, agentId); registered.clear() },
  }
}
