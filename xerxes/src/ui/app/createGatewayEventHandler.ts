// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { LEGACY_RETRY_LABEL } from '../../client/retryProgress.js'
import { compactObj, str, trimStr } from '../../client/wireSchema.js'
import { turnOutcomeReason } from '../../types/turnOutcome.js'
import { STARTUP_IMAGE, STARTUP_QUERY } from '../config/env.js'
import { buildSetupRequiredSections, SETUP_REQUIRED_TITLE } from '../content/setup.js'
import { reconcileArchivedSubagent, type SubagentProgressPatch } from '../domain/subagentProgress.js'
import { mergeLiveUsage } from '../domain/usage.js'
import type {
  CommandsCatalogResponse, ConfigFullResponse, GatewayEvent, GatewaySkin,
  SessionMostRecentResponse, SubagentEventPayload, SwarmStatusSnapshot
} from '../gatewayTypes.js'
import { compact } from '../lib/compact.js'
import { rpcErrorMessage } from '../lib/rpc.js'
import { sendTerminalNotification } from '../lib/terminalNotify.js'
import { formatAbandonedClarify, formatToolCall, stripAnsi } from '../lib/text.js'
import { summarizeToolStartDisplay } from '../lib/toolStartDisplay.js'
import { fromSkin } from '../theme.js'
import type {
  ApprovalReq, ClarifyQuestion, ClarifyReq, Msg, SessionInfo, SlashCatalog,
  SubagentProgress, SubagentStatus, SubagentToolCall
} from '../types.js'

import type { GatewayEventHandlerContext, Notice } from './interfaces.js'
import { getOverlayState, patchOverlayState } from './overlayStore.js'
import { applyBtwEvent } from './sideQuestionStore.js'
import { catalogFromSessionSkills, mergeSkillCatalog, skillInfoFromCatalog } from './skillCatalog.js'
import { reconcileSpawnHistorySubagent } from './spawnHistoryStore.js'
import { applySwarmEvent, applySwarmStatus } from './swarmStore.js'
import { turnController } from './turnController.js'
import { getTurnPulse, patchTurnState } from './turnStore.js'
import { getUiState, patchUiState } from './uiStore.js'

const NO_PROVIDER_RE = /\bNo (?:LLM|inference) provider configured\b/i
const SUBAGENT_TOOL_CALL_LIMIT = 120
const KNOWN_SUBAGENT_STATUSES = new Set<SubagentStatus>(['completed', 'error', 'failed', 'interrupted', 'queued', 'running', 'timeout'])
const TERMINAL_STATUSES = new Set<SubagentStatus>(['completed', 'error', 'failed', 'interrupted', 'timeout'])

const liveTurnDuration = (): { durationMs?: number } => {
  const started = getTurnPulse().startedAt
  return started > 0 ? { durationMs: Math.max(0, Date.now() - started) } : {}
}

const applySkin = (s: GatewaySkin) =>
  patchUiState({ theme: fromSkin(s.colors ?? {}, s.branding ?? {}, s.banner_logo ?? '', s.banner_hero ?? '', s.tool_prefix ?? '', s.help_header ?? '') })

const dropBgTask = (taskId: string) =>
  patchUiState(state => { const bgTasks = new Set(state.bgTasks); bgTasks.delete(taskId); return { ...state, bgTasks } })

const pushUnique = (max: number) => <T>(xs: T[], x: T): T[] => xs.at(-1) === x ? xs : [...xs, x].slice(-max)
const pushThinking = pushUnique(6), pushNote = pushUnique(6), pushTool = pushUnique(8)

const appendToolCall = (calls: SubagentToolCall[] | undefined, call: SubagentToolCall): SubagentToolCall[] =>
  [...(calls ?? []), call].slice(-SUBAGENT_TOOL_CALL_LIMIT)

const closeToolCall = (
  calls: SubagentToolCall[] | undefined,
  result: { durationMs?: number; id?: string; name: string; ok: boolean; preview?: string },
  now: number
): SubagentToolCall[] => {
  const list = calls ?? []
  const index = result.id
    ? list.findIndex(call => call.id === result.id)
    : list.map(call => call.name === result.name && call.endedAt === undefined).lastIndexOf(true)
  if (index < 0) {
    const startedAt = now - (result.durationMs ?? 0)
    return appendToolCall(list, {
      id: result.id || `${result.name}:${startedAt}`, name: result.name, startedAt, endedAt: now, ok: result.ok,
      ...(result.preview ? { result: result.preview } : {})
    })
  }
  return list.map((call, pos) => pos === index
    ? { ...call, endedAt: result.durationMs === undefined ? now : call.startedAt + result.durationMs, ok: result.ok, ...(result.preview ? { result: result.preview } : {}) }
    : call)
}

const normalizeSubagentStatus = (status: unknown, fallback: SubagentStatus): SubagentStatus => {
  if (typeof status !== 'string') return fallback
  const n = status.toLowerCase() as SubagentStatus
  return KNOWN_SUBAGENT_STATUSES.has(n) ? n : fallback
}

const isTerminalStatus = (s: SubagentProgress['status']) => TERMINAL_STATUSES.has(s)
const keepTerminalElseRunning = (s: SubagentProgress['status']) => (isTerminalStatus(s) ? s : 'running')
const hasSkillEntries = (skills?: Record<string, string[]>) => Object.values(skills ?? {}).some(v => v.length > 0)

const mergeCatalogSkillInfo = (info: SessionInfo | undefined, catalogSkills: ReturnType<typeof skillInfoFromCatalog>) => {
  if (!catalogSkills) return info
  const base: SessionInfo = info ?? { model: '', skills: {}, tools: {} }
  return {
    ...base,
    skillDescriptions: { ...catalogSkills.skillDescriptions, ...(base.skillDescriptions ?? {}) },
    skills: hasSkillEntries(base.skills) ? base.skills : catalogSkills.skills
  }
}

const mergeSessionInfo = (existing: SessionInfo, incoming: SessionInfo, includeModeFields: boolean): SessionInfo =>
  compact<SessionInfo>({
    ...existing, ...incoming,
    cwd: incoming.cwd || existing.cwd,
    head_hash: incoming.head_hash || existing.head_hash,
    model: incoming.model || existing.model,
    profile_name: incoming.profile_name || existing.profile_name,
    version: incoming.version || existing.version,
    ...(includeModeFields ? {
      mode: incoming.mode || existing.mode,
      permission_mode: incoming.permission_mode ?? existing.permission_mode,
      reasoning_effort: incoming.reasoning_effort || existing.reasoning_effort
    } : {}),
    skills: Object.keys(incoming.skills ?? {}).length ? incoming.skills : existing.skills,
    skillDescriptions: Object.keys(incoming.skillDescriptions ?? {}).length ? incoming.skillDescriptions : existing.skillDescriptions,
    tools: Object.keys(incoming.tools ?? {}).length ? incoming.tools : existing.tools
  })

type EventOf<K extends GatewayEvent['type']> = GatewayEvent extends infer E ? (E extends { type: infer T } ? (K extends T ? E : never) : never) : never
type HandlerMap = { [K in GatewayEvent['type']]?: (ev: EventOf<K>) => void }

export function createGatewayEventHandler(ctx: GatewayEventHandlerContext): (ev: GatewayEvent) => void {
  const { rpc } = ctx.gateway
  const { STARTUP_RESUME_ID, newSession, recoverSidRef, resumeById, setCatalog } = ctx.session
  const { bellOnComplete, stdout, sys } = ctx.system
  const { appendMessage, panel, setHistoryItems } = ctx.transcript
  const { setInput } = ctx.composer
  const { submitRef } = ctx.submission
  const { setProcessing: setVoiceProcessing, setRecording: setVoiceRecording, setVoiceEnabled } = ctx.voice

  let startupPromptSubmitted = false, lastNotifyKey = '', lastNotifyAt = 0
  let fullConfigPromise: null | Promise<ConfigFullResponse | null> = null
  let agentsNudgeEnabled = true, agentsNudgeConfigFetched = false, agentsNudgedThisTurn = false, swarmNudgedThisTurn = false
  const persistedAbandonedClarify = new Set<string>()

  const setStatus = (status: string) => patchUiState({ status })

  const restoreStatusAfter = (ms: number) => {
    turnController.clearStatusTimer()
    turnController.statusTimer = setTimeout(() => {
      turnController.statusTimer = null
      patchUiState({ status: getUiState().busy ? 'running…' : 'ready' })
    }, ms)
  }

  const notifyTerminal = (title: string, body: string, opts?: { bell?: boolean; dedupKey?: string }): void => {
    if (!bellOnComplete || !stdout?.isTTY) return
    const key = opts?.dedupKey ?? `${title}:${body}`, now = Date.now()
    if (key === lastNotifyKey && now - lastNotifyAt < 1_500) return
    lastNotifyKey = key; lastNotifyAt = now
    sendTerminalNotification({ title, body, ...(opts?.bell ? { bell: true } : {}), isTTY: true })
  }

  const updateSubagent = (payload: SubagentEventPayload, patch: SubagentProgressPatch) => {
    turnController.upsertSubagent(payload, patch, { createIfMissing: false })
    setHistoryItems(messages => reconcileArchivedSubagent(messages, payload, patch))
    reconcileSpawnHistorySubagent(payload, patch)
  }

  const flushAbandonedClarify = () => {
    const { clarify } = getOverlayState()
    if (!clarify || persistedAbandonedClarify.has(clarify.requestId)) return
    persistedAbandonedClarify.add(clarify.requestId)
    appendMessage({ role: 'system', text: formatAbandonedClarify(clarify.question, clarify.choices, 'timed out') })
    patchOverlayState({ clarify: null })
  }

  const getFullConfigOnce = () => (fullConfigPromise ??= rpc<ConfigFullResponse>('config.get', { key: 'full' }).catch(() => null))

  const ensureAgentsNudgeConfig = () => {
    if (agentsNudgeConfigFetched) return
    agentsNudgeConfigFetched = true
    getFullConfigOnce().then(cfg => { if (cfg?.config?.display?.tui_agents_nudge === false) agentsNudgeEnabled = false })
  }

  const maybeNudgeAgents = () => {
    ensureAgentsNudgeConfig()
    if (!agentsNudgeEnabled || agentsNudgedThisTurn || getOverlayState().agents) return
    agentsNudgedThisTurn = true
    turnController.pushActivity('subagents working · /agents to watch live', 'info')
  }

  const maybeNudgeSwarm = () => {
    ensureAgentsNudgeConfig()
    if (!agentsNudgeEnabled || swarmNudgedThisTurn || getOverlayState().swarm) return
    swarmNudgedThisTurn = true
    turnController.pushActivity('Immortals active · /immortals to open board', 'info')
  }

  const scheduleStartupPrompt = () => {
    if (startupPromptSubmitted || (!STARTUP_QUERY && !STARTUP_IMAGE)) return
    startupPromptSubmitted = true
    setTimeout(async () => {
      let sid = getUiState().sid
      for (let i = 0; !sid && i < 40; i += 1) { await new Promise(r => setTimeout(r, 100)); sid = getUiState().sid }
      if (!sid) return sys('startup query skipped: no active session')
      if (STARTUP_IMAGE) sys(`startup image attachment is unavailable in the native Bun daemon: ${STARTUP_IMAGE}`)
      if (STARTUP_QUERY) submitRef.current(STARTUP_QUERY)
    }, 0)
  }

  const forgeStartupSession = () => { setStatus('forging session…'); newSession(); scheduleStartupPrompt() }

  const handleReady = (skin?: GatewaySkin) => {
    if (skin) applySkin(skin)
    ensureAgentsNudgeConfig()
    rpc<CommandsCatalogResponse>('commands.catalog', {})
      .then(r => {
        if (!r?.pairs) return
        const nextCatalog: SlashCatalog = {
          canon: (r.canon ?? {}) as Record<string, string>, categories: r.categories ?? [],
          pairs: r.pairs as [string, string][], skillCount: (r.skill_count ?? 0) as number, sub: (r.sub ?? {}) as Record<string, string[]>
        }
        setCatalog(nextCatalog)
        const catalogSkills = skillInfoFromCatalog(nextCatalog)
        if (catalogSkills) {
          patchUiState(s => ({ ...s, info: mergeCatalogSkillInfo(s.info ?? undefined, catalogSkills) ?? s.info }))
          setHistoryItems(prev => prev.map(m => m.kind === 'intro' ? compact<Msg>({ ...m, info: mergeCatalogSkillInfo(m.info, catalogSkills) ?? m.info }) : m))
        }
        if (r.warning) turnController.pushActivity(String(r.warning), 'warn')
      })
      .catch((e: unknown) => turnController.pushActivity(`command catalog unavailable: ${rpcErrorMessage(e)}`, 'info'))

    const recoverSid = recoverSidRef?.current
    if (recoverSidRef && recoverSid) {
      recoverSidRef.current = null
      resumeById(recoverSid, { preserveView: true, keepCurrent: true })
      setStatus('recovering session…')
      return
    }
    if (STARTUP_RESUME_ID) { setStatus('resuming…'); resumeById(STARTUP_RESUME_ID); scheduleStartupPrompt(); return }

    getFullConfigOnce()
      .then(cfg => {
        if (!cfg?.config?.display?.tui_auto_resume_recent) return forgeStartupSession()
        return rpc<SessionMostRecentResponse>('session.most_recent', {}).then(r => {
          if (r?.session_id) { setStatus('resuming most recent…'); resumeById(r.session_id); scheduleStartupPrompt() }
          else forgeStartupSession()
        })
      })
      .catch(forgeStartupSession)
  }

  const handlers: HandlerMap = {
    'gateway.ready': ev => handleReady(ev.payload?.skin),
    'skin.changed': ev => { if (ev.payload) applySkin(ev.payload) },
    'session.info': ev => {
      const info = ev.payload
      const eventSessionId = str(ev.session_id) ?? info.session_id
      const skillCatalog = catalogFromSessionSkills(info.skills, info.skillDescriptions)
      const hasRenderableInfo = Boolean(info.cwd || info.version || info.head_hash || Object.keys(info.skills ?? {}).length || Object.keys(info.tools ?? {}).length)
      patchUiState(s => ({
        ...s,
        ...(info.acp_binding !== undefined ? { acpBinding: info.acp_binding ?? null } : {}),
        info: s.info ? mergeSessionInfo(s.info, info, true) : hasRenderableInfo ? info : s.info,
        sid: s.sid || eventSessionId || null,
        status: s.status === 'starting agent…' && (s.info || hasRenderableInfo) ? 'ready' : s.status,
        usage: info.usage ? { ...s.usage, ...info.usage } : s.usage
      }))
      setHistoryItems(prev => prev.map(m => m.kind === 'intro' ? { ...m, info: mergeSessionInfo(m.info ?? info, info, false) } : m))
      if (skillCatalog) setCatalog(current => mergeSkillCatalog(current, skillCatalog))
    },
    'thinking.delta': ev => {
      if (!getUiState().busy || ev.payload?.text === undefined) return
      const value = String(ev.payload.text)
      if (value) turnController.recordReasoningDelta(value)
    },
    'message.start': () => { agentsNudgedThisTurn = false; swarmNudgedThisTurn = false; turnController.startMessage() },
    'status.update': ev => {
      const p = ev.payload
      if (p?.kind === 'network_retry') {
        // Native retries suppress repeated text on the wire. The next delta
        // can be just the suffix, or absent if the whole answer was replayed.
        if (p.retryProgress && !getUiState().busy) return
        if (!p.retryProgress) setStatus(LEGACY_RETRY_LABEL)
        patchTurnState({ networkRetrying: true, retryProgress: p.retryProgress ?? null })
        return
      }
      if (p?.kind === 'provider_wait' || p?.kind === 'provider_ready') {
        patchTurnState(p.kind === 'provider_wait'
          ? { providerStarted: true, providerWaiting: true, providerPromptTokens: p.prompt_tokens ?? 0 }
          : { networkRetrying: false, retryProgress: null, providerWaiting: false })
        if (p.kind === 'provider_ready' && getUiState().status === LEGACY_RETRY_LABEL) setStatus(getUiState().busy ? 'running…' : 'ready')
        return
      }
      if (!p?.text) return
      patchUiState(s => ({
        ...s,
        info: s.info ? compact<SessionInfo>({ ...s.info, mode: p.mode || s.info.mode, reasoning_effort: p.reasoning_effort || s.info.reasoning_effort }) : s.info,
        usage: mergeLiveUsage(s.usage, p.usage, p.telemetry_delta)
      }))
      if (p.kind === 'goal') {
        sys(p.text)
        setStatus(p.text.startsWith('✓') ? '✓ goal complete' : p.text.startsWith('↻') ? '↻ goal continuing' : p.text.startsWith('⏸') ? '⏸ goal paused' : 'ready')
        restoreStatusAfter(6000); return
      }
      setStatus(p.text)
      if (p.kind === 'compressing') { patchTurnState({ compacting: true }); return }
      if (p.kind === 'compaction') {
        patchTurnState({ compacting: false })
        if (p.compacted === true) appendMessage({ kind: 'compaction', role: 'system', text: p.text || 'Conversation compacted' })
        return
      }
      if (!p.kind || p.kind === 'status') return
      if (turnController.lastStatusNote !== p.text) {
        turnController.lastStatusNote = p.text
        turnController.pushActivity(p.text, p.kind === 'error' ? 'error' : p.kind === 'warn' || p.kind === 'approval' ? 'warn' : 'info')
      }
      restoreStatusAfter(4000)
    },
    'notification.show': ev => {
      const p = ev.payload
      if (p?.text) turnController.showNotice(compact<Notice>({ id: p.id, key: p.key, kind: p.kind ?? 'sticky', level: p.level ?? 'info', text: p.text, ttl_ms: p.ttl_ms ?? null }))
    },
    'notification.clear': ev => turnController.clearNotice(ev.payload?.key),
    'gateway.stderr': ev => { if (getUiState().busy) turnController.pushActivity(String(ev.payload.line).slice(0, 120), 'info') },
    'browser.progress': ev => { const m = trimStr(ev.payload?.message); if (m) sys(m) },
    'voice.status': ev => {
      const s = String(ev.payload?.state ?? '')
      setVoiceRecording(s === 'listening'); setVoiceProcessing(s === 'transcribing')
    },
    'voice.transcript': ev => {
      if (ev.payload?.no_speech_limit) {
        setVoiceEnabled(false); setVoiceRecording(false); setVoiceProcessing(false)
        sys('voice: no speech detected 3 times, continuous mode stopped'); return
      }
      const text = trimStr(ev.payload?.text)
      if (text) { setInput(''); setTimeout(() => submitRef.current(text), 0) }
    },
    'gateway.start_timeout': ev => {
      const { bun, cwd, entry_path: entryPath, stderr_tail: stderrTail } = ev.payload ?? {}
      const parts = [bun && `Bun: ${String(bun)}`, entryPath && `entry: ${String(entryPath)}`, cwd && `cwd: ${String(cwd)}`].filter(Boolean)
      setStatus('Bun daemon startup timeout')
      turnController.pushActivity(`Bun daemon startup timed out${parts.length ? ` · ${parts.join(' · ')}` : ''} · /logs to inspect`, 'error')
      for (const line of (stderrTail ?? '').split('\n').map(l => l.trim()).filter(Boolean).slice(-8)) {
        turnController.pushActivity(line.slice(0, 120), 'error')
      }
    },
    'gateway.protocol_error': ev => {
      setStatus('protocol warning'); restoreStatusAfter(4000)
      if (!turnController.protocolWarned) { turnController.protocolWarned = true; turnController.pushActivity('protocol noise detected · /logs to inspect', 'info') }
      if (ev.payload?.preview) turnController.pushActivity(`protocol noise: ${String(ev.payload.preview).slice(0, 120)}`, 'info')
    },
    'reasoning.delta': ev => { if (ev.payload?.text) turnController.recordReasoningDelta(ev.payload.text, Boolean(ev.payload.verbose)) },
    'reasoning.available': ev => turnController.recordReasoningAvailable(String(ev.payload?.text ?? ''), Boolean(ev.payload?.verbose)),
    'tool.progress': ev => { if (ev.payload?.preview && ev.payload.name) turnController.recordToolProgress(ev.payload.name, ev.payload.preview) },
    'tool.generating': ev => { if (ev.payload?.name) turnController.pushTrail(`drafting ${ev.payload.name}…`) },
    'tool.start': ev => {
      turnController.recordTodos(ev.payload.todos)
      const display = summarizeToolStartDisplay(ev.payload.name ?? 'tool', ev.payload.context ?? '', ev.payload.args_text ? stripAnsi(String(ev.payload.args_text)) : undefined)
      turnController.recordToolStart(ev.payload.tool_id, ev.payload.name ?? 'tool', display.context, ev.payload.reasoning, ev.payload.args_text)
    },
    'tool.update': ev => {
      const p = ev.payload
      turnController.recordToolUpdate({
        ...compactObj({ diff: p.diff, diffs: p.diffs, inputs: p.inputs, kind: p.kind, locations: p.locations, name: p.name, output: p.output, status: p.status, title: p.title }),
        toolId: p.tool_id
      })
    },
    'tool.complete': ev => {
      const p = ev.payload
      if (p.name === 'clarify') flushAbandonedClarify()
      const inlineDiff = p.inline_diff && getUiState().inlineDiffs ? stripAnsi(String(p.inline_diff)).trim() : ''
      const resultText = p.result_text ? stripAnsi(String(p.result_text)) : undefined
      if (inlineDiff) turnController.recordInlineDiffToolComplete(inlineDiff, p.tool_id, p.name, p.error, p.duration_s, resultText, p.reasoning)
      else turnController.recordToolComplete(p.tool_id, p.name, p.error, p.summary, p.duration_s, p.todos, resultText, p.reasoning)
    },
    'clarify.request': ev => {
      const p = ev.payload
      const questions = Array.isArray(p.questions)
        ? p.questions.map(q => compact<ClarifyQuestion>({ allowFreeform: q.allow_free_form, choices: Array.isArray(q.options) ? q.options : null, id: q.id, multiSelect: q.multi_select, placeholder: q.placeholder, question: q.question }))
        : undefined
      patchOverlayState({
        clarify: compact<ClarifyReq>({
          allowFreeform: p.allow_free_form, choices: p.choices, elicitationId: p.elicitation_id, message: p.message,
          mode: p.mode, multiSelect: p.multi_select, placeholder: p.placeholder, question: p.question,
          questionId: p.question_id, questions, requestId: p.request_id, source: p.source, toolId: p.tool_id, url: p.url
        })
      })
      setStatus('waiting for input…')
      notifyTerminal('Xerxes has a question', String(questions?.[0]?.question ?? p.question ?? p.message ?? 'Input requested'), { dedupKey: `clarify:${p.request_id}` })
    },
    'clarify.resolved': ev => {
      const { clarify } = getOverlayState(), p = ev.payload
      if (!clarify) return
      const matchesReq = Boolean(p.request_id) && (clarify.requestId === p.request_id || clarify.requestId.startsWith(`${p.request_id}:`))
      const matchesElicit = Boolean(p.elicitation_id) && clarify.elicitationId === p.elicitation_id
      if (!matchesReq && !matchesElicit) return
      patchOverlayState({ clarify: null })
      if (p.auto) appendMessage({ role: 'system', text: `No answer within a minute; continued with the recommended option: ${p.answer ?? ''}`.trim() })
      else if (p.reason === 'complete') appendMessage({ role: 'system', text: 'External elicitation completed.' })
      setStatus('running…')
    },
    'approval.request': ev => {
      const p = ev.payload, description = String(p.description ?? 'dangerous command'), cmd = String(p.command ?? '')
      patchOverlayState({
        approval: compact<ApprovalReq>({
          allowPermanent: p.allow_permanent !== false, command: cmd, cwd: p.cwd, description,
          diff: p.diff, diffs: p.diffs, inputs: p.inputs, locations: p.locations, options: p.options, requestId: p.request_id
        })
      })
      setStatus('approval needed')
      const isPlanReady = /^ExitPlanMode(?:Tool)?$/i.test(cmd.trim()) || /\bexit\s+plan\s+mode\b/i.test(description)
      notifyTerminal(isPlanReady ? 'Plan ready' : 'Approval needed', isPlanReady ? 'Review and approve the plan to continue.' : description, { dedupKey: `approval:${p.request_id}` })
    },
    'sudo.request': ev => {
      patchOverlayState({ sudo: { requestId: ev.payload.request_id } })
      setStatus('sudo password needed')
      notifyTerminal('Password needed', 'Sudo password requested.', { dedupKey: `sudo:${ev.payload.request_id}` })
    },
    'secret.request': ev => {
      patchOverlayState({ secret: { envVar: ev.payload.env_var, prompt: ev.payload.prompt, requestId: ev.payload.request_id } })
      setStatus('secret input needed')
      notifyTerminal('Input needed', String(ev.payload.prompt || ev.payload.env_var || 'Secret value requested.'), { dedupKey: `secret:${ev.payload.request_id}` })
    },
    'review.summary': ev => { const t = trimStr(ev.payload?.text); if (t) sys(t) },
    'subagent.spawn_requested': ev => { turnController.upsertSubagent(ev.payload, c => (isTerminalStatus(c.status) ? {} : { status: 'queued' })); maybeNudgeAgents() },
    'subagent.start': ev => { turnController.upsertSubagent(ev.payload, c => (isTerminalStatus(c.status) ? {} : { status: 'running' })); maybeNudgeAgents() },
    'subagent.thinking': ev => {
      const text = trimStr(ev.payload.text)
      if (text) updateSubagent(ev.payload, c => ({ status: keepTerminalElseRunning(c.status), thinking: pushThinking(c.thinking, text) }))
    },
    'subagent.tool': ev => {
      const name = ev.payload.tool_name ?? 'delegate_task', preview = ev.payload.tool_preview ?? ev.payload.text ?? ''
      const line = formatToolCall(name, summarizeToolStartDisplay(name, '', preview).context), startedAt = Date.now()
      updateSubagent(ev.payload, c => ({
        status: keepTerminalElseRunning(c.status),
        toolCalls: appendToolCall(c.toolCalls, { id: ev.payload.tool_call_id || `${name}:${startedAt}:${c.toolCalls?.length ?? 0}`, name, startedAt, ...(preview.trim() ? { preview: preview.trim() } : {}) }),
        tools: pushTool(c.tools, line)
      }))
    },
    'subagent.tool_result': ev => {
      const now = Date.now(), p = ev.payload
      const result = { name: p.tool_name ?? 'tool', ok: p.tool_ok !== false, ...compactObj({ id: p.tool_call_id || undefined, durationMs: p.tool_duration_ms, preview: p.tool_preview || undefined }) }
      updateSubagent(p, c => ({ status: keepTerminalElseRunning(c.status), toolCalls: closeToolCall(c.toolCalls, result, now) }))
    },
    'subagent.progress': ev => {
      const text = trimStr(ev.payload.text)
      if (text) updateSubagent(ev.payload, c => ({ notes: pushNote(c.notes, text), status: keepTerminalElseRunning(c.status) }))
    },
    'subagent.complete': ev => {
      const p = ev.payload
      updateSubagent(p, c => compact<Partial<SubagentProgress>>({
        durationSeconds: p.duration_seconds ?? c.durationSeconds ?? (c.startedAt ? Math.max(0, (Date.now() - c.startedAt) / 1000) : undefined),
        status: normalizeSubagentStatus(p.status, 'completed'),
        summary: p.summary || p.text || c.summary
      }))
    },
    'message.delta': ev => turnController.recordMessageDelta(ev.payload ?? {}),
    'turn.retry': ev => turnController.recordProviderRetry(ev.payload),
    'turn.checks': ev => turnController.recordHarnessNote(ev.payload),
    'transcript.append': ev => {
      const outcome = turnOutcomeReason(ev.payload?.outcome)
      if (outcome) { appendMessage({ kind: 'outcome', role: 'assistant', text: '', outcome, ...liveTurnDuration() }); return }
      if (ev.payload?.text?.trim()) appendMessage({ role: ev.payload.role, text: ev.payload.text, ...(ev.payload.thinking ? { thinking: ev.payload.thinking } : {}) })
    },
    'message.complete': ev => {
      flushAbandonedClarify()
      const { checksFailing, finalMessages, finalText, wasInterrupted } = turnController.recordMessageComplete(ev.payload ?? {})
      if (wasInterrupted) {
        finalMessages.forEach(appendMessage)
      } else {
        const unstarted = (ev.payload as { unstarted?: boolean } | undefined)?.unstarted === true
        const msgs: Msg[] = finalMessages.length ? finalMessages : finalText.trim() ? [{ role: 'assistant', text: finalText }] : []
        if (!unstarted && (!ev.payload?.outcome || ev.payload.outcome === 'completed' || ev.payload.outcome === 'objective_verified')) {
          const preview = finalText.trim().split('\n').find(l => l.trim())?.trim() ?? 'Task completed.'
          notifyTerminal('Task finished', preview, { bell: true, dedupKey: `complete:${preview.slice(0, 60)}` })
        } else if (!unstarted && (ev.payload?.outcome === 'provider_failed' || ev.payload?.outcome === 'turn_failed')) {
          const err = (ev.payload as { error?: unknown } | undefined)?.error
          notifyTerminal('Task failed', String(err ?? 'The current task ended with an error.'), { dedupKey: `failed:${ev.payload?.outcome}` })
        }
        msgs.forEach(appendMessage)
        setStatus('ready')
      }
      const outcome = turnOutcomeReason(ev.payload?.outcome) ?? (wasInterrupted ? 'aborted' : undefined)
      if (!ev.payload?.unstarted && outcome) appendMessage({ kind: 'outcome', role: 'assistant', text: '', outcome, ...liveTurnDuration(), ...(checksFailing ? { checksFailing } : {}) })
      if (ev.payload?.usage) patchUiState(s => ({ ...s, usage: { ...s.usage, ...ev.payload!.usage } }))
    },
    error: ev => {
      flushAbandonedClarify()
      turnController.recordError().forEach(appendMessage)
      const message = String(ev.payload?.message || 'unknown error')
      turnController.pushActivity(message, 'error')
      if (NO_PROVIDER_RE.test(message)) { panel(SETUP_REQUIRED_TITLE, buildSetupRequiredSections()); setStatus('setup required'); return }
      sys(`error: ${message}`)
      notifyTerminal('Task failed', message, { dedupKey: `error:${message.slice(0, 60)}` })
      setStatus('ready')
    }
  }

  return (ev: GatewayEvent) => {
    const sid = getUiState().sid
    if (ev.type === 'background.complete') { dropBgTask(ev.payload.task_id); sys(`[bg ${ev.payload.task_id}] ${ev.payload.text}`); return }
    if (ev.type === 'session_title') {
      const targetId = str(ev.payload?.session_id) ?? ev.session_id, title = trimStr(ev.payload?.title)
      if (targetId && title) {
        const s = getUiState()
        patchUiState({ sessionTabs: s.sessionTabs.map(t => (t.id === targetId ? { ...t, title } : t)), sessionTitle: s.sid === targetId ? title : s.sessionTitle })
      }
      return
    }
    if (ev.type === 'swarm_event') {
      const targetSid = ev.payload?.session_id || ev.session_id || sid
      const normalized = applySwarmEvent(ev.payload, targetSid)
      if (!sid || !targetSid || targetSid === sid) {
        if (normalized.status?.active || normalized.message) maybeNudgeSwarm()
        if (!normalized.status && normalized.kind !== 'message_posted' && normalized.kind !== 'member_activity' && targetSid) {
          void rpc<SwarmStatusSnapshot>('swarm.status', { session_id: targetSid }, { reportError: false }).then(st => { if (st) applySwarmStatus(st, targetSid) }).catch(() => {})
        }
      }
      return
    }
    if (ev.type === 'btw_event') { applyBtwEvent(ev.payload, ev.payload?.session_id || ev.session_id || sid); return }
    if (ev.type === 'acp_status') {
      const targetSid = ev.payload?.session_id || ev.session_id
      if (!targetSid || !sid || targetSid === sid) patchUiState({ acpBinding: ev.payload?.binding ?? null })
      return
    }
    if (ev.type === 'superagent_event') { ctx.onSuperagentEvent?.(ev.payload); return }
    if (ev.session_id && sid && ev.session_id !== sid && !ev.type.startsWith('gateway.')) return
    const fn = handlers[ev.type] as ((event: GatewayEvent) => void) | undefined
    fn?.(ev)
  }
}
