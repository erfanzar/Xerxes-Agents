// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { LEGACY_RETRY_LABEL, retryProgressFrom } from '../client/retryProgress.js'
import { compactObj, isPlainObject, num as finiteNum, str as nonEmptyStr, trimStr } from '../client/wireSchema.js'
import { readTurnOutcome, turnOutcomeLabel, turnOutcomeReason } from '../types/turnOutcome.js'
import {
  normalizeEventType,
  type AcpSessionBinding,
  type AcpStatusEventPayload,
  type AnyEvent,
  type BtwEventKind,
  type BtwEventPayload,
  type GatewayEvent,
  type GatewayTranscriptMessage,
  type LocalSuperagentEventPayload,
  type QuestionItem,
  type SubagentEventPayload
} from './gatewayTypes.js'
import { compact } from './lib/compact.js'
import { normalizeSwarmEventPayload } from './lib/swarmFormat.js'
import { summarizeToolStartDisplay } from './lib/toolStartDisplay.js'
import type { SessionInfo, ToolDiff, ToolLocation, Usage } from './types.js'

const TOOL_RESULT_PREVIEW_CHARS = 600
const STORED_ARGUMENTS_PREVIEW_CHARS = 200
const STORED_RESULT_PREVIEW_CHARS = 160
const HARNESS_ORIGINS = new Set(['goal', 'monitor', 'schedule', 'harness'])
const BUN_FETCH_HINT = /\s*For more information, pass `?verbose: true`? in the second argument to fetch\(\)\.?/gi
const FAILURE_LINE_RE = /^(?:tool execution failed|error|exception|failed|failure|denied|fatal)(?:\b|:)/i

const INTERNAL_HEAD_PREFIXES = [
  '[sub-agent events]', '<system-reminder>', '[mid-turn steer from user]', '[steer from user]',
  '[steer from user saved for next turn]', '[Workspace guard]', '[Objective gate]', '[Previous conversation summary'
] as const
const INTERNAL_FULL_PREFIXES = [
  'Please compact this conversation:', 'Write a reusable agent skill called', 'Generate an image matching this brief'
] as const

const str = (v: unknown, fallback = ''): string => (typeof v === 'string' ? v : fallback)
const num = (v: unknown, fallback = 0): number => finiteNum(v) ?? fallback
const bool = (v: unknown, fallback = false): boolean => (typeof v === 'boolean' ? v : fallback)
const asRec = (v: unknown): Record<string, unknown> => (v && typeof v === 'object' ? (v as Record<string, unknown>) : {})
const asStrRec = (v: unknown): Record<string, string> =>
  Object.fromEntries(Object.entries(asRec(v)).map(([k, val]) => [k, String(val ?? '')]))

const firstNonEmptyStr = (...values: unknown[]): string => {
  for (const v of values) {
    const t = trimStr(v)
    if (t) return t
  }
  return ''
}

const firstDefined = (sources: readonly Record<string, unknown>[], key: string): unknown => {
  for (const src of sources) if (src[key] !== undefined && src[key] !== null) return src[key]
  return undefined
}

const stringList = (value: unknown): string[] | undefined => {
  if (!Array.isArray(value)) return undefined
  const out = value.map(item => String(item).trim()).filter(Boolean)
  return out.length ? out : undefined
}

const firstLine = (text: string): string => text.split('\n', 1)[0]?.trim() ?? ''

const clipLine = (text: string, limit: number): string => {
  const flat = text.replace(/\s+/g, ' ').trim()
  return flat.length > limit ? `${flat.slice(0, limit - 1)}…` : flat
}

const safeJsonStringify = (value: unknown): string => {
  try { return JSON.stringify(value) ?? '' } catch { return '' }
}

const textFromContent = (content: unknown): string => {
  if (typeof content === 'string') return content
  if (Array.isArray(content)) return content.map(textFromContent).filter(Boolean).join('\n')
  const r = asRec(content)
  return str(r.text, str(r.content))
}

const permissionMode = (v: unknown): SessionInfo['permission_mode'] =>
  v === 'accept-all' || v === 'auto' || v === 'manual' || v === 'plan' ? v : undefined

const severityToLevel = (s: string): 'error' | 'info' | 'success' | 'warn' =>
  s === 'error' ? 'error' : s === 'warning' || s === 'warn' ? 'warn' : s === 'success' ? 'success' : 'info'

const statusText = (payload: Record<string, unknown>): string => {
  const max = num(payload.max_context ?? payload.context_limit), mode = str(payload.mode)
  const parts = [mode && `mode: ${mode}`, max > 0 && `context: ${num(payload.context_tokens)}/${max}`].filter(Boolean)
  return parts.length ? parts.join(' · ') : 'ready'
}

const SUBAGENT_STR_KEYS = ['agent_name', 'agent_type', 'creator_id', 'model', 'provider_profile', 'reasoning_effort', 'summary', 'title'] as const
const SUBAGENT_NUM_KEYS = [
  'api_calls', 'cost_usd', 'depth', 'duration_seconds', 'input_tokens', 'iteration',
  'output_tokens', 'cache_read_tokens', 'cache_creation_tokens', 'reasoning_tokens', 'task_count', 'tool_count'
] as const
const SUBAGENT_LIST_KEYS = ['files_read', 'files_written', 'rules', 'toolsets'] as const

const subagentMetadata = (...sources: Record<string, unknown>[]): Partial<SubagentEventPayload> => {
  const out: Record<string, unknown> = {}
  for (const k of SUBAGENT_STR_KEYS) { const v = nonEmptyStr(firstDefined(sources, k)); if (v) out[k] = v }
  for (const k of SUBAGENT_NUM_KEYS) { const v = finiteNum(firstDefined(sources, k)); if (v !== undefined) out[k] = v }
  for (const k of SUBAGENT_LIST_KEYS) { const v = stringList(firstDefined(sources, k)); if (v) out[k] = v }
  const output = firstDefined(sources, 'output_tail')
  if (Array.isArray(output)) {
    out.output_tail = output.map(v => { const r = asRec(v); return { is_error: bool(r.is_error), preview: str(r.preview), tool: str(r.tool, 'tool') } })
  }
  const groupRow = asRec(firstDefined(sources, 'group'))
  const groupId = nonEmptyStr(groupRow.id)
  if (groupId) out.group = { id: groupId, ...compactObj({ label: nonEmptyStr(groupRow.label), phase: nonEmptyStr(groupRow.phase) }) }
  return out as Partial<SubagentEventPayload>
}

export function sessionInfoFromInit(payload: Record<string, unknown>): SessionInfo {
  const skillList = Array.isArray(payload.skills) ? payload.skills.map(String).filter(Boolean) : []
  const acp = asRec(payload.acp_binding)
  const acpConnected = acp.connected === true && str(acp.transport) !== 'native'
  const acpRuntime = acpConnected ? firstNonEmptyStr(acp.name, acp.agent_id) : ''
  const acpModel = acpConnected ? firstNonEmptyStr(acp.current_model_name, acp.current_model) : ''
  const acpDisplayModel = acpRuntime ? (acpModel ? `${acpRuntime}: ${acpModel}` : acpRuntime) : ''
  const acpMode = acpConnected ? firstNonEmptyStr(acp.current_mode_name, acp.current_mode) : ''
  const acpSkills = acpConnected && Array.isArray(acp.discovered_skills)
    ? acp.discovered_skills.map(asRec).filter(item => typeof item.name === 'string' && item.name.trim().length > 0)
    : []
  const hasAcp = Object.prototype.hasOwnProperty.call(payload, 'acp_binding')
  const parsedAcp = hasAcp && isPlainObject(payload.acp_binding)
    ? (payload.acp_binding as unknown as AcpSessionBinding)
    : hasAcp && payload.acp_binding === null ? null : undefined
  return compact<SessionInfo>({
    acp_binding: parsedAcp,
    local_provider_label: typeof payload.local_provider_label === 'string' ? payload.local_provider_label : undefined,
    remote_provider_binding_supported: typeof payload.remote_provider_binding_supported === 'boolean' ? payload.remote_provider_binding_supported : undefined,
    remote_provider_bundle_supported: payload.remote_provider_bundle_supported === true,
    cwd: str(payload.cwd),
    goal: nonEmptyStr(payload.goal),
    goal_phase: nonEmptyStr(payload.goal_phase),
    head_hash: str(payload.head_hash),
    model: acpDisplayModel || str(payload.model),
    mode: acpMode || str(payload.mode, 'code'),
    permission_mode: permissionMode(payload.permission_mode),
    profile_name: acpRuntime || nonEmptyStr(payload.profile_name) || nonEmptyStr(payload.agent_name),
    reasoning_effort: (acpConnected ? nonEmptyStr(acp.thought_level) : undefined) || str(payload.reasoning_effort),
    session_id: nonEmptyStr(payload.session_id),
    skillDescriptions: acpConnected
      ? Object.fromEntries(acpSkills.map(item => [str(item.name), str(item.description)]))
      : asStrRec(payload.skill_descriptions),
    skills: acpConnected
      ? (acpSkills.length ? { [acpRuntime || 'acp']: acpSkills.map(item => str(item.name)) } : {})
      : (skillList.length ? { skills: skillList } : {}),
    tools: {},
    usage: usageFromStatus(payload),
    version: str(payload.version)
  })
}

export function withoutTurnContext(text: string): string {
  return text.replace(/<turn-context>[\s\S]*?<\/turn-context>\s*/g, '').trimStart()
}

export function looksLikeInternalUserPrompt(text: string): boolean {
  const trimmed = text.trimStart()
  const head = trimmed.slice(0, 64)
  if (/^Goal round \d+\/(?:\d+|unlimited) — /.test(trimmed)) return true
  if (head.startsWith('[Skill') && head.includes('activated')) return true
  return INTERNAL_HEAD_PREFIXES.some(p => head.startsWith(p)) || INTERNAL_FULL_PREFIXES.some(p => trimmed.startsWith(p))
}

function storedToolFailure(msg: Record<string, unknown>, content: string): string {
  const first = firstLine(content)
  if (msg.is_error === true) return clipLine(content, STORED_RESULT_PREVIEW_CHARS) || 'Tool execution failed.'
  if (msg.permitted === false) return first || 'Tool execution denied.'
  return FAILURE_LINE_RE.test(first) ? first : ''
}

export function transcriptFromStoredMessages(messages: unknown): GatewayTranscriptMessage[] {
  if (!Array.isArray(messages)) return []
  const out: GatewayTranscriptMessage[] = []
  const toolRowByCallId = new Map<string, GatewayTranscriptMessage>()
  for (const raw of messages) {
    const msg = asRec(raw), role = str(msg.role).toLowerCase()
    try {
      if (role === 'user') {
        if (HARNESS_ORIGINS.has(str(msg.origin))) continue
        const rawText = withoutTurnContext(firstNonEmptyStr(msg.text, msg.displayText, textFromContent(msg.content)))
        const text = /^Continue\. Your previous reply was cut off by an error \(/.test(rawText) ? 'Continue' : rawText
        if (!text.trim() || looksLikeInternalUserPrompt(text)) continue
        out.push({ role: 'user', text })
      } else if (role === 'assistant') {
        const text = firstNonEmptyStr(msg.text, textFromContent(msg.content)), thinking = nonEmptyStr(msg.thinking)
        if (text.trim()) out.push({ role: 'assistant', text, ...(thinking?.trim() ? { thinking } : {}) })
        for (const call of Array.isArray(msg.tool_calls) ? msg.tool_calls : []) {
          const rec = asRec(call), fn = asRec(rec.function), name = firstNonEmptyStr(fn.name, rec.name) || 'tool'
          const rawVal = fn.arguments ?? rec.input
          const argsText = typeof rawVal === 'string' ? rawVal : safeJsonStringify(rawVal)
          const summary = argsText.trim() ? summarizeToolStartDisplay(name, '', argsText.replace(/\s+/g, ' ').trim()).context : ''
          const context = summary.length > STORED_ARGUMENTS_PREVIEW_CHARS ? `${summary.slice(0, STORED_ARGUMENTS_PREVIEW_CHARS - 1)}…` : summary
          const row: GatewayTranscriptMessage = { role: 'tool', name, ...(context ? { context } : {}) }
          const callId = nonEmptyStr(rec.id)
          if (callId) toolRowByCallId.set(callId, row)
          out.push(row)
        }
      } else if (role === 'tool') {
        const callId = nonEmptyStr(msg.tool_call_id), existing = callId ? toolRowByCallId.get(callId) : undefined
        if (!existing) continue
        const failure = storedToolFailure(msg, firstNonEmptyStr(msg.text, textFromContent(msg.content)))
        const durationMs = finiteNum(msg.duration_ms ?? msg.durationMs)
        if (failure) existing.error = failure
        if (durationMs !== undefined) existing.duration_s = durationMs / 1000
      }
    } finally {
      const outcome = readTurnOutcome(msg.turn_outcome)
      if (outcome) out.push({ role: 'assistant', text: turnOutcomeLabel(outcome.reason), outcome: outcome.reason })
    }
  }
  return out
}

const USAGE_NUMERIC_FIELDS: readonly (readonly [string, keyof Usage])[] = [
  ['cache_read_tokens', 'cache_read'], ['cache_creation_tokens', 'cache_write'], ['calls', 'calls'],
  ['cost_usd', 'cost_usd'], ['context_tokens', 'context_used'], ['turn_count', 'turns'],
  ['llm_steps', 'llm_steps'], ['tool_steps', 'tool_steps'], ['llm_duration_ms', 'llm_ms'],
  ['tool_duration_ms', 'tool_ms'], ['ttft_avg_ms', 'ttft_avg_ms'], ['ttft_samples', 'ttft_samples'],
  ['ttft_total_ms', 'ttft_total_ms'], ['tokens_per_second', 'tok_per_sec'], ['cache_hit_rate', 'cache_hit_rate']
]

export function usageFromStatus(payload: Record<string, unknown>): Usage {
  const out: Record<string, unknown> = {}
  const hasInput = payload.total_input_tokens !== undefined || payload.input_tokens !== undefined
  const hasOutput = payload.total_output_tokens !== undefined || payload.output_tokens !== undefined
  const input = num(payload.total_input_tokens ?? payload.input_tokens)
  const output = num(payload.total_output_tokens ?? payload.output_tokens)
  if (hasInput) out.input = input
  if (hasOutput) out.output = output
  if (payload.total_tokens !== undefined || (hasInput && hasOutput)) out.total = num(payload.total_tokens, input + output)
  if (payload.context_limit !== undefined || payload.max_context !== undefined) out.context_max = num(payload.context_limit ?? payload.max_context)
  if (typeof payload.cost_status === 'string' && payload.cost_status) out.cost_status = payload.cost_status
  for (const [wire, field] of USAGE_NUMERIC_FIELDS) if (payload[wire] !== undefined) out[field] = num(payload[wire])
  return out as unknown as Usage
}

export function adaptDaemonEvent(type: string, payload: Record<string, unknown>): AnyEvent[] {
  const normalizedType = normalizeEventType(type)
  switch (normalizedType) {
    case 'init_done':
      return [
        { type: 'session.info', payload: sessionInfoFromInit(payload) },
        { type: 'status.update', payload: { kind: 'status', mode: str(payload.mode), reasoning_effort: str(payload.reasoning_effort), text: statusText(payload), usage: usageFromStatus(payload) } }
      ]
    case 'status_update':
      return statusUpdateEvents(payload)
    case 'turn_begin':
      return [{ type: 'message.start', payload: undefined }]
    case 'text_part':
      return [{ type: 'message.delta', payload: { text: str(payload.text) } }]
    case 'think_part':
      return [{ type: 'thinking.delta', payload: { text: str(payload.think) } }]
    case 'turn_end':
      return [{
        type: 'message.complete',
        payload: compactObj({
          interrupted: bool(payload.cancelled) ? true : undefined,
          outcome: turnOutcomeReason(payload.stop_reason),
          unstarted: bool(payload.unstarted) ? true : undefined
        })
      }]
    case 'step_interrupted':
      return [{ type: 'message.complete', payload: { text: '[interrupted]' } }]
    case 'tool_call':
      return [{
        type: 'tool.start',
        payload: {
          args_text: str(payload.arguments), name: str(payload.name, 'tool'),
          tool_id: str(payload.id, str(payload.tool_call_id, 'tool')),
          ...compactObj({ reasoning: nonEmptyStr(payload.reasoning) })
        }
      }]
    case 'tool_call_part':
      return [{ type: 'tool.progress', payload: { name: str(payload.name, 'tool'), preview: str(payload.arguments_part) } }]
    case 'tool_update': {
      const diffs = parseWireDiffs(payload.diffs)
      const blocks = Array.isArray(payload.content_blocks) ? payload.content_blocks.filter(isPlainObject) : undefined
      return [{
        type: 'tool.update',
        payload: {
          tool_id: str(payload.tool_call_id, str(payload.id, 'tool')),
          ...compactObj({
            name: nonEmptyStr(payload.name), title: nonEmptyStr(payload.title), kind: nonEmptyStr(payload.kind),
            status: nonEmptyStr(payload.status), inputs: isPlainObject(payload.inputs) ? payload.inputs : undefined,
            output: nonEmptyStr(payload.output), diff: parseWireDiff(payload.diff) ?? diffs?.[0], diffs,
            locations: parseWireLocations(payload.locations),
            content_blocks: blocks && blocks.length > 0 ? blocks : undefined
          })
        }
      }]
    }
    case 'tool_result':
      return [toolComplete(payload)]
    case 'approval_request': {
      const diffs = parseWireDiffs(payload.diffs)
      const options = Array.isArray(payload.options)
        ? payload.options.map(asRec).filter(i => typeof i.option_id === 'string' && i.option_id.length > 0).map(i => ({
            option_id: str(i.option_id), name: str(i.name, str(i.option_id)), kind: str(i.kind),
            ...compactObj({ warning: nonEmptyStr(i.warning) })
          }))
        : undefined
      return [{
        type: 'approval.request',
        payload: {
          allow_permanent: bool(payload.allow_permanent, true),
          command: str(payload.action, str(payload.name, 'tool')),
          description: str(payload.description, str(payload.action, 'approval required')),
          request_id: str(payload.id, str(payload.request_id)),
          ...compactObj({
            inputs: isPlainObject(payload.inputs) ? payload.inputs : undefined, cwd: nonEmptyStr(payload.cwd),
            diff: parseWireDiff(payload.diff) ?? diffs?.[0], diffs,
            options: options && options.length > 0 ? options : undefined, locations: parseWireLocations(payload.locations)
          })
        }
      }]
    }
    case 'question_request':
      return [clarifyRequest(payload)]
    case 'question_response': {
      const firstVal = Object.values(asRec(payload.answers)).find((v): v is string | string[] =>
        typeof v === 'string' || (Array.isArray(v) && v.every(item => typeof item === 'string'))
      )
      const answer = Array.isArray(firstVal) ? firstVal.join(', ') : firstVal
      return [{ type: 'clarify.resolved', payload: { request_id: str(payload.id), ...compactObj({ answer }), auto: payload.auto === true } }]
    }
    case 'question_resolved':
      return [{
        type: 'clarify.resolved',
        payload: {
          request_id: str(payload.id, str(payload.request_id)), auto: payload.auto === true,
          ...compactObj({ elicitation_id: nonEmptyStr(payload.elicitation_id), reason: nonEmptyStr(payload.reason) })
        }
      }]
    case 'learning_changed': {
      const c = asRec(payload.counts)
      return [{
        type: 'learning.changed',
        payload: {
          workspace: str(payload.workspace),
          counts: { pending_proposals: Math.max(0, Math.floor(num(c.pending_proposals))), pending_lessons: Math.max(0, Math.floor(num(c.pending_lessons))) }
        }
      }]
    }
    case 'notification':
      return notificationEvents(payload)
    case 'background.complete':
      return [{ type: 'background.complete', payload: { task_id: str(payload.task_id), text: str(payload.text) } }]
    case 'session_title':
      return [{ type: 'session_title', payload: compactObj({ session_id: nonEmptyStr(payload.session_id), title: nonEmptyStr(payload.title) }) }]
    case 'plan_display':
      return [{ type: 'status.update', payload: { kind: 'info', text: str(payload.content, str(payload.file_path, 'plan updated')) } }]
    case 'subagent_event':
      return subagentEvents(payload)
    case 'swarm_event':
      return [{ type: 'swarm_event', payload: normalizeSwarmEventPayload(payload) }]
    case 'btw_event':
      return [{ type: 'btw_event', payload: normalizeBtwEventPayload(payload) }]
    case 'superagent_event':
      return [{ type: 'superagent_event', payload: payload as unknown as LocalSuperagentEventPayload }]
    case 'acp_status':
      return acpStatusEvents(payload)
    default:
      return [{ type: normalizedType, payload } as GatewayEvent]
  }
}

function statusUpdateEvents(payload: Record<string, unknown>): AnyEvent[] {
  const kind = payload.kind
  if (kind === 'network_retry') {
    const retryProgress = retryProgressFrom(payload, Date.now())
    if (retryProgress) return [{ type: 'status.update', payload: { kind, retryProgress } }]
    return [
      { type: 'turn.retry', payload: { final: false, note: `Connection lost mid-reply · retry ${finiteNum(payload.attempt) ?? 1}` } },
      { type: 'status.update', payload: { kind, text: LEGACY_RETRY_LABEL } }
    ]
  }
  if (kind === 'provider_wait' || kind === 'provider_ready') {
    const pt = finiteNum(payload.prompt_tokens)
    return [{ type: 'status.update', payload: { kind, text: str(payload.text), ...(pt ? { prompt_tokens: pt } : {}) } }]
  }
  if (kind === 'compressing' || kind === 'compaction') {
    return [{ type: 'status.update', payload: { kind, text: str(payload.text), ...(payload.compacted === true ? { compacted: true } : {}) } }]
  }
  if (kind === 'plan') return [{ type: 'status.update', payload: { kind: 'info', text: str(payload.text, 'plan updated') } }]

  const mode = nonEmptyStr(payload.mode), activePerm = permissionMode(payload.permission_mode), effort = nonEmptyStr(payload.reasoning_effort)
  const usage: Usage = { ...usageFromStatus(payload) }
  const llmDurationMs = finiteNum(payload.llm_duration_ms), ttftMs = finiteNum(payload.ttft_ms)
  const timingIsDelta = llmDurationMs !== undefined && payload.llm_steps === undefined && payload.turn_count === undefined
  if (timingIsDelta) delete usage.llm_ms
  const telemetryDelta = timingIsDelta ? { llm_ms: llmDurationMs, ...compactObj({ ttft_ms: ttftMs }) } : undefined
  const shared = compactObj({ mode, permission_mode: activePerm, reasoning_effort: effort })
  return [
    { type: 'status.update', payload: { kind: 'status', ...shared, ...compactObj({ telemetry_delta: telemetryDelta }), text: statusText(payload), usage } },
    {
      type: 'session.info',
      payload: {
        model: str(payload.model),
        ...('goal' in payload ? { goal: nonEmptyStr(payload.goal) } : {}),
        ...('goal_phase' in payload ? { goal_phase: nonEmptyStr(payload.goal_phase) } : {}),
        ...shared, skills: {}, tools: {}, usage
      }
    }
  ]
}

function acpStatusEvents(payload: Record<string, unknown>): AnyEvent[] {
  const acpEvent: AnyEvent = { type: 'acp_status', payload: payload as unknown as AcpStatusEventPayload }
  const binding = isPlainObject(payload.binding) ? payload.binding : null
  if (binding && binding.connected === true && str(binding.transport) !== 'native') {
    const runtime = firstNonEmptyStr(binding.name, binding.agent_id) || 'ACP'
    const model = firstNonEmptyStr(binding.current_model_name, binding.current_model)
    const mode = firstNonEmptyStr(binding.current_mode_name, binding.current_mode)
    const thought = nonEmptyStr(binding.thought_level)
    const skills = Array.isArray(binding.discovered_skills) ? binding.discovered_skills.map(asRec).filter(i => typeof i.name === 'string' && i.name.trim().length > 0) : []
    const cmds = Array.isArray(binding.available_commands) ? binding.available_commands.map(asRec).filter(i => typeof i.name === 'string' && i.name.trim().length > 0 && i.kind !== 'skill') : []
    const parts = [runtime, model, thought ? `thinking: ${thought}` : '', mode ? `mode: ${mode}` : '', skills.length ? `${skills.length} skills` : '', cmds.length ? `${cmds.length} cmds` : ''].filter(Boolean)
    return [
      acpEvent,
      {
        type: 'session.info',
        payload: {
          model: model ? `${runtime}: ${model}` : runtime, profile_name: runtime,
          ...compactObj({
            mode: mode || undefined, reasoning_effort: thought,
            skillDescriptions: skills.length ? Object.fromEntries(skills.map(i => [str(i.name), str(i.description)])) : undefined
          }),
          skills: skills.length ? { [runtime]: skills.map(i => str(i.name)) } : {}, tools: {}
        }
      },
      { type: 'status.update', payload: { kind: 'status', ...compactObj({ mode: mode || undefined, reasoning_effort: thought }), text: parts.join(' · ') } }
    ]
  }
  const err = binding && binding.connected !== true ? nonEmptyStr(binding.error) : undefined
  if (err) {
    return [
      acpEvent,
      { type: 'notification.show', payload: { key: 'acp_status', kind: 'ttl', level: 'error', text: err, ttl_ms: 8000 } },
      { type: 'status.update', payload: { kind: 'error', text: err } }
    ]
  }
  return [acpEvent, { type: 'status.update', payload: { kind: 'status', text: 'ready' } }]
}

export function normalizeBtwEventPayload(raw: unknown): BtwEventPayload {
  const r = asRec(raw), rawKind = str(r.kind)
  const kind: BtwEventKind =
    rawKind === 'begin' || rawKind === 'delta' || rawKind === 'end' || rawKind === 'error'
      ? rawKind : typeof r.error === 'string' && r.error ? 'error' : typeof r.delta === 'string' ? 'delta' : 'end'
  return {
    session_id: str(r.session_id), request_id: str(r.request_id), kind,
    ...compactObj({
      question: nonEmptyStr(r.question), delta: typeof r.delta === 'string' ? r.delta : undefined,
      answer: typeof r.answer === 'string' ? r.answer : undefined, model: nonEmptyStr(r.model), error: nonEmptyStr(r.error)
    })
  }
}

function toolComplete(payload: Record<string, unknown>): AnyEvent {
  const blocks = Array.isArray(payload.display_blocks) ? payload.display_blocks.map(asRec) : []
  const byType = (t: string) => blocks.find(b => b.type === t)
  const diff = byType('diff'), todo = byType('todo'), brief = byType('brief'), generic = byType('generic')
  const text = str(payload.return_value), first = firstLine(clipLine(text, TOOL_RESULT_PREVIEW_CHARS) || text)
  const failure = firstNonEmptyStr(payload.error, payload.permitted === false ? first || 'Tool execution denied.' : '', FAILURE_LINE_RE.test(first) ? first : '')
  return {
    type: 'tool.complete',
    payload: {
      duration_s: num(payload.duration_ms) / 1000, inline_diff: str(diff?.diff), name: str(payload.name),
      result_text: text, summary: str(brief?.body, str(generic?.content, first)), tool_id: str(payload.tool_call_id, 'tool'),
      ...compactObj({
        error: failure || undefined,
        todos: Array.isArray(todo?.items) ? todo.items : undefined,
        reasoning: nonEmptyStr(payload.reasoning)
      })
    }
  }
}

function parseWireDiff(raw: unknown): ToolDiff | undefined {
  if (!isPlainObject(raw)) return undefined
  const path = str(raw.path)
  if (!path && typeof raw.old_text !== 'string' && typeof raw.new_text !== 'string') return undefined
  return { path, ...compactObj({ old_text: typeof raw.old_text === 'string' ? raw.old_text : undefined, new_text: typeof raw.new_text === 'string' ? raw.new_text : undefined }) }
}

function parseWireDiffs(raw: unknown): ToolDiff[] | undefined {
  if (!Array.isArray(raw)) return undefined
  const out = raw.map(parseWireDiff).filter((i): i is ToolDiff => i !== undefined)
  return out.length ? out : undefined
}

function parseWireLocations(raw: unknown): ToolLocation[] | undefined {
  if (!Array.isArray(raw)) return undefined
  const out = raw.map(asRec).filter(i => typeof i.path === 'string' && i.path.length > 0).map(i => ({
    path: str(i.path), ...compactObj({ line: finiteNum(i.line) !== undefined ? Math.trunc(i.line as number) : undefined })
  }))
  return out.length ? out : undefined
}

function clarifyRequest(payload: Record<string, unknown>): AnyEvent {
  const questions: QuestionItem[] = (Array.isArray(payload.questions) ? payload.questions.map(asRec) : []).map((row, idx) => ({
    allow_free_form: bool(row.allow_free_form, true), id: str(row.id, idx === 0 ? 'q' : `q_${idx + 1}`),
    question: str(row.question, 'Input required'),
    ...compactObj({
      multi_select: row.multi_select === true ? true : undefined,
      options: Array.isArray(row.options) ? row.options.map(String) : undefined,
      placeholder: nonEmptyStr(row.placeholder)
    })
  }))
  const first = questions[0], mode: 'form' | 'url' | undefined = payload.mode === 'url' ? 'url' : payload.mode === 'form' ? 'form' : undefined
  const message = nonEmptyStr(payload.message), questionId = first?.id ?? (mode === 'url' ? 'url_consent' : 'q')
  return {
    type: 'clarify.request',
    payload: {
      allow_free_form: first ? first.allow_free_form !== false : mode !== 'url',
      choices: first?.options ? [...first.options] : mode === 'url' ? ['Open link & continue', 'Decline'] : null,
      question: first?.question ?? message ?? (mode === 'url' ? 'Open external link to continue' : 'Input required'),
      question_id: questionId, request_id: `${str(payload.id, 'question')}:${questionId}`,
      source: str(payload.flow) === 'provider' ? 'provider' : 'agent',
      ...compactObj({
        elicitation_id: nonEmptyStr(payload.elicitation_id), message, mode,
        multi_select: first?.multi_select === true ? true : undefined, placeholder: first?.placeholder,
        questions: questions.length > 1 ? questions : undefined, tool_id: nonEmptyStr(payload.tool_call_id), url: nonEmptyStr(payload.url)
      })
    }
  }
}

export function checkNoteEvents(payload: Record<string, unknown>): AnyEvent[] | undefined {
  const findings = Array.isArray(payload.result_checks) ? payload.result_checks.map(asRec) : undefined
  if (findings?.length) {
    const lines = findings.map(f => `${str(f.path) ? `${str(f.path)}: ` : ''}${str(f.message, str(f.code, 'check failed'))}`)
    const head = `Checked the result: ${findings.length} problem${findings.length === 1 ? '' : 's'}`
    return [{ type: 'turn.checks', payload: { failing: findings.length, text: lines.length === 1 ? `${head}. ${lines[0]}` : `${head}:\n${lines.map(l => `- ${l}`).join('\n')}` } }]
  }
  const action = str(asRec(payload.escalation).action)
  if (!action) return undefined
  const message = str(payload.message), count = message.match(/\((\d+) of (\d+)\)/), ofTotal = count ? ` (${count[1]} of ${count[2]})` : ''
  if (action === 'retry_local') return [{ type: 'turn.checks', payload: { failing: 0, text: `Asked the model to fix it${ofTotal}.` } }]
  if (action === 'ask_advisor') return [{ type: 'turn.checks', payload: { failing: 0, text: `Asking the advisor how to fix it${ofTotal}.` } }]
  if (action === 'change_model') return [{ type: 'turn.checks', payload: { text: 'The checks keep failing. A stronger model may fix it: switch with /model.' } }]
  if (action === 'stop') {
    const reason = message.match(/^Escalation stopped: (.+?)\.(?:\s|$)/)?.[1]
    return [{ type: 'turn.checks', payload: { text: `Stopped retrying${reason ? `: ${reason}` : ''}. The problems above are still there.` } }]
  }
  return undefined
}

function notificationEvents(payload: Record<string, unknown>): AnyEvent[] {
  const checks = checkNoteEvents(payload)
  if (checks) return checks
  const retry = asRec(payload.retry)
  if (typeof retry.final === 'boolean') {
    const attempt = num(retry.attempt, 1), max = num(retry.maxAttempts), count = max > 1 ? ` of ${max - 1}` : ''
    const note = retry.final ? '' : retry.cause === 'reply_budget' ? `Reply stopped at its budget · asking again ${attempt}${count}` : `Model request failed · retry ${attempt}${count}`
    const msg = retry.final ? '' : firstNonEmptyStr(payload.message).replace(BUN_FETCH_HINT, '').trim()
    return [
      { type: 'turn.retry', payload: { final: retry.final, note } },
      ...(msg ? [{ type: 'notification.show' as const, payload: { kind: 'ttl' as const, level: severityToLevel(firstNonEmptyStr(payload.severity, payload.level)), text: msg, ttl_ms: 8000 } }] : [])
    ]
  }
  const category = str(payload.category), kind = str(payload.type), body = firstNonEmptyStr(payload.body, payload.title, payload.message)
  if (category === 'reflection' && kind === 'proposal') {
    const ref = asRec(payload.reflection)
    const line = `Reflection proposal ${str(ref.id, 'unknown')}: ${str(ref.kind, 'proposal')} ${str(ref.target)} — /xerxes to review`
    return [
      { type: 'notification.show', payload: { id: str(ref.id), key: 'reflection', kind: 'sticky', level: 'info', text: `${body || line}${body ? ' — /xerxes to review' : ''}` } },
      { type: 'transcript.append', payload: { role: 'system', text: line } }
    ]
  }
  if (category === 'subagent_stream') return subagentStreamEvents(payload, body)
  if (category === 'history') {
    if (kind === 'replay_outcome') {
      const outcome = readTurnOutcome(payload.payload)
      return outcome ? [{ type: 'transcript.append', payload: { role: 'assistant', text: turnOutcomeLabel(outcome.reason), outcome: outcome.reason } }] : []
    }
    if (kind === 'replay_assistant') {
      const thinking = str(asRec(payload.payload).thinking) || str(payload.thinking)
      return [{ type: 'transcript.append', payload: { role: 'assistant', text: body, ...(thinking ? { thinking } : {}) } }]
    }
    if (kind === 'replay_tool') {
      const tp = asRec(payload.payload), ok = bool(tp.ok, true), durationMs = finiteNum(tp.duration_ms), name = str(tp.name, 'tool'), rawCtx = str(tp.context)
      const context = rawCtx ? summarizeToolStartDisplay(name, '', rawCtx).context : ''
      return [{
        type: 'transcript.append',
        payload: {
          role: 'tool', name,
          ...compactObj({ context: context || undefined, error: ok ? undefined : str(tp.preview) || 'Tool execution failed.', duration_s: durationMs === undefined ? undefined : durationMs / 1000 })
        }
      }]
    }
    if (kind === 'replay_user') {
      const cleaned = withoutTurnContext(body.replace(/^✨\s?/, ''))
      return !cleaned.trim() || looksLikeInternalUserPrompt(cleaned) ? [] : [{ type: 'transcript.append', payload: { role: 'user', text: cleaned } }]
    }
    if (kind === 'compaction') return [{ type: 'transcript.append', payload: { role: 'system', text: body } }]
    return [{ type: 'status.update', payload: { kind: 'info', text: body } }]
  }
  if (!body) return []
  return [{ type: 'notification.show', payload: { id: str(payload.id), key: category, kind: 'ttl', level: severityToLevel(firstNonEmptyStr(payload.severity, payload.level)), text: body, ttl_ms: 8000 } }]
}

const SUBAGENT_STATUSES = new Set(['completed', 'error', 'failed', 'interrupted', 'queued', 'running', 'timeout'])
const subagentStreamStatus = (s: string): NonNullable<SubagentEventPayload['status']> =>
  SUBAGENT_STATUSES.has(s) ? (s as NonNullable<SubagentEventPayload['status']>)
    : s === 'cancelled' || s === 'canceled' ? 'interrupted'
    : s === 'done' || s === 'success' ? 'completed' : 'running'

function subagentStreamEvents(payload: Record<string, unknown>, body: string): AnyEvent[] {
  const sp = asRec(payload.payload), taskId = str(sp.task_id, str(payload.id, 'subagent'))
  const status = subagentStreamStatus(str(sp.status, body ? 'running' : 'completed')), count = num(sp.count)
  const action = str(sp.action, body), result = str(sp.result), text = action || body || result
  const base: SubagentEventPayload = {
    ...subagentMetadata(sp, payload),
    ...compactObj({
      agent_name: firstNonEmptyStr(sp.agent_name, sp.name, sp.label) || undefined,
      agent_type: firstNonEmptyStr(sp.agent_type) || undefined,
      tool_count: count > 0 ? count : undefined
    }),
    goal: firstNonEmptyStr(sp.agent_type, sp.agent_name, sp.name, sp.label, taskId, 'subagent'),
    parent_id: nonEmptyStr(sp.parent) ?? null, status, subagent_id: taskId, task_index: num(sp.task_index), text
  }
  if (status !== 'running' && status !== 'queued') return [{ type: 'subagent.complete', payload: { ...base, summary: result || text } }]
  if (!body && !action) return [{ type: 'subagent.complete', payload: { ...base, status: 'completed' } }]
  return [{ type: 'subagent.start', payload: base }, { type: 'subagent.progress', payload: base }]
}

function subagentEvents(payload: Record<string, unknown>): AnyEvent[] {
  const nested = asRec(payload.event), np = asRec(nested.payload)
  const nt = str(nested.type).replace(/([a-z0-9])([A-Z])/g, '$1_$2').replaceAll('-', '_').toLowerCase()
  const subagentId = str(payload.agent_id, str(payload.parent_tool_call_id, 'subagent'))
  const base: SubagentEventPayload = {
    ...subagentMetadata(np, payload),
    ...compactObj({ agent_name: firstNonEmptyStr(payload.agent_name) || undefined }),
    agent_type: firstNonEmptyStr(payload.subagent_type, payload.agent_name),
    depth: num(payload.depth),
    goal: firstNonEmptyStr(payload.goal, payload.subagent_type, payload.agent_name, subagentId, 'subagent'),
    parent_id: nonEmptyStr(payload.parent_id) ?? null, subagent_id: subagentId, task_index: num(payload.task_index)
  }
  if (nt === 'turn_begin') return [{ type: 'subagent.start', payload: { ...base, status: 'running' } }]
  if (nt === 'think_part') return [{ type: 'subagent.thinking', payload: { ...base, text: str(np.think), status: 'running' } }]
  if (nt === 'text_part') return [{ type: 'subagent.progress', payload: { ...base, text: str(np.text), status: 'running' } }]
  if (nt === 'tool_call') {
    return [{ type: 'subagent.tool', payload: { ...base, status: 'running', ...compactObj({ tool_call_id: nonEmptyStr(np.id) }), tool_name: str(np.name), tool_preview: str(np.arguments) } }]
  }
  if (nt === 'tool_result') {
    const tool = str(np.name, 'tool'), result = firstNonEmptyStr(np.return_value, np.result), ok = np.permitted !== false
    return [
      {
        type: 'subagent.tool_result',
        payload: {
          ...base, status: ok ? 'running' : 'failed', tool_name: tool, tool_ok: ok,
          ...compactObj({ tool_call_id: nonEmptyStr(np.tool_call_id), tool_duration_ms: finiteNum(np.duration_ms), tool_preview: result || undefined })
        }
      },
      { type: 'subagent.progress', payload: { ...base, status: ok ? 'running' : 'failed', text: `${ok ? '✓' : '✗'} ${tool}${result ? ` — ${firstLine(result)}` : ''}` } }
    ]
  }
  if (nt === 'turn_end') {
    return [{
      type: 'subagent.complete',
      payload: {
        ...base, status: subagentStreamStatus(str(np.status, 'completed')),
        ...compactObj({ summary: firstNonEmptyStr(np.summary, np.result) || undefined, tool_count: finiteNum(np.tool_count) })
      }
    }]
  }
  return [{ type: 'subagent.progress', payload: { ...base, text: nt, status: 'running' } }]
}
