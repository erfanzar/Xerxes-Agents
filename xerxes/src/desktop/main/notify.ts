// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Pure daemon-event -> native notification decision table (no Electron imports). */

import { turnOutcomeLabel, turnOutcomeReason } from '../../types/turnOutcome.js'

export interface NotifyEvent { readonly type: string; readonly payload: Record<string, unknown> }
export interface NotifyTarget { readonly sessionId?: string; readonly panel?: 'docs' | 'xerxes'; readonly artifactId?: string }
export type NotifyKind = 'artifact' | 'attention' | 'finished' | 'stopped' | 'failed'
export interface NotifyDecision {
  readonly title: string
  readonly body: string
  readonly kind?: NotifyKind
  readonly urgent?: boolean
  readonly target?: NotifyTarget
}

const ARTIFACT_RESULT = /^(Created|Updated) artifact "(.*)" \(id ([A-Za-z0-9_-]+), version (\d+)\)/s
const text = (v: unknown): string => (typeof v === 'string' ? v.trim() : '')
const truncate = (v: string, max = 140): string => (v.length > max ? `${v.slice(0, max - 1)}…` : v)
const targetOf = (payload: Record<string, unknown>, extra: Omit<NotifyTarget, 'sessionId'> = {}): NotifyTarget => {
  const sessionId = text(payload.session_id)
  return { ...(sessionId ? { sessionId } : {}), ...extra }
}
const withSessionPrefix = (title: string, detail: string): string =>
  !title || detail.toLowerCase().includes(title.toLowerCase()) ? truncate(detail) : truncate(`${title} — ${detail}`)

function supervisorItem(payload: Record<string, unknown>): Record<string, unknown> {
  const item = payload.kind === 'message' ? payload.message : payload.kind === 'confirmation' ? payload.confirmation : payload.kind === 'inbox' ? payload.item : payload.data
  return item && typeof item === 'object' && !Array.isArray(item) ? item as Record<string, unknown> : {}
}

function friendlyArtifactLabel(artifactId: string, payload: Record<string, unknown>): string {
  const explicit = text(payload.artifact_title)
  if (explicit) return explicit
  const raw = artifactId.startsWith('agy:') ? artifactId.slice(4) : artifactId
  const base = raw.split('/').filter(Boolean).at(-1) || raw
  return base.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').trim() || base
}

/** Unwrap a `session_attention` observer broadcast into its inner event + merged session context. */
export function unwrapAttentionEvent(event: NotifyEvent): NotifyEvent {
  if (event.type !== 'session_attention') return event
  const outer = event.payload ?? {}, innerType = text(outer.event_type), rawInner = outer.payload
  const innerPayload: Record<string, unknown> = rawInner && typeof rawInner === 'object' && !Array.isArray(rawInner)
    ? { ...(rawInner as Record<string, unknown>) } : {}
  if (!text(innerPayload.session_id) && text(outer.session_id)) innerPayload.session_id = text(outer.session_id)
  if (!text(innerPayload.session_title) && text(outer.session_title)) innerPayload.session_title = text(outer.session_title)
  return { type: innerType || event.type, payload: innerPayload }
}

/** The notification a daemon event earns, or null when it should stay quiet. */
export function notificationFor(rawEvent: NotifyEvent): NotifyDecision | null {
  const event = unwrapAttentionEvent(rawEvent), payload = event.payload ?? {}, sessionTitle = text(payload.session_title)
  switch (event.type) {
    case 'turn_end': {
      if (payload.unstarted === true) return null
      const reason = turnOutcomeReason(payload.stop_reason)
      if (payload.cancelled === true || reason === 'aborted') {
        return {
          title: 'Task stopped', kind: 'stopped', target: targetOf(payload),
          body: sessionTitle ? withSessionPrefix(sessionTitle, 'Interrupted before finishing.') : 'The current task was interrupted before it finished.',
        }
      }
      if (reason === 'provider_failed' || reason === 'turn_failed' || payload.failed === true || text(payload.error)) {
        return {
          title: 'Task failed', kind: 'failed', urgent: true, target: targetOf(payload),
          body: withSessionPrefix(sessionTitle, text(payload.error) || 'The current task ended with an error.'),
        }
      }
      if (reason && reason !== 'completed' && reason !== 'objective_verified') {
        return { title: 'Task stopped', body: withSessionPrefix(sessionTitle, turnOutcomeLabel(reason)), kind: 'stopped', target: targetOf(payload) }
      }
      return {
        title: 'Task finished', kind: 'finished', target: targetOf(payload),
        body: sessionTitle ? withSessionPrefix(sessionTitle, 'Completed.') : 'The current task completed.',
      }
    }
    case 'tool_result': {
      if (payload.permitted === false || text(payload.error)) return null
      if (text(payload.name) === 'ArtifactTool') {
        const m = ARTIFACT_RESULT.exec(text(payload.result) || text(payload.return_value))
        if (!m) return null
        const updated = m[1] === 'Updated'
        return {
          title: updated ? 'Artifact updated' : 'New artifact', kind: 'artifact',
          body: truncate(`${m[2]}${updated ? ` (v${m[4]})` : ''} — click to read it`),
          target: targetOf(payload, { panel: 'docs', artifactId: m[3]! }),
        }
      }
      const artifactId = text(payload.artifact_id)
      if (!artifactId) return null
      const updated = /\b(?:edit|update|replace|modify|patch)\b/.test(`${text(payload.name)} ${text(payload.title)}`.toLowerCase())
      return {
        title: updated ? 'Artifact updated' : 'New artifact', kind: 'artifact',
        body: truncate(`${friendlyArtifactLabel(artifactId, payload)} — click to read it`),
        target: targetOf(payload, { panel: 'docs', artifactId }),
      }
    }
    case 'approval_request': {
      if (/^ExitPlanMode(Tool)?$/.test(text(payload.tool_name) || text(payload.name) || text(payload.action))) {
        return {
          title: 'Plan ready', kind: 'attention', urgent: true, target: targetOf(payload),
          body: sessionTitle ? withSessionPrefix(sessionTitle, 'Continue with the plan or refine it.') : 'Continue with the plan or refine it.',
        }
      }
      const description = text(payload.description) || text(payload.title) || text(payload.summary)
        || `${text(payload.name)} ${text(payload.tool_name)}`.trim() || text(payload.action)
      return description ? { title: 'Approval needed', body: withSessionPrefix(sessionTitle, description), kind: 'attention', urgent: true, target: targetOf(payload) } : null
    }
    case 'question_request': {
      if (payload.superagent_review === 'reviewing') return null
      let prompt = ''
      for (const item of Array.isArray(payload.questions) ? payload.questions : []) {
        if (!item || typeof item !== 'object') continue
        const r = item as Record<string, unknown>
        const c = text(r.question) || text(r.prompt) || text(r.label) || text(r.title)
        if (c) { prompt = c; break }
      }
      prompt ||= text(payload.prompt) || text(payload.question) || text(payload.message) || text(payload.title)
      return prompt ? { title: payload.superagent_review === 'needs_user' ? 'Superagent needs your input' : 'Xerxes has a question', body: withSessionPrefix(sessionTitle, prompt), kind: 'attention', urgent: true, target: targetOf(payload) } : null
    }
    case 'superagent_event': {
      const kind = text(payload.kind)
      const data = supervisorItem(payload), target = { panel: 'xerxes' } as const
      // Only the final message is a reply. Idle status, partial steps and user echoes are silent.
      if (kind === 'message') {
        const body = truncate(text(data.text).replace(/\s+/g, ' '))
        if (!body) return null
        if (data.role === 'xerxes') return { title: 'Xerxes replied', body, kind: 'finished', target }
        if (data.role === 'system' && /^XERXES (?:stopped|failed):/i.test(body)) return { title: 'Xerxes stopped', body, kind: 'failed', urgent: true, target }
        if (data.role === 'system' && /^Needs attention\b/.test(body)) return { title: 'Xerxes needs you', body, kind: 'attention', urgent: true, target }
        return null
      }
      if (kind === 'confirmation' && data.state === 'pending' && data.auto !== true) {
        return { title: 'Approval needed', body: 'Review the proposed action in Superagent.', kind: 'attention', urgent: true, target }
      }
      if (kind === 'inbox' && text(data.title)) return { title: 'Superagent inbox', body: truncate(text(data.title)), kind: 'attention', target }
      if (kind === 'inbox_item' || kind === 'decision_needed' || kind === 'alert') {
        const title = text(data.title) || text(payload.title) || 'Superagent needs review'
        const body = text(data.body) || text(data.summary) || text(payload.text) || title
        const sev = text(data.severity || payload.severity).toLowerCase()
        const urgent = kind === 'decision_needed' || kind === 'alert' || sev === 'urgent' || sev === 'high' || sev === 'critical'
        return {
          title: urgent ? 'Superagent — action needed' : 'Superagent inbox',
          body: truncate(title === body ? title : `${title} — ${body}`), target,
          kind: urgent ? 'attention' : 'finished', ...(urgent ? { urgent: true } : {}),
        }
      }
      if (kind === 'done' || kind === 'turn_end') {
        const summary = text(data.summary) || text(data.text) || text(payload.text)
        return summary ? { title: 'Superagent finished', body: truncate(summary), kind: 'finished', target } : null
      }
      return null
    }
    default: return null
  }
}

/** A goal reaching complete or blocked; only a phase change from `previous` counts. */
export function goalPhaseNotification(previous: string | undefined, payload: Record<string, unknown>): NotifyDecision | null {
  const phase = text(payload.goal_phase)
  if (!phase || phase === previous) return null
  const goal = truncate(text(payload.goal) || 'The goal')
  if (phase === 'complete') return { title: 'Goal complete', body: goal, kind: 'finished', target: targetOf(payload) }
  if (phase === 'blocked') return { title: 'Goal blocked — needs you', body: goal, kind: 'attention', urgent: true, target: targetOf(payload) }
  return null
}

/** Deduplication key for suppressing duplicate alerts across retained views on one daemon. */
export function notificationDedupKey(rawEvent: NotifyEvent, decision: NotifyDecision): string {
  const event = unwrapAttentionEvent(rawEvent), payload = event.payload ?? {}
  const sessionId = decision.target?.sessionId ?? text(payload.session_id)
  const requestId = text(payload.request_id) || text(payload.id) || text(payload.tool_call_id)
  const artifactId = decision.target?.artifactId ?? text(payload.artifact_id)
  if (event.type === 'superagent_event') {
    const id = text(supervisorItem(payload).id)
    return `supervisor:${text(payload.kind)}:${id || decision.title + ':' + decision.body}`
  }
  if (event.type === 'turn_end' && sessionId) return `turn_end:${sessionId}:${text(payload.turn_id)}:${decision.kind}`
  if (event.type === 'approval_request' || event.type === 'question_request') return `${event.type}:${sessionId}:${requestId || decision.body}`
  if (event.type === 'tool_result' && artifactId) return `artifact:${sessionId}:${artifactId}:${requestId || decision.title}`
  return `${event.type}:${sessionId}:${decision.title}:${decision.body}`
}

/** The gate around the display: preference first, then event rules. */
export function shouldNotify(
  rawEvent: NotifyEvent, state: { readonly enabled: boolean; readonly anyWindowFocused: boolean }, previousGoalPhase?: string,
): NotifyDecision | null {
  if (!state.enabled) return null
  const event = unwrapAttentionEvent(rawEvent)
  return event.type === 'status_update' ? goalPhaseNotification(previousGoalPhase, event.payload) : notificationFor(event)
}
