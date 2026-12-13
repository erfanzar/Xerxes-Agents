// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const HUB_HEALTH_ACTIONS = ['status', 'recheck', 'dismiss', 'remind'] as const
export type HubHealthAction = typeof HUB_HEALTH_ACTIONS[number]
export const HUB_HEALTH_CHANNEL_PREFIX = 'hubhealth:'
export const HUB_HEALTH_STATE_EVENT = 'hubhealth:state'

export const HUB_HEALTH_KINDS = ['unknown', 'not_configured', 'online', 'degraded', 'unreachable'] as const
export type HubHealthKind = typeof HUB_HEALTH_KINDS[number]
export const HUB_NOTICE_KINDS = ['not_configured', 'unreachable'] as const
export type HubNoticeKind = typeof HUB_NOTICE_KINDS[number]

export interface HubWorkspaceCounts { readonly total: number; readonly online: number; readonly degraded: number }
export interface HubHealthDismissed { readonly not_configured: boolean; readonly unreachable: boolean }
export interface HubHealthState {
  readonly kind: HubHealthKind; readonly target: string | null; readonly origin: string | null
  readonly detail: string | null; readonly workspaces: HubWorkspaceCounts | null
  readonly checked_at: string | null; readonly dismissed: HubHealthDismissed
}
export type HubHealthFailureCode = 'unknown_action' | 'invalid_request' | 'failed'
export type HubHealthResult = { readonly ok: true; readonly state: HubHealthState } | { readonly ok: false; readonly code: HubHealthFailureCode; readonly message: string }

export const isHubHealthAction = (value: unknown): value is HubHealthAction => typeof value === 'string' && (HUB_HEALTH_ACTIONS as readonly string[]).includes(value)
export const isHubNoticeKind = (value: unknown): value is HubNoticeKind => typeof value === 'string' && (HUB_NOTICE_KINDS as readonly string[]).includes(value)
export const hubNoticeKind = (state: HubHealthState): HubNoticeKind | null =>
  state.kind === 'not_configured' && !state.dismissed.not_configured ? 'not_configured'
  : state.kind === 'unreachable' && !state.dismissed.unreachable ? 'unreachable' : null

const nullableText = (v: unknown, max: number): string | null | undefined => v === null ? null : typeof v === 'string' && v.length <= max ? v : undefined
const count = (v: unknown): number | undefined => typeof v === 'number' && Number.isInteger(v) && v >= 0 && v <= 1_000_000 ? v : undefined

export function asHubWorkspaceCounts(value: unknown): HubWorkspaceCounts | null | undefined {
  if (value === null) return null
  if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined
  const raw = value as Record<string, unknown>, total = count(raw.total), online = count(raw.online), degraded = count(raw.degraded)
  return total === undefined || online === undefined || degraded === undefined ? undefined : { total, online, degraded }
}

export function asHubHealthState(value: unknown): HubHealthState | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined
  const raw = value as Record<string, unknown>
  if (typeof raw.kind !== 'string' || !(HUB_HEALTH_KINDS as readonly string[]).includes(raw.kind)) return undefined
  const target = nullableText(raw.target, 300), origin = nullableText(raw.origin, 300), detail = nullableText(raw.detail, 400), checkedAt = nullableText(raw.checked_at, 64)
  const workspaces = asHubWorkspaceCounts(raw.workspaces)
  if (target === undefined || origin === undefined || detail === undefined || checkedAt === undefined || workspaces === undefined) return undefined
  if (origin !== null && !/^https?:\/\//.test(origin)) return undefined
  if (!raw.dismissed || typeof raw.dismissed !== 'object') return undefined
  const flags = raw.dismissed as Record<string, unknown>
  if (typeof flags.not_configured !== 'boolean' || typeof flags.unreachable !== 'boolean') return undefined
  return { kind: raw.kind as HubHealthKind, target, origin, detail, workspaces, checked_at: checkedAt, dismissed: { not_configured: flags.not_configured, unreachable: flags.unreachable } }
}
