// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const HUB_SCOPES = [
  'session.read', 'usage.read', 'presence.read', 'session.steer', 'session.submit', 'session.cancel',
  'session.configure', 'goal.write', 'permission.respond', 'question.respond', 'grants.manage',
  'approvals.manage', 'devices.manage', 'supervisor.model', 'question.delegated', 'lessons.sync', 'permission.delegated',
] as const
export type HubScope = (typeof HUB_SCOPES)[number]

export const HUMAN_ONLY_SCOPES: ReadonlySet<HubScope> = new Set<HubScope>([
  'permission.respond', 'question.respond', 'grants.manage', 'approvals.manage', 'devices.manage',
])

export const HUB_ROLES = ['viewer', 'steer', 'operator', 'owner'] as const
export type HubRole = (typeof HUB_ROLES)[number]

const VIEWER: readonly HubScope[] = ['session.read', 'usage.read', 'presence.read']
const STEER: readonly HubScope[] = [...VIEWER, 'session.steer']
const OPERATOR: readonly HubScope[] = [
  ...STEER, 'session.submit', 'session.cancel', 'session.configure', 'goal.write', 'permission.respond', 'question.respond',
]
const OWNER: readonly HubScope[] = [
  ...OPERATOR, 'grants.manage', 'approvals.manage', 'devices.manage', 'supervisor.model', 'question.delegated', 'lessons.sync', 'permission.delegated',
]

export const ROLE_SCOPES: Readonly<Record<HubRole, ReadonlySet<HubScope>>> = Object.freeze({
  viewer: new Set(VIEWER), steer: new Set(STEER), operator: new Set(OPERATOR), owner: new Set(OWNER),
})

export const AGENT_SCOPE_CEILING: ReadonlySet<HubScope> = new Set<HubScope>([
  'session.read', 'usage.read', 'session.steer', 'session.submit', 'session.cancel',
  'session.configure', 'goal.write', 'supervisor.model', 'question.delegated', 'lessons.sync', 'permission.delegated',
])

export type HubPrincipal =
  | { readonly kind: 'user'; readonly id: string; readonly displayName: string; readonly deviceId: string; readonly deviceScopeCeiling?: ReadonlySet<HubScope>; readonly hubOwner: boolean }
  | { readonly kind: 'agent'; readonly id: string; readonly displayName: string; readonly onBehalfOf?: string }

export type GrantResource =
  | { readonly type: 'hub' }
  | { readonly type: 'workspace'; readonly workspaceId: string }
  | { readonly type: 'session'; readonly workspaceId: string; readonly sessionId: string }

export interface HubGrant {
  readonly principalId: string
  readonly resource: GrantResource
  readonly effect: 'allow' | 'deny'
  readonly role?: HubRole
  readonly scopes?: readonly HubScope[]
  readonly expiresAt?: string
}

export interface AccessTarget { readonly workspaceId: string; readonly sessionId?: string }

const SCOPE_SET: ReadonlySet<string> = new Set(HUB_SCOPES)
const ROLE_SET: ReadonlySet<string> = new Set(HUB_ROLES)

export const isHubScope = (value: unknown): value is HubScope => typeof value === 'string' && SCOPE_SET.has(value)
export const isHubRole = (value: unknown): value is HubRole => typeof value === 'string' && ROLE_SET.has(value)

function grantApplies(grant: HubGrant, target: AccessTarget, now: number): boolean {
  if (grant.expiresAt !== undefined) {
    const expires = Date.parse(grant.expiresAt)
    if (!Number.isFinite(expires) || expires <= now) return false
  }
  const r = grant.resource
  if (r.type === 'hub') return true
  if (r.type === 'workspace') return r.workspaceId === target.workspaceId
  return r.workspaceId === target.workspaceId && target.sessionId !== undefined && r.sessionId === target.sessionId
}

export function effectiveScopes(
  principal: HubPrincipal,
  grants: readonly HubGrant[],
  target: AccessTarget,
  now: number = Date.now(),
): ReadonlySet<HubScope> {
  const allowed = new Set<HubScope>(principal.kind === 'user' && principal.hubOwner ? HUB_SCOPES : [])
  const denied = new Set<HubScope>()
  for (const grant of grants) {
    if (grant.principalId !== principal.id || !grantApplies(grant, target, now)) continue
    const into = grant.effect === 'deny' ? denied : allowed
    if (grant.role) for (const s of ROLE_SCOPES[grant.role]) into.add(s)
    for (const s of grant.scopes ?? []) into.add(s)
  }
  for (const s of denied) allowed.delete(s)
  const ceiling = principal.kind === 'agent' ? AGENT_SCOPE_CEILING : principal.deviceScopeCeiling
  if (ceiling) for (const s of allowed) if (!ceiling.has(s)) allowed.delete(s)
  return allowed
}

export function hasScope(
  principal: HubPrincipal,
  grants: readonly HubGrant[],
  target: AccessTarget,
  scope: HubScope,
  now: number = Date.now(),
): boolean {
  if (principal.kind === 'agent' && HUMAN_ONLY_SCOPES.has(scope)) return false
  return effectiveScopes(principal, grants, target, now).has(scope)
}

export function canSeeWorkspace(principal: HubPrincipal, grants: readonly HubGrant[], workspaceId: string, now: number = Date.now()): boolean {
  return (principal.kind === 'user' && principal.hubOwner) || effectiveScopes(principal, grants, { workspaceId }, now).has('session.read')
}

export function grantedSessionIds(principal: HubPrincipal, grants: readonly HubGrant[], workspaceId: string, now: number = Date.now()): string[] {
  const ids = new Set<string>()
  for (const g of grants) {
    if (g.principalId !== principal.id || g.effect !== 'allow' || g.resource.type !== 'session' || g.resource.workspaceId !== workspaceId) continue
    const target = { workspaceId, sessionId: g.resource.sessionId }
    if (grantApplies(g, target, now) && hasScope(principal, grants, target, 'session.read', now)) ids.add(g.resource.sessionId)
  }
  return [...ids].sort()
}

export function parseGrant(value: unknown): HubGrant {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) throw new Error('grant must be an object')
  const r = value as Record<string, unknown>
  if (typeof r.principalId !== 'string' || !r.principalId) throw new Error('grant.principalId is required')
  if (r.effect !== 'allow' && r.effect !== 'deny') throw new Error('grant.effect must be allow or deny')
  const resource = parseResource(r.resource)
  if (r.role !== undefined && !isHubRole(r.role)) throw new Error(`grant.role ${JSON.stringify(r.role)} is not a known role`)
  let scopes: HubScope[] | undefined
  if (r.scopes !== undefined) {
    if (!Array.isArray(r.scopes)) throw new Error('grant.scopes must be an array')
    scopes = r.scopes.map(s => { if (!isHubScope(s)) throw new Error(`grant scope ${JSON.stringify(s)} is not known`); return s })
  }
  if (r.role === undefined && (!scopes || !scopes.length)) throw new Error('grant needs a role or at least one scope')
  if (r.expiresAt !== undefined && (typeof r.expiresAt !== 'string' || !Number.isFinite(Date.parse(r.expiresAt)))) {
    throw new Error('grant.expiresAt must be an ISO timestamp')
  }
  return {
    principalId: r.principalId, effect: r.effect, resource,
    ...(r.role === undefined ? {} : { role: r.role }),
    ...(scopes === undefined ? {} : { scopes }),
    ...(r.expiresAt === undefined ? {} : { expiresAt: r.expiresAt as string }),
  }
}

function parseResource(value: unknown): GrantResource {
  if (typeof value !== 'object' || value === null) throw new Error('grant.resource is required')
  const r = value as Record<string, unknown>
  if (r.type === 'hub') return { type: 'hub' }
  if (typeof r.workspaceId !== 'string' || !r.workspaceId) throw new Error('grant.resource.workspaceId is required')
  if (r.type === 'workspace') return { type: 'workspace', workspaceId: r.workspaceId }
  if (r.type === 'session') {
    if (typeof r.sessionId !== 'string' || !r.sessionId) throw new Error('grant.resource.sessionId is required')
    return { type: 'session', workspaceId: r.workspaceId, sessionId: r.sessionId }
  }
  throw new Error('grant.resource.type must be hub, workspace or session')
}
