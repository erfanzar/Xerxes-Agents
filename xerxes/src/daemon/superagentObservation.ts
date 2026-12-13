// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { validateAbilityInput } from '../hub/supervisor/abilities/catalog.js'
import { WorkspaceObservations, type ObservationHosts } from '../hub/supervisor/abilities/observations.js'

const FALLBACK_KEYS = {
  'workspace.diff': new Set(['scope', 'workspace_id']),
  'workspace.artifacts': new Set(['subpath', 'limit', 'workspace_id']),
  'workspace.glob': new Set(['pattern', 'limit', 'workspace_id']),
} as const
const STRING_LIMITS: Readonly<Record<string, number>> = { workspace_id: 200, subpath: 4096, pattern: 256 }

function validateFallbackTierA(ability: keyof typeof FALLBACK_KEYS, fields: Readonly<Record<string, unknown>>): Readonly<Record<string, unknown>> {
  const allowed = FALLBACK_KEYS[ability], args: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(fields)) {
    if (value === undefined) continue
    if (!allowed.has(key)) throw new Error(`Unknown field ${key}`)
    const strMax = STRING_LIMITS[key]
    if (strMax !== undefined) {
      if (typeof value !== 'string' || [...value].length < 1 || [...value].length > strMax) throw new Error(`Invalid length for ${key}`)
      if (key !== 'workspace_id') args[key] = value
    } else if (key === 'scope') {
      if (value !== 'working' && value !== 'staged' && value !== 'head') throw new Error('Invalid value for scope')
      args.scope = value
    } else if (key === 'limit') {
      const maxLimit = ability === 'workspace.glob' ? 200 : 100
      if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 1 || value > maxLimit) throw new Error('Out of range limit')
      args.limit = value
    }
  }
  if (ability === 'workspace.glob' && typeof args.pattern !== 'string') throw new Error('Missing required field pattern')
  return args
}

/** Root is supplied by the daemon's verified project context, never by the model. */
export async function observeWorkspace(root: string, input: Readonly<Record<string, unknown>>, hosts: ObservationHosts = {}, signal?: AbortSignal): Promise<Readonly<Record<string, unknown>>> {
  const { ability, project_dir: _p, session_key: _s, hub_auth: _h, ...fields } = input
  if (typeof ability !== 'string') throw new Error('An observation ability is required')
  const checked = validateAbilityInput(ability, { ...fields, workspace_id: 'native' })
  const args: Readonly<Record<string, unknown>> = checked.ok
    ? checked.args
    : checked.error === 'Unknown superagent ability' && ability in FALLBACK_KEYS
      ? validateFallbackTierA(ability as keyof typeof FALLBACK_KEYS, fields)
      : (() => { throw new Error(checked.error) })()
  const observer = new WorkspaceObservations(root, hosts)
  const text = (k: string, fb = '') => (typeof args[k] === 'string' ? args[k] : fb)
  const num = (k: string, fb: number) => (typeof args[k] === 'number' ? args[k] : fb)
  const optNum = (k: string) => (typeof args[k] === 'number' ? args[k] : undefined)
  const oneOf = <T extends string>(v: unknown, vals: readonly T[], err: string): T => { if (vals.includes(v as T)) return v as T; throw new Error(err) }
  let result: Readonly<Record<string, unknown>>
  switch (ability) {
    case 'workspace.read': result = await observer.read(text('path'), num('offset', 0), num('max_bytes', 12000)); break
    case 'workspace.ls': result = await observer.list(text('path', '.'), num('offset', 0), num('limit', 100)); break
    case 'workspace.grep': result = await observer.search(text('query'), num('offset', 0), num('limit', 50), signal); break
    case 'workspace.glob': result = await observer.glob(text('pattern'), optNum('limit'), signal); break
    case 'workspace.git': result = await observer.git(oneOf(text('view'), ['status', 'log', 'diff'] as const, 'Invalid git view'), signal); break
    case 'workspace.diff': result = await observer.diff(oneOf(args.scope ?? 'working', ['working', 'staged', 'head'] as const, 'Invalid git diff scope'), signal); break
    case 'workspace.artifacts': result = await observer.artifacts(typeof args.subpath === 'string' ? args.subpath : undefined, optNum('limit')); break
    case 'machine.health': result = await observer.health(signal, text('view') === 'disk' ? 'disk' : 'all'); break
    case 'github.read': result = await observer.github(oneOf(text('view'), ['issues', 'prs', 'ci'] as const, 'Invalid GitHub view'), signal); break
    case 'ui.screenshot': result = await observer.screenshot(num('width', 1280), signal); break
    default: throw new Error('Only Tier A observation abilities may run on this daemon route')
  }
  const maxBytes = ability === 'ui.screenshot' ? 384 * 1024 : 60 * 1024
  if (Buffer.byteLength(JSON.stringify(result)) > maxBytes) throw new Error('Observation exceeds its byte budget; reduce max_bytes or limit and page the result')
  return result
}
