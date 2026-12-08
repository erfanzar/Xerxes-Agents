// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { validateAbilityInput } from '../hub/supervisor/abilities/catalog.js'
import { WorkspaceObservations, type ObservationHosts } from '../hub/supervisor/abilities/observations.js'

function validateFallbackTierA(ability: 'workspace.diff' | 'workspace.artifacts' | 'workspace.glob', fields: Readonly<Record<string, unknown>>): Readonly<Record<string, unknown>> {
  const allowedKeys = ability === 'workspace.diff'
    ? new Set(['scope', 'workspace_id'])
    : ability === 'workspace.artifacts'
      ? new Set(['subpath', 'limit', 'workspace_id'])
      : new Set(['pattern', 'limit', 'workspace_id'])
  const args: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(fields)) {
    if (value === undefined) continue
    if (!allowedKeys.has(key)) throw new Error(`Unknown field ${key}`)
    if (key === 'workspace_id') {
      if (typeof value !== 'string' || [...value].length < 1 || [...value].length > 200) throw new Error('Invalid length for workspace_id')
      continue
    }
    if (key === 'scope') {
      if (value !== 'working' && value !== 'staged' && value !== 'head') throw new Error('Invalid value for scope')
      args.scope = value
      continue
    }
    if (key === 'subpath') {
      if (typeof value !== 'string' || [...value].length < 1 || [...value].length > 4096) throw new Error('Invalid length for subpath')
      args.subpath = value
      continue
    }
    if (key === 'pattern') {
      if (typeof value !== 'string' || [...value].length < 1 || [...value].length > 256) throw new Error('Invalid length for pattern')
      args.pattern = value
      continue
    }
    if (key === 'limit') {
      const maxLimit = ability === 'workspace.glob' ? 200 : 100
      if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 1 || value > maxLimit) throw new Error('Out of range limit')
      args.limit = value
    }
  }
  if (ability === 'workspace.glob' && typeof args.pattern !== 'string') {
    throw new Error('Missing required field pattern')
  }
  return args
}

/** Root is supplied by the daemon's verified project context, never by the model. */
export async function observeWorkspace(root: string, input: Readonly<Record<string, unknown>>, hosts: ObservationHosts = {}, signal?: AbortSignal): Promise<Readonly<Record<string, unknown>>> {
  const { ability, project_dir: _projectDir, session_key: _sessionKey, hub_auth: _hubAuth, ...fields } = input
  if (typeof ability !== 'string') throw new Error('An observation ability is required')
  const checked = validateAbilityInput(ability, { ...fields, workspace_id: 'native' })
  const args: Readonly<Record<string, unknown>> = checked.ok
    ? checked.args
    : checked.error === 'Unknown superagent ability' && (ability === 'workspace.diff' || ability === 'workspace.artifacts' || ability === 'workspace.glob')
      ? validateFallbackTierA(ability, fields)
      : (() => { throw new Error(checked.error) })()
  const observer = new WorkspaceObservations(root, hosts)
  const text = (key: string, fallback = '') => typeof args[key] === 'string' ? args[key] : fallback
  const number = (key: string, fallback: number) => typeof args[key] === 'number' ? args[key] : fallback
  let result: Readonly<Record<string, unknown>>
  switch (ability) {
    case 'workspace.read': result = await observer.read(text('path'), number('offset', 0), number('max_bytes', 12000)); break
    case 'workspace.ls': result = await observer.list(text('path', '.'), number('offset', 0), number('limit', 100)); break
    case 'workspace.grep': result = await observer.search(text('query'), number('offset', 0), number('limit', 50), signal); break
    case 'workspace.glob': {
      const pattern = text('pattern')
      const limit = typeof args.limit === 'number' ? args.limit : undefined
      result = await observer.glob(pattern, limit, signal); break
    }
    case 'workspace.git': {
      const view = text('view')
      if (view !== 'status' && view !== 'log' && view !== 'diff') throw new Error('Invalid git view')
      result = await observer.git(view, signal); break
    }
    case 'workspace.diff': {
      const rawScope = args.scope
      const scope = rawScope === undefined ? 'working' : rawScope
      if (scope !== 'working' && scope !== 'staged' && scope !== 'head') throw new Error('Invalid git diff scope')
      result = await observer.diff(scope, signal); break
    }
    case 'workspace.artifacts': {
      const subpath = typeof args.subpath === 'string' ? args.subpath : undefined
      const limit = typeof args.limit === 'number' ? args.limit : undefined
      result = await observer.artifacts(subpath, limit); break
    }
    case 'machine.health': result = await observer.health(signal, text('view') === 'disk' ? 'disk' : 'all'); break
    case 'github.read': {
      const view = text('view')
      if (view !== 'issues' && view !== 'prs' && view !== 'ci') throw new Error('Invalid GitHub view')
      result = await observer.github(view, signal); break
    }
    case 'ui.screenshot': result = await observer.screenshot(number('width', 1280), signal); break
    default: throw new Error('Only Tier A observation abilities may run on this daemon route')
  }
  const maxBytes = ability === 'ui.screenshot' ? 384 * 1024 : 60 * 1024
  if (Buffer.byteLength(JSON.stringify(result)) > maxBytes) throw new Error('Observation exceeds its byte budget; reduce max_bytes or limit and page the result')
  return result
}
