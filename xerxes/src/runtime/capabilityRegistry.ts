// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export interface CapabilityGrant { readonly scope: string; readonly action: string; readonly resources?: readonly string[]; readonly hosts?: readonly string[] }
export interface CapabilityManifest { readonly id: string; readonly capabilities: readonly CapabilityGrant[] }
export interface CapabilityDiff {
  readonly added: readonly { readonly pluginId: string; readonly capability: CapabilityGrant }[]
  readonly removed: readonly { readonly pluginId: string; readonly capability: CapabilityGrant }[]
}
interface RegistryState { readonly entries: ReadonlyMap<string, readonly CapabilityGrant[]> }

const GLOB_CACHE = new Map<string, RegExp>()
const MAX_GLOB_CACHE = 256

export class CapabilityRegistry {
  private entries = new Map<string, readonly CapabilityGrant[]>()

  register(manifest: CapabilityManifest): void {
    if (!manifest.id) throw new Error('capability manifest id cannot be empty')
    this.entries.set(manifest.id, [...manifest.capabilities])
  }

  unregister(pluginId: string): void { this.entries.delete(pluginId) }

  isAllowed(pluginId: string, capability: string, target?: string): boolean {
    const [scope, action] = capability.split(':')
    const grants = this.entries.get(pluginId)
    if (!grants) return false
    for (const g of grants) {
      if (g.scope !== scope || g.action !== action) continue
      if (target === undefined) return true
      if (g.resources !== undefined || g.hosts !== undefined) {
        const ok = (g.resources !== undefined && g.resources.some(p => matchPattern(target, p)))
          || (g.hosts !== undefined && g.hosts.some(p => matchPattern(target, p)))
        if (!ok) continue
      }
      return true
    }
    return false
  }

  snapshot(): RegistryState { return { entries: new Map(this.entries) } }
  restore(state: RegistryState): void { this.entries = new Map(state.entries) }

  transaction<T>(operation: (tx: CapabilityRegistry) => T): T {
    const before = this.snapshot()
    let result: T
    try { result = operation(this) } catch (err) { this.restore(before); throw err }
    if (typeof (result as PromiseLike<unknown> | undefined)?.then === 'function') {
      return Promise.resolve(result).catch((err: unknown) => { this.restore(before); throw err }) as T
    }
    return result
  }

  diff(manifests: readonly CapabilityManifest[]): CapabilityDiff {
    const next = new Map<string, readonly CapabilityGrant[]>(manifests.map(m => [m.id, [...m.capabilities]]))
    const added: { readonly pluginId: string; readonly capability: CapabilityGrant }[] = []
    const removed: { readonly pluginId: string; readonly capability: CapabilityGrant }[] = []
    for (const [pluginId, grants] of next) {
      const current = this.entries.get(pluginId) ?? []
      for (const capability of grants) if (!hasEquivalent(current, capability)) added.push({ pluginId, capability })
    }
    for (const [pluginId, grants] of this.entries) {
      const future = next.get(pluginId) ?? []
      for (const capability of grants) if (!hasEquivalent(future, capability)) removed.push({ pluginId, capability })
    }
    return { added, removed }
  }
}

function matchPattern(target: string, pattern: string): boolean {
  if (pattern === '*' || pattern === '**') return true
  if (pattern.endsWith('/**')) { const prefix = pattern.slice(0, -2); return target === prefix.slice(0, -1) || target.startsWith(prefix) }
  if (pattern.endsWith('/*')) { const prefix = pattern.slice(0, -1); return target.startsWith(prefix) && !target.slice(prefix.length).includes('/') }
  if (pattern.includes('*')) {
    let re = GLOB_CACHE.get(pattern)
    if (!re) {
      if (GLOB_CACHE.size >= MAX_GLOB_CACHE) GLOB_CACHE.delete(GLOB_CACHE.keys().next().value!)
      re = new RegExp(`^${pattern.replace(/\*\*/g, '___GLOBSTAR___').replace(/\*/g, '[^/]*').replace(/___GLOBSTAR___/g, '.*')}$`)
      GLOB_CACHE.set(pattern, re)
    }
    return re.test(target)
  }
  return target === pattern
}

const arrEq = (a: readonly string[] | undefined, b: readonly string[] | undefined): boolean =>
  a === undefined ? b === undefined : b !== undefined && a.length === b.length && [...a].sort().join(',') === [...b].sort().join(',')
const hasEquivalent = (grants: readonly CapabilityGrant[], t: CapabilityGrant): boolean =>
  grants.some(g => g.scope === t.scope && g.action === t.action && arrEq(g.resources, t.resources) && arrEq(g.hosts, t.hosts))
