// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ExecutionRegistry, RegistryEntry } from './executionRegistry.js'

export interface ToolPoolOptions { readonly categories?: readonly string[]; readonly deniedTools?: Iterable<string>; readonly safeOnly?: boolean; readonly tools?: readonly RegistryEntry[] }
export interface AssembleToolPoolOptions { readonly categories?: readonly string[]; readonly denyTools?: Iterable<string>; readonly denyPrefixes?: readonly string[]; readonly safeOnly?: boolean; readonly includeMcp?: boolean }

/** Immutable schema-ready view of tools exposed for one turn or sub-agent. */
export class ToolPool {
  readonly categories: readonly string[]
  readonly deniedTools: ReadonlySet<string>
  readonly safeOnly: boolean
  readonly tools: readonly RegistryEntry[]

  constructor(options: ToolPoolOptions = {}) {
    this.tools = Object.freeze((options.tools ?? []).map(snapshotEntry))
    this.deniedTools = immutableSet(options.deniedTools ?? [])
    this.categories = Object.freeze([...(options.categories ?? [])])
    this.safeOnly = options.safeOnly ?? false
    Object.freeze(this)
  }

  get toolCount(): number { return this.tools.length }
  get toolNames(): readonly string[] { return Object.freeze(this.tools.map(t => t.name)) }
  getTool(name: string): RegistryEntry | undefined { return this.tools.find(t => t.name === name) }
  toSchemas(): ReadonlyArray<Readonly<Record<string, unknown>>> { return Object.freeze(this.tools.map(toolSchema)) }

  asMarkdown(): string {
    const lines = [
      '# Tool Pool', '', `Tools: ${this.toolCount}`, `Safe only: ${this.safeOnly}`,
      `Categories: ${this.categories.join(', ') || 'all'}`, `Denied: ${[...this.deniedTools].sort().join(', ') || 'none'}`, '',
    ]
    for (const t of this.tools) lines.push(`- **${t.name}**${t.safe ? ' [safe]' : ''}${t.category ? ` (${t.category})` : ''} — ${t.description}`)
    return lines.join('\n')
  }
}

/** Build an immutable filtered tool pool from a registry. */
export function assembleToolPool(registry: ExecutionRegistry | null | undefined = undefined, options: AssembleToolPoolOptions = {}): ToolPool {
  if (!registry) return new ToolPool()
  const denied = new Set(options.denyTools ?? []), prefixes = options.denyPrefixes ?? [], categories = options.categories ?? []
  const safeOnly = options.safeOnly ?? false, includeMcp = options.includeMcp ?? true
  let tools = registry.listTools({ safeOnly })
  if (categories.length > 0) tools = tools.filter(t => categories.includes(t.category))
  if (denied.size > 0) tools = tools.filter(t => !denied.has(t.name))
  if (prefixes.length > 0) tools = tools.filter(t => !prefixes.some(p => t.name.startsWith(p)))
  if (!includeMcp) tools = tools.filter(t => !t.sourceHint.toLowerCase().includes('mcp'))
  return new ToolPool({ tools, deniedTools: denied, categories, safeOnly })
}

const toolSchema = (e: RegistryEntry): Readonly<Record<string, unknown>> =>
  e.schema !== undefined && Object.keys(e.schema).length > 0 ? e.schema
    : Object.freeze({ name: e.name, description: e.description || `Execute ${e.name}`, input_schema: Object.freeze({ type: 'object', properties: Object.freeze({}) }) })

const snapshotEntry = (e: RegistryEntry): RegistryEntry => Object.freeze({
  name: e.name, kind: e.kind, description: e.description, handler: e.handler, category: e.category,
  safe: e.safe, sourceHint: e.sourceHint, schema: e.schema === undefined ? undefined : freezeRecord(e.schema),
})

const freezeValue = (v: unknown): unknown =>
  Array.isArray(v) ? Object.freeze(v.map(freezeValue)) : v instanceof Date ? v.toISOString() : v !== null && typeof v === 'object' ? freezeRecord(v as Readonly<Record<string, unknown>>) : v

function freezeRecord(record: Readonly<Record<string, unknown>>): Readonly<Record<string, unknown>> {
  const out: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(record)) out[k] = freezeValue(v)
  return Object.freeze(out)
}

function immutableSet(values: Iterable<string>): ReadonlySet<string> {
  const s = new Set(values)
  const view: ReadonlySet<string> = {
    get size() { return s.size },
    has: v => s.has(v), entries: () => s.entries(), keys: () => s.keys(), values: () => s.values(),
    forEach: (cb, thisArg) => { s.forEach(v => cb.call(thisArg, v, v, view)) },
    [Symbol.iterator]: () => s[Symbol.iterator](),
    union: other => s.union(other), intersection: other => s.intersection(other),
    difference: other => s.difference(other), symmetricDifference: other => s.symmetricDifference(other),
    isSubsetOf: other => s.isSubsetOf(other), isSupersetOf: other => s.isSupersetOf(other), isDisjointFrom: other => s.isDisjointFrom(other),
  }
  return Object.freeze(view)
}
