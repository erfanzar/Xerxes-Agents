// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from './shared.js'

export type ContextControlScope = 'global' | 'project'
export interface ContextControlPin { readonly scope: ContextControlScope; readonly path: string; readonly content: string }
export interface ContextControlExclusion { readonly scope: ContextControlScope; readonly path: string }
export interface ContextControls {
  readonly version: 1; readonly revision: number
  readonly pins: readonly ContextControlPin[]; readonly excluded: readonly ContextControlExclusion[]
}

const MAX_PINS = 16
const MAX_PIN_BYTES = 8_000
const MAX_TOTAL_PIN_BYTES = 32_000
const MAX_EXCLUSIONS = 128
const utf8Bytes = (v: string): number => Buffer.byteLength(v, 'utf8')
const invalid = (label: string, detail: string): Error => new Error(`Invalid ${label}: ${detail}`)
const samePath = (a: ContextControlExclusion, b: ContextControlExclusion): boolean => a.scope === b.scope && a.path === b.path

export function readContextControls(metadata: Readonly<Record<string, unknown>>): ContextControls {
  return Object.hasOwn(metadata, 'context_controls') ? parseControls(metadata.context_controls, 'metadata.context_controls') : makeControls(0, [], [])
}

export function updateContextControls(current: ContextControls, patch: Readonly<Record<string, unknown>>): ContextControls {
  const base = parseControls(current, 'current context controls')
  if (!isRecord(patch)) throw invalid('context control patch', 'must be an object')
  const action = patch.action
  if (action !== 'pin' && action !== 'unpin' && action !== 'exclude' && action !== 'include') {
    throw invalid('context control patch.action', 'must be pin, unpin, exclude, or include')
  }
  assertKnownKeys(patch, action === 'pin' ? ['action', 'revision', 'scope', 'path', 'content'] : ['action', 'revision', 'scope', 'path'], 'context control patch')
  const revision = parseRevision(patch.revision, 'context control patch.revision')
  const scope = parseScope(patch.scope, 'context control patch.scope')
  const path = normalizePath(patch.path, 'context control patch.path')
  let content: string | undefined
  if (action === 'pin') {
    if (typeof patch.content !== 'string') throw invalid('context control patch.content', 'must be a string')
    if (utf8Bytes(patch.content) > MAX_PIN_BYTES) throw new Error(`context control patch.content exceeds the ${MAX_PIN_BYTES}-byte limit`)
    content = patch.content
  }
  if (revision !== base.revision) throw new Error(`Context controls revision mismatch: expected ${base.revision}, received ${revision}`)
  if (base.revision >= Number.MAX_SAFE_INTEGER) throw new Error('Context controls revision cannot be incremented safely')

  const pins = base.pins.map(p => ({ ...p }))
  const excluded = base.excluded.map(e => ({ ...e }))
  const target = { scope, path }
  const pinIdx = pins.findIndex(p => samePath(p, target))
  const exIdx = excluded.findIndex(e => samePath(e, target))

  if (action === 'pin') {
    const repl: ContextControlPin = { scope, path, content: content! }
    if (pinIdx === -1) pins.push(repl); else pins[pinIdx] = repl
    if (exIdx !== -1) excluded.splice(exIdx, 1)
  } else if (action === 'unpin') { if (pinIdx !== -1) pins.splice(pinIdx, 1) }
  else if (action === 'exclude') { if (pinIdx !== -1) pins.splice(pinIdx, 1); if (exIdx === -1) excluded.push(target) }
  else if (exIdx !== -1) excluded.splice(exIdx, 1)

  validateLimits(pins, excluded, 'updated context controls')
  return makeControls(base.revision + 1, pins, excluded)
}

function parseControls(value: unknown, label: string): ContextControls {
  if (!isRecord(value)) throw invalid(label, 'must be an object')
  assertKnownKeys(value, ['version', 'revision', 'pins', 'excluded'], label)
  if (value.version !== 1) throw invalid(`${label}.version`, 'must be 1')
  const revision = parseRevision(value.revision, `${label}.revision`)
  if (!Array.isArray(value.pins)) throw invalid(`${label}.pins`, 'must be an array')
  if (!Array.isArray(value.excluded)) throw invalid(`${label}.excluded`, 'must be an array')
  const pins = value.pins.map((e, i) => parseEntry(e, `${label}.pins[${i}]`, true) as ContextControlPin)
  const excluded = value.excluded.map((e, i) => parseEntry(e, `${label}.excluded[${i}]`, false))
  validateUnique(pins, `${label}.pins`)
  validateUnique(excluded, `${label}.excluded`)
  if (pins.some(p => excluded.some(e => samePath(p, e)))) throw invalid(label, 'cannot contain both a pin and exclusion for the same scope/path')
  validateLimits(pins, excluded, label)
  return makeControls(revision, pins, excluded)
}

function parseEntry(value: unknown, label: string, withContent: boolean): ContextControlPin | ContextControlExclusion {
  if (!isRecord(value)) throw invalid(label, 'must be an object')
  assertKnownKeys(value, withContent ? ['scope', 'path', 'content'] : ['scope', 'path'], label)
  const scope = parseScope(value.scope, `${label}.scope`)
  const path = normalizePath(value.path, `${label}.path`)
  if (!withContent) return { scope, path }
  if (typeof value.content !== 'string') throw invalid(`${label}.content`, 'must be a string')
  return { scope, path, content: value.content }
}

function parseRevision(v: unknown, label: string): number {
  if (typeof v !== 'number' || !Number.isSafeInteger(v) || v < 0) throw invalid(label, 'must be a non-negative safe integer')
  return v
}

function parseScope(v: unknown, label: string): ContextControlScope {
  if (v === 'global' || v === 'project') return v
  throw invalid(label, 'must be global or project')
}

function normalizePath(v: unknown, label: string): string {
  if (typeof v !== 'string' || !v.length || utf8Bytes(v) > 1024) throw invalid(label, 'must be a non-empty relative .md path of at most 1024 UTF-8 bytes')
  if (/[\\\u0000-\u001f\u007f-\u009f]/u.test(v)) throw invalid(label, 'must not contain backslashes or control characters')
  if (v.startsWith('/') || /^[A-Za-z]:/.test(v)) throw invalid(label, 'must be relative')
  if (!v.endsWith('.md')) throw invalid(label, 'must end with .md')
  if (v.split('/').some(s => !s || s === '.' || s === '..')) throw invalid(label, 'must be normalized and must not traverse directories')
  return v
}

function validateLimits(pins: readonly ContextControlPin[], excluded: readonly ContextControlExclusion[], label: string): void {
  if (pins.length > MAX_PINS) throw new Error(`${label} exceeds the ${MAX_PINS}-pin limit`)
  if (excluded.length > MAX_EXCLUSIONS) throw new Error(`${label} exceeds the ${MAX_EXCLUSIONS}-exclusion limit`)
  let total = 0
  for (const pin of pins) {
    const b = utf8Bytes(pin.content)
    if (b > MAX_PIN_BYTES) throw new Error(`${label} contains a pin exceeding the ${MAX_PIN_BYTES}-byte limit`)
    total += b
  }
  if (total > MAX_TOTAL_PIN_BYTES) throw new Error(`${label} exceeds the ${MAX_TOTAL_PIN_BYTES}-byte total pin limit`)
}

function validateUnique(entries: readonly ContextControlExclusion[], label: string): void {
  const seen = new Set<string>()
  for (const e of entries) {
    const k = `${e.scope}\u0000${e.path}`
    if (seen.has(k)) throw invalid(label, `contains duplicate ${e.scope}:${e.path}`)
    seen.add(k)
  }
}

const makeControls = (revision: number, pins: readonly ContextControlPin[], excluded: readonly ContextControlExclusion[]): ContextControls =>
  Object.freeze({ version: 1 as const, revision, pins: Object.freeze(pins.map(p => Object.freeze({ ...p }))), excluded: Object.freeze(excluded.map(e => Object.freeze({ ...e }))) })

function assertKnownKeys(value: Readonly<Record<string, unknown>>, keys: readonly string[], label: string): void {
  for (const k of Object.keys(value)) if (!keys.includes(k)) throw invalid(label, `contains unknown field ${JSON.stringify(k)}`)
}
