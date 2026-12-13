// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdirSync, readFileSync, statSync } from 'node:fs'
import { dirname, join } from 'node:path'

import { atomicWriteJsonSync, isMissingFileError } from '../core/atomicFs.js'
import { ValidationError } from '../core/errors.js'
import { isRecord } from '../core/parse.js'
import { xerxesHome } from '../daemon/paths.js'

export const CREATOR_TRACE_METADATA_KEY = 'xerxes_creator_trace_v1'
const DOCUMENT_VERSION = 1
const MAX_PACKAGES = 128, MAX_PARAMETERS = 64, MAX_TEMPLATE_CHARS = 16_384, MAX_RENDERED_CHARS = 65_536, MAX_TRACE_ROWS = 64
const TOOL_NAME = /^[a-z][a-z0-9_-]{1,63}$/, PARAMETER_NAME = /^[A-Za-z_][A-Za-z0-9_]{0,63}$/
const VERSION = /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/, PLACEHOLDER = /{{\s*([A-Za-z_][A-Za-z0-9_]*)\s*}}/g

export interface DeclarativeForgeParameter { readonly name: string; readonly description: string; readonly required: boolean; readonly defaultValue?: string }
export interface DeclarativeForgePackage { readonly name: string; readonly version: string; readonly description: string; readonly parameters: readonly DeclarativeForgeParameter[]; readonly template: string; readonly createdAt: string }
export interface DeclarativeForgeDefinition { readonly name: string; readonly version: string; readonly description: string; readonly parameters?: readonly Readonly<Record<string, unknown>>[]; readonly template: string }
export interface CreatorTraceRow { readonly action: string; readonly name: string; readonly version: string; readonly status: 'error' | 'ok'; readonly detail: string; readonly at: string }
interface ForgeDocument { readonly version: typeof DOCUMENT_VERSION; readonly packages: readonly DeclarativeForgePackage[] }

const statSig = (s: { mtimeMs: number; ctimeMs: number; size: number; ino: number }): string => `${s.mtimeMs}:${s.ctimeMs}:${s.size}:${s.ino}`
const text = (v: unknown): string => (typeof v === 'string' ? v.trim() : '')
const bounded = (v: string, limit: number): string => (v.length <= limit ? v : `${v.slice(0, limit - 1)}…`)
const checkPattern = (v: string, re: RegExp, field: string, msg: string): string => { const c = text(v); if (!re.test(c)) throw new ValidationError(field, msg); return c }
const validName = (v: string): string => checkPattern(v, TOOL_NAME, 'forge.name', 'must be 2-64 lowercase letters, numbers, underscores, or hyphens')
const validVersion = (v: string): string => checkPattern(v, VERSION, 'forge.version', 'must be semantic version x.y.z')

/** Persistent declarative creator-mode store; forged tools only render bounded scalar templates. */
export class DeclarativeToolForge {
  readonly filePath: string
  private cache: { readonly sig: string; readonly doc: ForgeDocument } | undefined

  constructor(filePath = join(xerxesHome(), 'forged-tools.json')) { this.filePath = filePath }

  list(): DeclarativeForgePackage[] {
    return [...this.load().packages].sort((a, b) => a.name.localeCompare(b.name) || compareVersions(b.version, a.version))
  }

  inspect(name: string, version?: string): DeclarativeForgePackage | undefined {
    const cleanName = validName(name), candidates = this.list().filter(p => p.name === cleanName)
    return version ? candidates.find(p => p.version === validVersion(version)) : candidates[0]
  }

  define(input: DeclarativeForgeDefinition): DeclarativeForgePackage {
    const pkg = normalizePackage(input), doc = this.load()
    if (doc.packages.some(p => p.name === pkg.name && p.version === pkg.version)) throw new ValidationError('forge.version', `${pkg.name}@${pkg.version} already exists; forged versions are immutable`)
    if (doc.packages.length >= MAX_PACKAGES) throw new ValidationError('forge.packages', `cannot exceed ${MAX_PACKAGES} versions`)
    this.write({ version: DOCUMENT_VERSION, packages: [...doc.packages, pkg] })
    return pkg
  }

  undefine(name: string, version: string): boolean {
    const cleanName = validName(name), cleanVersion = validVersion(version), doc = this.load()
    const packages = doc.packages.filter(p => !(p.name === cleanName && p.version === cleanVersion))
    if (packages.length === doc.packages.length) return false
    this.write({ version: DOCUMENT_VERSION, packages })
    return true
  }

  run(name: string, version: string | undefined, inputs: Readonly<Record<string, unknown>>): { readonly name: string; readonly version: string; readonly output: string } {
    const pkg = this.inspect(name, version)
    if (!pkg) throw new ValidationError('forge.name', `no forged package named ${name}${version ? `@${version}` : ''}`)
    const declared = new Set(pkg.parameters.map(p => p.name))
    for (const key of Object.keys(inputs)) if (!declared.has(key)) throw new ValidationError(`forge.inputs.${key}`, 'is not a declared parameter')
    const values = new Map<string, string>()
    for (const param of pkg.parameters) {
      const val = Object.hasOwn(inputs, param.name) ? scalarText(inputs[param.name], `forge.inputs.${param.name}`) : param.defaultValue
      if (val === undefined && param.required) throw new ValidationError(`forge.inputs.${param.name}`, 'is required')
      values.set(param.name, val ?? '')
    }
    const output = pkg.template.replace(PLACEHOLDER, (_m, param: string) => values.get(param) ?? '')
    if (output.length > MAX_RENDERED_CHARS) throw new ValidationError('forge.output', `cannot exceed ${MAX_RENDERED_CHARS} characters`)
    return { name: pkg.name, version: pkg.version, output }
  }

  private load(): ForgeDocument {
    let sig: string
    try { sig = statSig(statSync(this.filePath)) } catch (error) {
      if (isMissingFileError(error)) { this.cache = undefined; return { version: DOCUMENT_VERSION, packages: [] } }
      throw error
    }
    if (this.cache?.sig === sig) return this.cache.doc
    const parsed: unknown = JSON.parse(readFileSync(this.filePath, 'utf8'))
    if (!isRecord(parsed)) throw new ValidationError('forge.document', 'must be an object')
    if (parsed.version !== DOCUMENT_VERSION || !Array.isArray(parsed.packages)) throw new ValidationError('forge.document', `must use version ${DOCUMENT_VERSION}`)
    const doc: ForgeDocument = { version: DOCUMENT_VERSION, packages: parsed.packages.map(persistedPackage) }
    this.cache = { sig, doc }
    return doc
  }

  private write(doc: ForgeDocument): void {
    mkdirSync(dirname(this.filePath), { recursive: true, mode: 0o700 })
    atomicWriteJsonSync(this.filePath, doc, { mode: 0o600 })
    try { this.cache = { sig: statSig(statSync(this.filePath)), doc } } catch { this.cache = undefined }
  }
}

export function recordCreatorTrace(metadata: Record<string, unknown>, input: Omit<CreatorTraceRow, 'at'> & { readonly at?: string }): void {
  const rows = creatorTraceValues(metadata)
  rows.push({ action: bounded(input.action, 32), name: bounded(input.name, 64), version: bounded(input.version, 64), status: input.status, detail: bounded(input.detail, 500), at: input.at ?? new Date().toISOString() })
  metadata[CREATOR_TRACE_METADATA_KEY] = rows.slice(-MAX_TRACE_ROWS)
}

export function creatorTraceValues(metadata: Readonly<Record<string, unknown>>): CreatorTraceRow[] {
  const value = metadata[CREATOR_TRACE_METADATA_KEY]
  return Array.isArray(value)
    ? value.slice(-MAX_TRACE_ROWS).flatMap(item =>
      isRecord(item) && (item.status === 'error' || item.status === 'ok')
        ? [{ action: text(item.action), name: text(item.name), version: text(item.version), status: item.status, detail: text(item.detail), at: text(item.at) }]
        : [])
    : []
}

function normalizePackage(input: DeclarativeForgeDefinition): DeclarativeForgePackage {
  const name = validName(input.name), version = validVersion(input.version)
  const description = requiredBoundedText(input.description, 'forge.description', 1_000)
  const template = requiredBoundedText(input.template, 'forge.template', MAX_TEMPLATE_CHARS)
  const rawParams = input.parameters ?? []
  if (rawParams.length > MAX_PARAMETERS) throw new ValidationError('forge.parameters', `cannot exceed ${MAX_PARAMETERS} entries`)
  const names = new Set<string>()
  const parameters = rawParams.map((value, index): DeclarativeForgeParameter => {
    const paramName = checkPattern(text(value.name), PARAMETER_NAME, `forge.parameters.${index}.name`, 'must be a safe identifier')
    if (names.has(paramName)) throw new ValidationError(`forge.parameters.${paramName}`, 'is duplicated')
    names.add(paramName)
    const defaultValue = value.default === undefined ? undefined : scalarText(value.default, `forge.parameters.${index}.default`)
    return { name: paramName, description: bounded(text(value.description), 500), required: value.required === true, ...(defaultValue === undefined ? {} : { defaultValue }) }
  })
  for (const match of template.matchAll(PLACEHOLDER)) {
    const param = match[1] ?? ''
    if (!names.has(param)) throw new ValidationError('forge.template', `references undeclared parameter ${param}`)
  }
  return { name, version, description, parameters, template, createdAt: new Date().toISOString() }
}

function persistedPackage(value: unknown, index: number): DeclarativeForgePackage {
  if (!isRecord(value)) throw new ValidationError(`forge.packages.${index}`, 'must be an object')
  const parameters = Array.isArray(value.parameters)
    ? value.parameters.map(p => (isRecord(p) ? { name: p.name, description: p.description, required: p.required, ...(p.defaultValue === undefined ? {} : { default: p.defaultValue }) } : {}))
    : []
  const normalized = normalizePackage({ name: text(value.name), version: text(value.version), description: text(value.description), template: text(value.template), parameters })
  return { ...normalized, createdAt: text(value.createdAt) || normalized.createdAt }
}

function requiredBoundedText(value: unknown, field: string, max: number): string {
  const clean = text(value)
  if (!clean) throw new ValidationError(field, 'must not be empty')
  if (clean.length > max) throw new ValidationError(field, `cannot exceed ${max} characters`)
  return clean
}

function scalarText(value: unknown, field: string): string {
  if (typeof value === 'string') return value
  if ((typeof value === 'number' && Number.isFinite(value)) || typeof value === 'boolean' || value === null) return String(value)
  throw new ValidationError(field, 'must be a string, finite number, boolean, or null')
}

function compareVersions(left: string, right: string): number {
  const split = (v: string): [string, string | undefined] => { const i = v.indexOf('-'); return i < 0 ? [v, undefined] : [v.slice(0, i), v.slice(i + 1)] }
  const [lCore, lPre] = split(left), [rCore, rPre] = split(right)
  const a = lCore.split('.').map(Number), b = rCore.split('.').map(Number)
  for (let i = 0; i < 3; i += 1) { const d = (a[i] ?? 0) - (b[i] ?? 0); if (d !== 0) return d }
  if (lPre === rPre) return 0
  if (lPre === undefined || rPre === undefined) return lPre === undefined ? 1 : -1
  const lp = lPre.split('.'), rp = rPre.split('.')
  for (let i = 0; i < Math.max(lp.length, rp.length); i += 1) {
    const l = lp[i], r = rp[i]
    if (l === undefined || r === undefined) return l === undefined ? -1 : 1
    if (l === r) continue
    const ln = /^\d+$/.test(l), rn = /^\d+$/.test(r)
    return ln && rn ? Number(l) - Number(r) : ln !== rn ? (ln ? -1 : 1) : (l < r ? -1 : 1)
  }
  return 0
}
