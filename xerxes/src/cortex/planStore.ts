// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { chmod, mkdir, readdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { ValidationError } from '../core/errors.js'
import { xerxesHome } from '../daemon/paths.js'
import { externalInputRefs, parseHybridPlan, rebindHybridPlan, validateHybridPlan, type HybridPlan, type HybridRef } from './hybridPlan.js'

export const PLAN_ID_PATTERN = /^[a-z0-9-]{1,64}$/
const MAX_NAME = 200

export interface PlanStoreOptions { readonly dir?: string; readonly now?: () => Date }
export interface SavePlanOptions { readonly reviewed: boolean; readonly name?: string }
export interface StoredPlan { readonly id: string; readonly name?: string; readonly reviewed: boolean; readonly savedAt: string; readonly plan: HybridPlan }
export interface PlanSummary { readonly id: string; readonly name?: string; readonly objective: string; readonly reviewed: boolean; readonly savedAt: string; readonly steps: number }
export type RerunErrorCode = 'not_found' | 'not_reviewed' | 'missing_input' | 'unknown_input' | 'invalid'
export type RerunResult =
  | { readonly ok: true; readonly plan: HybridPlan; readonly rebound: Readonly<Record<string, string>> }
  | { readonly ok: false; readonly code: RerunErrorCode; readonly error: string; readonly refs?: readonly string[] }

const isMissing = (e: unknown): boolean => typeof e === 'object' && e !== null && 'code' in e && e.code === 'ENOENT'

function assertPlanId(id: string): void {
  if (typeof id !== 'string' || !PLAN_ID_PATTERN.test(id)) throw new ValidationError('id', 'plan id must match [a-z0-9-]{1,64}', id)
}

function parseRecord(raw: unknown, expectedId: string): StoredPlan {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new ValidationError('record', 'must be an object')
  const r = raw as Record<string, unknown>
  if (r.version !== 1) throw new ValidationError('record.version', 'unsupported plan file version', r.version)
  if (r.id !== expectedId) throw new ValidationError('record.id', 'does not match the file name', r.id)
  if (typeof r.reviewed !== 'boolean') throw new ValidationError('record.reviewed', 'must be true or false', r.reviewed)
  if (typeof r.savedAt !== 'string' || Number.isNaN(Date.parse(r.savedAt))) throw new ValidationError('record.savedAt', 'must be an ISO timestamp', r.savedAt)
  if (r.name !== undefined && (typeof r.name !== 'string' || r.name.length > MAX_NAME)) {
    throw new ValidationError('record.name', `must be a string of at most ${MAX_NAME} characters`, r.name)
  }
  return { id: expectedId, reviewed: r.reviewed, savedAt: r.savedAt, plan: parseHybridPlan(r.plan), ...(typeof r.name === 'string' ? { name: r.name } : {}) }
}

/** Durable store for reviewed hybrid plans (`<dir>/<id>.json`, mode 0600, dir 0700). */
export class PlanStore {
  readonly dir: string
  private readonly now: () => Date

  constructor(options: PlanStoreOptions = {}) {
    this.dir = options.dir ?? join(xerxesHome(), 'plans')
    this.now = options.now ?? (() => new Date())
  }

  private pathFor(id: string): string {
    assertPlanId(id)
    return join(this.dir, `${id}.json`)
  }

  async save(plan: HybridPlan, options: SavePlanOptions): Promise<StoredPlan> {
    const validated = parseHybridPlan(JSON.parse(JSON.stringify(plan)))
    assertPlanId(validated.id)
    if (typeof options.reviewed !== 'boolean') throw new ValidationError('reviewed', 'must be true or false', options.reviewed)
    const name = options.name?.trim()
    if (name !== undefined && (name.length === 0 || name.length > MAX_NAME)) throw new ValidationError('name', `must be 1-${MAX_NAME} characters`, options.name)
    const stored: StoredPlan = { id: validated.id, reviewed: options.reviewed, savedAt: this.now().toISOString(), plan: validated, ...(name !== undefined ? { name } : {}) }
    await mkdir(this.dir, { recursive: true, mode: 0o700 })
    await chmod(this.dir, 0o700)
    const path = this.pathFor(stored.id)
    const temporary = `${path}.${process.pid}.${Date.now()}.tmp`
    const body = { version: 1, id: stored.id, ...(stored.name !== undefined ? { name: stored.name } : {}), reviewed: stored.reviewed, savedAt: stored.savedAt, plan: stored.plan }
    try {
      await writeFile(temporary, `${JSON.stringify(body, null, 2)}\n`, { mode: 0o600 })
      await chmod(temporary, 0o600)
      await rename(temporary, path)
    } catch (error) { await rm(temporary, { force: true }); throw error }
    return stored
  }

  async load(id: string): Promise<StoredPlan | undefined> {
    let text: string
    try { text = await readFile(this.pathFor(id), 'utf8') }
    catch (error) { if (isMissing(error)) return undefined; throw error }
    let raw: unknown
    try { raw = JSON.parse(text) }
    catch (error) { throw new ValidationError('record', `plan file ${id} is not valid JSON: ${error instanceof Error ? error.message : String(error)}`) }
    return parseRecord(raw, id)
  }

  private async scan(): Promise<{ readonly plans: StoredPlan[]; readonly invalid: { readonly id: string; readonly error: string }[] }> {
    let names: string[]
    try { names = await readdir(this.dir) }
    catch (error) { if (isMissing(error)) return { plans: [], invalid: [] }; throw error }
    const plans: StoredPlan[] = [], invalid: { id: string; error: string }[] = []
    for (const name of names.sort()) {
      if (!name.endsWith('.json')) continue
      const id = name.slice(0, -5)
      try {
        const stored = await this.load(id)
        if (stored) plans.push(stored)
      } catch (error) {
        if (!(error instanceof ValidationError)) throw error
        invalid.push({ id, error: error.message })
      }
    }
    return { plans, invalid }
  }

  async list(): Promise<PlanSummary[]> {
    return (await this.scan()).plans.map(s => ({
      id: s.id, objective: s.plan.objective, reviewed: s.reviewed, savedAt: s.savedAt,
      steps: s.plan.steps.length, ...(s.name !== undefined ? { name: s.name } : {}),
    }))
  }

  async listInvalid(): Promise<{ readonly id: string; readonly error: string }[]> { return (await this.scan()).invalid }

  async remove(id: string): Promise<boolean> {
    try { await rm(this.pathFor(id)); return true }
    catch (error) { if (isMissing(error)) return false; throw error }
  }

  async prepareRerun(id: string, newInputs: Readonly<Record<string, string>>): Promise<RerunResult> {
    let stored: StoredPlan | undefined
    try { stored = await this.load(id) }
    catch (error) { if (error instanceof ValidationError) return { ok: false, code: 'invalid', error: error.message }; throw error }
    if (!stored) return { ok: false, code: 'not_found', error: `No saved plan ${id}` }
    if (!stored.reviewed) return { ok: false, code: 'not_reviewed', error: `Plan ${id} has not been reviewed; review it before re-running.` }
    const required = externalInputRefs(stored.plan)
    const missing = [...required.keys()].filter(ref => !Object.hasOwn(newInputs, ref))
    if (missing.length) return { ok: false, code: 'missing_input', error: `Missing input(s): ${missing.join(', ')}`, refs: missing }
    const unknown = Object.keys(newInputs).filter(ref => !required.has(ref))
    if (unknown.length) return { ok: false, code: 'unknown_input', error: `Plan ${id} has no input(s): ${unknown.join(', ')}`, refs: unknown }
    const bindings = new Map<string, HybridRef>()
    const rebound: Record<string, string> = {}
    for (const [ref, sensitivity] of required) {
      const replacement = newInputs[ref]
      if (typeof replacement !== 'string' || !replacement.trim()) return { ok: false, code: 'invalid', error: `Input ${ref} needs a non-empty replacement` }
      bindings.set(ref, { ref: replacement, sensitivity })
      rebound[ref] = replacement
    }
    const plan = rebindHybridPlan(stored.plan, bindings)
    const verdict = validateHybridPlan(plan, 'hybrid')
    return verdict.ok ? { ok: true, plan, rebound } : { ok: false, code: 'invalid', error: verdict.errors.join('; ') }
  }
}
