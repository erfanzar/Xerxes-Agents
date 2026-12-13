// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { nonNegativeInteger } from '../../core/parse.js'
import type { SkillCandidate } from './model.js'

export interface SkillCatalogEntry {
  readonly instructions: string
  readonly metadata: { readonly description: string; readonly name: string; readonly requiredTools: readonly string[]; readonly tags: readonly string[]; readonly version: string }
}
export interface SkillCatalogPort { all(): readonly SkillCatalogEntry[] }
export interface SkillAuthoringConfigOptions {
  readonly enabled?: boolean; readonly maxRetriesAllowed?: number; readonly minToolCalls?: number
  readonly minUniqueTools?: number; readonly requireSuccess?: boolean; readonly skipIfSkillSignatureExists?: boolean
}
export interface SkillAuthoringDecision { readonly eligible: boolean; readonly reason: string; readonly terminalFailureIndexes: readonly number[] }
export interface SkillAuthoringTriggerOptions { readonly catalog?: SkillCatalogPort; readonly config?: SkillAuthoringConfig | SkillAuthoringConfigOptions }

export class SkillAuthoringConfig {
  readonly enabled: boolean; readonly maxRetriesAllowed: number; readonly minToolCalls: number
  readonly minUniqueTools: number; readonly requireSuccess: boolean; readonly skipIfSkillSignatureExists: boolean

  constructor(options: SkillAuthoringConfigOptions = {}) {
    this.enabled = options.enabled ?? true
    this.minToolCalls = nonNegativeInteger(options.minToolCalls ?? 5, 'minToolCalls')
    this.maxRetriesAllowed = nonNegativeInteger(options.maxRetriesAllowed ?? 2, 'maxRetriesAllowed')
    this.minUniqueTools = nonNegativeInteger(options.minUniqueTools ?? 2, 'minUniqueTools')
    this.requireSuccess = options.requireSuccess ?? true
    this.skipIfSkillSignatureExists = options.skipIfSkillSignatureExists ?? true
  }
}

export class SkillAuthoringTrigger {
  readonly catalog: SkillCatalogPort | undefined; readonly config: SkillAuthoringConfig

  constructor(options: SkillAuthoringTriggerOptions | SkillAuthoringConfig = {}) {
    const resolved = options instanceof SkillAuthoringConfig ? { config: options } : options
    this.config = resolved.config instanceof SkillAuthoringConfig ? resolved.config : new SkillAuthoringConfig(resolved.config)
    this.catalog = resolved.catalog
  }

  evaluate(candidate: SkillCandidate): SkillAuthoringDecision {
    const c = this.config, failures = terminalFailureIndexes(candidate)
    const out = (eligible: boolean, reason: string): SkillAuthoringDecision => ({ eligible, reason, terminalFailureIndexes: failures })
    if (!c.enabled) return out(false, 'skill authoring disabled')
    if (candidate.events.length < c.minToolCalls) return out(false, `only ${candidate.events.length} tool calls (< ${c.minToolCalls})`)
    if (c.requireSuccess && !candidate.successfulEvents.length) return out(false, 'candidate has no successful tool calls')
    if (c.requireSuccess && failures.length) return out(false, 'candidate has unrecovered failures')
    if (candidate.retries > c.maxRetriesAllowed) return out(false, `${candidate.retries} retries (> ${c.maxRetriesAllowed})`)
    if (candidate.uniqueTools.length < c.minUniqueTools) return out(false, `${candidate.uniqueTools.length} unique tools (< ${c.minUniqueTools})`)
    if (c.skipIfSkillSignatureExists && this.catalog) {
      let skills: readonly SkillCatalogEntry[]
      try { skills = this.catalog.all() } catch { return out(false, 'skill catalog unavailable for duplicate detection') }
      if (skills.some(s => { const covered = new Set([...s.metadata.tags, ...s.metadata.requiredTools]); return covered.size > 0 && candidate.uniqueTools.every(t => covered.has(t)) })) {
        return out(false, 'an existing skill already covers this tool combination')
      }
    }
    return out(true, 'skill-worthy')
  }

  reason(candidate: SkillCandidate): string { return this.evaluate(candidate).reason }
  shouldAuthor(candidate: SkillCandidate): boolean { return this.evaluate(candidate).eligible }
}

export function terminalFailureIndexes(candidate: SkillCandidate): number[] {
  const recovered = new Set<number>()
  for (const event of candidate.events) {
    if (event.status !== 'success' || event.retryOf === undefined) continue
    let retryOf: number | undefined = event.retryOf
    while (retryOf !== undefined && retryOf >= 0 && retryOf < candidate.events.length && !recovered.has(retryOf)) {
      recovered.add(retryOf); retryOf = candidate.events[retryOf]?.retryOf
    }
  }
  const failures: number[] = []
  for (let i = 0; i < candidate.events.length; i += 1) {
    const event = candidate.events[i]
    if (event && event.status !== 'success' && !recovered.has(i)) failures.push(i)
  }
  return failures
}
