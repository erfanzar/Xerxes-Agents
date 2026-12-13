// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { nonNegativeInteger } from '../../core/parse.js'
import type { SkillCatalogEntry, SkillCatalogPort } from './trigger.js'

const MAX_EMBEDDING_CACHE = 1024

export interface SkillEmbeddingPort { embed(text: string): readonly number[] | Promise<readonly number[]> }
export interface SkillMatch { readonly score: number; readonly skill: SkillCatalogEntry }
export interface SkillMatchOptions { readonly limit?: number; readonly skills?: readonly SkillCatalogEntry[] }

export class SkillMatcher {
  private readonly cache = new Map<string, readonly number[]>()
  private readonly catalog: SkillCatalogPort | undefined; private readonly embedder: SkillEmbeddingPort; readonly minScore: number

  constructor(embedder: SkillEmbeddingPort, options: { readonly catalog?: SkillCatalogPort; readonly minScore?: number } = {}) {
    if (!Number.isFinite(options.minScore ?? 0.15)) throw new RangeError('minScore must be finite')
    this.embedder = embedder; this.catalog = options.catalog; this.minScore = options.minScore ?? 0.15
  }

  async best(query: string): Promise<SkillMatch | undefined> { return (await this.match(query, { limit: 1 }))[0] }
  invalidate(): void { this.cache.clear() }

  async match(query: string, options: SkillMatchOptions = {}): Promise<SkillMatch[]> {
    if (!query.trim()) return []
    const limit = nonNegativeInteger(options.limit ?? 5, 'limit')
    const skills = options.skills ?? this.catalog?.all() ?? []
    if (!skills.length || limit === 0) return []
    const queryVector = await this.embedder.embed(query), matches: SkillMatch[] = []
    for (const skill of skills) {
      const score = cosineSimilarity(queryVector, await this.embedSkill(skill))
      if (score >= this.minScore) matches.push({ skill, score })
    }
    return matches.sort((a, b) => b.score - a.score || a.skill.metadata.name.localeCompare(b.skill.metadata.name)).slice(0, limit)
  }

  private async embedSkill(skill: SkillCatalogEntry): Promise<readonly number[]> {
    const key = `${skill.metadata.name}:${skill.metadata.version}`
    const cached = this.cache.get(key)
    if (cached) return cached
    const vector = Object.freeze([...(await this.embedder.embed(skillText(skill)))])
    if (this.cache.size >= MAX_EMBEDDING_CACHE) { const oldest = this.cache.keys().next().value; if (oldest !== undefined) this.cache.delete(oldest) }
    this.cache.set(key, vector)
    return vector
  }
}

export function cosineSimilarity(left: readonly number[], right: readonly number[]): number {
  if (!left.length || left.length !== right.length) throw new RangeError('embedding vectors must be non-empty and have equal dimensions')
  let dot = 0, leftMag = 0, rightMag = 0
  for (let i = 0; i < left.length; i += 1) {
    const a = left[i], b = right[i]
    if (a === undefined || b === undefined || !Number.isFinite(a) || !Number.isFinite(b)) throw new TypeError('embedding vectors must contain finite numbers')
    dot += a * b; leftMag += a * a; rightMag += b * b
  }
  return leftMag === 0 || rightMag === 0 ? 0 : dot / Math.sqrt(leftMag * rightMag)
}

export const skillText = (skill: SkillCatalogEntry): string =>
  [skill.metadata.name, skill.metadata.description, skill.metadata.tags.join(' '), skill.instructions.slice(0, 1_000)].filter(Boolean).join(' ')
