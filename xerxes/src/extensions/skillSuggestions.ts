// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'

export const SKILL_SUGGESTIONS_METADATA_KEY = 'xerxes_skill_suggestions_v1'
const MAX_SKILL_SUGGESTIONS = 32

export interface SkillSuggestionRecord {
  readonly description: string; readonly skillName: string; readonly sourcePath: string
  readonly toolCount: number; readonly uniqueTools: readonly string[]; readonly version: string
}

const text = (v: unknown): string => (typeof v === 'string' ? v.trim() : '')
const bounded = (v: string, limit: number): string => (v.length <= limit ? v : `${v.slice(0, limit - 1)}…`)
const nonNegInt = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? Math.floor(v) : 0)
const boundedTools = (v: unknown): string[] => Array.isArray(v) ? v.filter((t): t is string => typeof t === 'string' && t.length > 0).slice(0, 64) : []

export function appendSkillSuggestion(metadata: Record<string, unknown>, suggestion: SkillSuggestionRecord): void {
  const rows = skillSuggestionValues(metadata).filter(row => row.skillName !== suggestion.skillName)
  rows.push({
    description: bounded(suggestion.description, 1_000), skillName: bounded(suggestion.skillName, 128),
    sourcePath: bounded(suggestion.sourcePath, 1_000), toolCount: nonNegInt(suggestion.toolCount),
    uniqueTools: boundedTools(suggestion.uniqueTools), version: bounded(suggestion.version, 64),
  })
  metadata[SKILL_SUGGESTIONS_METADATA_KEY] = rows.slice(-MAX_SKILL_SUGGESTIONS)
}

export function skillSuggestionValues(metadata: Readonly<Record<string, unknown>>): SkillSuggestionRecord[] {
  const value = metadata[SKILL_SUGGESTIONS_METADATA_KEY]
  if (!Array.isArray(value)) return []
  return value.slice(-MAX_SKILL_SUGGESTIONS).flatMap(item => {
    if (!isRecord(item)) return []
    const skillName = text(item.skillName ?? item.skill_name)
    return skillName ? [{
      skillName, description: text(item.description), version: text(item.version),
      sourcePath: text(item.sourcePath ?? item.source_path), toolCount: nonNegInt(item.toolCount ?? item.tool_count),
      uniqueTools: boundedTools(item.uniqueTools ?? item.unique_tools),
    } satisfies SkillSuggestionRecord] : []
  })
}
