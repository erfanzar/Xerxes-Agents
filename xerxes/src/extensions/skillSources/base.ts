// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type SkillSourceMetadata = Readonly<Record<string, unknown>>
export interface SkillBundle { readonly bodyMarkdown: string; readonly metadata: SkillSourceMetadata; readonly name: string; readonly sourceName: string; readonly version: string }
export interface SkillSearchHit { readonly description: string; readonly name: string; readonly sourceName: string; readonly tags: readonly string[]; readonly version: string }
export interface SkillSource { readonly name: string; fetch(identifier: string): Promise<SkillBundle>; search(query: string, limit?: number): Promise<readonly SkillSearchHit[]> }

export class SkillSourceError extends Error {
  constructor(message: string, options: { readonly cause?: unknown } = {}) { super(message, options); this.name = 'SkillSourceError' }
}
export class SkillSourceNotFoundError extends SkillSourceError {
  constructor(sourceName: string, identifier: string) { super(`skill not found in ${sourceName}: ${identifier}`); this.name = 'SkillSourceNotFoundError' }
}
export class SkillSourceConfigurationError extends SkillSourceError {
  constructor(message: string) { super(message); this.name = 'SkillSourceConfigurationError' }
}

export function normalizeSkillSearchLimit(limit = 20): number {
  if (!Number.isSafeInteger(limit) || limit < 0) throw new SkillSourceError('skill search limit must be a non-negative safe integer')
  return limit
}
export function requireSkillIdentifier(identifier: string): string {
  if (typeof identifier !== 'string' || !identifier.trim()) throw new SkillSourceError('skill identifier must be a non-empty string')
  return identifier
}
export function requireSkillSearchQuery(query: string): string {
  if (typeof query !== 'string') throw new SkillSourceError('skill search query must be a string')
  return query
}
