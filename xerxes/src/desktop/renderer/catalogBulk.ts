// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { text, type RpcRecord } from './desktopRpc.js'

export interface SkillTrustFailure { readonly name: string; readonly error: string }
export interface SkillTrustBatch { readonly trusted: readonly string[]; readonly failed: readonly SkillTrustFailure[] }

export async function trustAllSkills(names: readonly string[], trust: (name: string) => Promise<RpcRecord>): Promise<SkillTrustBatch> {
  const trusted: string[] = [], failed: SkillTrustFailure[] = []
  for (const name of names) {
    try {
      const result = await trust(name)
      if (result.ok === false) failed.push({ name, error: text(result.error) || text(result.output) || 'Trust was not accepted.' })
      else trusted.push(name)
    } catch (err) { failed.push({ name, error: err instanceof Error ? err.message : String(err) }) }
  }
  return { trusted, failed }
}
