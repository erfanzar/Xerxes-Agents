// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { memoryTextProblem } from '../client/superagentRedaction.js'
import type { SupervisorOperatorMemory } from '../hub/supervisor/abilities/operatorMemory.js'

export function memorySettings(memory: SupervisorOperatorMemory, owner: string, busy: boolean, params: Readonly<Record<string, unknown>>) {
  const { action, key, original, text } = params
  const invalid = { ok: false, code: 'invalid' }
  if (action !== 'list') {
    if (busy) return { ok: false, code: 'busy' }
    if ((action !== 'correct' && action !== 'delete') || typeof key !== 'string' || !/^[a-zA-Z0-9._:-]{1,120}$/.test(key) ||
        typeof original !== 'string' || (action === 'correct' && (typeof text !== 'string' || memoryTextProblem(text)))) return invalid
    if (!memory.revise(owner, key, original, action === 'correct' ? text as string : undefined)) return { ok: false, code: 'stale' }
  }
  return { ok: true, entries: memory.settings(owner) }
}
