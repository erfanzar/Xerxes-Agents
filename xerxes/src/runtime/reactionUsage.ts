// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage } from '../core/parse.js'
import type { ReactionUsage } from './reactionMailbox.js'

export class ReactionExecutionError extends Error {
  override readonly name = 'ReactionExecutionError'
  constructor(cause: unknown, readonly usage: ReactionUsage) { super(errorMessage(cause), { cause }) }
}

export class ReactionChildUsage {
  private readonly children = new Map<string, { input: number; output: number }>()
  private uncertain = false

  observe(payload: Record<string, unknown>): void {
    if (typeof payload.agent_id !== 'string') { this.uncertain = true; return }
    const key = `${payload.agent_id}:${String(payload.task_index ?? '')}`
    if ((payload.event as { type?: unknown } | undefined)?.type === 'turn_begin' && !this.children.has(key)) {
      if (this.children.size >= 4096) { this.uncertain = true; return }
      this.children.set(key, { input: 0, output: 0 })
    }
    const child = this.children.get(key)
    if (!child) return
    for (const [field, wire] of [['input', 'input_tokens'], ['output', 'output_tokens']] as const) {
      const v = payload[wire]
      if (v === undefined) continue
      if (typeof v !== 'number' || !Number.isSafeInteger(v) || v < 0) { this.uncertain = true; continue }
      child[field] = Math.max(child[field], v)
    }
  }

  addTo(parent: ReactionUsage): ReactionUsage {
    let inputTokens = parent.inputTokens, outputTokens = parent.outputTokens
    for (const c of this.children.values()) { inputTokens = Math.min(Number.MAX_SAFE_INTEGER, inputTokens + c.input); outputTokens = Math.min(Number.MAX_SAFE_INTEGER, outputTokens + c.output) }
    return { inputTokens, outputTokens, complete: parent.complete && !this.uncertain && this.children.size === 0 }
  }
}
