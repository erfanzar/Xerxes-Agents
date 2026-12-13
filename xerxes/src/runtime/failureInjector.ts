// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type FailureMode = 'error' | 'latency' | 'hang' | 'ok'
export interface FailureRule { readonly mode: FailureMode; readonly probability: number; readonly latencyMs?: number; readonly errorMessage?: string; readonly match?: (operation: string) => boolean }
export interface FailureInjectorOptions { readonly rules?: Readonly<FailureRule[]>; readonly random?: () => number }

/** Deterministic failure injector for resiliency tests. */
export class FailureInjector {
  private readonly rules: readonly FailureRule[]
  private readonly random: () => number

  constructor(options: FailureInjectorOptions = {}) {
    this.rules = options.rules ?? []
    this.random = options.random ?? (() => Math.random())
  }

  async inject<T>(operation: string, fn: () => T | Promise<T>): Promise<T> {
    const rule = this.rules.find(r => (r.match ?? (() => true))(operation))
    if (rule !== undefined && this.random() < rule.probability) {
      if (rule.mode === 'latency' && rule.latencyMs !== undefined) await sleep(rule.latencyMs)
      else if (rule.mode === 'hang') await sleep(2_147_483_647)
      else if (rule.mode === 'error') throw new Error(rule.errorMessage ?? `injected failure for ${operation}`)
    }
    return fn()
  }
}

const sleep = (ms: number): Promise<void> => new Promise(resolve => { const t = setTimeout(resolve, ms); t.unref?.() })
