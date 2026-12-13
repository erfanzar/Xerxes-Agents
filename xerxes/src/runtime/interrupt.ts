// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { AsyncLocalStorage } from 'node:async_hooks'

export class InterruptRequestedError extends Error {
  constructor() { super('Tool interrupted by user'); this.name = 'InterruptRequestedError' }
}

export class InterruptToken {
  private controller = new AbortController()
  private interrupted = false
  private readonly waiters = new Set<() => void>()

  get signal(): AbortSignal { return this.controller.signal }
  isSet(): boolean { return this.interrupted }

  set(): void {
    if (this.interrupted) return
    this.interrupted = true
    this.controller.abort(new InterruptRequestedError())
    for (const resolve of [...this.waiters]) resolve()
    this.waiters.clear()
  }

  clear(): void {
    if (!this.interrupted) return
    this.interrupted = false
    this.controller = new AbortController()
  }

  wait(timeoutMs?: number): Promise<boolean> {
    if (timeoutMs !== undefined && (!Number.isFinite(timeoutMs) || timeoutMs < 0)) throw new RangeError('timeoutMs must be a non-negative finite number')
    if (this.interrupted) return Promise.resolve(true)
    return new Promise(resolve => {
      let timer: ReturnType<typeof setTimeout> | undefined
      const wake = () => { this.waiters.delete(wake); if (timer !== undefined) clearTimeout(timer); resolve(true) }
      this.waiters.add(wake)
      if (timeoutMs !== undefined) timer = setTimeout(() => { if (this.waiters.delete(wake)) resolve(false) }, timeoutMs)
    })
  }

  throwIfSet(): void {
    if (!this.interrupted) return
    const reason = this.controller.signal.reason
    throw reason instanceof Error ? reason : new InterruptRequestedError()
  }
}

export class AsyncInterruptScope {
  private readonly storage = new AsyncLocalStorage<InterruptToken | undefined>()
  current(): InterruptToken | undefined { return this.storage.getStore() }
  run<T>(token: InterruptToken | undefined, callback: () => T): T { return this.storage.run(token, callback) }
  enter(token: InterruptToken | undefined): void { this.storage.enterWith(token) }
}

const defaultInterruptScope = new AsyncInterruptScope()

export const currentToken = (): InterruptToken | undefined => defaultInterruptScope.current()
export const setCurrentToken = (token: InterruptToken | undefined): void => defaultInterruptScope.enter(token)
export const clearCurrentToken = (): void => setCurrentToken(undefined)
export const interruptScope = <T>(callback: (token: InterruptToken) => T, token: InterruptToken = new InterruptToken()): T =>
  defaultInterruptScope.run(token, () => callback(token))
