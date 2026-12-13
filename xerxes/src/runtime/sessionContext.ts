// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { AsyncLocalStorage } from 'node:async_hooks'

export class AsyncSessionContext<Session> {
  private readonly storage = new AsyncLocalStorage<Session | undefined>()

  current(): Session | undefined { return this.storage.getStore() }
  enter(session: Session | undefined): void { this.storage.enterWith(session) }
  run<Value>(session: Session | undefined, operation: () => Value): Value { return this.storage.run(session, operation) }

  async *iterate<Value>(session: Session | undefined, source: AsyncIterable<Value>): AsyncGenerator<Value> {
    const iterator = source[Symbol.asyncIterator]()
    try {
      for (;;) {
        const next = await this.storage.run(session, () => iterator.next())
        if (next.done) return
        yield next.value
      }
    } finally {
      await this.storage.run(session, () => iterator.return?.())
    }
  }
}

const defaultSessionContext = new AsyncSessionContext<unknown>()

export const getActiveSession = <Session = unknown>(): Session | undefined => defaultSessionContext.current() as Session | undefined
export const setActiveSession = <Session>(session: Session | undefined): void => defaultSessionContext.enter(session)
export const clearActiveSession = (): void => defaultSessionContext.enter(undefined)
export const runWithActiveSession = <Session, Value>(session: Session | undefined, operation: () => Value): Value =>
  defaultSessionContext.run(session, operation)
export const withActiveSession = <Session, Value>(session: Session | undefined, source: AsyncIterable<Value>): AsyncGenerator<Value> =>
  defaultSessionContext.iterate(session, source)
