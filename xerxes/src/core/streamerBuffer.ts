// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const KILL_TAG = '/<[KILL-LOOP]>/'

export interface StreamerBufferOptions<T> {
  readonly maxSize?: number
  readonly isCompletion?: (item: T) => boolean
}

export interface StreamerBufferGetOptions {
  readonly signal?: AbortSignal
  readonly timeoutMs?: number
}

export class StreamerBufferError extends Error {
  constructor(message: string) { super(message); this.name = 'StreamerBufferError' }
}

interface PendingReader<T> {
  reject(reason: unknown): void
  resolve(value: IteratorResult<T | null>): void
}

export class StreamerBuffer<T> implements AsyncIterable<T> {
  private readonly completionPredicate: (item: T) => boolean
  private readonly maxSize: number
  private readonly queue: Array<T | null> = []
  private readonly readers = new Set<PendingReader<T>>()
  private readonly spaceWaiters = new Set<() => void>()
  private completionSeen = false
  private isClosed = false

  constructor(options: StreamerBufferOptions<T> = {}) {
    const maxSize = options.maxSize ?? 0
    if (!Number.isInteger(maxSize) || maxSize < 0) throw new StreamerBufferError('maxSize must be a non-negative integer')
    this.maxSize = maxSize
    this.completionPredicate = options.isCompletion ?? (() => false)
  }

  get closed(): boolean { return this.isClosed }
  get finishHit(): boolean { return this.completionSeen }

  put(item: T | null): boolean {
    if (typeof item === 'string' && item === KILL_TAG) {
      if (this.isClosed) return false
      this.close()
      return true
    }
    if (this.isClosed) return false
    const reader = this.readers.values().next().value
    if (reader) { this.readers.delete(reader); reader.resolve({ done: false, value: item }); return true }
    if (this.maxSize > 0 && this.queue.length >= this.maxSize) return false
    this.queue.push(item)
    return true
  }

  async push(item: T | null): Promise<boolean> {
    if (typeof item === 'string' && item === KILL_TAG) return this.put(item)
    while (!this.isClosed) {
      if (this.put(item)) return true
      if (!this.isClosed && this.maxSize > 0 && this.queue.length >= this.maxSize) {
        await new Promise<void>(resolve => this.spaceWaiters.add(resolve))
      }
    }
    return false
  }

  async get(options: StreamerBufferGetOptions = {}): Promise<T | null | undefined> {
    const item = await this.take(options)
    return item === undefined || item.done ? undefined : item.value
  }

  close(): boolean {
    if (this.isClosed) return false
    this.isClosed = true
    const done: IteratorResult<T | null> = { done: true, value: undefined }
    const readers = [...this.readers]; this.readers.clear()
    for (const r of readers) r.resolve(done)
    for (const w of this.spaceWaiters) w()
    this.spaceWaiters.clear()
    return true
  }

  maybeFinish(value: unknown): void {
    if ((value === null || value === undefined) && this.completionSeen) this.close()
  }

  async *stream(): AsyncGenerator<T> {
    while (true) {
      const next = await this.take()
      if (next === undefined || next.done) return
      if (next.value === null) continue
      if (this.completionPredicate(next.value)) this.completionSeen = true
      yield next.value
    }
  }

  [Symbol.asyncIterator](): AsyncIterator<T> { return this.stream() }

  private take(options: StreamerBufferGetOptions = {}): Promise<IteratorResult<T | null> | undefined> {
    const { timeoutMs, signal } = options
    if (timeoutMs !== undefined && (!Number.isFinite(timeoutMs) || timeoutMs < 0)) {
      throw new StreamerBufferError('timeoutMs must be a non-negative finite number')
    }
    if (this.queue.length > 0) {
      const value = this.queue.shift() as T | null
      const waiter = this.spaceWaiters.values().next().value
      if (waiter) { this.spaceWaiters.delete(waiter); waiter() }
      return Promise.resolve({ done: false, value })
    }
    if (this.isClosed) return Promise.resolve({ done: true, value: undefined })
    return new Promise((resolve, reject) => {
      let timer: ReturnType<typeof setTimeout> | undefined, settled = false
      const finish = (cb: () => void): void => {
        if (settled) return
        settled = true
        this.readers.delete(reader)
        if (timer !== undefined) clearTimeout(timer)
        signal?.removeEventListener('abort', abort)
        cb()
      }
      const reader: PendingReader<T> = { reject: r => finish(() => reject(r)), resolve: v => finish(() => resolve(v)) }
      const abort = (): void => reader.reject(signal?.reason instanceof Error ? signal.reason : new DOMException('StreamerBuffer read was aborted', 'AbortError'))
      if (signal?.aborted) { abort(); return }
      this.readers.add(reader)
      signal?.addEventListener('abort', abort, { once: true })
      if (timeoutMs !== undefined) timer = setTimeout(() => finish(() => resolve(undefined)), timeoutMs)
    })
  }
}
