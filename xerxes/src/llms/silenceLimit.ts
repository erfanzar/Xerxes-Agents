// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { LlmDelta } from './client.js'

export class ModelSilenceError extends Error {
  constructor(readonly silentMs: number) {
    super(`the model sent nothing for ${silentMs / 1000} s`)
    this.name = 'ModelSilenceError'
  }
}

/**
 * Ends a stream only when the provider goes quiet. Any delta, including an empty
 * heartbeat, restarts the clock, so a slow but working reply is never cut off.
 */
export async function* withSilenceLimit(
  open: (signal: AbortSignal) => AsyncIterable<LlmDelta>, silentMs: number, signal?: AbortSignal,
): AsyncGenerator<LlmDelta> {
  const controller = new AbortController()
  const iterator = open(signal ? AbortSignal.any([signal, controller.signal]) : controller.signal)[Symbol.asyncIterator]()
  let finished = false
  try {
    for (;;) {
      let timer: ReturnType<typeof setTimeout> | undefined
      const quiet = new Promise<never>((_resolve, reject) => {
        timer = setTimeout(() => reject(new ModelSilenceError(silentMs)), silentMs)
        timer.unref?.()
      })
      let next: IteratorResult<LlmDelta>
      try { next = await Promise.race([iterator.next(), quiet]) } finally { clearTimeout(timer) }
      if (next.done) { finished = true; return }
      yield next.value
    }
  } finally {
    if (!finished) {
      controller.abort(new Error('the model stream was abandoned'))
      // A stuck provider may never settle this, so it is not awaited.
      void Promise.resolve(iterator.return?.()).catch(() => undefined)
    }
  }
}
