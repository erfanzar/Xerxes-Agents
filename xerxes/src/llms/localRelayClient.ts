// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomBytes } from 'node:crypto'
import { isRecord } from '../core/parse.js'
import { isRelayFailureCode, LocalProviderRelayError } from '../security/localProviderRelay.js'
import { decodeRelayCompletion, decodeRelayDelta, type ProviderRelayRequest } from '../security/providerRelayProtocol.js'
import type { CompletionRequest, LlmClient, LlmDelta } from './client.js'

export type ProviderRelayCall = (frame: ProviderRelayRequest, signal?: AbortSignal) => Promise<unknown>

export class LocalRelayClient implements LlmClient {
  constructor(private readonly call: ProviderRelayCall) {}
  async *stream(request: CompletionRequest, signal?: AbortSignal): AsyncGenerator<LlmDelta> {
    if (signal?.aborted) throw new LocalProviderRelayError('cancelled')
    const decoded = decodeRelayCompletion(request), id = randomBytes(16).toString('hex')
    let complete = false
    try {
      for (let first = true; ; first = false) {
        if (signal?.aborted) throw new LocalProviderRelayError('cancelled')
        const value = await withCancellation(this.call({ op: 'next', id, ...(first ? { request: decoded } : {}) }, signal), signal)
        if (signal?.aborted) throw new LocalProviderRelayError('cancelled')
        if (!isRecord(value)) throw new LocalProviderRelayError('provider_failed')
        if (Object.hasOwn(value, 'error')) {
          if (Object.keys(value).length !== 1 || !isRelayFailureCode(value.error)) throw new LocalProviderRelayError('provider_failed')
          throw new LocalProviderRelayError(value.error)
        }
        if (typeof value.done !== 'boolean' || Object.keys(value).some(k => k !== 'done' && k !== 'deltas')
          || (value.deltas !== undefined && !Array.isArray(value.deltas))
          || (value.done === false && (!Array.isArray(value.deltas) || !value.deltas.length))
          || (Array.isArray(value.deltas) && value.deltas.length > 256)) throw new LocalProviderRelayError('provider_failed')
        const deltas = value.deltas === undefined ? [] : value.deltas.map(decodeRelayDelta)
        if (Buffer.byteLength(JSON.stringify(deltas)) > 1024 * 1024 + 1024) throw new LocalProviderRelayError('provider_failed')
        for (const delta of deltas) { if (signal?.aborted) throw new LocalProviderRelayError('cancelled'); yield delta }
        if (value.done) { complete = true; return }
      }
    } catch (error) {
      if (signal?.aborted) throw new LocalProviderRelayError('cancelled')
      if (error instanceof LocalProviderRelayError) throw new LocalProviderRelayError(error.code, { restorable: error.restorable })
      throw new LocalProviderRelayError('provider_failed')
    } finally { if (!complete) void this.call({ op: 'cancel', id }).catch(() => {}) }
  }
}

function withCancellation<T>(pending: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return pending
  return new Promise((resolve, reject) => {
    const cancel = () => { signal.removeEventListener('abort', cancel); reject(new LocalProviderRelayError('cancelled')) }
    signal.addEventListener('abort', cancel, { once: true })
    pending.then(v => { signal.removeEventListener('abort', cancel); resolve(v) }, e => { signal.removeEventListener('abort', cancel); reject(e) })
    if (signal.aborted) cancel()
  })
}
