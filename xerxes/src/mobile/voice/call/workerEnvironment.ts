// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { env } from '@huggingface/transformers'

import { createCallFetch } from './logic.js'
import type { CallWorkerRequest, CallWorkerResponse } from './protocol.js'

export interface CallWorkerScope {
  readonly location: { readonly origin: string; readonly href: string; readonly protocol: string }
  readonly navigator: { readonly gpu?: unknown }
  onmessage: ((event: MessageEvent<CallWorkerRequest>) => void) | null
  postMessage(message: CallWorkerResponse, transfer?: Transferable[]): void
}

export function workerErrorDetail(error: unknown): string {
  const raw = error instanceof Error ? `${error.name}: ${error.message}` : typeof error === 'string' ? error : 'unknown error'
  const cleaned = raw.replace(/\b[a-z][a-z0-9+.-]*:\/\/\S+/giu, '<url>').replace(/(?:^|\s)\/[^\s:]+/gu, ' <path>').replace(/\s+/gu, ' ').trim()
  return cleaned.length > 160 ? `${cleaned.slice(0, 157)}...` : cleaned || 'unknown error'
}

export function configureCallWorker(): CallWorkerScope {
  const scope = globalThis as unknown as CallWorkerScope
  // Electron's file: workers have no HTTP origin. Run URL validation against
  // a fixed virtual origin, then route only model reads to the packaged host.
  const desktop = scope.location.protocol === 'file:'
  const origin = desktop ? 'https://voice.invalid' : scope.location.origin
  const nativeFetch = globalThis.fetch.bind(globalThis)
  globalThis.fetch = Object.assign(createCallFetch(origin, desktop ? (input, init) => {
    const { pathname } = new URL(String(input))
    if (pathname.startsWith('/voice-models/')) return nativeFetch(`xerxes-voice://local${pathname}`, init)
    if (pathname.startsWith('/voice-ort/')) return nativeFetch(new URL('.' + pathname, scope.location.href), init)
    throw new Error('Unsupported voice asset.')
  } : nativeFetch), nativeFetch)
  env.allowLocalModels = false
  if (desktop) env.useBrowserCache = false
  env.remoteHost = `${origin}/voice-models/`
  env.remotePathTemplate = '{model}/resolve/{revision}/'
  const wasm = env.backends.onnx.wasm
  if (!wasm) throw new Error('ONNX browser runtime unavailable.')
  wasm.wasmPaths = desktop ? new URL('./voice-ort/', scope.location.href).href : `${origin}/voice-ort/`
  wasm.numThreads = 1
  wasm.proxy = false
  return scope
}
