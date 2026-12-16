// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'

import { tierDownloadBytes, VOICE_MODELS, VOICE_MODELS_PATH_PREFIX, type ResolvedVoiceModelFile } from '../../client/voiceModelManifest.js'
import { HubVoiceModelStore, type VoiceModelFetch } from '../../hub/voice/modelStore.js'

const key = (entry: ResolvedVoiceModelFile) => `${entry.id}/${entry.file.path}`

/** Only the explicit preflight can fetch from upstream. The protocol is a
 * read-only view over verified standard-tier assets, never a URL proxy. */
export function desktopVoiceModels(stateDir: string, fetch?: VoiceModelFetch) {
  const bytes = new Map<string, number>(), files = new Map<string, string>()
  const createStore = () => new HubVoiceModelStore({
    stateDir, environment: {}, ...(fetch ? { fetch } : {}), onDownload: (entry, n) => bytes.set(key(entry), n),
  })
  let store = createStore(), job: Promise<void> | undefined
  const preparing = new Set<number>()
  let includeKokoro = false
  const recognitionBytes = tierDownloadBytes('standard') - VOICE_MODELS.tts.files.reduce((sum, f) => sum + f.size, 0)
  const prepare = async (source: HubVoiceModelStore) => {
    bytes.clear()
    for (const entry of source.files('standard')) {
      if (entry.id === 'tts' && !includeKokoro) continue
      const path = await source.get(entry)
      if (source !== store) return
      files.set(key(entry), path)
      bytes.set(key(entry), entry.file.size)
    }
  }
  return {
    prepare(surface: number, recognitionOnly = false) {
      includeKokoro = !recognitionOnly || (!!job && includeKokoro)
      preparing.add(surface)
      const source = store
      return job ??= prepare(source).finally(() => {
        if (source === store) { job = undefined; preparing.clear() }
      })
    },
    cancel(surface: number) {
      if (!preparing.delete(surface) || preparing.size || !job) return
      void store.close()
      store = createStore()
      job = undefined
    },
    progress: () => ({ loaded: [...bytes.values()].reduce((a, b) => a + b, 0), total: includeKokoro ? tierDownloadBytes('standard') : recognitionBytes }),
    close: () => store.close(),
    async serve(request: Request): Promise<Response> {
      const url = new URL(request.url)
      if (request.method !== 'GET' || url.protocol !== 'xerxes-voice:' || url.host !== 'local' || url.username || url.password ||
          url.search || url.hash || !url.pathname.startsWith(VOICE_MODELS_PATH_PREFIX)) return new Response(null, { status: 404 })
      const resolved = store.resolve(url.pathname.slice(VOICE_MODELS_PATH_PREFIX.length))
      const path = resolved && files.get(key(resolved))
      const headers = { 'Access-Control-Allow-Origin': 'file://', 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' }
      if (!resolved || !path) return new Response(null, { status: 404, headers })
      try {
        const data = await readFile(path)
        if (data.length === resolved.file.size && createHash('sha256').update(data).digest('hex') === resolved.file.sha256) {
          return new Response(data, { headers: { ...headers, 'Content-Length': String(data.length), 'Content-Type': path.endsWith('.json') ? 'application/json' : 'application/octet-stream' } })
        }
      } catch { /* The cache disappeared after preflight. Never serve unverified bytes. */ }
      return new Response(null, { status: 503, headers })
    },
  }
}
