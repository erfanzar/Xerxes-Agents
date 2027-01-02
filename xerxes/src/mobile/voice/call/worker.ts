// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Kokoro, the voice that speaks replies. Speech recognition runs on the Mac, never here. */

import { AutoTokenizer, StyleTextToSpeech2Model, type ProgressCallback } from '@huggingface/transformers'
import { KokoroTTS } from 'kokoro-js'

import { VOICE_CALL_TTS_VOICE, VOICE_MODELS, tierDownloadBytes } from '../../../client/voiceModelManifest.js'
import { workerFailureMessage, type CallWorkerRequest, type CallWorkerResponse } from './protocol.js'
import { configureCallWorker, workerErrorDetail } from './workerEnvironment.js'

const scope = configureCallWorker(), queue: CallWorkerRequest[] = [], liveIds = new Set<number>(), cancelled = new Set<number>()
let tts: KokoroTTS | undefined, stopping = false, running = false
const yieldToMessages = (): Promise<void> => new Promise(r => setTimeout(r, 0))
const emit = (res: CallWorkerResponse, transfer?: Transferable[]): void => {
  if (!cancelled.has(res.id) && (!stopping || res.type === 'done')) scope.postMessage(res, transfer)
}

async function load(id: number): Promise<void> {
  const spec = VOICE_MODELS.tts, total = tierDownloadBytes('standard')
  const totals = new Map<string, number>(), vadBytes = VOICE_MODELS.vad.files.reduce((sum, f) => sum + f.size, 0)
  const progress: ProgressCallback = value => {
    if (value.status === 'progress') totals.set(value.file, value.loaded)
    else if (value.status === 'done') {
      const file = spec.files.find(f => f.path === value.file)
      if (file) totals.set(value.file, file.size)
    }
    emit({ id, type: 'progress', progress: { loaded: Math.min(total, vadBytes + [...totals.values()].reduce((a, b) => a + b, 0)), total } })
  }
  let model: StyleTextToSpeech2Model | undefined
  try {
    model = await StyleTextToSpeech2Model.from_pretrained(spec.repo, { revision: spec.revision, dtype: spec.dtype, device: 'wasm', progress_callback: progress })
    tts = new KokoroTTS(model, await AutoTokenizer.from_pretrained(spec.repo, { revision: spec.revision, progress_callback: progress }))
    await tts.generate('Ready.', { voice: VOICE_CALL_TTS_VOICE })
    emit({ id, type: 'loaded', tier: 'standard' })
  } catch {
    await model?.dispose(); tts = undefined
    emit({ id, type: 'loaded', tier: 'light', notice: 'Kokoro could not load. Using Light with the phone’s built-in English voice for this call.' })
  }
}

async function handle(request: CallWorkerRequest): Promise<void> {
  if (request.type === 'dispose') { await tts?.model.dispose(); tts = undefined; emit({ id: request.id, type: 'done' }) }
  else if (request.type === 'load') await load(request.id)
  else if (request.type === 'synthesize') {
    if (!tts || request.text.length > 300) throw new Error('Speech output not ready or sentence too long.')
    const audio = await tts.generate(request.text, { voice: VOICE_CALL_TTS_VOICE })
    await yieldToMessages()
    if (cancelled.has(request.id) || stopping) return
    const samples = Float32Array.from(audio.audio)
    emit({ id: request.id, type: 'audio', audio: { samples, sampleRate: audio.sampling_rate } }, [samples.buffer])
  } else throw new Error('Unsupported speech worker job.')
}

async function drain(): Promise<void> {
  if (running) return
  running = true
  try {
    while (queue.length > 0) {
      await yieldToMessages()
      const req = queue.shift()!
      try { if (!cancelled.has(req.id) && (!stopping || req.type === 'dispose')) await handle(req) }
      catch (error) { emit({ id: req.id, type: 'error', message: workerFailureMessage(req.type, workerErrorDetail(error)) }) }
      finally { liveIds.delete(req.id); cancelled.delete(req.id) }
    }
  } finally { running = false }
}

scope.onmessage = event => {
  const req = event.data
  if (req.type === 'cancel') { if (liveIds.has(req.id)) cancelled.add(req.id); return }
  if (req.type === 'dispose') stopping = true
  if (stopping && req.type !== 'dispose') return
  liveIds.add(req.id); queue.push(req); void drain()
}
