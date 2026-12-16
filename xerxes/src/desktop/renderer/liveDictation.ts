// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { InvokeVoice, Recording, VoiceStep } from './voiceInput.js'

/** People often stop on the last syllable, so keep listening briefly. */
export const releaseTailMs = 200
/** About ten seconds of audio, enough for the first model load. */
const maxQueuedPackets = 84

export function livePreview(invoke: InvokeVoice, language: string, signal: AbortSignal, update: (text: string) => void, unavailable?: () => void) {
  const id = crypto.randomUUID()
  let closed = false, queued = 0
  const cancel = (): void => {
    if (closed) return
    closed = true
    signal.removeEventListener('abort', cancel)
    void invoke('stream-cancel', { id }).catch(() => {})
  }
  signal.throwIfAborted()
  signal.addEventListener('abort', cancel, { once: true })
  const fallback = (): void => { if (!closed) { cancel(); unavailable?.() } }
  let chain = invoke('stream-start', { id, language }).then(() => {}, fallback)
  return {
    add(bytes: Uint8Array) {
      if (closed) return
      if (++queued > maxQueuedPackets) { fallback(); return }
      chain = chain.then(async () => {
        if (closed) return
        const part = await invoke('stream-audio', { id, bytes })
        queued--
        if (!closed && typeof part === 'string') update(part)
      }).catch(fallback)
    },
    cancel,
    async finish(): Promise<string> {
      let timer: ReturnType<typeof setTimeout> | undefined
      try {
        const run = async (): Promise<string> => {
          await chain
          if (closed) return ''
          const text = await invoke('stream-finish', { id })
          return !closed && typeof text === 'string' ? text : ''
        }
        return await Promise.race([run(), new Promise<string>(r => { timer = setTimeout(() => r(''), 15000) })])
      } catch { return '' }
      finally { clearTimeout(timer); cancel() }
    },
  }
}

export interface LiveAudio { samples: Float32Array; preview: ReturnType<typeof livePreview> }

export async function captureLive(
  stream: MediaStream, signal: AbortSignal, show: (state: VoiceStep) => void, invoke: InvokeVoice,
  language: string, update: (text: string) => void, duration: number,
): Promise<LiveAudio | null> {
  if (typeof AudioWorkletNode === 'undefined' || typeof AudioContext === 'undefined') return null
  let context: AudioContext | undefined, node: AudioWorkletNode | undefined, source: MediaStreamAudioSourceNode | undefined, started = false
  try {
    context = new AudioContext({ sampleRate: 16000, latencyHint: 'interactive' })
    if (context.sampleRate !== 16000) return null
    await context.audioWorklet.addModule(new URL('voice-worklet.js', location.href).href)
    signal.throwIfAborted()
    node = new AudioWorkletNode(context, 'xerxes-pcm-capture', { numberOfOutputs: 0, numberOfInputs: 1, channelCount: 1, channelCountMode: 'explicit' })
    source = context.createMediaStreamSource(stream)
    await context.resume(); signal.throwIfAborted()
    if (context.state !== 'running') return null
    const tap = node
    let active: Recording | undefined
    const preview = livePreview(invoke, language, signal, update, () => { if (active) { update(''); show({ ...active, live: false }) } })
    started = true
    try {
      const samples = await new Promise<Float32Array>((resolve, reject) => {
        const frames: Float32Array[] = [], packet = new Int16Array(1920)
        let length = 0, used = 0, tail: ReturnType<typeof setTimeout> | undefined
        const flush = (): void => { if (used) preview.add(new Uint8Array(packet.slice(0, used).buffer)); used = 0 }
        const cleanup = (): void => {
          active = undefined; clearTimeout(timer); clearTimeout(tail); signal.removeEventListener('abort', fail)
          stream.getAudioTracks().forEach(t => t.removeEventListener('ended', fail))
          tap.port.onmessage = null; tap.onprocessorerror = null
        }
        const stop = (): void => {
          cleanup(); flush()
          const data = new Float32Array(length)
          let offset = 0
          for (const f of frames) { data.set(f, offset); offset += f.length }
          resolve(data)
        }
        const fail = (): void => { cleanup(); reject(new Error('Microphone interrupted. Check your input and try again.')) }
        // Clearing active keeps a late stream failure from showing the recording state again.
        const release = (): void => { active = undefined; tail ??= setTimeout(stop, releaseTailMs) }
        const timer = setTimeout(stop, duration)
        signal.addEventListener('abort', fail, { once: true })
        stream.getAudioTracks().forEach(t => t.addEventListener('ended', fail, { once: true }))
        tap.onprocessorerror = fail
        tap.port.onmessage = ({ data }: MessageEvent<Float32Array>) => {
          if (!(data instanceof Float32Array)) return
          if (length + data.length > duration * 16) { stop(); return }
          frames.push(data); length += data.length
          for (const sample of data) {
            packet[used++] = Math.round(Math.max(-1, Math.min(1, sample)) * 32767)
            if (used === packet.length) flush()
          }
        }
        try {
          source!.connect(tap)
          active = { stream, since: performance.now(), stop: release, live: true, context: tap.context as AudioContext }
          show(active)
        } catch (err) { cleanup(); reject(err) }
      })
      return { samples, preview }
    } catch (err) { preview.cancel(); throw err }
  } catch (err) {
    if (started || signal.aborted) throw err
    return null
  } finally {
    source?.disconnect(); node?.port.close(); void context?.close().catch(() => {})
  }
}
