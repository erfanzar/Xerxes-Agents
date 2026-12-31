// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { captureLive, releaseTailMs } from './liveDictation.js'
import { isMacPlatform } from './runModeView.js'
import type { WakeName } from '../wake.js'
import { cleanTranscript, defaultNames, dictionaryText, wordRows } from './speechText.js'
export { cleanTranscript } from './speechText.js'

export interface VoicePreferences {
  engine: 'apple' | 'parakeet' | 'tinyasr' | 'provider' | 'off'; language: string; dictionary: string; rules?: string; wake?: boolean
  backgroundWake?: boolean; wakeName?: WakeName; screenLook?: boolean; overlayCaptions?: boolean; defaultsVersion?: number
  microphone: string; removeFillers: boolean; shortcut: 'auto' | 'hold' | 'toggle'
}

export const preferencesKey = 'xerxes.voice.v1'
export const voiceChange = 'xerxes:voice-settings'
export const recordingLimitMs = 300_000
export const holdThresholdMs = 350
/** Settings saved before version 2 stored the old "off" hands-free defaults rather than a choice, and before
 * version 3 the old Apple Speech default. */
const VOICE_DEFAULTS_VERSION = 3
const ENGINES: readonly VoicePreferences['engine'][] = ['apple', 'parakeet', 'tinyasr', 'provider', 'off']
export const defaultEngine = (): VoicePreferences['engine'] => isMacPlatform() ? 'tinyasr' : 'provider'

// Previous versions saved the full factory dictionary even on unrelated settings changes.
// Match that snapshot as a whole so custom dictionaries (including empty ones) stay intact.
function isFactorySnapshot(text: string): boolean {
  if (text.length !== 444) return false
  let hash = 2166136261
  for (let i = 0; i < text.length; i++) hash = Math.imul(hash ^ text.charCodeAt(i), 16777619)
  return (hash >>> 0) === 0xbc338123
}

export function readVoicePreferences(): VoicePreferences {
  let prefs: Partial<VoicePreferences> = {}
  try { prefs = JSON.parse(localStorage.getItem(preferencesKey) || '{}') ?? {} } catch { /* no storage */ }
  const saved = typeof prefs.dictionary === 'string' && (prefs.rules !== undefined || prefs.dictionary.trim()) && !isFactorySnapshot(prefs.dictionary)
    ? prefs.dictionary : defaultNames
  const legacy = typeof prefs.rules === 'string' ? prefs.rules : ''
  // Hands-free switches default on. Older saves recorded the previous off defaults, so turn them on once;
  // anything saved from now on carries the version and is respected as the owner's choice.
  const version = typeof prefs.defaultsVersion === 'number' ? prefs.defaultsVersion : 0, current = version >= 2
  const enabled = (value: unknown): boolean => !current || value !== false
  const wake = enabled(prefs.wake)
  const language = typeof prefs.language === 'string' ? prefs.language : ''
  // Every save recorded the engine, so an older Apple Speech entry is most likely the old default. Move it to
  // Built-In ASR once, unless it was set to a language that Built-In ASR would first have to download.
  const upgrade = prefs.engine === 'apple' && version < 3 && isMacPlatform() && /^(?:$|en\b|fa\b)/u.test(language)
  return {
    engine: !upgrade && prefs.engine && ENGINES.includes(prefs.engine) ? prefs.engine : defaultEngine(),
    language: upgrade ? '' : language,
    dictionary: legacy ? dictionaryText(wordRows(saved, legacy)) : saved,
    rules: '', // Retain the marker for an intentionally emptied list.
    wake,
    backgroundWake: wake && enabled(prefs.backgroundWake),
    wakeName: prefs.wakeName === 'Xerxes' || prefs.wakeName === 'both' ? prefs.wakeName : 'Artemis',
    screenLook: enabled(prefs.screenLook),
    overlayCaptions: enabled(prefs.overlayCaptions),
    microphone: typeof prefs.microphone === 'string' ? prefs.microphone : '',
    removeFillers: prefs.removeFillers === true,
    shortcut: prefs.shortcut === 'hold' || prefs.shortcut === 'toggle' ? prefs.shortcut : 'auto',
    defaultsVersion: VOICE_DEFAULTS_VERSION,
  }
}

export function saveVoicePreferences(prefs: VoicePreferences): void {
  localStorage.setItem(preferencesKey, JSON.stringify(prefs))
  window.dispatchEvent(new Event(voiceChange))
}

export function insertionAt(value: string, start: number, end: number, text: string): string {
  const before = value.slice(0, start), after = value.slice(end)
  const left = before && !/[\s([{/]$/.test(before) && !/^[,.;:!?)}\]]/.test(text)
  const right = after && !/^[\s,.;:!?)}\]/]/.test(after) && !/[(\[{/]$/.test(text)
  return (left ? ' ' : '') + text + (right ? ' ' : '')
}

export function audibleRange(samples: Float32Array): Float32Array {
  let first = -1, last = 0
  for (let i = 0; i < samples.length; i += 320) {
    let energy = 0
    const end = Math.min(samples.length, i + 320)
    for (let j = i; j < end; j++) energy += samples[j]! ** 2
    if (energy > (end - i) * 0.000001) { if (first < 0) first = i; last = end }
  }
  if (first < 0) throw new Error('No speech detected. Check your microphone and try again.')
  return samples.subarray(Math.max(0, first - 4000), last + 4000)
}

export function speechPcm(speech: Float32Array): Uint8Array {
  const pcm = new Int16Array(speech.length)
  for (let i = 0; i < speech.length; i++) pcm[i] = Math.round(Math.max(-1, Math.min(1, speech[i]!)) * 32767)
  return new Uint8Array(pcm.buffer)
}

export interface Recording { stream: MediaStream; since: number; live?: boolean; context?: AudioContext; stop(): void }
export type VoiceStep = 'preparing' | 'opening' | 'transcribing' | Recording
export type InvokeVoice = (action: string, payload?: Record<string, unknown>) => Promise<unknown>

export function recordAudio(stream: MediaStream, signal: AbortSignal, show: (state: VoiceStep) => void): Promise<Blob> {
  return new Promise((resolve, reject) => {
    signal.throwIfAborted()
    const mimeType = ['audio/webm;codecs=opus', 'audio/ogg;codecs=opus', 'audio/mp4'].find(t => MediaRecorder.isTypeSupported(t))
    if (!mimeType) throw new Error('No supported microphone format is available.')
    const recorder = new MediaRecorder(stream, { mimeType, audioBitsPerSecond: 64000 })
    const chunks: Blob[] = []
    let size = 0, tail: ReturnType<typeof setTimeout> | undefined
    const stop = (): void => { if (recorder.state === 'recording') recorder.stop() }
    const release = (): void => { tail ??= setTimeout(stop, releaseTailMs) }
    const cleanup = (): void => {
      clearTimeout(timer); clearTimeout(tail); signal.removeEventListener('abort', abort)
      stream.getAudioTracks().forEach(t => t.removeEventListener('ended', disconnected))
      recorder.ondataavailable = recorder.onstop = recorder.onerror = null
    }
    const fail = (msg: string): void => { cleanup(); stop(); reject(new Error(msg)) }
    const abort = (): void => fail('Recording cancelled')
    const disconnected = (): void => fail('Microphone disconnected. Choose an input in Settings → Voice.')
    recorder.ondataavailable = e => { size += e.data.size; if (size > 8 * 1024 * 1024) fail('Recording exceeds 8 MiB. Try a shorter message.'); else chunks.push(e.data) }
    recorder.onerror = () => fail('Microphone recording failed.')
    recorder.onstop = () => { cleanup(); if (!size) reject(new Error('No audio captured. Check your microphone and try again.')); else resolve(new Blob(chunks, { type: mimeType })) }
    recorder.start(1000)
    const timer = setTimeout(stop, recordingLimitMs)
    signal.addEventListener('abort', abort, { once: true })
    stream.getAudioTracks().forEach(t => t.addEventListener('ended', disconnected, { once: true }))
    show({ stream, since: performance.now(), stop: release })
  })
}

export async function dictate(
  prefs: VoicePreferences, signal: AbortSignal, show: (state: VoiceStep) => void, invoke: InvokeVoice, onPreview?: (text: string) => void,
): Promise<string> {
  const { engine, language, microphone } = prefs
  if (engine === 'off') throw new Error('Voice input is off.')
  const local = engine !== 'provider'
  const request = async (action: string, audio?: { mediaType: string; bytes: Uint8Array }) => {
    signal.throwIfAborted()
    const cancel = () => { void invoke('cancel').catch(() => {}) }
    signal.addEventListener('abort', cancel, { once: true })
    try { const res = await invoke(action, { engine, language, ...audio }); signal.throwIfAborted(); return res }
    finally { signal.removeEventListener('abort', cancel) }
  }
  show('preparing'); await request('check'); signal.throwIfAborted()
  show('opening')
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, noiseSuppression: true, ...(microphone ? { deviceId: { exact: microphone } } : {}) } })
  let captured
  try {
    signal.throwIfAborted()
    captured = (local && onPreview
      ? await captureLive(stream, signal, show, (action, payload) => invoke(action, { engine, ...payload }), language, onPreview, recordingLimitMs) : null)
      ?? await recordAudio(stream, signal, show)
  } finally { stream.getTracks().forEach(t => t.stop()) }
  signal.throwIfAborted()
  show('transcribing')
  let result: unknown
  if (captured instanceof Blob) {
    const buffer = await captured.arrayBuffer(); signal.throwIfAborted()
    const decoded = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(local ? buffer : buffer.slice(0))
    signal.throwIfAborted()
    const audible = audibleRange(decoded.getChannelData(0))
    result = await request('transcribe', local ? { mediaType: 'audio/pcm', bytes: speechPcm(audible) } : { mediaType: captured.type, bytes: new Uint8Array(buffer) })
  } else {
    try {
      const audible = audibleRange(captured.samples)
      result = await captured.preview.finish(); signal.throwIfAborted()
      if (!result) result = await request('transcribe', { mediaType: 'audio/pcm', bytes: speechPcm(audible) })
    } finally { captured.preview.cancel() }
  }
  const text = typeof result === 'string' ? cleanTranscript(result, prefs) : ''
  if (!text) throw new Error('No speech detected. Check your microphone and try again.')
  return text
}
