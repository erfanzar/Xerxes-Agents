// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { execFile } from 'node:child_process'
import { OpenAiCompatibleTranscriptionPort, type TranscriptionPort } from '../../tools/transcription.js'
import type { LocalSpeech } from './localSpeech.js'
import type { TinyAsr } from './tinyAsr.js'

type Environment = Readonly<Record<string, string | undefined>>
export const MAX_DICTATION_BYTES = 8 * 1024 * 1024

export function dictationPort(env: Environment): TranscriptionPort {
  const apiKey = env.XERXES_DICTATION_API_KEY, baseUrl = env.XERXES_DICTATION_BASE_URL
  if (!apiKey || !baseUrl) {
    throw new Error('Configure XERXES_DICTATION_BASE_URL and XERXES_DICTATION_API_KEY for a transcription provider, then relaunch. Dictation does not use your chat model credentials.')
  }
  return new OpenAiCompatibleTranscriptionPort({ apiKey, baseUrl, defaultModel: env.XERXES_DICTATION_MODEL || 'whisper-1' })
}

export async function transcribeDictation(value: unknown, port: TranscriptionPort, signal: AbortSignal): Promise<string> {
  if (!value || typeof value !== 'object') throw new Error('Invalid recording')
  const row = value as Record<string, unknown>
  if (!(row.bytes instanceof Uint8Array) || !row.bytes.length || row.bytes.length > MAX_DICTATION_BYTES) throw new Error('Recording must contain 1 byte to 8 MiB')
  if (typeof row.mediaType !== 'string' || !/^audio\/(webm|ogg|mp4)(;codecs=[a-z0-9.-]+)?$/.test(row.mediaType)) throw new Error('Unsupported recording format')
  const ext = row.mediaType.split('/')[1]!.split(';')[0]
  return (await port.transcribe({
    audio: { bytes: row.bytes, mediaType: row.mediaType, filename: `dictation.${ext}` },
    ...(row.language ? { language: dictationLanguage(row.language).split('-')[0]! } : {}),
  }, signal)).text
}

export function dictationLanguage(value: unknown): string {
  if (value === undefined || value === '') return ''
  if (typeof value !== 'string' || !/^[a-z]{2,3}(-[A-Z]{2})?$/.test(value)) throw new Error('Invalid dictation language')
  return value
}

export function voiceOptions(env: Environment, apple: boolean) {
  let host = ''
  if (env.XERXES_DICTATION_BASE_URL && env.XERXES_DICTATION_API_KEY) {
    try { host = new URL(env.XERXES_DICTATION_BASE_URL).hostname } catch {}
  }
  return { apple, host, model: host ? env.XERXES_DICTATION_MODEL || 'whisper-1' : '' }
}

// Audio stays in the pipe. Use a fixed bundled binary, never a renderer-supplied path.
export function runAppleSpeech(helper: string, language: string, signal: AbortSignal, bytes?: Uint8Array): Promise<string> {
  return new Promise((resolve, reject) => {
    signal.throwIfAborted()
    const child = execFile(helper, [bytes ? 'transcribe' : 'prepare', language], { signal, encoding: 'utf8', maxBuffer: 256 * 1024 }, (err, stdout, stderr) => {
      if (err) reject(new Error(signal.aborted ? 'Apple Speech stopped.' : stderr.trim().slice(-600) || 'Apple Speech could not start on this Mac.'))
      else resolve(stdout.trim())
    })
    child.stdin?.on('error', (error: NodeJS.ErrnoException) => { if (error.code !== 'EPIPE') { child.kill(); reject(error) } })
    child.stdin?.end(bytes)
  })
}

/** A single bounded utterance to a fixed local helper. No shell, user
 * selected paths or provider fallback. A missing voice selects Kokoro. */
export async function renderLocalSpeech(helper: string | null, text: unknown): Promise<{ samples: Float32Array; sampleRate: number } | null> {
  if (!helper || typeof text !== 'string' || !text.trim() || text.length > 300) return null
  return new Promise(resolve => {
    const child = execFile(helper, ['synthesize'], { encoding: 'buffer', timeout: 5000, killSignal: 'SIGKILL', maxBuffer: 8 * 1024 * 1024 }, (err, data) => {
      if (err || data.length < 8 || data.length % 4) return resolve(null)
      const sampleRate = data.readUInt32LE(0)
      if (sampleRate < 8000 || sampleRate > 96000) return resolve(null)
      const samples = new Float32Array(data.buffer.slice(data.byteOffset + 4, data.byteOffset + data.byteLength))
      resolve({ samples, sampleRate })
    })
    child.stdin?.on('error', () => { child.kill(); resolve(null) })
    child.stdin?.end(text)
  })
}

export function appleSpeechRunner(run = runAppleSpeech): typeof runAppleSpeech {
  let ready: { language: string; until: number } | null = null
  return async (helper, language, signal, bytes) => {
    signal.throwIfAborted()
    if (!bytes && ready?.language === language && Date.now() < ready.until) return ''
    try {
      const result = await run(helper, language, signal, bytes)
      signal.throwIfAborted()
      ready = { language, until: Date.now() + 300_000 }
      return result
    } catch (error) { ready = null; throw error }
  }
}

function microphonePcm(row: Record<string, unknown>): Uint8Array {
  if (row.mediaType !== 'audio/pcm' || !(row.bytes instanceof Uint8Array) || !row.bytes.length
    || row.bytes.length % 2 !== 0 || row.bytes.length > 16000 * 2 * 301) {
    throw new Error('Invalid microphone audio. Record up to five minutes.')
  }
  return row.bytes
}

function untilAborted<T>(work: Promise<T>, signal: AbortSignal): Promise<T> {
  return new Promise((resolve, reject) => {
    const abort = (): void => reject(new Error('Dictation stopped.'))
    if (signal.aborted) abort()
    signal.addEventListener('abort', abort, { once: true })
    void work.then(resolve, reject).finally(() => signal.removeEventListener('abort', abort))
  })
}

export async function desktopDictation(
  action: 'check' | 'transcribe', value: unknown, signal: AbortSignal,
  env: Environment, helper: string | null, local = runAppleSpeech,
  parakeet: Pick<LocalSpeech, 'warm' | 'transcribe'> | null = null,
  tinyasr: Pick<TinyAsr, 'check' | 'transcribe'> | null = null,
): Promise<string | boolean> {
  if (!value || typeof value !== 'object') throw new Error('Invalid dictation request')
  const row = value as Record<string, unknown>, language = dictationLanguage(row.language)
  if (row.engine === 'parakeet') {
    if (!parakeet) throw new Error('This build does not include the Parakeet speech engine.')
    if (action === 'check') { await untilAborted(parakeet.warm(), signal); return true }
    return untilAborted(parakeet.transcribe(microphonePcm(row)), signal)
  }
  if (row.engine === 'tinyasr') {
    if (!tinyasr) throw new Error('This build does not include Built-In ASR.')
    if (action === 'check') { await untilAborted(tinyasr.check(language), signal); return true }
    return untilAborted(tinyasr.transcribe(language, microphonePcm(row), signal), signal)
  }
  if (row.engine === 'apple') {
    if (!helper) throw new Error('On-device speech requires macOS 26 or later and a build with Apple Speech.')
    if (action === 'check') { await local(helper, language, signal); return true }
    return local(helper, language, signal, microphonePcm(row))
  }
  if (row.engine !== 'provider') throw new Error('Choose a transcription method in Settings → Voice.')
  const port = dictationPort(env)
  return action === 'check' ? true : transcribeDictation(value, port, signal)
}
