// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { execFile } from 'node:child_process'
import { OpenAiCompatibleTranscriptionPort, type TranscriptionPort } from '../../tools/transcription.js'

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

export async function desktopDictation(
  action: 'check' | 'transcribe', value: unknown, signal: AbortSignal,
  env: Environment, helper: string | null, local = runAppleSpeech,
): Promise<string | boolean> {
  if (!value || typeof value !== 'object') throw new Error('Invalid dictation request')
  const row = value as Record<string, unknown>, language = dictationLanguage(row.language)
  if (row.engine === 'apple') {
    if (!helper) throw new Error('On-device speech requires macOS 26 or later and a build with Apple Speech.')
    if (action === 'check') { await local(helper, language, signal); return true }
    if (row.mediaType !== 'audio/pcm' || !(row.bytes instanceof Uint8Array) || !row.bytes.length
      || row.bytes.length % 2 !== 0 || row.bytes.length > 16000 * 2 * 301) {
      throw new Error('Invalid microphone audio. Record up to five minutes.')
    }
    return local(helper, language, signal, row.bytes)
  }
  if (row.engine !== 'provider') throw new Error('Choose a transcription method in Settings → Voice.')
  const port = dictationPort(env)
  return action === 'check' ? true : transcribeDictation(value, port, signal)
}
