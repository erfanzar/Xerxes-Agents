// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { spawn } from 'node:child_process'
import type { SpeechPipe } from './localSpeech.js'
import { dictationLanguage } from './voice.js'

/** NDJSON phrase accumulator; volatile text stays uncommitted on EOF. */
export class SpeechPhrases {
  private stable = ''
  private volatile = ''
  private buffer = ''
  private changed = false

  push(chunk: string): void {
    this.buffer += chunk
    if (this.buffer.length > 256 * 1024) throw new Error('Invalid speech response')
    for (let end; (end = this.buffer.indexOf('\n')) >= 0;) {
      const row = JSON.parse(this.buffer.slice(0, end)) as { text?: unknown; final?: unknown; restart?: unknown }
      this.buffer = this.buffer.slice(end + 1)
      if (!row || typeof row.text !== 'string' || typeof row.final !== 'boolean' || row.text.length + this.stable.length > 128 * 1024) {
        throw new Error('Invalid speech phrase')
      }
      if (row.restart === true) this.stable = '' // The helper corrected the language and reads the recording again.
      if (row.final) this.stable += row.text
      this.volatile = row.final ? '' : row.text
      this.changed = true
    }
  }

  preview(): string | null {
    if (!this.changed) return null
    this.changed = false
    return (this.stable + this.volatile).trim()
  }

  final(): string {
    if (this.buffer.length) throw new Error('Incomplete speech response')
    return this.stable.trim()
  }
}

/** One recording through a fixed bundled helper: PCM on stdin, NDJSON phrases on stdout. */
export function openPipe(helper: string, args: readonly string[], name: string, env?: NodeJS.ProcessEnv): SpeechPipe {
  const child = spawn(helper, args, { stdio: ['pipe', 'pipe', 'pipe'], ...(env ? { env } : {}) }), phrases = new SpeechPhrases()
  let stopped = false, writing = false, received = 0, detail = ''
  const timeout = setTimeout(() => child.kill('SIGKILL'), 330_000); timeout.unref?.()
  const done = new Promise<string>((resolve, reject) => {
    const fail = (error: Error) => { child.kill(); reject(error) }
    child.once('error', fail); child.stdin.on('error', fail); child.stdout.on('error', fail)
    child.stderr.setEncoding('utf8').on('data', c => { detail = (detail + c).slice(-600) })
    child.stdout.setEncoding('utf8').on('data', (c: string) => { try { phrases.push(c) } catch { fail(new Error('Invalid live speech response.')) } })
    child.once('close', code => {
      clearTimeout(timeout)
      if (code !== 0 || !stopped) reject(new Error(detail.trim() || `${name} stopped before finishing.`))
      else try { resolve(phrases.final()) } catch (err) { reject(err) }
    })
  })
  return {
    done,
    async write(bytes: unknown) {
      if (writing || stopped || !(bytes instanceof Uint8Array) || !bytes.length || bytes.length % 2
        || bytes.length > 32_000 || received + bytes.length > 16_000 * 2 * 301) throw new Error('Invalid live microphone audio.')
      received += bytes.length; writing = true
      try {
        await new Promise<void>((res, rej) => { child.stdin.write(bytes, err => (err ? rej(err) : res())) })
        return phrases.preview()
      } finally { writing = false }
    },
    finish() {
      if (writing || stopped || !received) throw new Error('No complete recording.')
      stopped = true; child.stdin.end(); return done
    },
    cancel() { child.kill('SIGKILL') },
  }
}

const openApple = (helper: string, language: string): SpeechPipe => openPipe(helper, ['stream', language], 'Apple Speech')

/** Engines other than Apple Speech. A missing one fails; it never falls through to another. */
export interface LocalEngines { readonly parakeet?: () => SpeechPipe; readonly tinyasr?: (language: string) => SpeechPipe }

/** Scoped to one renderer. Late chunks or cancellation cannot touch a new take. */
export class LiveSpeech {
  private active: { id: string; pipe: SpeechPipe } | undefined
  constructor(private readonly launch = openApple) {}
  get busy(): boolean { return Boolean(this.active) }
  cancel(): void { const cur = this.active; this.active = undefined; cur?.pipe.cancel() }

  async handle(action: string, value: unknown, helper: string | null, engines: LocalEngines = {}): Promise<string | null> {
    if (!value || typeof value !== 'object') throw new Error('Invalid voice request.')
    const { id, engine, language, bytes } = value as Record<string, unknown>
    if (typeof id !== 'string' || !/^[a-zA-Z0-9-]{1,64}$/.test(id)) throw new Error('Invalid voice session.')
    if (action === 'stream-start') {
      if (this.active) throw new Error('Already dictating.')
      const pipe = engine === 'parakeet' ? engines.parakeet?.() : engine === 'tinyasr' ? engines.tinyasr?.(dictationLanguage(language)) : helper ? this.launch(helper, dictationLanguage(language)) : undefined
      if (!pipe) throw new Error('Live on-device speech is unavailable.')
      this.active = { id, pipe }
      const clear = () => { if (this.active?.pipe === pipe) this.active = undefined }
      void pipe.done.then(clear, clear)
      return null
    }
    if (action === 'stream-cancel') { if (this.active?.id === id) this.cancel(); return null }
    if (this.active?.id !== id) throw new Error('Voice session ended.')
    if (action === 'stream-audio') return this.active.pipe.write(bytes)
    if (action === 'stream-finish') return this.active.pipe.finish()
    throw new Error('Unknown voice action.')
  }
}
