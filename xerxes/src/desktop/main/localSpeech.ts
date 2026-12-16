// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** App side of on-device dictation: one helper process shared by every window, ended when idle. */

import { fork } from 'node:child_process'

type Unsent<T> = T extends unknown ? Omit<T, 'id'> : never
export type SpeechRequest = { readonly id: number } & (
  | { readonly action: 'load'; readonly path: string }
  | { readonly action: 'start' | 'finish' | 'cancel'; readonly take: number }
  | { readonly action: 'audio'; readonly take: number; readonly bytes: Uint8Array }
  | { readonly action: 'transcribe'; readonly bytes: Uint8Array })
export type SpeechReply = { readonly id: number } & ({ readonly text: string | null } | { readonly error: string })

export interface SpeechProcess {
  send(request: SpeechRequest): void
  kill(): void
}
export type LaunchSpeech = (onReply: (reply: SpeechReply) => void, onExit: (detail: string) => void) => SpeechProcess

export interface SpeechPipe {
  readonly done: Promise<string>
  write(bytes: unknown): Promise<string | null>
  finish(): Promise<string>
  cancel(): void
}

const MAX_BYTES = 16_000 * 2 * 301
const LOAD_MS = 120_000, REPLY_MS = 60_000, IDLE_MS = 5 * 60_000
/** The helper needs paths and graphics settings, never the app's credentials. */
const HELPER_ENV = ['HOME', 'PATH', 'TMPDIR', 'TMP', 'TEMP', 'LANG', 'USERPROFILE', 'SystemRoot', 'APPDATA', 'LOCALAPPDATA',
  'LD_LIBRARY_PATH', 'XDG_CACHE_HOME', 'XDG_DATA_DIRS', 'XDG_RUNTIME_DIR', 'DISPLAY', 'WAYLAND_DISPLAY', 'VK_ICD_FILENAMES', 'VK_DRIVER_FILES']

export function forkSpeech(script: string, execPath = process.execPath): LaunchSpeech {
  return (onReply, onExit) => {
    const env: Record<string, string> = { ELECTRON_RUN_AS_NODE: '1' }
    for (const key of HELPER_ENV) { const value = process.env[key]; if (value !== undefined) env[key] = value }
    const child = fork(script, [], { execPath, execArgv: [], env, serialization: 'advanced', stdio: ['ignore', 'ignore', 'pipe', 'ipc'] })
    let detail = '', ended = false
    const exit = (reason: string): void => { if (!ended) { ended = true; onExit(reason) } }
    child.stderr?.setEncoding('utf8').on('data', (chunk: string) => { detail = (detail + chunk).slice(-600) })
    child.on('message', reply => onReply(reply as SpeechReply))
    child.once('error', error => exit(error.message))
    child.once('exit', (code, signal) => exit(detail.trim() || `exit ${code ?? signal}`))
    return {
      send(request) { child.send(request, error => { if (error) { child.kill('SIGKILL'); exit(error.message) } }) },
      kill() { child.kill('SIGKILL') },
    }
  }
}

interface Helper {
  readonly process: SpeechProcess
  readonly pending: Map<number, { resolve(text: string | null): void; reject(error: Error): void }>
  loaded?: Promise<void>
}

export interface LocalSpeechOptions {
  readonly launch: LaunchSpeech
  /** Resolves to a verified model file, or rejects with what the person should do. */
  readonly model: () => Promise<string>
  readonly idleMs?: number
  readonly replyMs?: number
}

export class LocalSpeech {
  private helper: Helper | undefined
  private ids = 0
  private busy = false
  private idle: ReturnType<typeof setTimeout> | undefined

  constructor(private readonly options: LocalSpeechOptions) {}

  /** Fails at once when the model is missing. Loading continues while the microphone opens. */
  async warm(): Promise<void> {
    await this.options.model()
    this.prepare().catch(() => {}) // The recording retries the load and reports its failure.
  }

  /** Loads the model so the first words do not wait for it. */
  async prepare(): Promise<void> {
    const path = await this.options.model(), helper = this.helper ?? this.start()
    helper.loaded ??= this.request(helper, { action: 'load', path }, LOAD_MS).then(() => {})
    try { await helper.loaded } catch (error) { this.drop(helper, error as Error); throw error }
    this.rest()
  }

  open(): SpeechPipe {
    this.claim()
    const take = ++this.ids
    let ended = false, stopped = false, writing = false, received = 0, helper: Helper | undefined
    let settle!: (text: string) => void, fail!: (error: Error) => void
    const done = new Promise<string>((resolve, reject) => { settle = resolve; fail = reject })
    done.catch(() => {}) // The caller also sees the failure from write() or finish().
    const end = (): void => { if (!ended) { ended = true; this.release() } }
    const started = this.prepare().then(async () => {
      if (ended) throw new Error('Voice session ended.')
      helper = this.helper
      if (!helper) throw new Error('On-device speech stopped. Try again.')
      await this.request(helper, { action: 'start', take })
    })
    started.catch((error: Error) => { end(); fail(error) })
    const ask = async (request: Unsent<SpeechRequest>): Promise<string | null> => {
      try {
        await started
        if (ended) throw new Error('Voice session ended.')
        return await this.request(helper!, request)
      } catch (error) { end(); fail(error as Error); throw error }
    }
    return {
      done,
      write: async bytes => {
        if (writing || stopped || ended || !(bytes instanceof Uint8Array) || !bytes.length || bytes.length % 2
          || bytes.length > 32_000 || received + bytes.length > MAX_BYTES) throw new Error('Invalid live microphone audio.')
        received += bytes.length; writing = true
        try { return await ask({ action: 'audio', take, bytes }) } finally { writing = false }
      },
      finish: () => {
        if (writing || stopped || ended || !received) throw new Error('No complete recording.')
        stopped = true
        void ask({ action: 'finish', take }).then(text => { end(); settle(text ?? '') }, () => {})
        return done
      },
      cancel: () => {
        if (ended) return
        end()
        if (helper) void this.request(helper, { action: 'cancel', take }).catch(() => {})
        fail(new Error('Dictation stopped.'))
      },
    }
  }

  /** Whole recording at once. Used when live recognition failed part-way. */
  async transcribe(bytes: Uint8Array): Promise<string> {
    if (!bytes.length || bytes.length % 2 || bytes.length > MAX_BYTES) throw new Error('Invalid microphone audio. Record up to five minutes.')
    this.claim()
    try {
      await this.prepare()
      if (!this.helper) throw new Error('On-device speech stopped. Try again.')
      return await this.request(this.helper, { action: 'transcribe', bytes }) ?? ''
    } finally { this.release() }
  }

  /** Ends the helper. Ending the process is the only way to get all of its memory back. */
  stop(): void { if (this.helper) this.drop(this.helper, new Error('On-device speech stopped.')) }

  private claim(): void {
    if (this.busy) throw new Error('Another window is already dictating.')
    this.busy = true; clearTimeout(this.idle)
  }

  private release(): void { this.busy = false; this.rest() }

  private rest(): void {
    clearTimeout(this.idle)
    if (this.busy || !this.helper) return
    this.idle = setTimeout(() => this.stop(), this.options.idleMs ?? IDLE_MS)
    this.idle.unref?.()
  }

  private start(): Helper {
    const pending: Helper['pending'] = new Map()
    const process = this.options.launch(reply => {
      const waiting = pending.get(reply.id)
      if (!waiting) return
      pending.delete(reply.id)
      if ('error' in reply) waiting.reject(new Error(reply.error)); else waiting.resolve(reply.text)
    }, detail => {
      if (this.helper !== helper) return // We ended it ourselves.
      console.warn('On-device speech helper ended:', detail)
      this.drop(helper, new Error('On-device speech stopped unexpectedly. Try again.'))
    })
    const helper: Helper = { process, pending }
    this.helper = helper
    return helper
  }

  private drop(helper: Helper, error: Error): void {
    if (this.helper === helper) { this.helper = undefined; clearTimeout(this.idle) }
    for (const waiting of helper.pending.values()) waiting.reject(error)
    helper.pending.clear()
    helper.process.kill()
  }

  private request(helper: Helper, request: Unsent<SpeechRequest>, limit = this.options.replyMs ?? REPLY_MS): Promise<string | null> {
    if (this.helper !== helper) return Promise.reject(new Error('On-device speech stopped. Try again.'))
    const id = ++this.ids
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => this.drop(helper, new Error('On-device speech stopped responding. Try again.')), limit)
      timer.unref?.()
      helper.pending.set(id, {
        resolve(text) { clearTimeout(timer); resolve(text) },
        reject(error) { clearTimeout(timer); reject(error) },
      })
      helper.process.send({ ...request, id } as SpeechRequest)
    })
  }
}
