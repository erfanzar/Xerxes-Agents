// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Pinned on-device dictation model. Downloads only on request and is verified before use. */

import { createHash } from 'node:crypto'
import { mkdir, open, rename, rm, stat, statfs } from 'node:fs/promises'
import { join } from 'node:path'

export interface SpeechModelFile { readonly name: string; readonly url: string; readonly size: number; readonly sha256: string }

/** NVIDIA Parakeet Unified English 0.6B, 8-bit GGUF. NVIDIA Open Model License. */
export const PARAKEET_MODEL: SpeechModelFile = Object.freeze({
  name: 'parakeet-unified-en-0.6b-Q8_0.gguf',
  url: 'https://huggingface.co/handy-computer/parakeet-unified-en-0.6b-gguf/resolve/7e948f21b7bdbac698d3318db9d350f1096f3b6c/parakeet-unified-en-0.6b-Q8_0.gguf',
  size: 731_357_568,
  sha256: '4b50b6dd862bf6e346929aaf4f5eaacec003bfa3f56462d6c874b41ef2f38795',
})

export type SpeechModelState =
  | { readonly phase: 'missing' | 'ready'; readonly total: number }
  | { readonly phase: 'downloading'; readonly total: number; readonly received: number }
  | { readonly phase: 'error'; readonly total: number; readonly message: string }

type Fetch = (url: string, init?: RequestInit) => Promise<Response>
export interface SpeechModelOptions {
  readonly directory: string
  readonly file?: SpeechModelFile
  readonly fetch?: Fetch
  readonly freeBytes?: (directory: string) => Promise<number>
  readonly stallMs?: number
}

const diskFree = async (directory: string): Promise<number> => { const s = await statfs(directory); return s.bavail * s.bsize }

/** One per app. Every window reads the same state, so a download survives closing Settings. */
export class SpeechModelStore {
  readonly path: string
  private readonly file: SpeechModelFile
  private job: { readonly controller: AbortController; readonly done: Promise<void>; received: number } | undefined
  private failure = ''

  constructor(private readonly options: SpeechModelOptions) {
    this.file = options.file ?? PARAKEET_MODEL
    this.path = join(options.directory, this.file.name)
  }

  /** The file only gets its final name after its checksum matched, so the size is enough here. */
  async ready(): Promise<boolean> {
    const found = await stat(this.path).catch((error: NodeJS.ErrnoException) => { if (error.code === 'ENOENT') return null; throw error })
    return found?.isFile() === true && found.size === this.file.size
  }

  async state(): Promise<SpeechModelState> {
    const total = this.file.size
    if (this.job) return { phase: 'downloading', total, received: this.job.received }
    if (await this.ready()) return { phase: 'ready', total }
    return this.failure ? { phase: 'error', total, message: this.failure } : { phase: 'missing', total }
  }

  /** Starts in the background; read progress and failures from state(). */
  start(): void {
    if (this.job) return
    this.failure = ''
    const controller = new AbortController()
    const job = { controller, received: 0, done: Promise.resolve() }
    this.job = job
    job.done = this.download(controller, received => { job.received = received })
      .catch((error: unknown) => { if (!controller.signal.aborted || controller.signal.reason instanceof Error && controller.signal.reason.name === 'StallError') this.failure = error instanceof Error ? error.message : String(error) })
      .finally(() => { if (this.job === job) this.job = undefined })
  }

  async cancel(): Promise<void> {
    const job = this.job
    job?.controller.abort()
    await job?.done
    this.failure = ''
  }

  async remove(): Promise<void> {
    await this.cancel()
    await rm(this.path, { force: true })
  }

  private async download(controller: AbortController, progress: (received: number) => void): Promise<void> {
    if (await this.ready()) return
    const { signal } = controller, { file } = this, partial = `${this.path}.part`
    await mkdir(this.options.directory, { recursive: true, mode: 0o700 })
    // Leave room for the rest of the system as well as the model.
    if (await (this.options.freeBytes ?? diskFree)(this.options.directory) < file.size + 500_000_000) {
      throw new Error(`Not enough disk space. The speech model needs ${Math.ceil(file.size / 1e6)} MB plus some free room.`)
    }
    signal.throwIfAborted()
    const stalled = Object.assign(new Error('The download stopped responding. Check your connection and try again.'), { name: 'StallError' })
    let timer: ReturnType<typeof setTimeout> | undefined
    const alive = (): void => { clearTimeout(timer); timer = setTimeout(() => controller.abort(stalled), this.options.stallMs ?? 60_000); timer.unref?.() }
    let handle: Awaited<ReturnType<typeof open>> | undefined
    try {
      alive()
      const response = await (this.options.fetch ?? fetch)(file.url, { signal })
      if (!response.ok || !response.body) throw new Error(`The speech model download failed (${response.status}). Try again later.`)
      handle = await open(partial, 'w', 0o600)
      const hash = createHash('sha256'), reader = response.body.getReader()
      // End a stuck read ourselves; the abort check below then reports why.
      signal.addEventListener('abort', () => { void reader.cancel().catch(() => {}) }, { once: true })
      let received = 0
      try {
        for (;;) {
          const { done, value } = await reader.read()
          signal.throwIfAborted()
          if (done) break
          alive()
          received += value.byteLength
          if (received > file.size) throw new Error('The speech model download does not match the expected file.')
          hash.update(value)
          await handle.appendFile(value)
          progress(received)
        }
      } finally { void reader.cancel().catch(() => {}) }
      if (received !== file.size) throw new Error('The speech model download is incomplete. Try again.')
      if (hash.digest('hex') !== file.sha256) throw new Error('The speech model download does not match the expected file.')
      await handle.sync()
      await handle.close(); handle = undefined
      signal.throwIfAborted()
      await rename(partial, this.path)
    } finally {
      clearTimeout(timer)
      await handle?.close().catch(() => {})
      await rm(partial, { force: true })
    }
  }
}
