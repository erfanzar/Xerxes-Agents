// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Pinned on-device dictation models, verified before use. English and Persian ship with the app; others download only on request. */

import { createHash } from 'node:crypto'
import { createReadStream, createWriteStream } from 'node:fs'
import { mkdir, open, rename, rm, stat, statfs } from 'node:fs/promises'
import { join } from 'node:path'
import { pipeline } from 'node:stream/promises'
import { createGunzip } from 'node:zlib'

export interface SpeechModelFile {
  /** Name on disk. */
  readonly name: string
  readonly url: string
  /** Size and checksum of the download. */
  readonly size: number
  readonly sha256: string
  /** Set when the download is gzipped: the size on disk after unpacking. */
  readonly unpacked?: number
}

/** NVIDIA Parakeet Unified English 0.6B, 8-bit GGUF. NVIDIA Open Model License. */
export const PARAKEET_MODEL: SpeechModelFile = Object.freeze({
  name: 'parakeet-unified-en-0.6b-Q8_0.gguf',
  url: 'https://huggingface.co/handy-computer/parakeet-unified-en-0.6b-gguf/resolve/7e948f21b7bdbac698d3318db9d350f1096f3b6c/parakeet-unified-en-0.6b-Q8_0.gguf',
  size: 731_357_568,
  sha256: '4b50b6dd862bf6e346929aaf4f5eaacec003bfa3f56462d6c874b41ef2f38795',
})

const TINYASR = 'https://huggingface.co/TelegramMessenger/TinyASR/resolve/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/models'
const tinyAsrFile = (name: string, size: number, unpacked: number, sha256: string): SpeechModelFile =>
  Object.freeze({ name, url: `${TINYASR}/${name}.gz`, size, unpacked, sha256 })

/** Finds speech in the audio. Every language pack needs it. Silero VAD, MIT. */
export const SILERO_VAD = tinyAsrFile('silero_vad.onnx', 1_936_861, 2_204_103, '4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13')

/** Hears which language is spoken. TinyASR's tinylid, Apache-2.0. */
export const TINYLID = tinyAsrFile('tinylid.bin', 3_877_996, 4_443_098, '40237963d6012b31ac8a62a3efe887f0a1a1a07ed6dd99bf0b3e48b739029876')

/** Telegram TinyASR language packs, Apache-2.0. English uses en-ru-uk: en-fa made more mistakes in both of its languages. */
export const TINYASR_PACKS = Object.freeze({
  ar: tinyAsrFile('ar.tzf', 31_288_180, 47_732_701, 'ab77dcb6a17fd2b4b0d0ecf1534f6b1147ab28dbabcd6e5a4c4340bdd5eeb4e3'),
  'en-es-it-pt': tinyAsrFile('en-es-it-pt.tzf', 32_201_841, 36_923_569, '7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20'),
  'en-ru-uk': tinyAsrFile('en-ru-uk.tzf', 33_400_935, 38_257_705, '5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53'),
  fa: tinyAsrFile('fa.tzf', 35_815_690, 40_114_515, '88dce8f9af55e337f325834222808017fe5764a35e5a8ac52375b4779808e71f'),
  'fr-de': tinyAsrFile('fr-de.tzf', 32_274_593, 37_013_290, 'bad824503ae2250abab9004e36e863746e540209e01200a2294314e185a6b226'),
  'hi-mr-ur': tinyAsrFile('hi-mr-ur.tzf', 31_845_582, 42_916_681, 'e3e961db0dfb0fc7508b70015280a1e7aae97d5a458840ca08b7d475e59a94ed'),
  ja: tinyAsrFile('ja.tzf', 38_764_152, 43_302_166, 'a45ae9ceefd835f445129186d305162ee40a2c7603b2c8bd762e4a51cbb303d7'),
  ko: tinyAsrFile('ko.tzf', 37_771_646, 42_241_406, '90628502ceb88b0d06f7d47a0d01f2a2c5be7ff5df940050c8a58837396a24f0'),
  'nl-sv-no-da-is-af': tinyAsrFile('nl-sv-no-da-is-af.tzf', 38_278_216, 42_774_575, 'f3953e13b986071c11fc333ae6d9ca973fc0a67e9364fb5203e4ac7082e8d234'),
  'tr-az': tinyAsrFile('tr-az.tzf', 31_313_496, 37_020_527, '8c24de3262e4615cb0734a32be7ebf9e48eaddf60d9a9bfd4f95d16bb0691a78'),
  zh: tinyAsrFile('zh.tzf', 37_248_428, 49_852_403, '533cd1ccf30fc6f4e0308dfa81f80f0323bacc51a927c1850a24e7a8e176bb59'),
})
export type TinyAsrPack = keyof typeof TINYASR_PACKS

/** English and Persian work without a download. These files ship in this folder of the app. */
export const BUILT_IN_ASR = 'asr'
export const BUILT_IN_PACKS: readonly TinyAsrPack[] = ['en-ru-uk', 'fa']
export const BUILT_IN_ASR_FILES: readonly SpeechModelFile[] = [...BUILT_IN_PACKS.map(pack => TINYASR_PACKS[pack]), SILERO_VAD, TINYLID]

const TINYASR_LANGUAGES: Readonly<Record<string, TinyAsrPack>> = {
  en: 'en-ru-uk', ru: 'en-ru-uk', uk: 'en-ru-uk', fa: 'fa', ar: 'ar', zh: 'zh', ja: 'ja', ko: 'ko', fr: 'fr-de', de: 'fr-de',
  es: 'en-es-it-pt', it: 'en-es-it-pt', pt: 'en-es-it-pt', hi: 'hi-mr-ur', mr: 'hi-mr-ur', ur: 'hi-mr-ur', tr: 'tr-az', az: 'tr-az',
  nl: 'nl-sv-no-da-is-af', sv: 'nl-sv-no-da-is-af', da: 'nl-sv-no-da-is-af', is: 'nl-sv-no-da-is-af', af: 'nl-sv-no-da-is-af',
}

/** Every language of a downloadable pack. */
export const tinyAsrLanguages = (pack: TinyAsrPack): string[] => Object.keys(TINYASR_LANGUAGES).filter(code => TINYASR_LANGUAGES[code] === pack)

/** The pack for a dictation language such as fa-IR, and the name that pack gives the language. */
export function tinyAsrPack(tag: string): { readonly pack: TinyAsrPack; readonly language: string } {
  const base = tag.toLowerCase().split('-')[0]!
  if (!Object.hasOwn(TINYASR_LANGUAGES, base)) throw new Error('Built-In ASR does not cover this language. Choose another in Settings → Voice.')
  return { pack: TINYASR_LANGUAGES[base]!, language: base === 'zh' ? /-(?:Hant|TW|HK|MO)\b/iu.test(tag) ? 'zh-Hant' : 'zh-Hans' : base }
}

export type SpeechModelState =
  | { readonly phase: 'missing' | 'ready' | 'built-in'; readonly total: number }
  | { readonly phase: 'downloading'; readonly total: number; readonly received: number }
  | { readonly phase: 'error'; readonly total: number; readonly message: string }

type Fetch = (url: string, init?: RequestInit) => Promise<Response>
export interface SpeechModelOptions {
  readonly directory: string
  /** Everything the engine needs. Downloaded, checked and removed together. */
  readonly files?: readonly SpeechModelFile[]
  readonly fetch?: Fetch
  readonly freeBytes?: (directory: string) => Promise<number>
  readonly stallMs?: number
}

const diskFree = async (directory: string): Promise<number> => { const s = await statfs(directory); return s.bavail * s.bsize }

/** One per app. Every window reads the same state, so a download survives closing Settings. */
export class SpeechModelStore {
  readonly paths: readonly string[]
  private readonly files: readonly SpeechModelFile[]
  private readonly total: number
  private job: { readonly controller: AbortController; readonly done: Promise<void>; received: number } | undefined
  private failure = ''

  constructor(private readonly options: SpeechModelOptions) {
    this.files = options.files ?? [PARAKEET_MODEL]
    this.paths = this.files.map(file => join(options.directory, file.name))
    this.total = this.files.reduce((sum, file) => sum + file.size, 0)
  }

  async ready(): Promise<boolean> {
    return (await Promise.all(this.files.map((_, index) => this.has(index)))).every(Boolean)
  }

  /** A file only gets its final name after its checksum matched, so the size is enough here. */
  private async has(index: number): Promise<boolean> {
    const { size, unpacked } = this.files[index]!
    const found = await stat(this.paths[index]!).catch((error: NodeJS.ErrnoException) => { if (error.code === 'ENOENT') return null; throw error })
    return found?.isFile() === true && found.size === (unpacked ?? size)
  }

  async state(): Promise<SpeechModelState> {
    const { total } = this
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
    for (const path of this.paths) await rm(path, { force: true })
  }

  private async download(controller: AbortController, progress: (received: number) => void): Promise<void> {
    if (await this.ready()) return
    await mkdir(this.options.directory, { recursive: true, mode: 0o700 })
    // Leave room for the rest of the system as well as the model.
    const needed = this.files.reduce((sum, file) => sum + file.size + (file.unpacked ?? 0), 0)
    if (await (this.options.freeBytes ?? diskFree)(this.options.directory) < needed + 500_000_000) {
      throw new Error(`Not enough disk space. The speech model needs ${Math.ceil(needed / 1e6)} MB plus some free room.`)
    }
    let before = 0
    for (const [index, file] of this.files.entries()) {
      if (!await this.has(index)) await this.fetchFile(file, this.paths[index]!, controller, received => progress(before + received))
      before += file.size
      progress(before)
    }
  }

  private async fetchFile(file: SpeechModelFile, path: string, controller: AbortController, progress: (received: number) => void): Promise<void> {
    const { signal } = controller, partial = `${path}.part`, unpacking = `${path}.unpack`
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
      if (file.unpacked === undefined) { await rename(partial, path); return }
      clearTimeout(timer)
      await pipeline(createReadStream(partial), createGunzip(), createWriteStream(unpacking, { mode: 0o600 }), { signal })
      if ((await stat(unpacking)).size !== file.unpacked) throw new Error('The speech model download does not match the expected file.')
      await rename(unpacking, path)
    } finally {
      clearTimeout(timer)
      await handle?.close().catch(() => {})
      await rm(partial, { force: true })
      await rm(unpacking, { force: true })
    }
  }
}
