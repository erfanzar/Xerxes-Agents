// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Built-In ASR: dictation with Telegram's TinyASR. One small model per language group, one helper process per recording. */

import { existsSync } from 'node:fs'
import { join } from 'node:path'
import { openPipe } from './liveSpeech.js'
import type { SpeechPipe } from './localSpeech.js'
import {
  BUILT_IN_PACKS, SILERO_VAD, SpeechModelStore, TINYASR_PACKS, tinyAsrLanguages, tinyAsrPack, TINYLID,
  type SpeechModelOptions, type SpeechModelState, type TinyAsrPack,
} from './speechModel.js'
import { dictationLanguage } from './voice.js'

export interface TinyAsrOptions extends Omit<SpeechModelOptions, 'files'> {
  readonly helper: string
  /** The models that ship with the app. */
  readonly builtIn: string
  /** The owner's languages, first choice first. Automatic listens for these too when their pack is installed. */
  readonly systemLanguages: () => readonly string[]
  readonly launch?: typeof openPipe
}

/**
 * The helper's whole environment, so it cannot see the app's credentials. The setting asks macOS to return freed
 * memory: about 140 MB in use instead of 360 MB, with the same text. Without it only the memory use differs.
 */
const HELPER_ENV = { MallocSpaceEfficient: '1' }

/** Half a second of silence on each side of 16 kHz, 16-bit audio. Without it a lone short word such as "Stop" comes back empty. */
const QUIET_BYTES = 16_000
export function withQuietEdges(pcm: Uint8Array): Uint8Array {
  const padded = new Uint8Array(pcm.length + 2 * QUIET_BYTES)
  padded.set(pcm, QUIET_BYTES)
  return padded
}

const isBuiltIn = (pack: TinyAsrPack): boolean => BUILT_IN_PACKS.includes(pack)

export class TinyAsr {
  private readonly stores = new Map<TinyAsrPack, SpeechModelStore>()

  constructor(private readonly options: TinyAsrOptions) {}

  /** The download for a dictation language, or null when it needs none. Languages in the same pack share it. */
  model(language: unknown): SpeechModelStore | null {
    const tag = dictationLanguage(language)
    if (!tag) return null
    const { pack } = tinyAsrPack(tag)
    return isBuiltIn(pack) ? null : this.store(pack)
  }

  async state(language: unknown): Promise<SpeechModelState> { return await this.model(language)?.state() ?? { phase: 'built-in', total: 0 } }

  async check(language: unknown): Promise<void> {
    if (await this.model(language)?.ready() === false) throw new Error('Download the speech model for this language in Settings → Voice first.')
  }

  /** No language means automatic: the helper hears which of the installed ones is spoken. */
  open(language: unknown, mode: 'stream' | 'transcribe' = 'stream'): SpeechPipe {
    const tag = dictationLanguage(language), { helper, builtIn, launch = openPipe } = this.options
    const languages = tag ? [tinyAsrPack(tag)] : this.installed()
    return launch(helper, [
      mode, join(builtIn, SILERO_VAD.name), join(builtIn, TINYLID.name), ...languages.map(({ pack, language: code }) => `${code}=${this.path(pack)}`),
    ], 'Built-In ASR', HELPER_ENV)
  }

  /** Whole recording at once. Used when live recognition failed part-way. */
  async transcribe(language: unknown, bytes: Uint8Array, signal: AbortSignal): Promise<string> {
    await this.check(language)
    signal.throwIfAborted()
    const pipe = this.open(language, 'transcribe'), cancel = (): void => pipe.cancel()
    pipe.done.catch(() => {}) // Also reported by write() or finish().
    signal.addEventListener('abort', cancel, { once: true })
    try {
      for (let at = 0; at < bytes.length; at += 32_000) await pipe.write(bytes.subarray(at, at + 32_000))
      return await pipe.finish()
    } catch (error) { pipe.cancel(); throw otherLanguage(error) ?? error }
    finally { signal.removeEventListener('abort', cancel) }
  }

  async cancelDownloads(): Promise<void> { await Promise.all([...this.stores.values()].map(store => store.cancel())) }

  /**
   * What automatic chooses from: the owner's own languages, English and Persian, and whatever was downloaded.
   * Russian and Ukrainian ship inside the English pack, but listening for them made short English harder to place,
   * so they count only when they are among the owner's languages.
   */
  private installed(): { readonly pack: TinyAsrPack; readonly language: string }[] {
    const own = this.options.systemLanguages().flatMap(tag => { try { return [tinyAsrPack(tag)] } catch { return [] } })
    const packs = (Object.keys(TINYASR_PACKS) as TinyAsrPack[]).filter(pack => !isBuiltIn(pack) && existsSync(this.path(pack)))
    const all = [...own, ...['en', 'fa', ...packs.flatMap(tinyAsrLanguages)].map(tinyAsrPack)]
    const seen = new Set<string>()
    return all.filter(({ pack, language }) => {
      const base = language.split('-')[0]!
      if (seen.has(base) || !isBuiltIn(pack) && !packs.includes(pack)) return false
      seen.add(base)
      return true
    })
  }

  private path(pack: TinyAsrPack): string { return isBuiltIn(pack) ? join(this.options.builtIn, TINYASR_PACKS[pack].name) : this.store(pack).paths[0]! }

  private store(pack: TinyAsrPack): SpeechModelStore {
    let store = this.stores.get(pack)
    if (!store) {
      const { directory, fetch, freeBytes, stallMs } = this.options
      store = new SpeechModelStore({
        directory: join(directory, 'tinyasr', pack), files: [TINYASR_PACKS[pack]],
        ...(fetch ? { fetch } : {}), ...(freeBytes ? { freeBytes } : {}), ...(stallMs === undefined ? {} : { stallMs }),
      })
      this.stores.set(pack, store)
    }
    return store
  }
}

export const NO_CALL_SPEECH = 'This build does not include Built-In ASR, so live voice cannot hear you. Reinstall Xerxes to restore it.'
const MAX_CALL_CLIP_BYTES = 30 * 16_000 * 2, CALL_CLIP_TIMEOUT_MS = 30_000

/** One clip of a live call. A language that automatic cannot write is an answer, not a fault: the call goes on. */
export async function transcribeCallClip(asr: Pick<TinyAsr, 'transcribe'> | null, bytes: unknown, signal: AbortSignal): Promise<string | { readonly otherLanguage: string }> {
  if (!asr) throw new Error(NO_CALL_SPEECH)
  if (!(bytes instanceof Uint8Array) || !bytes.length || bytes.length % 2 || bytes.length > MAX_CALL_CLIP_BYTES) throw new Error('Invalid call audio')
  try { return (await asr.transcribe('', withQuietEdges(bytes), AbortSignal.any([signal, AbortSignal.timeout(CALL_CLIP_TIMEOUT_MS)]))).trim() }
  catch (error) {
    const heard = error instanceof Error ? /^This sounds like [^.]{1,60}\./u.exec(error.message)?.[0] : undefined
    if (heard) return { otherLanguage: `${heard} Download that language in Voice settings to use it in calls.` }
    throw error
  }
}

/** The helper stops with `language:de` when a recording is clearly in a language that automatic cannot write. */
function otherLanguage(error: unknown): Error | undefined {
  const code = error instanceof Error ? /^language:([a-zA-Z-]{2,20})$/u.exec(error.message)?.[1] : undefined
  if (!code) return undefined
  const name = new Intl.DisplayNames(['en'], { type: 'language', fallback: 'code' }).of(code.split('-')[0]!) ?? code
  return new Error(`This sounds like ${name}. Choose that language or another method in Settings → Voice.`)
}
