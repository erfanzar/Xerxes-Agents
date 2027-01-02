// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Speech from the owner's phone, recognized by the Built-In ASR that ships inside the Mac app. Audio stays in memory. */

import { existsSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { HUB_SPEECH_MAX_BYTES } from '../../client/hubSpeech.js'
import { BUILT_IN_ASR } from '../../desktop/main/speechModel.js'
import { TinyAsr, withQuietEdges } from '../../desktop/main/tinyAsr.js'

export type HubSpeechFailure = 'speech_unavailable' | 'speech_busy' | 'speech_timeout' | 'speech_language' | 'speech_failed' | 'invalid_audio'

/** Its message is written for the owner and never holds audio, text that was heard, or a path. */
export class HubSpeechError extends Error {
  constructor(readonly code: HubSpeechFailure, message: string) { super(message); this.name = 'HubSpeechError' }
}

export interface HubSpeech {
  readonly available: boolean
  transcribe(pcm: Uint8Array, signal: AbortSignal): Promise<string>
}

export const SPEECH_UNAVAILABLE = 'This Hub cannot recognize speech. Voice needs a Hub that runs from the Xerxes app on a Mac.'
export const SPEECH_TIMEOUT_MS = 30_000, SPEECH_MAX_ACTIVE = 2

export interface BuiltInSpeechOptions {
  /** Where Desktop keeps the language models the owner downloaded. */
  readonly modelsDirectory: string
  /** The folder that holds the helper and its built-in models. Null when this build has none. */
  readonly appDirectory?: string | null
  readonly timeoutMs?: number
  readonly engine?: Pick<TinyAsr, 'transcribe'>
}

const HELPER = 'xerxes-tinyasr'

/** Beside the runtime inside the Mac app, or in the build output of a source checkout. */
export function speechAppDirectory(base: string = import.meta.url): string | null {
  return ['../app', './desktop', '../../../dist/desktop'].map(rel => fileURLToPath(new URL(rel, base)))
    .find(dir => existsSync(join(dir, HELPER)) && existsSync(join(dir, BUILT_IN_ASR))) ?? null
}

export function createBuiltInSpeech(options: BuiltInSpeechOptions): HubSpeech {
  const directory = options.appDirectory === undefined ? speechAppDirectory() : options.appDirectory
  const engine = options.engine ?? (directory === null ? undefined : new TinyAsr({
    helper: join(directory, HELPER), builtIn: join(directory, BUILT_IN_ASR), directory: options.modelsDirectory,
    systemLanguages: () => [Intl.DateTimeFormat().resolvedOptions().locale],
  }))
  let active = 0
  return {
    available: engine !== undefined,
    async transcribe(pcm, signal) {
      if (!engine) throw new HubSpeechError('speech_unavailable', SPEECH_UNAVAILABLE)
      if (!pcm.length || pcm.length % 2 || pcm.length > HUB_SPEECH_MAX_BYTES) throw new HubSpeechError('invalid_audio', 'The recording is empty, incomplete or longer than 30 seconds.')
      if (active >= SPEECH_MAX_ACTIVE) throw new HubSpeechError('speech_busy', 'Your Mac is still working on earlier speech. Try again in a moment.')
      const timeout = AbortSignal.timeout(options.timeoutMs ?? SPEECH_TIMEOUT_MS)
      active += 1
      // No language means automatic: English, Persian and whatever the owner downloaded in Desktop.
      try { return (await engine.transcribe('', withQuietEdges(pcm), AbortSignal.any([signal, timeout]))).trim() }
      catch (error) {
        if (timeout.aborted) throw new HubSpeechError('speech_timeout', 'Your Mac took too long to recognize that. Try again.')
        const heard = error instanceof Error ? /^This sounds like [^.]{1,60}\./u.exec(error.message)?.[0] : undefined
        if (heard) throw new HubSpeechError('speech_language', `${heard} Download that language in Xerxes on your Mac, under Settings → Voice.`)
        throw new HubSpeechError('speech_failed', 'Speech recognition stopped on your Mac. Try again.')
      } finally { active -= 1 }
    },
  }
}
