// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { spawn } from 'node:child_process'
import { constants, accessSync, statSync } from 'node:fs'
import { dirname } from 'node:path'

import { VOICE_MODELS } from '../../client/voiceModelManifest.js'
import { HubVoiceModelStore, type VoiceModelFetch } from '../../hub/voice/modelStore.js'
import { PHONON_BYTES, PHONON_MODEL, speakerId, speakerModel } from './phononManifest.js'

/** One process per live surface. The helper has no network or audio device
 * access in its interface. Only the main process supplies model paths. */
function startHelper(executable: string, checkpoint: string, speaker: string) {
  const child = spawn(executable, [checkpoint, speaker], {
    stdio: ['pipe', 'pipe', 'ignore'], env: { RAYON_NUM_THREADS: '4' },
  })
  const close = () => { if (!child.killed) child.kill('SIGKILL') }
  child.on('error', () => child.stdout.destroy())
  child.stdin.on('error', close)
  const input = child.stdout[Symbol.asyncIterator]()
  let buffer: Buffer = Buffer.alloc(0)
  async function read(length: number): Promise<Buffer> {
    while (buffer.length < length) {
      const part = await input.next()
      if (part.done || !Buffer.isBuffer(part.value)) throw new Error('Phonon stopped.')
      buffer = Buffer.concat([buffer, part.value])
    }
    const result = buffer.subarray(0, length)
    buffer = buffer.subarray(length)
    return result
  }
  const uint = async () => (await read(4)).readUInt32LE(0)
  const timed = async <T>(work: () => Promise<T>): Promise<T> => {
    const timer = setTimeout(close, 10_000)
    timer.unref?.()
    try { return await work() } finally { clearTimeout(timer) }
  }
  return {
    close,
    ready: timed(async () => {
      if (await uint() !== 24_000) throw new Error('Invalid Phonon sample rate.')
    }),
    async next(text?: string) {
      return timed(async () => {
        if (text) child.stdin.write(text.replace(/[\r\n\0]/gu, ' ') + '\n')
        const count = await uint()
        if (!count) return null
        if (count > 1920) throw new Error('Invalid Phonon frame.')
        const b = await read(count * 4)
        const samples = new Float32Array(count)
        for (let i = 0; i < count; i++) samples[i] = b.readFloatLE(i * 4)
        if (!samples.every(Number.isFinite)) throw new Error('Invalid Phonon samples.')
        return samples
      })
    },
  }
}

export type DesktopSpeechEngine = 'phonon' | 'apple' | 'fallback'

/** Only download Kokoro when both native voices are unavailable. A cached
 * recognition model and an installed Apple voice can still work offline.
 * The result names the engine that will actually speak and, when Phonon is
 * not it, the reason, so the surface can say why the voice changed. */
export async function selectDesktopSpeech(phonon: boolean, probeApple: (() => Promise<boolean>) | null, phononReason?: string) {
  const native = !!probeApple && (phonon || await probeApple().catch(() => false))
  const engine: DesktopSpeechEngine = phonon ? 'phonon' : native ? 'apple' : 'fallback'
  return {
    phonon, native, recognitionOnly: phonon || native, engine,
    ...(phonon ? {} : { reason: phononReason ?? 'Phonon voice unavailable.' }),
  }
}

/** Why the bundled helper cannot be used, or undefined when it is a regular executable file.
 * Models are downloaded separately; only the app bundle supplies this executable. */
export function phononHelperProblem(path: string): string | undefined {
  let info
  try { info = statSync(path) } catch { return 'This build has no Phonon voice helper. Rebuild the desktop app with Cargo installed (https://rustup.rs).' }
  if (!info.isFile()) return 'The Phonon voice helper in this build is not a regular file. Rebuild the desktop app.'
  try { accessSync(path, constants.X_OK) } catch { return 'The Phonon voice helper in this build is not executable. Rebuild the desktop app.' }
  return undefined
}

export function desktopPhonon(executable: string | null, stateDir: string, fetch?: VoiceModelFetch, speaker = speakerId(null), unavailable?: string) {
  let worker: ReturnType<typeof startHelper> | undefined
  let files: { checkpoint: string; speaker: string } | undefined
  let current: { id: string; samples: number; reading: boolean } | undefined
  const stores = new Set<HubVoiceModelStore>()
  let generation = 0, loaded = 0, preparing: Promise<boolean> | undefined
  let failure: string | undefined = executable ? undefined : unavailable ?? 'This build has no Phonon voice helper.'
  const reset = () => { worker?.close(); worker = undefined; current = undefined }
  const open = async () => {
    if (!executable || !files) throw new Error('Phonon unavailable.')
    const helper = worker ??= startHelper(executable, files.checkpoint, files.speaker)
    await helper.ready
    if (helper !== worker) throw new Error('Phonon cancelled.')
    return helper
  }
  const prepare = async (epoch: number) => {
    const embedding = speakerModel(speaker)
    if (!executable) return false
    if (!embedding) { failure = 'The selected Phonon speaker is unknown.'; return false }
    loaded = 0
    const paths: string[] = []
    try {
      // Separate allowlists keep native weights out of the renderer protocol.
      for (const model of [PHONON_MODEL, embedding]) {
        let saved = loaded
        const store = new HubVoiceModelStore({
          stateDir, environment: {}, ...(fetch ? { fetch } : {}), models: { ...VOICE_MODELS, tts: model },
          onDownload: (_, bytes) => { if (epoch === generation) loaded = saved + bytes },
        })
        stores.add(store)
        try {
          for (const file of model.files) {
            const path = await store.get({ id: 'tts', model, file })
            if (epoch !== generation) return false
            saved += file.size; loaded = saved
            paths.push(path)
          }
        } finally { stores.delete(store); await store.close() }
        if (epoch !== generation) return false
      }
      files = { checkpoint: dirname(paths[0]!), speaker: paths.at(-1)! }
      // Exercise generation before selecting the voice. A model that
      // loads but cannot decode must take the same fallback as a bad file.
      const helper = await open()
      let frame = await helper.next('Ready.')
      if (!frame) throw new Error('Empty Phonon probe.')
      while (frame) frame = await helper.next()
      if (epoch === generation) failure = undefined
      return epoch === generation
    } catch (error) {
      if (epoch === generation) {
        const downloaded = paths.length >= PHONON_MODEL.files.length + 1
        reset(); files = undefined; loaded = 0
        const detail = error instanceof Error ? error.message : String(error)
        failure = downloaded
          ? `The Phonon helper could not start or speak: ${detail}`
          : `Phonon voice files could not be downloaded or verified: ${detail}`
      }
      return false
    }
  }
  return {
    speaker,
    /** Why the last preparation did not select Phonon; undefined when it did. */
    failure: () => failure,
    prepare() {
      const epoch = generation
      return preparing ??= prepare(epoch).finally(() => { if (epoch === generation) preparing = undefined })
    },
    progress: () => ({ loaded, total: executable && (preparing || files) ? PHONON_BYTES : 0 }),
    // Pull one bounded packet per IPC. An old request can never consume
    // audio for the next utterance or cancel it after an interruption.
    async read(id: unknown, text: unknown) {
      if (!files || typeof id !== 'string' || !/^[\w-]{1,80}$/u.test(id)) return null
      if (text !== undefined) {
        if (current || typeof text !== 'string' || !text.trim() || text.length > 300) return null
        current = { id, samples: 0, reading: false }
      }
      const job = current
      if (!job || job.id !== id || job.reading) return null
      job.reading = true
      try {
        const helper = await open()
        const samples = await helper.next(typeof text === 'string' ? text : undefined)
        if (current !== job) return null
        if (!samples) { current = undefined; return { done: true } }
        if ((job.samples += samples.length) > 24_000 * 90) throw new Error('Speech too long.')
        return { samples }
      } catch {
        if (current === job) reset()
        return null
      } finally { job.reading = false }
    },
    cancel(id: unknown) { if (current && current.id === id) reset() },
    close() {
      generation++; reset(); preparing = undefined; files = undefined; loaded = 0
      for (const store of stores) void store.close()
    },
  }
}

/** Probe an isolated candidate, not the current call. The renderer cannot
 * supply arbitrary text or file paths to this settings-only operation. */
export async function checkSpeaker(candidate: ReturnType<typeof desktopPhonon>, preview: boolean) {
  try {
    if (!await candidate.prepare()) return false
    if (!preview) return true
    const line = new Float32Array(24_000 * 10)
    let offset = 0
    for (;;) {
      const packet = await candidate.read('preview', offset ? undefined : 'Hello, I am ready when you are.')
      if (!packet) return false
      if ('done' in packet) return offset ? line.slice(0, offset) : false
      if (offset + packet.samples.length > line.length) return false
      line.set(packet.samples, offset); offset += packet.samples.length
    }
  } finally { candidate.close() }
}
