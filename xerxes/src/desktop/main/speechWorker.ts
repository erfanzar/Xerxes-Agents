// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * On-device dictation process. Runs in Electron's Node, not Bun: the native binding crashes there.
 * It only reads the model path and PCM it is sent. Nothing is written to disk or the network.
 */

import { TranscribeModel, type Session, type Stream } from 'transcribe-cpp'
import type { SpeechReply, SpeechRequest } from './localSpeech.js'

let model: TranscribeModel | undefined, session: Session | undefined
let live: { readonly take: number; readonly stream: Stream; readonly heard: Float32Array[]; shown: string } | undefined

function samples(bytes: Uint8Array): Float32Array {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), pcm = new Float32Array(bytes.byteLength >> 1)
  for (let i = 0; i < pcm.length; i++) pcm[i] = view.getInt16(i * 2, true) / 32768
  return pcm
}

function loaded(): Session {
  if (!session) throw new Error('The speech model is not loaded.')
  return session
}

function reset(): void { live?.stream.reset(); live = undefined }

async function whole(pcm: Float32Array): Promise<string> {
  return (await loaded().run(pcm, { language: 'en', timestamps: 'none' })).text.trim()
}

function joined(parts: readonly Float32Array[]): Float32Array {
  const all = new Float32Array(parts.reduce((sum, part) => sum + part.length, 0))
  let at = 0
  for (const part of parts) { all.set(part, at); at += part.length }
  return all
}

function current(take: number): NonNullable<typeof live> {
  if (live?.take !== take) throw new Error('Voice session ended.')
  return live
}

async function handle(request: SpeechRequest): Promise<string | null> {
  switch (request.action) {
    case 'load':
      if (model) return null
      model = await TranscribeModel.load(request.path)
      session = model.createSession()
      return null
    case 'start':
      reset()
      live = { take: request.take, stream: await loaded().stream({ language: 'en', timestamps: 'none' }), heard: [], shown: '' }
      return null
    case 'audio': {
      const active = current(request.take), pcm = samples(request.bytes)
      active.heard.push(pcm)
      await active.stream.feed(pcm)
      const text = active.stream.text.full.trim()
      if (text === active.shown) return null
      active.shown = text
      return text
    }
    case 'finish': {
      // Live text usually loses its closing punctuation. Hearing the whole recording keeps it.
      const { heard } = current(request.take)
      reset()
      return whole(joined(heard))
    }
    case 'cancel':
      if (live?.take === request.take) reset()
      return null
    case 'transcribe':
      reset()
      return whole(samples(request.bytes))
  }
}

// One request at a time, in order: the native session is single-threaded.
let queue = Promise.resolve()
process.on('message', (request: SpeechRequest) => {
  queue = queue.then(async () => {
    let reply: SpeechReply
    try { reply = { id: request.id, text: await handle(request) } }
    catch (error) { reply = { id: request.id, error: error instanceof Error ? error.message : String(error) } }
    process.send?.(reply)
  })
})
// Skip native teardown: the app has gone, and the OS reclaims the memory.
process.on('disconnect', () => process.kill(process.pid, 'SIGKILL'))
