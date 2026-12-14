// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'

import { LiveSpeech, SpeechPhrases } from '../src/desktop/main/liveSpeech.js'
import { ComposerSend } from '../src/desktop/renderer/ComposerSend.js'
import { livePreview } from '../src/desktop/renderer/liveDictation.js'
import { promptSpeech } from '../src/desktop/renderer/promptSpeech.js'
import { decisionContour } from '../src/desktop/renderer/DecisionEdge.js'
import { VoiceMeter, voiceLevel } from '../src/desktop/renderer/VoiceEdge.js'
import { dictate, type Recording } from '../src/desktop/renderer/voiceInput.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

test('both composers can queue a recording during a turn without stopping the agent', () => {
  for (const vibes of [true, false]) {
    const render = (voice: Parameters<typeof ComposerSend>[0]['voice'], ready = true) => renderToStaticMarkup(
      <ComposerSend vibes={vibes} active ready={ready} hasContent={false} voice={voice} onSend={() => {}} onStop={() => {}} />,
    )
    expect(render('idle')).toContain('composer__send--stop')
    for (const phase of ['recording', 'live'] as const) {
      expectMarkupContainsAll(render(phase), ['Finish dictation and send', 'Queue message'])
      expect(render(phase)).not.toContain('disabled')
      expect(render(phase, false)).toContain('disabled')
    }
    expect(render('starting')).toContain('disabled')
    expect(render('transcribing')).toContain('disabled')
  }
})

test('partial phrases replace each other, finals append once, and only finals enter the draft', () => {
  const phrases = new SpeechPhrases()
  phrases.push('{"text":"Open the fail",')
  expect(phrases.preview()).toBeNull()
  phrases.push('"final":false}\n')
  expect(phrases.preview()).toBe('Open the fail')
  phrases.push('{"text":"Open the file","final":false}\n')
  expect(phrases.preview()).toBe('Open the file')
  expect(phrases.preview()).toBeNull()
  phrases.push('{"text":"Open the file.","final":true}\n{"text":" Try it","final":false}\n')
  expect(phrases.preview()).toBe('Open the file. Try it')
  expect(phrases.final()).toBe('Open the file.')
  phrases.push('{"text":" Try it again.","final":true}\n')
  expect(phrases.final()).toBe('Open the file. Try it again.')
})

test('incomplete or malformed helper output is never accepted as a final result', () => {
  const partial = new SpeechPhrases()
  partial.push('{"text":"incomplete')
  expect(() => partial.final()).toThrow('Incomplete')
  expect(() => new SpeechPhrases().push('{"text":123,"final":true}\n')).toThrow('Invalid')
})

test('stale audio and cancellation cannot mutate another take', async () => {
  let cancelled = 0
  const stream = new LiveSpeech(() => {
    let finish!: (value: string) => void
    const done = new Promise<string>(resolve => { finish = resolve })
    return { done, cancel() { cancelled++; finish('') }, async write() { return 'live' }, finish() { finish('complete'); return done } }
  })
  const run = (action: string, id: string) => stream.handle(action, { id }, '/bundled')
  await run('stream-start', 'first')
  await run('stream-cancel', 'first')
  await run('stream-start', 'second')
  await run('stream-cancel', 'first')
  await expect(run('stream-audio', 'first')).rejects.toThrow('ended')
  await expect(run('stream-finish', 'first')).rejects.toThrow('ended')
  expect(cancelled).toBe(1)
  expect(stream.busy).toBe(true)
  expect(await run('stream-audio', 'second')).toBe('live')
  expect(await run('stream-finish', 'second')).toBe('complete')
  expect(stream.busy).toBe(false)
})

test('live preview serializes writes and flushes before final recognition', async () => {
  const calls: string[] = [], parts: string[] = []
  const preview = livePreview(async (action, data) => {
    calls.push(action)
    if (action === 'stream-audio') return 'word ' + (data?.bytes as Uint8Array)[0]
    return action === 'stream-finish' ? 'final text' : null
  }, 'en-US', new AbortController().signal, part => parts.push(part))
  preview.add(new Uint8Array([1, 0]))
  preview.add(new Uint8Array([2, 0]))
  expect(await preview.finish()).toBe('final text')
  expect(calls.slice(0, 4)).toEqual(['stream-start', 'stream-audio', 'stream-audio', 'stream-finish'])
  expect(parts).toEqual(['word 1', 'word 2'])
})

test('cancel drops a delayed partial without completing or sending a draft', async () => {
  const controller = new AbortController(), calls: string[] = []
  let respond!: (result: string) => void
  const delayed = new Promise<string>(resolve => { respond = resolve })
  const preview = livePreview(async action => { calls.push(action); return action === 'stream-audio' ? delayed : null }, '', controller.signal, () => { calls.push('unexpected-preview') })
  preview.add(new Uint8Array([1, 2]))
  await Bun.sleep(0)
  controller.abort()
  respond('late')
  expect(await preview.finish()).toBe('')
  expect(calls).toEqual(['stream-start', 'stream-audio', 'stream-cancel'])
})

const field = (value: string, selectionStart: number, selectionEnd = selectionStart) => ({
  value, selectionStart, selectionEnd, scrollTop: 12, scrollHeight: 65,
  selectionDirection: 'backward' as HTMLTextAreaElement['selectionDirection'],
  setSelectionRange(left: number, right: number, dir?: HTMLTextAreaElement['selectionDirection']) { this.selectionStart = left; this.selectionEnd = right; this.selectionDirection = dir ?? 'none' },
  setRangeText(text: string, left = this.selectionStart, right = this.selectionEnd, mode?: SelectionMode) {
    this.value = this.value.slice(0, left) + text + this.value.slice(right)
    this.setSelectionRange(mode === 'end' ? left + text.length : left, left + text.length)
  },
})

test('speech revises the actual textarea and restores the original selection before one final insert', () => {
  const box = field('Fix the old path.', 8, 11), speech = promptSpeech(box)
  expect(speech.update('fail')).toBe(true)
  expect(box.value).toBe('Fix the fail path.')
  speech.update('file'); speech.update('file')
  expect(box.value).toBe('Fix the file path.')
  expect(box.selectionStart).toBe(12)
  expect(speech.restore()).toBe(true)
  expect(box).toMatchObject({ value: 'Fix the old path.', selectionStart: 8, selectionEnd: 11, selectionDirection: 'backward' })
  box.setRangeText('final')
  expect(box.value).toBe('Fix the final path.')
})

test('fallback and cancellation remove tentative words, without touching a manual edit or a new chat', () => {
  const box = field('Hello', 5), speech = promptSpeech(box)
  speech.update('there\r\nagain')
  expect(box.value).toBe('Hello there\nagain')
  speech.update('')
  expect(box).toMatchObject({ value: 'Hello', selectionStart: 5, scrollTop: 12 })
  speech.update('world')
  box.value = 'Hello edited'
  expect(speech.update('late reply')).toBe(false)
  expect(speech.restore()).toBe(false)
  expect(box.value).toBe('Hello edited')
})

test('the mic level stays in its own control and settles after speech', () => {
  const html = renderToStaticMarkup(<VoiceMeter recording={{ stream: {} as MediaStream, since: 0, live: true, stop() {} }} />)
  expectMarkupContainsAll(html, ['voice-meter', 'aria-hidden="true"'])
  expect(html).not.toContain('decision-edge')
  expect(html).not.toContain('button')
  expect(html).not.toContain('textarea')
  const quiet = new Float32Array(1024).fill(.001)
  expect(voiceLevel(quiet, 0, .033)).toBe(0)
  const rise = voiceLevel(new Float32Array(1024).fill(.15), 0, .033)
  expect(rise).toBeGreaterThan(.5)
  expect(voiceLevel(quiet, rise, .033)).toBeLessThan(rise)
  expect(voiceLevel(quiet, rise, .033)).toBeGreaterThan(.4)
})

test('the decision contour follows narrow and wide cards with rounded or square corners', () => {
  for (const [w, h, radius] of [[292, 92, 0], [860, 290, 19], [28, 26, 18]] as const) {
    const points = decisionContour(w, h, radius)
    let largestGap = 0, normalError = 0
    points.forEach(({ x, y, nx, ny }, i) => {
      const next = points[(i + 1) % points.length]!
      largestGap = Math.max(largestGap, Math.hypot(next.x - x, next.y - y))
      normalError = Math.max(normalError, Math.abs(1 - Math.hypot(nx, ny)))
    })
    expect(largestGap).toBeLessThan(2.01)
    expect(normalError).toBeLessThan(1e-6)
    expect(Math.max(...points.map(p => p.x))).toBeCloseTo(w)
    expect(Math.max(...points.map(p => p.y))).toBeCloseTo(h)
  }
})

test('Mac capture shows words during recording, flushes a short last frame and retries a broken stream locally', async () => {
  const prior = new Map<string, PropertyDescriptor | undefined>()
  const install = (k: string, value: unknown) => { prior.set(k, Object.getOwnPropertyDescriptor(globalThis, k)); Object.defineProperty(globalThis, k, { configurable: true, value }) }
  let mic = false, port!: { onmessage?: (e: { data: Float32Array }) => void; close(): void }
  class Context { sampleRate = 16000; state = 'running'; audioWorklet = { async addModule() {} }; createMediaStreamSource() { return { connect() {}, disconnect() {} } }; async resume() {}; async close() {} }
  class Tap { port = port = { close() {} }; constructor(readonly context: Context) {} }
  try {
    install('location', { href: 'file:///renderer/index.html' })
    install('AudioContext', Context)
    install('AudioWorkletNode', Tap)
    install('navigator', { mediaDevices: { async getUserMedia() { mic = true; return { getAudioTracks: () => [], getTracks: () => [{ stop() { mic = false } }] } } } })
    for (const broken of [false, true]) {
      const flow: string[] = [], controller = new AbortController()
      let current: Recording | undefined
      const result = dictate({ engine: 'apple', language: 'en-US', microphone: '', dictionary: '', removeFillers: false, shortcut: 'auto' }, controller.signal, step => {
        if (typeof step === 'object') { current = step; flow.push(step.live ? 'live' : 'fallback') }
      }, async (action, data) => {
        if (action === 'stream-audio') { flow.push('audio ' + (data?.bytes as Uint8Array).byteLength); if (broken) throw new Error('stream interrupted'); return 'pending' }
        if (action === 'transcribe') { flow.push(String(data?.engine) + ' retry ' + (data?.bytes as Uint8Array).byteLength); return 'local text' }
        return action === 'stream-finish' ? 'finished' : null
      }, word => { if (word) flow.push(word) })
      try {
        await Bun.sleep(0)
        expect(current?.live).toBe(true)
        for (let i = 0; i < 7; i++) port.onmessage?.({ data: new Float32Array(320).fill(0.1) })
        await Bun.sleep(0)
        expect(mic).toBe(true)
        expect(flow).toEqual(['live', 'audio 3840', broken ? 'fallback' : 'pending'])
        current!.stop()
        expect(await result).toBe(broken ? 'local text' : 'finished')
        expect(mic).toBe(false)
        expect(flow).toContain(broken ? 'apple retry 4480' : 'audio 640')
      } finally { controller.abort(); await result.catch(() => {}) }
    }
  } finally {
    for (const [k, d] of prior) if (d) Object.defineProperty(globalThis, k, d); else Reflect.deleteProperty(globalThis, k)
  }
})
