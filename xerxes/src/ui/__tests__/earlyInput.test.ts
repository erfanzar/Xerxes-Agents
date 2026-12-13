// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { testRender } from '@opentui/react/test-utils'
import { act, createElement } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { useComposerState } from '../app/useComposerState.js'
import type { GatewayClient } from '../gatewayClient.js'
import { EMPTY_EARLY_INPUT, type EarlyInputStdin, dropLastGrapheme, finalizeEarlyInputText, reduceEarlyInput, setEarlyInputText, startEarlyInputCapture, takeEarlyInputText } from '../lib/earlyInput.js'

const feed = (...chunks: (string | Uint8Array)[]) => chunks.reduce(reduceEarlyInput, EMPTY_EARLY_INPUT)

describe('reduceEarlyInput', () => {
  it.each<[string, (string | Uint8Array)[], string]>([
    ['accumulates plain typing across chunks', ['fix ', 'the ', 'build'], 'fix the build'],
    ['decodes byte chunks, including multi-byte characters', [new TextEncoder().encode('héllo ✅')], 'héllo ✅'],
    ['translates CR to LF and folds CRLF into a single newline', ['one\rtwo\r\nthree'], 'one\ntwo\nthree'],
    ['keeps tabs but drops other control bytes', ['a\tb\x00\x01\x1f\x7fz'], 'a\tz'],
    ['strips CSI sequences such as arrow keys and mouse reports', ['a\x1b[Db\x1b[<0;10;5Mc'], 'abc'],
    ['strips SS3 sequences from application cursor mode', ['a\x1bOAb'], 'ab'],
    ['strips OSC sequences terminated by BEL or ST', ['a\x1b]0;title\x07b\x1b]52;c;ZGF0YQ==\x1b\\c'], 'abc'],
    ['drops Alt-modified two-character escapes', ['a\x1bbz'], 'az']
  ])('%s', (_name, chunks, expected) => { expect(feed(...chunks).text).toBe(expected) })

  it('carries an escape sequence split across chunk boundaries', () => {
    const split = reduceEarlyInput(reduceEarlyInput(EMPTY_EARLY_INPUT, 'go\x1b['), 'Dnow')
    expect(split.text).toBe('gonow'); expect(split.pending).toBe('')
  })
  it('reports a pending tail while a sequence is unfinished', () => {
    expect(reduceEarlyInput(EMPTY_EARLY_INPUT, 'hi\x1b]0;ti').pending).toBe('\x1b]0;ti')
  })
  it('abandons a runaway unterminated sequence instead of swallowing all input', () => {
    expect(reduceEarlyInput(EMPTY_EARLY_INPUT, `\x1b]0;${'x'.repeat(400)}`).pending).toBe('')
  })
  it('applies backspace and DEL by grapheme', () => {
    expect(feed('abc\x7f').text).toBe('ab'); expect(feed('ab\x08\x08\x08').text).toBe(''); expect(feed('hi 👍\x7f').text).toBe('hi ')
  })
  it('flags interrupt on Ctrl-C without keeping the byte', () => {
    const state = feed('oops\x03')
    expect(state.interrupt).toBe(true); expect(state.text).toBe('oops')
  })
  it('bounds the captured text so a startup paste cannot seed megabytes', () => {
    expect(feed('y'.repeat(20_000)).text.length).toBe(4096)
  })
  it('is pure — the previous state is never mutated', () => {
    const previous = reduceEarlyInput(EMPTY_EARLY_INPUT, 'seed')
    reduceEarlyInput(previous, ' more')
    expect(previous.text).toBe('seed'); expect(EMPTY_EARLY_INPUT.text).toBe('')
  })
})

describe('dropLastGrapheme', () => {
  it.each([
    ['removes a whole surrogate pair rather than half of one', 'a😀', 'a'],
    ['is a no-op on empty text', '', '']
  ])('%s', (_n, input, expected) => { expect(dropLastGrapheme(input)).toBe(expected) })
})

describe('finalizeEarlyInputText', () => {
  it.each([
    ['trims the trailing newline left by an Enter press', 'ship it\r', 'ship it'],
    ['preserves interior newlines and leading text', 'one\rtwo', 'one\ntwo'],
    ['discards everything once Ctrl-C was pressed', 'draft\x03', '']
  ])('%s', (_n, raw, expected) => { expect(finalizeEarlyInputText(feed(raw))).toBe(expected) })
})

class FakeStdin implements EarlyInputStdin {
  isTTY = true
  rawMode: boolean | null = null
  private listeners: ((chunk: string | Uint8Array) => void)[] = []
  emit(chunk: string | Uint8Array) { for (const l of [...this.listeners]) l(chunk) }
  get listenerCount() { return this.listeners.length }
  off(_e: 'data', l: (chunk: string | Uint8Array) => void) { this.listeners = this.listeners.filter(x => x !== l) }
  on(_e: 'data', l: (chunk: string | Uint8Array) => void) { this.listeners.push(l) }
  setRawMode(mode: boolean) { this.rawMode = mode }
}

describe('startEarlyInputCapture', () => {
  it('enables raw mode and collects typing until stop', () => {
    const stdin = new FakeStdin(), capture = startEarlyInputCapture({ stdin })
    expect(stdin.rawMode).toBe(true)
    stdin.emit('hello\x1b[D'); stdin.emit(' there\r')
    expect(capture.stop()).toBe('hello there'); expect(stdin.listenerCount).toBe(0)
  })
  it('leaves raw mode enabled at stop so the renderer handover does not flicker', () => {
    const stdin = new FakeStdin(); startEarlyInputCapture({ stdin }).stop(); expect(stdin.rawMode).toBe(true)
  })
  it('ignores bytes that arrive after stop', () => {
    const stdin = new FakeStdin(), capture = startEarlyInputCapture({ stdin })
    stdin.emit('kept'); capture.stop(); stdin.emit('lost'); expect(capture.stop()).toBe('kept')
  })
  it('reports Ctrl-C exactly once', () => {
    const stdin = new FakeStdin(), onInterrupt = vi.fn()
    startEarlyInputCapture({ onInterrupt, stdin }); stdin.emit('a\x03'); stdin.emit('b\x03')
    expect(onInterrupt).toHaveBeenCalledTimes(1)
  })
  it('does no capture and touches no mode when stdin is not a tty', () => {
    const stdin = new FakeStdin(); stdin.isTTY = false
    expect(startEarlyInputCapture({ stdin }).stop()).toBe('')
    expect(stdin.rawMode).toBeNull(); expect(stdin.listenerCount).toBe(0)
  })
})

describe('early input handoff', () => {
  beforeEach(() => { takeEarlyInputText() })
  it('hands the captured text to the first reader', () => {
    setEarlyInputText('seeded prompt'); expect(takeEarlyInputText()).toBe('seeded prompt')
  })
  it('clears after one read so a remount cannot resurrect old keystrokes', () => {
    setEarlyInputText('seeded prompt'); takeEarlyInputText(); expect(takeEarlyInputText()).toBe('')
  })
})

describe('composer seeding', () => {
  const initialComposerInput = async (): Promise<null | string> => {
    let observed: null | string = null
    const submits: string[] = []
    const Probe = () => {
      observed = useComposerState({ catalog: null, gw: {} as GatewayClient, onClipboardPaste: () => {}, submitRef: { current: v => submits.push(v) } }).state.input
      return null
    }
    const setup = await testRender(createElement(Probe), { height: 6, width: 40 })
    try { await setup.flush(); expect(submits).toEqual([]); return observed }
    finally { act(() => setup.renderer.destroy()) }
  }
  beforeEach(() => { takeEarlyInputText() })
  it('starts the composer with the startup keystrokes instead of submitting them', async () => {
    setEarlyInputText('review the diff'); expect(await initialComposerInput()).toBe('review the diff')
  })
  it('starts empty when nothing was typed during startup', async () => {
    expect(await initialComposerInput()).toBe('')
  })
})
