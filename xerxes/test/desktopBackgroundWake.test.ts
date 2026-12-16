// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createWakeGate, wakeAllowed, type WakeScope } from '../src/desktop/main/wakeGate.js'
import { createVoiceOverlay } from '../src/desktop/main/voiceOverlay.js'
import { handsFreeCommand, wakeMatches } from '../src/desktop/wake.js'

const scope: WakeScope = { owner: 7, background: true, name: 'Xerxes' }
const hidden = { blocked: false, selected: true, foreground: undefined, permission: 'granted' }

test('only explicit background scope can listen without a foreground host, never to request permission', () => {
  const front = { ...scope, background: false }
  expect(wakeAllowed(front, hidden)).toBe(false)
  expect(wakeAllowed(front, { ...hidden, foreground: 7 })).toBe(true)
  expect(wakeAllowed(scope, hidden)).toBe(true)
  for (const permission of ['not-determined', 'restricted', 'denied', 'unknown']) {
    expect(wakeAllowed(scope, { ...hidden, permission })).toBe(false)
  }
  for (const target of [scope, front]) {
    expect(wakeAllowed(target, { ...hidden, foreground: 7, blocked: true })).toBe(false)
    expect(wakeAllowed(target, { ...hidden, foreground: 7, selected: false })).toBe(false)
  }
})

test('one capture lease and one match per handoff, scoped to owner, selected name and mode', async () => {
  const gate = createWakeGate(() => true, () => {})
  const token = gate.acquire(scope)
  expect(typeof token).toBe('number')
  expect(gate.acquire(scope)).toBe(token)
  expect(gate.acquire({ ...scope, owner: 8 })).toBe(false)
  expect(gate.acquire({ ...scope, name: 'both' })).toBe(false)
  for (const words of ['Artemis', 'Hey Xerxes please approve', 'Ask Xerxes']) {
    expect(await gate.recognize(7, token, async () => words)).toBe('')
    expect(gate.claim(7, token, true)).toBe(false)
  }
  const match = gate.recognize(7, token, async () => 'Hey, Xerxes!')
  expect(await gate.recognize(7, token, async () => 'Xerxes')).toBe('')
  expect(await match).toBe('Hey, Xerxes!')
  expect(gate.claim(8, token, true)).toBe(false)
  expect(gate.claim(7, token, false)).toBe(false)
  expect(gate.claim(7, token, true)).toBe(true)
  expect(gate.claim(7, token, true)).toBe(false)
})

test('lock, sleep, quit, preview, permission revocation or manual calls invalidate in-flight recognition before rearm', async () => {
  const resets: number[] = []
  let blocked = false
  const gate = createWakeGate(s => wakeAllowed(s, { ...hidden, blocked }), owner => resets.push(owner))
  const token = gate.acquire(scope), result = Promise.withResolvers<string>()
  let cancelled = false
  const pending = gate.recognize(7, token, signal => {
    signal.addEventListener('abort', () => { cancelled = true })
    return result.promise
  })
  blocked = true; gate.recheck(); gate.recheck()
  expect(cancelled).toBe(true); expect(resets).toEqual([7])
  blocked = false
  expect(gate.acquire(scope)).toBe(false)
  gate.release(7, token)
  const next = gate.acquire(scope)
  expect(next).not.toBe(token)
  gate.release(7, token)
  result.resolve('Xerxes')
  expect(await pending).toBe('')
  expect(gate.claim(7, next, true)).toBe(false)
  expect(await gate.recognize(7, next, async () => 'Xerxes')).toBe('Xerxes')
  blocked = true
  expect(gate.claim(7, next, true)).toBe(false)
})

test('both wake names, echoes and standalone local controls do not swallow ordinary requests', () => {
  for (const name of ['Hey Artemis', 'Xerxes.', 'Hey, art miss!']) {
    expect(wakeMatches(name, 'both')).toBe(true)
    expect(handsFreeCommand(name)).toBe('ignore')
  }
  expect(wakeMatches('Xerxes')).toBe(false)
  for (const phrase of ['Hang up.', 'Stop!', 'Cancel', 'End the conversation']) expect(handsFreeCommand(phrase)).toBe('end')
  for (const phrase of ['Mute', 'Stop listening.', 'Mute the mic']) expect(handsFreeCommand(phrase)).toBe('mute')
  for (const phrase of ['Stop the timer', 'What is next?', 'Cancel my booking']) expect(handsFreeCommand(phrase)).toBe('send')
})

function display() {
  const events: unknown[] = [], load = Promise.withResolvers<void>()
  let destroyed = false, lost = 0, crash = () => {}, x = -1440
  const overlay = createVoiceOverlay(options => {
    events.push(options)
    return {
      once() {}, destroy() { destroyed = true }, isDestroyed: () => destroyed,
      loadFile: () => load.promise, showInactive() { events.push('showInactive') },
      setAlwaysOnTop(top, level) { events.push([top, level]) },
      setVisibleOnAllWorkspaces(all, settings) { events.push([all, settings]) },
      setIgnoreMouseEvents(ignore) { events.push(['pass-through', ignore]) },
      setBounds(bounds) { events.push(bounds) },
      webContents: { once(_event, listener) { crash = listener }, on() {}, setWindowOpenHandler() {},
        send(channel, frame) { events.push([channel, frame]) } },
    }
  }, () => ({ x, y: 30, width: 1440, height: 900 }), 'orbPreload.js', 'orb.html', () => { lost++ })
  return { overlay, events, load, crash: () => crash(), move: () => { x = 0 }, status: () => ({ destroyed, lost }) }
}

test('overlay is inactive, click-through and fullscreen eligible; only sanitized frames reach its private preload', async () => {
  const d = display(), opening = d.overlay.open({ state: 'working', level: 0 })
  expect(d.events[0]).toMatchObject({ x: -776, y: 794, width: 112, height: 112, type: 'panel', frame: false,
    transparent: true, hasShadow: false, focusable: false, show: false, skipTaskbar: true,
    webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false, preload: 'orbPreload.js' } })
  expect(d.events.slice(1)).toEqual([['pass-through', true], [true, { visibleOnFullScreen: true, skipTransformProcessType: true }], [true, 'screen-saver']])
  const frame = { state: 'speaking' as const, level: 0.6, transcript: 'private' }
  d.overlay.paint(frame); d.move(); d.load.resolve()
  expect(await opening).toBe(true)
  expect(d.events.slice(-3)).toEqual([{ x: 664, y: 794, width: 112, height: 112 }, ['desktop:orb', { state: 'speaking', level: 0.6 }], 'showInactive'])
  d.overlay.dismiss(); expect(d.events.at(-1)).toEqual(['desktop:orb', null])
  d.overlay.destroy(); d.crash(); expect(d.status()).toEqual({ destroyed: true, lost: 0 })
})

test('late panel loads cannot resurrect ended calls; a crashed display closes its call once', async () => {
  for (const crash of [false, true]) {
    const d = display(), opening = d.overlay.open({ state: 'idle', level: 0 })
    if (crash) { d.crash(); d.crash() } else d.overlay.dismiss()
    d.load.resolve(); expect(await opening).toBe(false)
    expect(d.events).not.toContain('showInactive')
    expect(d.status()).toEqual({ destroyed: true, lost: crash ? 1 : 0 })
  }
})
