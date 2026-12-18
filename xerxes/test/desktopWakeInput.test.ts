// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, test } from 'bun:test'
import type { LiveCapture } from '../src/mobile/voice/liveCapture.js'
import { HeadsetOnlyError, isBluetoothInput, wakeCapture, wakeInput, type InputDevice } from '../src/desktop/renderer/wakeInput.js'

const mic = (deviceId: string, label: string): InputDevice => ({ deviceId, kind: 'audioinput', label })
const builtIn = mic('mac', 'MacBook Pro Microphone (Built-in)')
const pods = mic('pods', 'AirPods Pro (Bluetooth)')
const usb = mic('usb', 'Wired USB Headset (USB)')
const speaker: InputDevice = { deviceId: 'out', kind: 'audiooutput', label: 'AirPods Pro (Bluetooth)' }

test('Bluetooth inputs are recognized by transport or common headset names', () => {
  for (const label of ['AirPods Pro (Bluetooth)', 'Jabra Elite Hands-Free', 'Galaxy Buds2', 'Beats Studio']) expect(isBluetoothInput(label)).toBe(true)
  for (const label of ['MacBook Pro Microphone (Built-in)', 'Wired USB Headset (USB)', 'Shure MV7', '']) expect(isBluetoothInput(label)).toBe(false)
})

test('wake input skips a Bluetooth default, honors a safe choice and pauses when only a headset exists', () => {
  // Hidden labels (no grant yet): keep the default and let the opened label decide.
  expect(wakeInput([mic('default', ''), mic('a', '')], '')).toBeUndefined()
  // Safe default stays the default.
  expect(wakeInput([mic('default', 'Default - MacBook Pro Microphone (Built-in)'), builtIn, pods], '')).toBeUndefined()
  // Bluetooth default falls back to the built-in mic, then any other safe input.
  expect(wakeInput([mic('default', 'Default - AirPods Pro (Bluetooth)'), pods, usb, builtIn, speaker], '')).toBe('mac')
  expect(wakeInput([mic('default', 'Default - AirPods Pro (Bluetooth)'), pods, usb], '')).toBe('usb')
  // A safe chosen mic wins; a chosen headset does not hold the wake word open.
  expect(wakeInput([mic('default', 'Default - MacBook Pro Microphone (Built-in)'), builtIn, usb], 'usb')).toBe('usb')
  expect(wakeInput([mic('default', 'Default - AirPods Pro (Bluetooth)'), pods, builtIn], 'pods')).toBe('mac')
  expect(wakeInput([mic('default', 'Default - AirPods Pro (Bluetooth)'), pods, speaker], '')).toBeNull()
})

test('wake capture reopens on a safe input when the first open turns out to be a headset', async () => {
  const opened: Array<string | undefined> = [], closed: string[] = []
  const source = (label: string): LiveCapture => ({ sampleRate: 16000, label, onFrame() {}, close() { closed.push(label) } })
  let devices: InputDevice[] = [mic('default', ''), mic('x', '')]
  const deps = { async open(_signal: AbortSignal, input?: string) {
    opened.push(input)
    if (input === undefined) { devices = [mic('default', 'Default - AirPods Pro (Bluetooth)'), pods, builtIn]; return source(pods.label) }
    return source(input === 'mac' ? builtIn.label : pods.label)
  } }
  const capture = wakeCapture(deps, async () => devices, () => '')
  const result = await capture.open(new AbortController().signal)
  expect(result.label).toBe(builtIn.label); expect(opened).toEqual([undefined, 'mac']); expect(closed).toEqual([pods.label])

  devices = [mic('default', 'Default - AirPods Pro (Bluetooth)'), pods]
  opened.length = 0
  await expect(capture.open(new AbortController().signal)).rejects.toBeInstanceOf(HeadsetOnlyError)
  expect(opened).toEqual([])
})
