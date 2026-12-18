// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { LiveCapture, LiveCaptureDeps } from '../../mobile/voice/liveCapture.js'

export interface InputDevice { readonly deviceId: string; readonly kind: string; readonly label: string }

/** Opening a Bluetooth headset mic switches it to the hands-free profile, which turns all playback into low-quality mono. */
export function isBluetoothInput(label: string): boolean {
  // Chromium on macOS appends the transport, e.g. "AirPods Pro (Bluetooth)"; the names cover hosts that do not.
  return /bluetooth|hands-?free|airpods|beats|buds|bluez/i.test(label)
}

export class HeadsetOnlyError extends Error {
  constructor() { super('Only a Bluetooth headset microphone is available.'); this.name = 'HeadsetOnlyError' }
}

/** The input the always-on wake word may open: `undefined` keeps the system default (safe, or labels are hidden),
 * a device id opens that input, `null` means every input is a Bluetooth headset. */
export function wakeInput(devices: readonly InputDevice[], chosen: string): string | null | undefined {
  const inputs = devices.filter(device => device.kind === 'audioinput')
  if (!inputs.some(device => device.label)) return undefined
  const real = inputs.filter(device => device.deviceId && device.deviceId !== 'default' && device.deviceId !== 'communications')
  const safe = real.filter(device => !isBluetoothInput(device.label))
  if (chosen && safe.some(device => device.deviceId === chosen)) return chosen
  const current = inputs.find(device => device.deviceId === 'default') ?? real[0]
  if (current && !isBluetoothInput(current.label)) return undefined
  return (safe.find(device => /built-?in|macbook/i.test(device.label)) ?? safe[0])?.deviceId ?? null
}

/** Wake capture that never holds a Bluetooth headset mic open, so headphones keep high-quality audio. */
export function wakeCapture(capture: LiveCaptureDeps, list: () => Promise<readonly InputDevice[]>, chosen: () => string): LiveCaptureDeps {
  const pick = async (): Promise<string | undefined> => {
    const input = wakeInput(await list(), chosen())
    if (input === null) throw new HeadsetOnlyError()
    return input
  }
  return {
    async open(signal): Promise<LiveCapture> {
      const source = await capture.open(signal, await pick())
      if (!isBluetoothInput(source.label ?? '')) return source
      // Labels were hidden until the microphone was granted; they are visible now.
      source.close()
      const next = await pick()
      if (next === undefined) throw new HeadsetOnlyError()
      return capture.open(signal, next)
    },
  }
}
