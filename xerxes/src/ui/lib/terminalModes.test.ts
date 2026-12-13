// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { describe, expect, it, vi } from 'vitest'
import { createTerminalWatchdog, TERMINAL_MODE_RESET, type SttyRunner, withTerminalWatchdog } from './terminalModes.js'

const ok = (stdout = '') => ({ exitCode: 0, stdout })
function harness(handler: SttyRunner, platform: NodeJS.Platform = 'darwin') {
  const events: string[] = []
  const runStty: SttyRunner = args => { events.push(`stty:${args.join(' ')}`); return handler(args) }
  const resetModes = () => { events.push('reset'); return true }
  return { events, opts: { stdinIsTTY: true, platform, runStty, resetModes } }
}

describe('terminal mode reset', () => {
  it('covers the mouse, alternate-screen, paste, focus, and keyboard protocols', () => {
    for (const seq of ['\x1b[?1003l', '\x1b[?1006l', '\x1b[?1049l', '\x1b[?2004l', '\x1b[?1004l', '\x1b[?2026l', '\x1b[<u']) expect(TERMINAL_MODE_RESET).toContain(seq)
  })
})

describe('parent terminal watchdog', () => {
  it('captures and restores the exact opaque termios state before resetting escape modes', () => {
    const { events, opts } = harness(a => (a[0] === '-g' ? ok('gfmt1:abc123\n') : ok()))
    const watchdog = createTerminalWatchdog(opts)
    expect(watchdog.snapshot).toBe('gfmt1:abc123')
    expect(watchdog.restore()).toEqual({ exactStateRestored: true, fallbackStateRestored: false, modesReset: true })
    expect(events).toEqual(['stty:-g', 'stty:gfmt1:abc123', 'reset'])
  })
  it('restores a sane terminal when exact restoration fails and emits escape reset last', () => {
    const { events, opts } = harness(a => (a[0] === '-g' ? ok('saved-state\n') : a[0] === 'saved-state' ? { exitCode: 1, stdout: '' } : ok()), 'linux')
    expect(createTerminalWatchdog(opts).restore()).toEqual({ exactStateRestored: false, fallbackStateRestored: true, modesReset: true })
    expect(events).toEqual(['stty:-g', 'stty:saved-state', 'stty:sane', 'reset'])
  })
  it('still disables protocols when exact termios restoration throws', () => {
    const { events, opts } = harness(a => {
      if (a[0] === '-g') return ok('captured')
      if (a[0] === 'captured') throw new Error('controlling tty disappeared')
      return ok()
    })
    expect(createTerminalWatchdog(opts).restore()).toEqual({ exactStateRestored: false, fallbackStateRestored: true, modesReset: true })
    expect(events.at(-1)).toBe('reset')
  })
  it('uses escape cleanup without invoking stty on unsupported or non-TTY hosts', () => {
    const runStty = vi.fn<SttyRunner>(() => ok()), resetModes = vi.fn(() => true)
    const watchdog = createTerminalWatchdog({ stdinIsTTY: true, platform: 'win32', runStty, resetModes })
    expect(watchdog.snapshot).toBeNull()
    expect(watchdog.restore()).toEqual({ exactStateRestored: false, fallbackStateRestored: false, modesReset: true })
    expect(runStty).not.toHaveBeenCalled(); expect(resetModes).toHaveBeenCalledOnce()
  })
  it('restores only once when signal and child-exit paths race', () => {
    const runStty = vi.fn<SttyRunner>(a => (a[0] === '-g' ? ok('captured') : ok())), resetModes = vi.fn(() => true)
    const watchdog = createTerminalWatchdog({ stdinIsTTY: true, platform: 'linux', runStty, resetModes })
    const first = watchdog.restore()
    expect(watchdog.restore()).toBe(first); expect(runStty).toHaveBeenCalledTimes(2); expect(resetModes).toHaveBeenCalledOnce()
  })
  it('restores after an abnormal child wait rejects without replacing that failure', async () => {
    const { events, opts } = harness(a => (a[0] === '-g' ? ok('captured') : ok()))
    await expect(withTerminalWatchdog(async () => { events.push('child-died'); throw new Error('SIGTRAP') }, opts)).rejects.toThrow('SIGTRAP')
    expect(events).toEqual(['stty:-g', 'child-died', 'stty:captured', 'reset'])
  })
})
