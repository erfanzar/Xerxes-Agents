// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it, vi } from 'vitest'

import {
  detectTerminalNotifyProtocol,
  envDisablesTerminalNotifications,
  formatTerminalNotificationSequence,
  sendTerminalNotification,
} from '../lib/terminalNotify.js'

describe('terminalNotify', () => {
  it('detects OSC 777 for Rex, Ghostty, and WezTerm, OSC 99 for Kitty, OSC 9 for iTerm2, and osascript for Apple Terminal', () => {
    expect(detectTerminalNotifyProtocol({ TERM_PROGRAM: 'rex' }, 'darwin')).toBe('osc777')
    expect(detectTerminalNotifyProtocol({ TERM_PROGRAM: 'ghostty' }, 'darwin')).toBe('osc777')
    expect(detectTerminalNotifyProtocol({ TERM_PROGRAM: 'WezTerm' }, 'darwin')).toBe('osc777')
    expect(detectTerminalNotifyProtocol({ KITTY_WINDOW_ID: '1' }, 'darwin')).toBe('osc99')
    expect(detectTerminalNotifyProtocol({ TERM_PROGRAM: 'iTerm.app' }, 'darwin')).toBe('osc9')
    expect(detectTerminalNotifyProtocol({ TERM_PROGRAM: 'Apple_Terminal' }, 'darwin')).toBe('osascript')
    expect(detectTerminalNotifyProtocol({ TERM_PROGRAM: 'Apple_Terminal' }, 'linux')).toBe('osc777')
  })

  it('sanitizes control characters and semicolons in OSC 777 titles', () => {
    const out = formatTerminalNotificationSequence('osc777', 'Plan; ready\x1b[31m\n', 'Review\tplan\x07now', {})
    expect(out.sequence).toBe('\x1b]777;notify;Plan: ready;Review plan now\x07')
    expect(out.wrapped).toBeUndefined()
  })

  it('wraps escape sequences in tmux and screen DCS passthrough', () => {
    const tmux = formatTerminalNotificationSequence('osc777', 'Xerxes', 'Done', { TMUX: '/tmp/tmux-501/default,1,0' })
    expect(tmux.wrapped).toBe('tmux')
    expect(tmux.sequence).toBe('\x1bPtmux;\x1b\x1b]777;notify;Xerxes;Done\x07\x1b\\')

    const screen = formatTerminalNotificationSequence('osc9', 'Xerxes', 'Done', { STY: '1234.pts-0' })
    expect(screen.wrapped).toBe('screen')
    expect(screen.sequence).toBe('\x1bP\x1b]9;Xerxes — Done\x07\x1b\\')
  })

  it('formats Kitty OSC 99 with separate title and body chunks', () => {
    const kitty = formatTerminalNotificationSequence('osc99', 'Approval needed', 'Run bun test', {})
    expect(kitty.sequence).toBe('\x1b]99;i=1:d=0:p=title;Approval needed\x1b\\\x1b]99;i=1:d=1:p=body;Run bun test\x1b\\')
  })

  it('writes OSC notification and separate BEL when bell is enabled on a TTY', () => {
    const writes: string[] = []
    const res = sendTerminalNotification({
      title: 'Task finished',
      body: 'All tests passed.',
      bell: true,
      env: { TERM_PROGRAM: 'rex' },
      isTTY: true,
      write: chunk => { writes.push(chunk) },
    })
    expect(res.sent).toBe(true)
    expect(res.protocol).toBe('osc777')
    expect(writes).toEqual(['\x1b]777;notify;Task finished;All tests passed.\x07', '\x07'])
  })

  it('uses osascript on Apple Terminal with safely escaped quotes', () => {
    const runOsascript = vi.fn()
    const writes: string[] = []
    const res = sendTerminalNotification({
      title: 'Plan "ready"',
      body: 'Approve \\ continue',
      bell: true,
      env: { TERM_PROGRAM: 'Apple_Terminal' },
      platform: 'darwin',
      isTTY: true,
      write: chunk => { writes.push(chunk) },
      runOsascript,
    })
    expect(res.sent).toBe(true)
    expect(res.protocol).toBe('osascript')
    expect(runOsascript).toHaveBeenCalledWith('display notification "Approve \\\\ continue" with title "Plan \\"ready\\""')
    expect(writes).toEqual(['\x07'])
  })

  it('stays silent when stdout is not a TTY and respects XERXES_NOTIFICATIONS=0', () => {
    const writes: string[] = []
    const res = sendTerminalNotification({
      title: 'Task finished',
      body: 'Done',
      isTTY: false,
      write: chunk => { writes.push(chunk) },
    })
    expect(res.sent).toBe(false)
    expect(writes).toEqual([])
    expect(envDisablesTerminalNotifications({ XERXES_NOTIFICATIONS: '0' })).toBe(true)
    expect(envDisablesTerminalNotifications({ XERXES_NOTIFICATIONS: 'false' })).toBe(true)
    expect(envDisablesTerminalNotifications({})).toBe(false)
  })
})
