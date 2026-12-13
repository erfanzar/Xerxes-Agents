// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it, vi } from 'vitest'
import { detectTerminalNotifyProtocol, envDisablesTerminalNotifications, formatTerminalNotificationSequence, sendTerminalNotification } from '../lib/terminalNotify.js'

const send = (opts: Omit<Parameters<typeof sendTerminalNotification>[0], 'write'>) => {
  const writes: string[] = []
  return { res: sendTerminalNotification({ ...opts, write: c => { writes.push(c) } }), writes }
}

it('detects OSC 777/99/9 and Apple Terminal osascript by env and platform', () => {
  for (const [env, platform, want] of [
    [{ TERM_PROGRAM: 'rex' }, 'darwin', 'osc777'], [{ TERM_PROGRAM: 'ghostty' }, 'darwin', 'osc777'],
    [{ TERM_PROGRAM: 'WezTerm' }, 'darwin', 'osc777'], [{ KITTY_WINDOW_ID: '1' }, 'darwin', 'osc99'],
    [{ TERM_PROGRAM: 'iTerm.app' }, 'darwin', 'osc9'], [{ TERM_PROGRAM: 'Apple_Terminal' }, 'darwin', 'osascript'],
    [{ TERM_PROGRAM: 'Apple_Terminal' }, 'linux', 'osc777'],
  ] as Array<[Record<string, string>, NodeJS.Platform, string]>) expect(detectTerminalNotifyProtocol(env, platform)).toBe(want)
})

it.each([
  ['sanitizes control chars/semicolons in OSC 777', 'osc777', 'Plan; ready\x1b[31m\n', 'Review\tplan\x07now', {}, '\x1b]777;notify;Plan: ready;Review plan now\x07', undefined],
  ['wraps OSC 777 in tmux DCS passthrough', 'osc777', 'Xerxes', 'Done', { TMUX: '/tmp/tmux-501/default,1,0' }, '\x1bPtmux;\x1b\x1b]777;notify;Xerxes;Done\x07\x1b\\', 'tmux'],
  ['wraps OSC 9 in screen DCS passthrough', 'osc9', 'Xerxes', 'Done', { STY: '1234.pts-0' }, '\x1bP\x1b]9;Xerxes — Done\x07\x1b\\', 'screen'],
  ['formats Kitty OSC 99 with separate title/body chunks', 'osc99', 'Approval needed', 'Run bun test', {}, '\x1b]99;i=1:d=0:p=title;Approval needed\x1b\\\x1b]99;i=1:d=1:p=body;Run bun test\x1b\\', undefined],
] as const)('%s', (_name, proto, title, body, env, sequence, wrapped) => {
  expect(formatTerminalNotificationSequence(proto, title, body, env)).toEqual({ sequence, wrapped })
})

it('writes OSC notification and separate BEL when bell is enabled on a TTY', () => {
  const { res, writes } = send({ title: 'Task finished', body: 'All tests passed.', bell: true, env: { TERM_PROGRAM: 'rex' }, isTTY: true })
  expect(res).toMatchObject({ sent: true, protocol: 'osc777' })
  expect(writes).toEqual(['\x1b]777;notify;Task finished;All tests passed.\x07', '\x07'])
})

it('uses osascript on Apple Terminal with safely escaped quotes', () => {
  const runOsascript = vi.fn()
  const { res, writes } = send({ title: 'Plan "ready"', body: 'Approve \\ continue', bell: true, env: { TERM_PROGRAM: 'Apple_Terminal' }, platform: 'darwin', isTTY: true, runOsascript })
  expect(res).toMatchObject({ sent: true, protocol: 'osascript' })
  expect(runOsascript).toHaveBeenCalledWith('display notification "Approve \\\\ continue" with title "Plan \\"ready\\""')
  expect(writes).toEqual(['\x07'])
})

it('stays silent when stdout is not a TTY and respects XERXES_NOTIFICATIONS=0', () => {
  const { res, writes } = send({ title: 'Task finished', body: 'Done', isTTY: false })
  expect(res.sent).toBe(false); expect(writes).toEqual([])
  for (const [env, disabled] of [[{ XERXES_NOTIFICATIONS: '0' }, true], [{ XERXES_NOTIFICATIONS: 'false' }, true], [{}, false]] as const) expect(envDisablesTerminalNotifications(env)).toBe(disabled)
})
