// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { EventEmitter } from 'node:events'
import { act, useState } from 'react'
import { afterEach, expect, it, vi } from 'vitest'
import { getOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { ActivityOverlay, activityAction } from '../opentui/activityOverlay.js'
import { BackgroundStatus } from '../opentui/backgroundStatus.js'
import { parseActivity, recentOutcomes, type ActivityRow } from '../opentui/useActivity.js'
import { DEFAULT_THEME } from '../theme.js'
import { expectFrame, frameText, makeDeferred, pressEscape, pressKey, settle, withScreen } from './support/overlayRenderHarness.js'

const request = vi.fn()
vi.mock('../app/gatewayContext.js', () => ({ useOptionalGateway: () => gateway }))
const gw = Object.assign(new EventEmitter(), { request }), gateway = { gw }
const shell: ActivityRow = { id: 'shell-a', kind: 'shell', title: 'bun test', detail: '/repo', state: 'running', startedAt: Date.now() - 1000, endedAt: null, action: 'stop', scope: 'session' }
const watcher: ActivityRow = { ...shell, id: 'watch-a', kind: 'watcher', state: 'watching', title: 'Build completion' }
const reply = (rows: ActivityRow[]) => ({ ok: true, rows, omitted: 0 })
afterEach(() => { request.mockReset(); gw.removeAllListeners(); resetOverlayState() })

it.each([40, 220])('shows live counts at %s columns and opens unified activity', async width => {
  request.mockResolvedValue(reply([shell, { ...shell, id: 'b' }, watcher]))
  await withScreen(<BackgroundStatus sessionId="chat" t={DEFAULT_THEME} />, async ({ screen }) => {
    expectFrame(screen, ['2 shells running', '1 watcher active'])
    await act(async () => screen.mockMouse.click(5, 0)); await settle(screen)
    expect(getOverlayState().activity).toBe(true); expect(request).toHaveBeenCalledTimes(1)
  }, { width, height: 8 })
  expect(gw.listenerCount('background_changed')).toBe(0)
})

it.each([true, false])('joins two active segments with leading separator %s', leadingSeparator => {
  request.mockResolvedValue(reply([shell, watcher]))
  return withScreen(<BackgroundStatus sessionId="chat" t={DEFAULT_THEME} {...(leadingSeparator ? {} : { leadingSeparator: false })} />, async ({ screen }) => {
    expect(frameText(screen).trim()).toBe(`${leadingSeparator ? '· ' : ''}1 shell running · 1 watcher active`)
  }, { width: 80, height: 4 })
})

it('updates on lifecycle events while idle and clears stale counts on disconnect', () => {
  request.mockResolvedValueOnce(reply([shell])).mockResolvedValue(reply([{ ...shell, state: 'failed', endedAt: Date.now(), action: null }]))
  return withScreen(<BackgroundStatus sessionId="chat" t={DEFAULT_THEME} />, async ({ screen }) => {
    expectFrame(screen, ['1 shell running'])
    await act(async () => { gw.emit('background_changed') }); await settle(screen); expectFrame(screen, ['1 failed'], ['shell running'])
    await act(async () => { gw.emit('close') }); await settle(screen); expectFrame(screen, ['status unavailable'], ['failed'])
  }, { width: 80, height: 6 })
})

it('ignores old replies after switching chats', () => {
  const old = makeDeferred<unknown>()
  let switchSession!: (v: string) => void
  request.mockReturnValueOnce(old.promise).mockResolvedValue(reply([]))
  function Harness() { const [sid, setSid] = useState('old'); switchSession = setSid; return <BackgroundStatus sessionId={sid} t={DEFAULT_THEME} /> }
  return withScreen(<Harness />, async ({ screen }) => {
    act(() => switchSession('new')); await settle(screen); old.resolve(reply([shell])); await settle(screen)
    expect(frameText(screen).trim()).toBe(''); expect(request).toHaveBeenLastCalledWith('background.activity', { session_id: 'new' })
  }, { width: 80, height: 6 })
})

it('does not redirect an inspected shell action to a watcher with the same id', () => {
  let rows = [shell, { ...watcher, id: shell.id }], output = 'Shell log'
  request.mockImplementation(async (m: string) => m === 'terminal.inspect' ? { ok: true, terminal: { output } } : reply(rows))
  return withScreen(<ActivityOverlay sessionId="chat" t={DEFAULT_THEME} />, async ({ screen }) => {
    await pressKey(screen, 'RETURN'); expectFrame(screen, ['Shell log'])
    output = 'Refreshed log'; await pressKey(screen, 'r'); expectFrame(screen, [output])
    request.mockRejectedValueOnce(new Error('List unavailable'))
    await act(async () => { gw.emit('background_changed') }); await settle(screen); expectFrame(screen, ['List unavailable'], ['Item no longer available'])
    rows = [{ ...watcher, id: shell.id }]
    await act(async () => { gw.emit('background_changed') }); await settle(screen); expectFrame(screen, ['Item no longer available', 'Esc back'])
    await pressKey(screen, 's'); expect(request).not.toHaveBeenCalledWith('monitor.stop', expect.anything())
  }, { width: 100, height: 35 })
})

it('validates input and limits outcome badges to thirty seconds', () => {
  expect(() => parseActivity({ ok: true, rows: [{}] })).toThrow()
  expect(recentOutcomes([{ ...shell, endedAt: 100 }], 30100)).toHaveLength(0)
  expect(recentOutcomes([{ ...shell, endedAt: 100 }], 200)).toHaveLength(1)
  expect(activityAction(watcher)).toEqual({ method: 'monitor.stop', params: { monitor_id: 'watch-a' } })
})

it('shows command, elapsed time and sends a session-scoped stop from the activity panel', () => {
  request.mockImplementation((m: string) => Promise.resolve(m === 'terminal.control' ? { ok: true } : m === 'terminal.inspect' ? { ok: true, terminal: { output: '12 tests passed' } } : reply([shell])))
  return withScreen(<ActivityOverlay sessionId="chat" t={DEFAULT_THEME} />, async ({ screen }) => {
    expect(expectFrame(screen, ['bun test', 'shell · running', 'Keyboard:'], ['╭']).replace(/\n$/, '').split('\n').at(-1)?.trim()).toBe('')
    await pressKey(screen, 'RETURN'); expectFrame(screen, ['12 tests passed'])
    await pressEscape(screen); await pressKey(screen, 's')
    expect(request).toHaveBeenCalledWith('terminal.control', { terminal_id: 'shell-a', action: 'kill', session_id: 'chat' })
  }, { width: 100, height: 35 })
})
