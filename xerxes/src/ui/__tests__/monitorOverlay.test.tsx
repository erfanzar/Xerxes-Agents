// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { afterEach, expect, it, vi } from 'vitest'
import { getOverlayState, patchOverlayState, resetFlowOverlays, resetOverlayState } from '../app/overlayStore.js'
import { listMonitors } from '../lib/monitors.js'
import { MonitorOverlay } from '../opentui/monitorOverlay.js'
import { DARK_THEME } from '../theme.js'
import { expectFrame, pressEscape, pressKey, pressKeys, type RenderScreen, waitForCond, waitForFrame, withGateway } from './support/overlayRenderHarness.js'

const watch = { id: 'watch-1', terminalId: 'build', match: 'compile error', state: 'watching', expiresAt: 1000, reactionHealth: { state: 'queued', attempts: 1, maxReactions: 3 }, events: [{ text: 'compile error in app.ts' }] }
const makeRpc = (m: unknown, stopReply?: unknown) => vi.fn(async (method: string) => method === 'monitor.list' ? { ok: true, monitors: [m] } : stopReply && method === 'monitor.stop' ? stopReply : { ok: true, monitor: m })
const withMonitor = (rpc: ReturnType<typeof vi.fn>, fn: (screen: RenderScreen) => Promise<void>, width = 120, height = 30) =>
  withGateway(<MonitorOverlay t={DARK_THEME} />, ({ screen }) => fn(screen), { width, height, rpc })
afterEach(() => resetOverlayState())

it.each([[220, 65], [110, 35], [60, 24], [40, 18]])('renders monitor evidence and controls at %ix%i', (width, height) =>
  withMonitor(makeRpc(watch), async screen => { await waitForFrame(screen, 'compile error'); expectFrame(screen, ['Monitors', 'compile error', 'S stop', 'Esc close']) }, width, height))

it('stops only the selected monitor and preserves the user-opened overlay across completion', async () => {
  patchOverlayState({ monitors: true }); resetFlowOverlays(); expect(getOverlayState().monitors).toBe(true)
  const rpc = makeRpc(watch)
  await withMonitor(rpc, async screen => {
    await waitForFrame(screen, 'compile error')
    await pressKey(screen, 's'); expectFrame(screen, [`Stop monitor ${watch.id}?`])
    await pressKeys(screen, ['CTRL+y', 'META+y']); expect(rpc).not.toHaveBeenCalledWith('monitor.stop', { monitor_id: watch.id })
    await pressKey(screen, 'RETURN'); expect(rpc).toHaveBeenCalledWith('monitor.stop', { monitor_id: watch.id })
    await pressEscape(screen); await waitForCond(() => expect(getOverlayState().monitors).toBe(false))
  })
})

it('keeps a stop failure visible rather than claiming the watch stopped', () =>
  withMonitor(makeRpc(watch, { ok: false, error: 'Monitor no longer owned by this session' }), async screen => {
    await waitForFrame(screen, 'compile error'); await pressKeys(screen, ['s', 'y']); await waitForFrame(screen, 'Monitor no longer owned')
  }))

it('shows delivery failure separately from a completed monitor and retains its evidence', () =>
  withMonitor(makeRpc({ ...watch, state: 'source-ended', deliveryError: 'UI disconnected' }), async screen => {
    await waitForFrame(screen, 'Notification delivery: UI disconnected')
    expectFrame(screen, ['source-ended', 'Notification delivery: UI disconnected', 'compile error in app.ts'])
  }, 220, 65))

it.each(['archived', 'interrupted', 'detached'])('renders %s watch evidence without counting it as attached', state =>
  withMonitor(makeRpc({ ...watch, state, error: 'No live source is attached.', events: [{ text: 'retained command output' }] }), async screen => {
    await waitForFrame(screen, 'retained command output'); expectFrame(screen, ['0 watching', state, 'retained command output'])
  }, 220, 65))

it.each([
  ['archived', 'cancel-reactions', 'S cancel reactions', true],
  ['archived', null, 'No cancellable work', false],
  ['detached', null, 'Owned by another daemon', false],
] as const)('offers only the applicable control for %s / %s', async (state, stopAction, label, sends) => {
  const rpc = makeRpc({ ...watch, state, stopAction })
  await withMonitor(rpc, async screen => {
    await waitForFrame(screen, label)
    await pressKey(screen, 's'); expect(rpc.mock.calls.filter(a => a[0] === 'monitor.stop')).toHaveLength(0)
    await pressKey(screen, 'y'); expect(rpc.mock.calls.filter(a => a[0] === 'monitor.stop')).toHaveLength(sends ? 1 : 0)
  })
})

it('keeps reaction cancellation discoverable in a narrow terminal', () =>
  withMonitor(makeRpc({ ...watch, state: 'archived', stopAction: 'cancel-reactions' }), async screen => {
    await waitForFrame(screen, 'S cancel reactions'); expectFrame(screen, ['S cancel reactions', 'N new'])
  }, 40, 18))

it('shows reaction token totals and blocked admission in the inspector', () =>
  withMonitor(makeRpc({ ...watch, reactionHealth: { state: 'exhausted', attempts: 1, maxReactions: 3, tokenBudget: { maximum: 20, blocked: true }, usage: { inputTokens: 15, outputTokens: 5, complete: true } } }), async screen => {
    await waitForFrame(screen, 'tokens 20/20'); expectFrame(screen, ['token admission blocked'])
  }, 220, 65))

it('renders a file source distinctly from terminal matching', () =>
  withMonitor(makeRpc({ id: 'file-1', terminalId: '', source: { kind: 'file', path: 'src/app.ts', workspace: '/repo' }, trigger: 'change', match: '', state: 'interrupted', expiresAt: 1000, events: [{ text: 'changed metadata' }] }), async screen => {
    await waitForFrame(screen, 'File changes'); expectFrame(screen, ['File changes', 'src/app.ts', 'metadata changes only', 'interrupted'])
  }, 110, 35))

it('renders websocket source health and reconnect gap context', () =>
  withMonitor(makeRpc({ id: 'socket-1', terminalId: '', source: { kind: 'websocket', url: 'wss://events.example/ws' }, trigger: 'output', match: 'failure', state: 'interrupted', expiresAt: 1000, sourceStatus: 'Reconnected after an observation gap', events: [{ text: 'failure event' }] }), async screen => {
    await waitForFrame(screen, 'Websocket'); expectFrame(screen, ['Websocket', 'wss://events.example/ws', 'Text-only server push', 'observation gap'])
  }, 110, 35))

it.each([
  { trigger: 'change', terminalId: '', match: '' },
  { trigger: 'output', terminalId: '', match: '', source: { kind: 'file', path: 'a.txt', workspace: '/repo' } },
  { trigger: 'change', terminalId: 'term-1', match: '', source: { kind: 'terminal', terminalId: 'term-1' } },
  { trigger: 'change', terminalId: '', match: '', source: { kind: 'file', path: '', workspace: '/repo' } },
  { trigger: 'completion', terminalId: '', match: 'failure', source: { kind: 'websocket', url: 'wss://events.example/ws' } },
  { trigger: 'output', terminalId: '', match: 'failure', source: { kind: 'websocket', url: '' } },
] as const)('rejects malformed monitor source %o', async monitor => {
  await expect(listMonitors(vi.fn(async () => ({ ok: true, monitors: [{ id: 'bad', state: 'watching', expiresAt: 1000, ...monitor }] })))).rejects.toThrow(/Invalid monitor source|File monitor source/)
})
