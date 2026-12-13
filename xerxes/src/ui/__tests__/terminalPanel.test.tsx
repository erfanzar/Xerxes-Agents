// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act } from 'react'
import { describe, expect, it, vi } from 'vitest'

import type { GatewayServices } from '../app/interfaces.js'
import { listTerminals, terminalAge, terminalState, type TerminalSummary } from '../lib/terminals.js'
import { TerminalPanelOverlay } from '../opentui/terminalPanel.js'
import { DEFAULT_THEME } from '../theme.js'
import {
  advanceTimers, expectFrame, makeDeferred, pressEscape, pressKey, pressKeys,
  type RenderScreen, type RpcFn, settle, withFakeTimers, withGateway, withScreen,
} from './support/overlayRenderHarness.js'

const NOW = 1_800_000_000_000
const wireTerminal = (over: Record<string, unknown> = {}) => ({
  canInterrupt: false, canKill: true, canWrite: false, command: 'bun test ./test', cwd: '/repo', exitCode: null,
  id: 'proc-1', kind: 'background', label: 'bun test', outputChars: 2_400, pid: 4242, running: true, startedAt: NOW - 74_000, ...over,
})
const mockTermRpc = (
  terminals: Record<string, unknown>[] = [wireTerminal()],
  inspect?: Record<string, unknown>,
  control: () => unknown = () => ({ ok: true }),
): RpcFn => async method =>
  method === 'terminal.list' ? { ok: true, terminals } : method === 'terminal.inspect' ? { ok: true, terminal: inspect ?? { ...terminals[0], output: '', outputTruncated: false } } : control()

const withPanel = <T,>(
  rpc: RpcFn,
  fn: (ctx: { onClose: ReturnType<typeof vi.fn>; rpc: ReturnType<typeof vi.fn>; screen: RenderScreen }) => Promise<T>,
  { height = 24, width = 90 }: { height?: number; width?: number } = {},
) => {
  const onClose = vi.fn()
  return withGateway(<TerminalPanelOverlay onClose={onClose} t={DEFAULT_THEME} />, async ({ rpc: rpcSpy, screen }) => {
    await settle(screen, 5)
    return fn({ onClose, rpc: rpcSpy, screen })
  }, { height, rpc, width })
}

describe('terminal list model', () => {
  it('does not turn a daemon error into an empty terminal list', async () => {
    const rpc = vi.fn(async () => ({ ok: false, error: 'connection unavailable' }))
    await expect(listTerminals(rpc as unknown as GatewayServices['rpc'])).rejects.toThrow('connection unavailable')
  })

  it('puts running terminals first and drops rows it cannot address', async () => {
    const rpc = vi.fn(async () => ({
      ok: true,
      terminals: [
        wireTerminal({ endedAt: NOW - 1_000, exitCode: 0, id: 'old', running: false, startedAt: NOW - 9_000 }),
        wireTerminal({ id: 'live' }),
        wireTerminal({ id: '   ' }),
      ],
    }))
    expect((await listTerminals(rpc as unknown as GatewayServices['rpc'])).map(r => r.id)).toEqual(['live', 'old'])
  })

  it('reports state from the exit code rather than calling every exit a success', () => {
    expect(terminalState(wireTerminal() as unknown as TerminalSummary)).toBe('running')
    expect(terminalState(wireTerminal({ exitCode: 0, running: false }) as unknown as TerminalSummary)).toBe('exited')
    expect(terminalState(wireTerminal({ exitCode: 137, running: false }) as unknown as TerminalSummary)).toBe('failed')
  })

  it('ages a finished terminal from when it ended, not from now', () => {
    const finished = wireTerminal({ endedAt: NOW - 60_000, exitCode: 0, running: false, startedAt: NOW - 90_000 }) as unknown as TerminalSummary
    expect(terminalAge(finished, NOW)).toBe('30s')
    expect(terminalAge(wireTerminal() as unknown as TerminalSummary, NOW)).toBe('1m 14s')
  })
})

describe('OpenTUI terminal panel', () => {
  it('ignores superseded polls and keeps the selected terminal when the list reorders', () => {
    const target = wireTerminal({ id: 'selected', label: 'My terminal' })
    const newest = wireTerminal({ id: 'new', label: 'New terminal', startedAt: NOW })
    const list = makeDeferred<unknown>()
    let lists = 0
    return withPanel(
      async m => m === 'terminal.list' ? (++lists === 2 ? list.promise : { ok: true, terminals: lists === 1 ? [target] : [newest, target] }) : { ok: true, terminal: { ...target, output: 'Fresh output' } },
      async ({ rpc, screen }) => {
        await pressKeys(screen, ['r', 'r'])
        act(() => list.resolve({ ok: true, terminals: [] }))
        await settle(screen, 4)
        expectFrame(screen, ['New terminal'])
        await pressKey(screen, 'RETURN'); await settle(screen, 4)
        expect(rpc).toHaveBeenCalledWith('terminal.inspect', expect.objectContaining({ terminal_id: target.id }))
        expectFrame(screen, ['Fresh output'])
      },
      { height: 30, width: 95 },
    )
  })

  it('applies list and output replies slower than their respective poll intervals', () =>
    withFakeTimers(() => {
      const terminal = wireTerminal({ label: 'Slow terminal' })
      return withPanel(
        m => new Promise(res => setTimeout(() => res(m === 'terminal.list' ? { ok: true, terminals: [terminal] } : { ok: true, terminal: { ...terminal, output: 'Slow output arrived' } }), m === 'terminal.list' ? 1300 : 800)),
        async ({ rpc, screen }) => {
          await advanceTimers(screen, 1300)
          expectFrame(screen, ['Slow terminal'])
          expect(rpc.mock.calls.filter(([m]) => m === 'terminal.list')).toHaveLength(1)
          await pressKey(screen, 'RETURN')
          await advanceTimers(screen, 800)
          expectFrame(screen, ['Slow output arrived'])
          expect(rpc.mock.calls.filter(([m]) => m === 'terminal.inspect')).toHaveLength(1)
        },
        { height: 30, width: 95 },
      )
    }))

  it('retains rejected input and blocks duplicate writes while the request is pending', () => {
    const terminal = wireTerminal({ id: 'write-retry', canWrite: true, kind: 'pty' })
    let finish: (value: unknown) => void = () => undefined
    return withPanel(
      mockTermRpc([terminal], undefined, () => new Promise(resolve => { finish = resolve })),
      async ({ rpc, screen }) => {
        await pressKeys(screen, ['RETURN', 'i', { type: 'echo retained' }, 'RETURN', 'RETURN'])
        expect(rpc.mock.calls.filter(c => c[0] === 'terminal.control')).toHaveLength(1)
        act(() => finish({ ok: false, error: 'write rejected' })); await settle(screen, 4)
        expectFrame(screen, ['write rejected', 'echo retained'])
        await pressEscape(screen); await pressKey(screen, 'i')
        expectFrame(screen, ['echo retained'])
        await pressKey(screen, 'RETURN')
        expect(rpc.mock.calls.filter(c => c[0] === 'terminal.control')).toHaveLength(2)
        act(() => finish({ ok: true })); await settle(screen, 4)
      },
    )
  })

  it('lists what each terminal is and how long it has been running', () =>
    withPanel(mockTermRpc(), async ({ rpc, screen }) => {
      expectFrame(screen, ['Terminals', '1 tracked · 1 running', 'bun test', 'bun test ./test', 'running ·'])
      expect(rpc).toHaveBeenCalledWith('terminal.list', {})
    }))

  it('opens one terminal on Enter and shows its output tail', () =>
    withPanel(mockTermRpc([wireTerminal()], { ...wireTerminal(), output: 'compiling…\n42 tests passed\n', outputTruncated: false }), async ({ rpc, screen }) => {
      await pressKey(screen, 'RETURN'); await settle(screen, 4)
      expectFrame(screen, ['42 tests passed', '/repo'])
      expect(rpc).toHaveBeenCalledWith('terminal.inspect', { max_output_chars: 60_000, terminal_id: 'proc-1' })
    }))

  it('keeps bracketed paste intact while composing PTY input', () => {
    const terminal = wireTerminal({ canInterrupt: true, canWrite: true, kind: 'pty' })
    return withPanel(mockTermRpc([terminal]), async ({ rpc, screen }) => {
      await pressKeys(screen, ['RETURN', 'i'])
      act(() => screen.renderer.keyInput.processPaste(new TextEncoder().encode('echo alpha\nsecond line')))
      await settle(screen)
      expectFrame(screen, ['echo alpha'])
      await pressKey(screen, 'RETURN'); await settle(screen, 4)
      expect(rpc).toHaveBeenCalledWith('terminal.control', { action: 'write', chars: 'echo alpha\nsecond line\n', terminal_id: 'proc-1' })
    })
  })

  it('arms a two-step kill and only signals on the confirming repeat', () =>
    withPanel(mockTermRpc(), async ({ rpc, screen }) => {
      await pressKey(screen, 'k')
      expectFrame(screen, ['kill bun test? k again to confirm · Esc back'])
      expect(rpc.mock.calls.filter(([m]) => m === 'terminal.control')).toHaveLength(0)
      await pressKey(screen, 'k'); await settle(screen, 4)
      expect(rpc).toHaveBeenCalledWith('terminal.control', { action: 'kill', terminal_id: 'proc-1' })
      await pressKey(screen, 'i')
      expectFrame(screen, ['open a terminal first'])
    }))

  it('makes K (force) take the same two steps before sending SIGKILL', () =>
    withPanel(mockTermRpc(), async ({ rpc, screen }) => {
      await pressKey(screen, 'K')
      expectFrame(screen, ['force kill bun test? K again to confirm · Esc back'])
      expect(rpc).not.toHaveBeenCalledWith('terminal.control', expect.objectContaining({ action: 'kill' }))
      await pressKey(screen, 'K'); await settle(screen, 4)
      expect(rpc).toHaveBeenCalledWith('terminal.control', { action: 'kill', signal: 'SIGKILL', terminal_id: 'proc-1' })
    }))

  it('steps back cleanly: Esc cancels an armed kill without closing the panel', () =>
    withPanel(mockTermRpc([wireTerminal()], { ...wireTerminal(), output: 'tail', outputTruncated: false }), async ({ rpc, screen }) => {
      await pressKey(screen, 'k'); await pressEscape(screen)
      expectFrame(screen, [], ['again to confirm'])
      await pressKey(screen, 'RETURN'); await settle(screen, 4)
      expectFrame(screen, ['OUTPUT —'])
      expect(rpc).not.toHaveBeenCalledWith('terminal.control', expect.objectContaining({ action: 'kill' }))
    }))

  it('disarms the pending kill when the selection moves to another terminal', () =>
    withPanel(mockTermRpc([wireTerminal({ id: 'live-a', label: 'alpha' }), wireTerminal({ id: 'live-b', label: 'beta', startedAt: NOW - 200_000 })]), async ({ rpc, screen }) => {
      await pressKey(screen, 'k'); expectFrame(screen, ['kill alpha?'])
      await pressKeys(screen, [{ arrow: 'down' }]); expectFrame(screen, [], ['again to confirm'])
      await pressKeys(screen, ['k', 'k']); await settle(screen, 4)
      expect(rpc).toHaveBeenCalledWith('terminal.control', { action: 'kill', terminal_id: 'live-b' })
    }))

  it('says so plainly when no daemon is connected', () =>
    withScreen(<TerminalPanelOverlay onClose={() => undefined} t={DEFAULT_THEME} />, async ({ screen }) => {
      await settle(screen, 4); expectFrame(screen, ['not connected to a daemon'])
    }, { height: 20, width: 90 }))
})

it.each([[220, 65], [60, 24]])('filters terminals and searches retained output at %ix%i', (width, height) => {
  const live = wireTerminal({ label: 'Active build', command: 'compile' })
  const done = wireTerminal({ id: 'done', label: 'Finished tests', command: 'tests', running: false, exitCode: 0 })
  return withPanel(mockTermRpc([live, done], { ...done, output: 'healthy line\nERROR missing file\nhealthy tail', outputTruncated: false }), async ({ onClose, rpc, screen }) => {
    await pressKey(screen, 'f'); expectFrame(screen, ['Active build'], ['Finished tests'])
    await pressKey(screen, 'f'); expectFrame(screen, ['Finished tests'], ['Active build'])
    await pressKey(screen, 'RETURN'); await settle(screen, 4); expectFrame(screen, ['ended'])
    await pressKeys(screen, ['/', { type: 'error' }, 'RETURN'])
    expectFrame(screen, ['2: ERROR missing file'], ['healthy line'])
    expect(rpc.mock.calls.some(c => c[0] === 'terminal.control')).toBe(false)
    await pressEscape(screen)
    expectFrame(screen, ['healthy line'])
    expect(onClose).not.toHaveBeenCalled()
  }, { height, width })
})
