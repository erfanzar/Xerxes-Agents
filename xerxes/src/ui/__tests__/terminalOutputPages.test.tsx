// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { expect, it, vi } from 'vitest'
import { TerminalOutputPages } from '../opentui/terminalOutputPages.js'
import { DARK_THEME } from '../theme.js'
import { expectFrame, pressEscape, pressKey, waitForCond, waitForFrame, withGateway } from './support/overlayRenderHarness.js'

it.each([[140, 40], [80, 28], [40, 18]])('retains output on page failure and retries the same cursor at %ix%i', async (width, height) => {
  let fail = true
  const close = vi.fn()
  await withGateway(<TerminalOutputPages t={DARK_THEME} terminalId="terminal" onClose={close} />, async ({ screen, rpc }) => {
    await waitForFrame(screen, 'First output')
    await pressKey(screen, 'n'); await waitForFrame(screen, 'Disconnected'); expectFrame(screen, ['First output'])
    fail = false; await pressKey(screen, 'r'); await waitForFrame(screen, 'Next output'); expectFrame(screen, ['10 earlier characters'])
    expect(rpc).toHaveBeenLastCalledWith('terminal.output', { terminal_id: 'terminal', max_output_chars: 8000, cursor: { streamId: 'stream', offset: 20 } })
    await pressKey(screen, 'p'); await waitForFrame(screen, 'First output')
    await pressEscape(screen); await waitForCond(() => expect(close).toHaveBeenCalledOnce())
  }, {
    width, height,
    rpc: async (_, p) => p?.cursor && fail ? { ok: false, error: 'Disconnected' }
      : { ok: true, page: { text: p?.cursor ? 'Next output\nsecond line' : 'First output', cursor: { streamId: 'stream', offset: p?.cursor ? 40 : 20 }, droppedChars: p?.cursor ? 10 : 0, running: false, hasMore: !p?.cursor } },
  })
})
