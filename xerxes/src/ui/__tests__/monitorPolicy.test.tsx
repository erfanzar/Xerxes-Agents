// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { expect, it, vi } from 'vitest'
import { MonitorPolicy } from '../opentui/monitorPolicy.js'
import { DARK_THEME } from '../theme.js'
import { expectFrame, pressEscape, pressKey, pressKeys, waitForCond, waitForFrame, withGateway } from './support/overlayRenderHarness.js'

const monitor = { id: 'watch', terminalId: 'build', match: 'error', state: 'watching', expiresAt: 1000, reaction: 'queued', error: '', events: [], omittedEvents: 0, policy: { revision: 'guard', maxReactions: 3, maxDurationMs: 60000, maxTotalTokens: 100 } }

it.each([[220, 65], [40, 18]])('edits tokens and preserves draft after conflict at %ix%i', async (width, height) => {
  const closed = vi.fn(), saved = vi.fn()
  await withGateway(<MonitorPolicy t={DARK_THEME} monitor={monitor} onClose={closed} onSaved={saved} />, async ({ screen, rpc }) => {
    await pressKeys(screen, ['SHIFT+TAB', 'END', 'BACKSPACE:3', { type: '250' }, 'RETURN'])
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('monitor.update', { monitor_id: 'watch', revision: 'guard', max_reactions: 3, reaction_timeout_seconds: 60, max_total_tokens: 250 }))
    expect(saved).not.toHaveBeenCalled(); expectFrame(screen, ['250'])
    await waitForFrame(screen, f => !f.includes('Saving…'))
    await pressEscape(screen); await waitForFrame(screen, 'Discard changes?')
    await pressKey(screen, 'y'); await waitForCond(() => expect(closed).toHaveBeenCalledTimes(1))
  }, { width, height, rpc: async () => ({ ok: false, error: 'Reaction policy changed; refresh before editing' }) })
})
