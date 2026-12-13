// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { afterEach, expect, it, vi } from 'vitest'
import { getOverlayState, patchOverlayState, resetFlowOverlays, resetOverlayState } from '../app/overlayStore.js'
import { ContextOverlay } from '../opentui/contextOverlay.js'
import { DARK_THEME } from '../theme.js'
import { expectFrame, pressEscape, pressKey, pressKeys, type RenderScreen, type RpcFn, waitForCond, waitForFrame, withGateway } from './support/overlayRenderHarness.js'

const page = {
  ok: true, generation: 'stable', note: 'Approximate tokens, not billing.', section: 'instructions', offset: 0, next_offset: null,
  sections: ['instructions', 'memory', 'conversation', 'tools', 'compaction'].map(id => ({ id, count: 1, available: true, estimated_tokens: 20, provenance: 'Latest assembly' })),
  entries: [{ index: 0, title: 'bootstrap', text: 'mandatory policy', truncated: false, estimated_tokens: 20 }],
}
const withCtx = (rpc: RpcFn, fn: (screen: RenderScreen, spy: ReturnType<typeof vi.fn>) => Promise<void>, width = 120, height = 30) =>
  withGateway(<ContextOverlay t={DARK_THEME} />, ({ screen, rpc: spy }) => fn(screen, spy), { width, height, rpc })
afterEach(() => resetOverlayState())

it.each([[220, 65], [40, 18]])('renders context and closes without replacing chat at %ix%i', async (width, height) => {
  patchOverlayState({ contextInspector: true }); resetFlowOverlays(); expect(getOverlayState().contextInspector).toBe(true)
  await withCtx(async () => page, async screen => {
    await waitForFrame(screen, 'mandatory policy'); expectFrame(screen, ['mandatory policy', '~20'])
    await pressEscape(screen); await waitForCond(() => expect(getOverlayState().contextInspector).toBe(false))
  }, width, height)
})

it('labels the requested section and hides the last page when a generation becomes stale', () =>
  withCtx(async (_, p) => p?.section === 'memory' ? { ok: false, error: 'Context changed; refresh the inspector' } : page, async (screen, rpc) => {
    await waitForFrame(screen, 'mandatory policy'); await pressKey(screen, 'TAB'); await waitForFrame(screen, 'Context changed')
    expect(rpc).toHaveBeenCalledWith('context.inspect', { section: 'memory', offset: 0, generation: 'stable' })
    expectFrame(screen, ['Context changed', 'Context · memory'], ['mandatory policy'])
  }))

it.each([[220, 65], [40, 18]])('opens compaction history by keyboard at %ix%i', (width, height) =>
  withCtx(async (_, p) => ({ ...page, section: p?.section, entries: p?.section === 'compaction' ? [{ index: 0, title: '2026-09-06 · compact', text: '1000 → 200 tokens', truncated: false, estimated_tokens: 0 }] : page.entries }), async (screen, rpc) => {
    await waitForFrame(screen, 'mandatory policy'); await pressKeys(screen, [{ arrow: 'left' }])
    expect(rpc).toHaveBeenCalledWith('context.inspect', { section: 'compaction', offset: 0, generation: 'stable' })
    expectFrame(screen, ['1000 → 200 tokens'], ['~0 tokens'])
    await pressKey(screen, 'TAB'); expect(rpc).toHaveBeenLastCalledWith('context.inspect', { section: 'instructions', offset: 0, generation: 'stable' })
  }, width, height))

it('does not page a failed section using the retained previous section cursor', () =>
  withCtx(async (_, p) => p?.section === 'memory' ? { ok: false, error: 'Context changed; refresh the inspector' } : { ...page, next_offset: 20 }, async (screen, rpc) => {
    await waitForFrame(screen, 'mandatory policy'); await pressKey(screen, 'TAB')
    const calls = rpc.mock.calls.length
    await pressKey(screen, 'n'); expect(rpc).toHaveBeenCalledTimes(calls); expectFrame(screen, [], ['mandatory policy'])
    await pressKey(screen, 'r'); expect(rpc).toHaveBeenLastCalledWith('context.inspect', { section: 'memory', offset: 0 })
  }))

it('pins a selected optional memory source and retains its page after a rejected mutation', async () => {
  let revision = 0
  await withCtx(async (m, p) => {
    if (m === 'context.control') return p?.action === 'exclude' ? { ok: false, error: 'Wait for the active turn' } : { ok: true, revision: ++revision, applies_next_turn: true }
    return { ...page, section: p?.section, controls_revision: revision, generation: 'revision-' + revision, entries: p?.section === 'memory' ? [{ ...page.entries[0]!, title: '[project] MEMORY.md', text: 'a durable fact', control: { scope: 'project', path: 'MEMORY.md', pinned: revision > 0, excluded: false } }] : page.entries }
  }, async (screen, rpc) => {
    await waitForFrame(screen, 'mandatory policy'); await pressKeys(screen, ['TAB', 'i'])
    expect(rpc).toHaveBeenCalledWith('context.control', { action: 'pin', scope: 'project', path: 'MEMORY.md', revision: 0, generation: 'revision-0' })
    await waitForFrame(screen, 'pinned'); expectFrame(screen, ['Saved [project] MEMORY.md · applies on the next turn'])
    await pressKey(screen, 'x'); await waitForFrame(screen, 'Wait for the active turn'); expectFrame(screen, ['a durable fact'])
  })
})

it('rejects a mismatched response without showing entries from either wrong page', () =>
  withCtx(async (_, p) => p?.section === 'memory' ? { ...page, entries: [{ ...page.entries[0]!, text: 'wrong page content' }] } : page, async screen => {
    await waitForFrame(screen, 'mandatory policy'); await pressKey(screen, 'TAB')
    expectFrame(screen, ['does not match'], ['mandatory policy', 'wrong page content'])
  }))
