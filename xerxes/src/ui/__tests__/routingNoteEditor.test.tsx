// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { expect, it, vi } from 'vitest'
import { RoutingNoteEditor } from '../opentui/routingNoteEditor.js'
import { DARK_THEME } from '../theme.js'
import { expectFrame, pressEscape, pressKey, pressKeys, waitForCond, waitForFrame, withGateway } from './support/overlayRenderHarness.js'

it.each([[220, 65], [40, 18]])('preserves scoped drafts and failed saves at %ix%i', async (width, height) => {
  const close = vi.fn()
  await withGateway(<RoutingNoteEditor t={DARK_THEME} profile="local" model="small" onClose={close} />, async ({ screen, rpc }) => {
    await waitForFrame(screen, f => !f.includes('Loading notes'))
    await pressKeys(screen, [{ type: 'Broad work' }, 'TAB', { type: 'Quick checks' }, 'F2'])
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('model.routing_note.save', { provider_profile: 'local', model: 'small', note: 'Quick checks', revision: 4 }))
    await waitForFrame(screen, 'Routing note changed'); expectFrame(screen, ['Quick checks'])
    await pressKey(screen, 'TAB'); expectFrame(screen, ['Broad work'])
    await pressEscape(screen); await waitForFrame(screen, 'Discard changes?')
    await pressKey(screen, 'y'); await waitForCond(() => expect(close).toHaveBeenCalledTimes(1))
  }, { width, height, rpc: async m => m.endsWith('.get') ? { ok: true, routing_note: { note: '', revision: 4 } } : { ok: false, error: 'Routing note changed' } })
})

it('retries failed loading and displays saved text', async () => {
  let fail = true
  await withGateway(<RoutingNoteEditor t={DARK_THEME} profile="local" model="" onClose={() => {}} />, async ({ screen }) => {
    await waitForFrame(screen, 'F5 retry'); expectFrame(screen, [], ['Loading notes'])
    fail = false; await pressKey(screen, 'F5'); await waitForFrame(screen, f => !f.includes('Notes unavailable'))
    await pressKeys(screen, [{ type: 'draft' }, 'F2']); await waitForFrame(screen, 'canonical'); expectFrame(screen, [], ['draft'])
  }, { width: 100, height: 25, rpc: async m => m.endsWith('.get') ? (fail ? { ok: false, error: 'Offline' } : { ok: true, routing_note: { note: '', revision: 0 } }) : { ok: true, routing_note: { note: 'canonical', revision: 1 } } })
})
