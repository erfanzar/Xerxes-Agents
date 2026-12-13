// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { expect, it, vi } from 'vitest'
import { CustomAgentEditor } from '../opentui/customAgentEditor.js'
import { DARK_THEME } from '../theme.js'
import { expectFrame, pressEscape, pressKey, pressKeys, type RenderScreen, type RpcFn, waitForFrame, withGateway } from './support/overlayRenderHarness.js'

const withEditor = (rpc: RpcFn, fn: (screen: RenderScreen, spy: ReturnType<typeof vi.fn>, onClose: ReturnType<typeof vi.fn>) => Promise<void>, width = 100, height = 28) => {
  const onClose = vi.fn()
  return withGateway(<CustomAgentEditor t={DARK_THEME} onClose={onClose} />, ({ screen, rpc: spy }) => fn(screen, spy, onClose), { width, height, rpc })
}

it.each([[220, 65], [40, 18]])('edits actual markdown and preserves the draft on save failure at %sx%s', (width, height) => {
  const content = '---\nname: reviewer\ndescription: Review code\n---\nFind defects.'
  return withEditor(async m => m === 'agentPreset.projectList' ? { ok: true, agents: [{ id: 'reviewer', description: 'Review code' }] }
    : m === 'agentPreset.projectRead' ? { ok: true, content, revision: 'v1' } : { ok: false, error: 'Changed on disk' }, async (screen, rpc, onClose) => {
    expectFrame(screen, ['reviewer']); await pressKey(screen, 'RETURN'); expectFrame(screen, ['Find defects.'])
    await pressKey(screen, 's', { ctrl: true })
    expect(rpc).toHaveBeenCalledWith('agentPreset.projectWrite', { id: 'reviewer', content, revision: 'v1' })
    expectFrame(screen, ['Changed on disk', 'Find defects.']); expect(onClose).not.toHaveBeenCalled()
  }, width, height)
})

it('creates through the daemon and cancels edits without saving', () =>
  withEditor(async m => m === 'agentPreset.projectList' ? { ok: true, agents: [] } : { ok: true }, async (screen, rpc, onClose) => {
    await pressKey(screen, 'n'); await pressEscape(screen); await waitForFrame(screen, 'Discard changes?')
    await pressKey(screen, 'y'); await waitForFrame(screen, 'No custom agents.')
    expect(rpc.mock.calls.some(([m]) => m === 'agentPreset.projectWrite')).toBe(false); expect(onClose).not.toHaveBeenCalled()
    await pressKeys(screen, ['n', 'CTRL+s'])
    expect(rpc).toHaveBeenCalledWith('agentPreset.projectWrite', { id: '', content: expect.stringContaining('name: new-agent'), revision: null })
    expectFrame(screen, ['No custom agents.'])
  }))

it('generates an editable draft without saving automatically', () => {
  const content = '---\nname: jax-reviewer\ndescription: Review JAX\n---\nCheck array shapes.'
  return withEditor(async m => m === 'agentPreset.projectList' ? { ok: true, agents: [] }
    : m === 'agentPreset.projectGenerate' ? { ok: true, id: 'jax-reviewer', content } : { ok: true }, async (screen, rpc) => {
    await pressKeys(screen, ['g', { type: 'Review JAX shapes' }, 'CTRL+g'])
    expect(rpc).toHaveBeenCalledWith('agentPreset.projectGenerate', { description: 'Review JAX shapes' })
    expectFrame(screen, ['Check array shapes.']); expect(rpc.mock.calls.some(([m]) => m === 'agentPreset.projectWrite')).toBe(false)
    await pressKey(screen, 's', { ctrl: true })
    expect(rpc).toHaveBeenCalledWith('agentPreset.projectWrite', { id: '', content, revision: null })
  }, 110, 32)
})

it('keeps a generation description when the provider fails', () =>
  withEditor(async m => m === 'agentPreset.projectList' ? { ok: true, agents: [] } : { ok: false, error: 'Provider unavailable' }, async screen => {
    await pressKeys(screen, ['g', { type: 'Check array shapes' }, 'CTRL+g'])
    expectFrame(screen, ['Provider unavailable', 'Check array shapes'])
  }))

it.each([[120, 36], [44, 22]])('shows selected descriptions separately from the agent names at %sx%s', (width, height) => {
  const agents = Array.from({ length: 15 }, (_, i) => ({ id: `specialist-${i}`, description: `Find concurrency defects in scheduler ${i}. Verify cancellation and provide focused regression tests.` }))
  return withEditor(async () => ({ ok: true, agents }), async screen => {
    expectFrame(screen, ['WHEN TO DELEGATE', 'G Generate'])
    await pressKeys(screen, ['ARROW_DOWN:14']); expectFrame(screen, ['specialist-14', '15/15'])
  }, width, height)
})
