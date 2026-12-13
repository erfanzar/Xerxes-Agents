// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { afterEach, expect, it, vi } from 'vitest'
import { getOverlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { AgentSettingsOverlay } from '../opentui/agentSettingsOverlay.js'
import { DARK_THEME } from '../theme.js'
import { pressEscape, pressKey, pressKeys, type RenderScreen, type RpcFn, waitForCond, waitForFrame, withGateway } from './support/overlayRenderHarness.js'

const withSettings = (rpc: RpcFn, fn: (screen: RenderScreen, spy: ReturnType<typeof vi.fn>) => Promise<void>, width = 80, height = 24) =>
  withGateway(<AgentSettingsOverlay t={DARK_THEME} />, ({ screen, rpc: spy }) => fn(screen, spy), { width, height, rpc })
afterEach(() => resetOverlayState())

it('selects a provider, discovered model and supported effort with arrows and saves the selections', () =>
  withSettings(async m => m === 'agent.settings.get' ? { ok: true, revision: 0, settings: { light: 'gpt-5' }, profiles: [{ name: 'work', provider: 'openai', model: 'gpt-5' }] }
    : m === 'agent.settings.options' ? { ok: true, reasoning_efforts: ['low', 'high'] }
    : m === 'fetch_models' ? { ok: true, models: ['gpt-5', 'gpt-6-astra'] } : { ok: true, revision: 1 }, async (screen, rpc) => {
    await waitForFrame(screen, 'Provider profiles: work')
    await pressKeys(screen, ['ARROW_DOWN', 'TAB']); await waitForFrame(screen, 'gpt-6-astra')
    expect(rpc).toHaveBeenCalledWith('fetch_models', { profile_name: 'work' })
    await pressKeys(screen, ['ARROW_DOWN', 'TAB']); await waitForFrame(screen, '(inherit) · low · high')
    await pressKeys(screen, ['ARROW_UP', 'RETURN'])
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('agent.settings.save', { revision: 0, settings: { default: 'inherit', light: { model: 'gpt-6-astra', provider_profile: 'work', reasoning_effort: 'high' } } }))
  }))

it('keeps a custom model after discovery failure and allows refresh without overwriting it', async () => {
  let attempts = 0
  await withSettings(async m => m === 'agent.settings.get' ? { ok: true, revision: 0, settings: { light: 'custom-model' }, profiles: [] }
    : m === 'fetch_models' ? (++attempts === 1 ? Promise.reject(new Error('Provider offline')) : { ok: true, models: ['available-model'], warning: 'Cached catalog' })
    : { ok: true, revision: 1 }, async (screen, rpc) => {
    await waitForFrame(screen, 'custom-model')
    await pressKey(screen, 'TAB'); await waitForFrame(screen, 'Provider offline')
    await pressKey(screen, 'F5'); await waitForFrame(screen, 'Cached catalog'); expect(attempts).toBe(2)
    await pressKey(screen, 'RETURN')
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('agent.settings.save', { revision: 0, settings: { default: 'inherit', light: { model: 'custom-model' } } }))
  })
})

it.each([[150, 40], [40, 18]])('edits provider/model/effort settings at %ix%i without losing a rejected draft', (width, height) =>
  withSettings(async m => m === 'agent.settings.get'
    ? { ok: true, revision: 3, settings: { light: { provider_profile: 'work', model: 'fast', reasoning_effort: 'low' }, balanced: 'normal', smart: 'deep' }, profiles: [{ name: 'work', provider: 'openai', model: 'fast' }] }
    : { ok: false, error: 'Agent settings changed; reload before saving' }, async (screen, rpc) => {
    await waitForFrame(screen, 'LIGHT'); await pressKey(screen, 'RETURN')
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('agent.settings.save', expect.objectContaining({ revision: 3, settings: expect.objectContaining({ light: { provider_profile: 'work', model: 'fast', reasoning_effort: 'low' } }) })))
    await waitForFrame(screen, f => !f.includes('Saving…'))
    patchOverlayState({ agentSettings: true }); await pressEscape(screen)
    await waitForCond(() => expect(getOverlayState().agentSettings).toBe(false))
  }, width, height))

it('edits the selected model field and saves its provider and effort together', () =>
  withSettings(async m => m === 'agent.settings.get'
    ? { ok: true, revision: 0, settings: { light: { provider_profile: 'work', model: '', reasoning_effort: 'high' } }, profiles: [] }
    : { ok: true, revision: 1 }, async (screen, rpc) => {
    await waitForFrame(screen, 'work')
    await pressKeys(screen, ['TAB', { type: 'gpt-6-astra' }, 'RETURN'])
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('agent.settings.save', { revision: 0, settings: { default: 'inherit', light: { provider_profile: 'work', model: 'gpt-6-astra', reasoning_effort: 'high' } } }))
  }, 120, 35))

it.each([false, true])('configures default mode and disables a default tier safely (disable=%s)', disable =>
  withSettings(async m => m === 'agent.settings.get' ? { ok: true, revision: 0, settings: { light: 'fast', smart: 'deep' }, profiles: [] } : { ok: true, revision: 1 }, async (screen, rpc) => {
    await waitForFrame(screen, 'fast'); await pressKey(screen, 'F2'); await waitForFrame(screen, 'Default: light')
    if (disable) { await pressKey(screen, 'F4'); await waitForFrame(screen, 'Default: inherit') }
    expect(rpc).not.toHaveBeenCalledWith('agent.settings.save', expect.anything())
    await pressKey(screen, 'RETURN')
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('agent.settings.save', {
      revision: 0, settings: disable ? { default: 'inherit', smart: { model: 'deep' } } : { default: 'light', light: { model: 'fast' }, smart: { model: 'deep' } },
    }))
    expect(rpc).not.toHaveBeenCalledWith('agent.settings.options', expect.anything())
  }))
