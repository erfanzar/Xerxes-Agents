// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { testRender } from '@opentui/react/test-utils'
import { act } from 'react'
import { expect, it, vi } from 'vitest'
import type { RemoteTaskReview } from '../lib/remoteTaskSetup.js'
import { RemoteProviderReview } from '../opentui/remoteProviderReview.js'
import { DEFAULT_THEME } from '../theme.js'
import { expectFrame, pressEscape, pressKey, pressKeys, settle, withScreen } from './support/overlayRenderHarness.js'

const value: RemoteTaskReview = {
  destination: 'me@reviewed-host', workspace: '/remote/project', sessionId: 'abcd1234', remoteModel: 'remote-model', remoteProfile: 'remote',
  localRequirement: '', running: false, localBindingSupported: true, inventoryError: '',
  profiles: [{ name: 'local-profile', model: 'local-model', credentialSource: 'local saved profile', supported: true, providerControlledOutput: false, setup: '' }],
}

it.each([[80, 24], [40, 18]])('authorizes the local setup once at %ix%i', async (width, height) => {
  const choose = vi.fn()
  const screen = await testRender(<RemoteProviderReview value={{ ...value, localBundleSupported: true, profiles: [...value.profiles, { ...value.profiles[0]!, name: 'second', model: 'second-model', providerControlledOutput: true }] }} t={DEFAULT_THEME} onChoose={choose} onCancel={() => {}} />, { width, height, exitOnCtrlC: false })
  try {
    await settle(screen); await pressKeys(screen, ['ARROW_RIGHT', 'RETURN'])
    expectFrame(screen, ['Authorize SSH setup', 'C [not accepted]'])
    for (const k of ['CTRL+c', 'META+c']) { await pressKeys(screen, [k]); expectFrame(screen, ['C [not accepted]']) }
    await pressKey(screen, 'A'); expect(choose).not.toHaveBeenCalled(); await pressKey(screen, 'C')
    for (const k of ['CTRL+a', 'META+a']) { await pressKeys(screen, [k]); expect(choose).not.toHaveBeenCalled() }
    await pressKey(screen, 'A'); expect(choose).toHaveBeenCalledOnce()
    expect(choose).toHaveBeenCalledWith(expect.objectContaining({ profiles: ['local-profile', 'second'], maxOutputTokens: 16384, consentProviderControlledOutput: true }))
  } finally { act(() => screen.renderer.destroy()) }
})

it.each([[80, 24], [40, 18]])('requires a separate authorization action at %ix%i', async (width, height) => {
  const choose = vi.fn(), cancel = vi.fn()
  await withScreen(<RemoteProviderReview value={value} t={DEFAULT_THEME} onChoose={choose} onCancel={cancel} />, async ({ screen }) => {
    expectFrame(screen, ['Choose provider location']); await pressKeys(screen, ['ARROW_RIGHT', 'RETURN'])
    expect(choose).not.toHaveBeenCalled(); expectFrame(screen, ['Authorize local provider'])
    await pressKey(screen, 'RETURN'); expect(choose).not.toHaveBeenCalled(); await pressKey(screen, 'A')
    expect(choose).toHaveBeenCalledWith({ kind: 'local', profile: 'local-profile', durationMinutes: 60, maxRequests: 200, maxOutputTokens: 16384, maxConcurrent: 4, consentProviderControlledOutput: false })
    expect(cancel).not.toHaveBeenCalled()
  }, { width, height })
})

it('defaults to retaining current setup without sharing local authority', async () => {
  const choose = vi.fn()
  await withScreen(<RemoteProviderReview value={value} t={DEFAULT_THEME} onChoose={choose} onCancel={() => {}} />, async ({ screen }) => {
    await pressKey(screen, 'RETURN'); expect(choose).toHaveBeenCalledWith({ kind: 'remote' })
  }, { width: 80, height: 24 })
})

it('requires explicit provider-controlled-output consent in addition to approval', async () => {
  const choose = vi.fn()
  await withScreen(<RemoteProviderReview value={{ ...value, profiles: [{ ...value.profiles[0]!, providerControlledOutput: true }] }} t={DEFAULT_THEME} onChoose={choose} onCancel={() => {}} />, async ({ screen }) => {
    await pressKeys(screen, ['ARROW_RIGHT', 'RETURN', 'A']); expect(choose).not.toHaveBeenCalled()
    await pressKeys(screen, ['C', 'A']); expect(choose).toHaveBeenCalledWith(expect.objectContaining({ maxOutputTokens: null, consentProviderControlledOutput: true }))
  }, { width: 80, height: 24 })
})

it('running tasks cannot be rebound and Escape preserves their setup', async () => {
  const choose = vi.fn(), cancel = vi.fn()
  await withScreen(<RemoteProviderReview value={{ ...value, running: true }} t={DEFAULT_THEME} onChoose={choose} onCancel={cancel} />, async ({ screen }) => {
    await pressKeys(screen, ['ARROW_RIGHT', 'RETURN']); expect(choose).not.toHaveBeenCalled()
    await pressEscape(screen); expect(cancel).toHaveBeenCalledOnce()
  }, { width: 80, height: 24 })
})

it.each([[80, 24], [40, 18]])('shows the existing local requirement without implying remote credentials at %ix%i', async (width, height) => {
  const choose = vi.fn()
  await withScreen(<RemoteProviderReview value={{ ...value, remoteProfile: 'remote-fallback', localRequirement: 'Local provider: chosen · requires local access' }} t={DEFAULT_THEME} onChoose={choose} onCancel={() => {}} />, async ({ screen }) => {
    expectFrame(screen, ['Local provider: chosen'], ['remote-fallback', 'remote configuration'])
    await pressKey(screen, 'END'); expectFrame(screen, ['explicitly'], ['existing remote credentials']); expect(choose).not.toHaveBeenCalled()
  }, { width, height })
})
