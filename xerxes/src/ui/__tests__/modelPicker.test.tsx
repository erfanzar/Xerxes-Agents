// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { getUiState, resetUiState } from '../app/uiStore.js'
import type { AcpAgentsResponse, AcpCatalogResponse, AcpConnectResponse, AcpLoginResponse, AcpSessionBinding, ModelModelsResponse, ModelOptionsResponse } from '../gatewayTypes.js'
import { ModelPicker } from '../opentui/modelPicker.js'
import { DEFAULT_THEME } from '../theme.js'
import {
  advanceTimers, clickText, expectFrame, makeDeferred, makeModelPickerFixtures, pressEscape, pressKey, pressKeys,
  type RenderScreen, settle, typeText, waitForFrame, withFakeTimers, withGateway
} from './support/overlayRenderHarness.js'

const { options } = makeModelPickerFixtures()
const unexpected = (method: string) => Promise.reject(new Error(`unexpected request: ${method}`))
const countCalls = (req: ReturnType<typeof vi.fn>, method: string) => req.mock.calls.filter(([m]) => m === method).length

const withPicker = (
  request: (method: string, params?: Record<string, unknown>) => Promise<unknown>,
  fn: (ctx: { screen: RenderScreen; onSelect: ReturnType<typeof vi.fn>; request: ReturnType<typeof vi.fn> }) => Promise<void>,
  opts: { allowPersistGlobal?: boolean; width?: number; height?: number; onSelect?: ReturnType<typeof vi.fn> } = {}
) => {
  const onSelect = opts.onSelect ?? vi.fn()
  const reqSpy = vi.isMockFunction(request) ? request : vi.fn(request)
  return withGateway(
    <ModelPicker allowPersistGlobal={opts.allowPersistGlobal} onSelect={onSelect} sessionId="live-session" t={DEFAULT_THEME} />,
    async ({ screen }) => { await settle(screen, 5); await fn({ screen, onSelect, request: reqSpy }) },
    { request: reqSpy, width: opts.width ?? 76, height: opts.height ?? 24 }
  )
}

const sampleAcpAgents: AcpAgentsResponse = {
  ok: true, active: null,
  agents: [
    { id: 'xerxes', name: 'Xerxes', provider: 'xerxes', transport: 'native', available: true, description: 'Native Xerxes runtime' },
    { id: 'claude-code', name: 'Claude Code', provider: 'claude-code', transport: 'claude-stream-json', available: true, binaryPath: '/usr/local/bin/claude', description: 'Claude Code CLI' },
    { id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp', available: true, binaryPath: '/usr/local/bin/agy', description: 'Google Antigravity CLI' },
    { id: 'codex', name: 'Codex', provider: 'codex', transport: 'codex-exec-json', available: false, installHint: 'npm i -g @openai/codex', description: 'OpenAI Codex CLI' }
  ]
}
const activeAgyBinding: AcpSessionBinding = {
  session_id: 'live-session', agent_id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp', cwd: '/repo', connected: true,
  current_model: 'gemini-3-pro', current_model_name: 'Gemini 3 Pro',
  models: [{ id: 'gemini-3-pro', name: 'Gemini 3 Pro', description: 'Reasoning' }, { id: 'gemini-3-flash', name: 'Gemini 3 Flash', description: 'Fast' }]
}
const acpCatalog = (binding: AcpSessionBinding): AcpCatalogResponse => ({ ok: true, connected: true, binding, commands: [], skills: [], config_options: [] })

afterEach(resetUiState)

describe('OpenTUI dynamic model picker', () => {
  it.each([76, 140])('keeps local relay limits on the local workstation at width %s', async width => {
    const req = vi.fn((m: string) => m === 'model.options'
      ? Promise.resolve({ ...options, providers: [{ ...options.providers[1]!, provider_type: 'local relay' }] })
      : m === 'model.models' ? Promise.resolve({ models: ['k3'], source: 'approved_local_setup' }) : unexpected(m))
    await withPicker(req, async ({ screen }) => {
      await pressKey(screen, 'RETURN')
      expectFrame(screen, ['limits set locally'], ['Ctrl+E edit limits'])
      await pressKey(screen, 'e', { ctrl: true })
      expectFrame(screen, [], ['Edit model limits'])
      expect(req.mock.calls.some(([m]) => m === 'provider_model_override')).toBe(false)
    }, { width, allowPersistGlobal: false })
  })

  it('discovers only the selected profile, caches the result, and reports a real count', async () => {
    const models = makeDeferred<ModelModelsResponse>()
    const req = vi.fn((m: string, p?: Record<string, unknown>) => {
      if (m === 'model.options') { expect(p).toEqual({ session_id: 'live-session' }); return Promise.resolve(options) }
      if (m === 'model.models') { expect(p).toEqual({ profile_name: 'kimi-local' }); return models.promise }
      return unexpected(m)
    })
    await withPicker(req, async ({ screen }) => {
      expectFrame(screen, ['Current: k3', 'discover models'], ['1 models'])
      expect([countCalls(req, 'model.options'), countCalls(req, 'model.models')]).toEqual([1, 0])
      await pressKey(screen, 'RETURN')
      expectFrame(screen, ['discovering models from this profile'])
      expect(countCalls(req, 'model.models')).toBe(1)
      await act(async () => { models.resolve({ models: ['k3', 'kimi-k2.5'], source: 'remote' }) })
      await settle(screen)
      expectFrame(screen, ['k3', 'kimi-k2.5', 'source: remote'])
      await pressEscape(screen)
      expectFrame(screen, ['2 available'])
      await pressKey(screen, 'RETURN')
      expect(countCalls(req, 'model.models')).toBe(1)
    })
  })

  it('edits cached input and output limits without inventing defaults', async () => {
    const req = vi.fn((m: string) => m === 'model.options' ? Promise.resolve(options)
      : m === 'model.models' ? Promise.resolve({ models: ['k3'], catalog: [{ id: 'k3', context_limit: 1_000_000, context_source: 'catalog', max_output_tokens: 131_072, output_source: 'catalog' }] } satisfies ModelModelsResponse)
      : m === 'provider_model_override' ? Promise.resolve({ ok: true }) : unexpected(m))
    await withPicker(req, async ({ screen }) => {
      await pressKeys(screen, ['RETURN', 'CTRL+e'])
      expectFrame(screen, ['Edit model limits', 'inherit: 1,000,000', 'inherit: 131,072'])
      await pressKeys(screen, [{ type: '262144' }, 'TAB', { type: '65536' }, 'RETURN'])
      expect(req).toHaveBeenCalledWith('provider_model_override', { profile_name: 'kimi-local', model: 'k3', context_limit: 262_144, max_output_tokens: 65_536 })
    })
  })

  it('keeps warning-backed fallbacks retryable when the profile is entered again', async () => {
    let attempts = 0
    const req = vi.fn((m: string) => m === 'model.options' ? Promise.resolve(options)
      : m === 'model.models' ? Promise.resolve(++attempts === 1
        ? ({ models: ['kimi-for-coding'], source: 'profile', warning: 'provider catalogue unavailable' } satisfies ModelModelsResponse)
        : ({ models: ['fresh-dynamic-model'], source: 'remote' } satisfies ModelModelsResponse))
      : unexpected(m))
    await withPicker(req, async ({ screen }) => {
      await pressKey(screen, 'RETURN')
      expectFrame(screen, ['warning: provider catalogue unavailable', 'fallback available'])
      await pressEscape(screen)
      expectFrame(screen, ['incomplete · provider catalogue unavailable'])
      await pressKey(screen, 'RETURN')
      expectFrame(screen, ['fresh-dynamic-model'])
      expect([countCalls(req, 'model.options'), countCalls(req, 'model.models')]).toEqual([1, 2])
    })
  })

  it('keeps live and typed fallbacks usable while discovery is still pending', async () => {
    const models = makeDeferred<ModelModelsResponse>()
    const req = vi.fn((m: string) => m === 'model.options' ? Promise.resolve(options) : m === 'model.models' ? models.promise : unexpected(m))
    try {
      await withPicker(req, async ({ screen, onSelect }) => {
        await pressKey(screen, 'RETURN')
        expectFrame(screen, ['Enter fallback'])
        await typeText(screen, 'runtime/preview-model')
        expectFrame(screen, ['Use "runtime/preview-model"'])
        await pressKey(screen, 'RETURN')
        expect(onSelect).toHaveBeenCalledWith('runtime/preview-model --provider kimi-local --tui-session')
      })
    } finally { models.resolve({ models: ['late-model'], source: 'remote' }) }
  })

  it('keeps discovery errors local and accepts a typed full model ID', async () => {
    const req = vi.fn((m: string) => m === 'model.options'
      ? Promise.resolve({ model: 'saved-default', providers: [{ configured_model: 'saved-default', is_current: true, name: 'Custom profile', provider_type: 'custom', slug: 'custom-profile' }] } satisfies ModelOptionsResponse)
      : m === 'model.models' ? Promise.reject(new Error('catalogue unavailable')) : unexpected(m))
    await withPicker(req, async ({ screen, onSelect }) => {
      await pressKey(screen, 'RETURN')
      expectFrame(screen, ['discovery failed: catalogue unavailable', 'saved-default', 'type full ID'])
      await typeText(screen, 'vendor/new-model')
      expectFrame(screen, ['Use "vendor/new-model"'])
      await pressKey(screen, 'RETURN')
      expect(onSelect).toHaveBeenCalledWith('vendor/new-model --provider custom-profile --tui-session')
    })
  })

  it('treats q as filter input and lets Escape leave an in-flight discovery', async () => {
    const first = makeDeferred<ModelModelsResponse>(), second = makeDeferred<ModelModelsResponse>()
    const req = vi.fn((m: string, p?: Record<string, unknown>) => m === 'model.options'
      ? Promise.resolve({ model: 'a-current', providers: [{ configured_model: 'a-current', is_current: true, name: 'Alpha', slug: 'alpha' }, { configured_model: 'qwen-default', is_current: false, name: 'Qwen', slug: 'qwen' }] } satisfies ModelOptionsResponse)
      : m === 'model.models' ? (p?.profile_name === 'alpha' ? first.promise : second.promise) : unexpected(m))
    await withPicker(req, async ({ screen }) => {
      await pressKey(screen, 'q')
      expectFrame(screen, ['filter: q', 'Qwen'])
      await pressKeys(screen, ['ESCAPE', 'RETURN'])
      expectFrame(screen, ['discovering models'])
      await pressEscape(screen)
      expectFrame(screen, ['Model'])
      await pressKeys(screen, [{ arrow: 'down' }, 'RETURN'])
      await act(async () => { second.resolve({ models: ['qwen-dynamic'], source: 'remote' }) })
      await settle(screen)
      expectFrame(screen, ['qwen-dynamic'])
      await act(async () => { first.resolve({ models: ['stale-alpha'], source: 'remote' }) })
      await settle(screen)
      expectFrame(screen, ['qwen-dynamic'], ['stale-alpha'])
    })
  })

  it('keeps a failed options load inline and retryable without taking over the picker', async () => {
    let attempts = 0
    const req = vi.fn((m: string) => m === 'model.options'
      ? (++attempts === 1 ? Promise.reject(new Error('catalog unreachable')) : Promise.resolve(options)) : unexpected(m))
    await withPicker(req, async ({ screen }) => {
      expectFrame(screen, ['Model', 'error: catalog unreachable', 'no providers available'])
      await typeText(screen, 'kimi')
      expectFrame(screen, ['filter: kimi', 'no providers match'])
      await pressKeys(screen, ['CTRL+u', 'CTRL+r'])
      expectFrame(screen, ['Kimi work'], ['error: catalog unreachable'])
      expect(countCalls(req, 'model.options')).toBe(2)
    })
  })

  it('retries one failed profile without reloading every provider', async () => {
    let attempts = 0
    const req = vi.fn((m: string) => m === 'model.options' ? Promise.resolve(options)
      : m === 'model.models' ? (++attempts === 1 ? Promise.reject(new Error('temporary failure')) : Promise.resolve({ models: ['retry-model'], source: 'remote' } satisfies ModelModelsResponse))
      : unexpected(m))
    await withPicker(req, async ({ screen }) => {
      await pressKey(screen, 'RETURN')
      expectFrame(screen, ['temporary failure'])
      await pressKey(screen, 'r', { ctrl: true })
      expectFrame(screen, ['retry-model'])
      expect([countCalls(req, 'model.options'), countCalls(req, 'model.models')]).toEqual([1, 2])
    })
  })
})

describe('OpenTUI model picker — model pane scrolling', () => {
  it('follows the selection instead of showing the first rows forever', async () => {
    const many = Array.from({ length: 14 }, (_, i) => `vendor/model-${String(i).padStart(2, '0')}`)
    await withPicker(async m => m === 'model.options' ? options : { models: many, source: 'remote' }, async ({ screen }) => {
      await waitForFrame(screen, 'model-00')
      await pressKeys(screen, [{ arrow: 'right' }, { arrow: 'down', repeat: 13 }])
      expectFrame(screen, ['model-13'], ['model-00'])
    }, { width: 120, height: 26 })
  })
})

describe('OpenTUI model picker — mockup 09 two-pane layout', () => {
  it('never applies a model from an empty filtered provider rail', async () => {
    await withPicker(async m => m === 'model.options' ? options : { models: ['k3'] }, async ({ screen, onSelect }) => {
      await pressKeys(screen, ['CTRL+g', { type: 'zzzzzz' }, 'RETURN'])
      expect(onSelect).not.toHaveBeenCalled()
      expectFrame(screen, ['STEP 2 model  · 0'])
    }, { width: 120, allowPersistGlobal: true })
  })

  it.each(['right', 'enter', 'click'])('enters the filtered provider by slug with %s', async via => {
    await withPicker(async m => m === 'model.options' ? options : { models: ['k3'] }, async ({ screen, onSelect }) => {
      await typeText(screen, 'kimi-local')
      expectFrame(screen, [], ['Ctrl+E edit limits', 'Enter use'])
      if (via === 'click') await clickText(screen, 'kimi-for-coding')
      else await pressKeys(screen, [via === 'right' ? { arrow: 'right' } : 'RETURN'])
      expectFrame(screen, ['models · type to filter', /> ● Kimi work/, 'Ctrl+E edit limits'])
      await pressKey(screen, 'RETURN')
      expect(onSelect.mock.calls[0]?.[0]).toContain('--provider kimi-local')
    }, { width: 120 })
  })

  it("shows the provider rail and the focused profile's models side by side", async () => {
    await withPicker(async m => m === 'model.options' ? options : { models: ['kimi-for-coding', 'k3', 'k3-256k'], source: 'remote' }, async ({ screen, onSelect }) => {
      await waitForFrame(screen, 'k3 · 2')
      expectFrame(screen, ['STEP 1 provider  · 5', 'Kimi work', 'k3 · 2', 'kimi-for-coding'], ['kimi-for-coding ·'])
      await pressKeys(screen, [{ arrow: 'right' }, { arrow: 'down' }, 'RETURN'])
      expect(onSelect).toHaveBeenCalledTimes(1)
      expect(String(onSelect.mock.calls[0]?.[0])).toContain('--provider kimi-local')
    }, { width: 100, height: 24 })
  })

  it('uses compact shared overlay chrome instead of stretching through tall terminals', async () => {
    await withPicker(async m => m === 'model.options' ? options : { models: ['kimi-for-coding', 'k3', 'k3-256k'], source: 'remote' }, async ({ screen }) => {
      const frame = await waitForFrame(screen, 'STEP 2 model  · 3')
      expectFrame(frame, ['Model  ›  Kimi work', 'profiles · type to filter', 'STEP 2 model  · 3', 'active', 'Keyboard:', 'current k3 (session)', 'Esc close'], ['╭', '╰'])
      expect(frame.split('\n').filter(l => l.trim().length > 0).length).toBeLessThanOrEqual(12)
    }, { width: 120, height: 48 })
  })

  it('keeps the sequential wizard below the wide threshold', async () => {
    await withPicker(async m => m === 'model.options' ? options : { models: ['k3'], source: 'remote' }, async ({ screen }) => {
      expectFrame(screen, ['Model'], ['PROFILES ·'])
    }, { width: 76, height: 24 })
  })
})

describe('OpenTUI model picker — mockup 09 persistence alias', () => {
  it("filters with 'a' and reserves persistence for Ctrl+G", async () => {
    await withPicker(async m => m === 'model.options' ? options : { models: ['k3'], source: 'remote' }, async ({ screen }) => {
      expectFrame(screen, ['persist: live runtime', 'Ctrl+G set as default'])
      await pressKey(screen, 'a')
      expectFrame(screen, ['persist: live runtime', 'filter: a'])
      await pressKey(screen, 'g', { ctrl: true })
      expectFrame(screen, ['persist: global'])
    }, { allowPersistGlobal: true })
  })

  it('shows the Ctrl+G persistence hint in the two-pane footer', async () => {
    await withPicker(async m => m === 'model.options' ? options : { models: ['k3'], source: 'remote' }, async ({ screen }) => {
      expectFrame(screen, ['Ctrl+G set as default'])
    }, { allowPersistGlobal: true, width: 100 })
  })
})

describe('OpenTUI model picker — mockup 09 profile health', () => {
  it('marks a profile whose discovery failed offline before you select it', async () => {
    await withFakeTimers(async () => {
      const req = vi.fn(async (m: string, p?: Record<string, unknown>) => m === 'model.options' ? options
        : m === 'model.models' ? (p?.profile_name === 'openai-work' ? Promise.reject(new Error('connection refused')) : { models: ['kimi-for-coding'], source: 'remote' })
        : unexpected(m))
      await withPicker(req, async ({ screen }) => {
        await pressKeys(screen, [{ arrow: 'up' }])
        await advanceTimers(screen, 260)
        expectFrame(screen, ['● OpenAI work', 'offline', '● Kimi work'])
        expect(req.mock.calls.some(([m, p]) => m === 'model.models' && p?.profile_name === 'openai-work')).toBe(true)
      }, { width: 100 })
    })
  })
})

describe('OpenTUI model picker — unified ACP integration', () => {
  it('always shows Claude-ACP, AGY-ACP, and Codex-ACP in STEP 1 with disabled/install/active states', async () => {
    await withPicker(async m => m === 'model.options' ? options : m === 'model.models' ? { models: ['k3'], source: 'remote' } : m === 'acp.agents' ? sampleAcpAgents : unexpected(m), async ({ screen }) => {
      expectFrame(await waitForFrame(screen, 'Claude-ACP'), ['Claude-ACP', 'AGY-ACP', 'Codex-ACP', '○ Claude-ACP', 'acp · disabled', '○ Codex-ACP', 'acp · install'])
    }, { width: 110 })
    await withPicker(async m => m === 'model.options' ? options : m === 'acp.agents' ? ({ ...sampleAcpAgents, active: activeAgyBinding } satisfies AcpAgentsResponse) : m === 'acp.catalog' ? acpCatalog(activeAgyBinding) : unexpected(m), async ({ screen }) => {
      expectFrame(await waitForFrame(screen, 'Gemini 3 Flash'), ['> ● AGY-ACP', 'active', 'Gemini 3 Pro', 'Gemini 3 Flash', 'Disconnect ACP (return to native Xerxes)'])
    }, { width: 110 })
  })

  it('connects a ready unactivated ACP on Enter, loads acp.catalog, and selects a model via acp.set_model', async () => {
    const req = vi.fn(async (m: string, p?: Record<string, unknown>) => {
      if (m === 'model.options') return options
      if (m === 'model.models') return { models: ['k3'], source: 'remote' }
      if (m === 'acp.agents') return sampleAcpAgents
      if (m === 'acp.connect') { expect(p).toEqual({ session_id: 'live-session', agent_id: 'antigravity' }); return { ok: true, binding: activeAgyBinding } satisfies AcpConnectResponse }
      if (m === 'acp.catalog') return acpCatalog(activeAgyBinding)
      if (m === 'acp.set_model') { expect(p).toEqual({ session_id: 'live-session', model_id: 'gemini-3-flash' }); return { ok: true, binding: { ...activeAgyBinding, current_model: 'gemini-3-flash', current_model_name: 'Gemini 3 Flash' } } }
      return unexpected(m)
    })
    await withPicker(req, async ({ screen, onSelect }) => {
      await waitForFrame(screen, 'AGY-ACP')
      await pressKeys(screen, [{ arrow: 'down', repeat: 2 }])
      expectFrame(screen, ['Connect AGY-ACP & load models'])
      await pressKey(screen, 'RETURN')
      expectFrame(await waitForFrame(screen, 'Gemini 3 Flash'), ['Gemini 3 Pro', 'Gemini 3 Flash'])
      await pressKeys(screen, [{ arrow: 'down' }, 'RETURN'])
      expect(req).toHaveBeenCalledWith('acp.set_model', { session_id: 'live-session', model_id: 'gemini-3-flash' })
      expect(onSelect).not.toHaveBeenCalled()
      expect(getUiState().acpBinding?.current_model).toBe('gemini-3-flash')
    }, { width: 110 })
  })

  it('renders interactive sign-in using acp.login when ACP connect requires auth and auto-connects on completion', async () => {
    let connectAttempts = 0
    const req = vi.fn(async (m: string, p?: Record<string, unknown>) => {
      if (m === 'model.options') return options
      if (m === 'model.models') return { models: ['k3'], source: 'remote' }
      if (m === 'acp.agents') return sampleAcpAgents
      if (m === 'acp.connect') return ++connectAttempts === 1
        ? ({ ok: false, auth_required: true, error: 'Sign in to Antigravity to continue', auth_methods: [{ id: 'oauth-personal', name: 'Google OAuth', description: 'Browser login', type: 'terminal', args: ['acp', '--login'] }] } satisfies AcpConnectResponse)
        : ({ ok: true, binding: activeAgyBinding } satisfies AcpConnectResponse)
      if (m === 'acp.login') {
        if (p?.action === 'start') return { ok: true, login_id: 'login-42', phase: 'awaiting_code', needs_code: true, authorization_url: 'https://accounts.google.com/o/oauth2/auth?state=xyz' } satisfies AcpLoginResponse
        if (p?.action === 'submit') { expect(p.login_id).toBe('login-42'); expect(p.code).toBe('AUTH-CODE-99'); return { ok: true, login_id: 'login-42', phase: 'done', needs_code: false } satisfies AcpLoginResponse }
        return { ok: true, login_id: 'login-42', phase: 'awaiting_code', needs_code: true } satisfies AcpLoginResponse
      }
      if (m === 'acp.catalog') return acpCatalog(activeAgyBinding)
      return unexpected(m)
    })
    await withPicker(req, async ({ screen }) => {
      await waitForFrame(screen, 'AGY-ACP')
      await pressKeys(screen, [{ arrow: 'down', repeat: 2 }, 'RETURN'])
      expectFrame(await waitForFrame(screen, 'Sign in: Google OAuth'), ['acp · sign in', 'AGY-ACP requires sign-in', 'Sign in: Google OAuth'])
      await pressKey(screen, 'RETURN')
      expectFrame(await waitForFrame(screen, '> Code:'), ['https://accounts.google.com/o/oauth2/auth?state=xyz', '> Code:'])
      await pressKeys(screen, [{ type: 'AUTH-CODE-99' }, 'RETURN'])
      expectFrame(await waitForFrame(screen, 'Gemini 3 Flash'), ['Gemini 3 Pro', 'Gemini 3 Flash'])
      expect(connectAttempts).toBe(2)
    }, { width: 110 })
  })

  it('shows clear disabled reason, install hint, and R re-check for unavailable ACP runtimes', async () => {
    let agentChecks = 0
    const req = vi.fn(async (m: string) => {
      if (m === 'model.options') return options
      if (m === 'model.models') return { models: ['k3'], source: 'remote' }
      if (m === 'acp.agents') return ++agentChecks === 1 ? sampleAcpAgents
        : ({ ...sampleAcpAgents, agents: sampleAcpAgents.agents.map(a => a.id === 'codex' ? { ...a, available: true, binaryPath: '/usr/local/bin/codex' } : a) } satisfies AcpAgentsResponse)
      return unexpected(m)
    })
    await withPicker(req, async ({ screen }) => {
      await waitForFrame(screen, 'Codex-ACP')
      await pressKeys(screen, [{ arrow: 'down', repeat: 3 }, 'RETURN'])
      expectFrame(screen, ['Codex-ACP is disabled because its CLI binary (codex)', 'installed or not on PATH.', 'npm i -g @openai/codex', 'Re-check availability (R)'])
      await pressKey(screen, 'r')
      expect(agentChecks).toBe(2)
      expectFrame(await waitForFrame(screen, 'Connect Codex-ACP & load models'), ['Connect Codex-ACP & load models'])
    }, { width: 110 })
  })

  it('calls acp.disconnect first when switching back to a native provider model while ACP is active', async () => {
    const callOrder: string[] = []
    const onSelect = vi.fn((v: string) => { callOrder.push(`onSelect:${v}`) })
    const req = vi.fn(async (m: string) => {
      callOrder.push(m)
      if (m === 'model.options') return options
      if (m === 'model.models') return { models: ['k3'], source: 'remote' }
      if (m === 'acp.agents') return { ...sampleAcpAgents, active: activeAgyBinding } satisfies AcpAgentsResponse
      if (m === 'acp.catalog') return acpCatalog(activeAgyBinding)
      if (m === 'acp.disconnect') return { ok: true, disconnected: true, binding: null }
      return unexpected(m)
    })
    await withPicker(req, async ({ screen }) => {
      await waitForFrame(screen, 'Gemini 3 Pro')
      await pressKeys(screen, [{ arrow: 'up', repeat: 2 }, 'RETURN'])
      await waitForFrame(screen, 'k3')
      await pressKey(screen, 'RETURN')
      const disconnectIdx = callOrder.indexOf('acp.disconnect')
      const selectIdx = callOrder.findIndex(e => e.startsWith('onSelect:'))
      expect(disconnectIdx).toBeGreaterThan(-1)
      expect(selectIdx).toBeGreaterThan(disconnectIdx)
      expect(onSelect).toHaveBeenCalledWith('k3 --provider kimi-local --tui-session')
      expect(getUiState().acpBinding).toBeNull()
    }, { width: 110, onSelect })
  })

  it('authenticates via acp.authenticate (agent mode) and supports Disconnect ACP row in STEP 2', async () => {
    let connectAttempts = 0
    const claudeBinding: AcpSessionBinding = {
      session_id: 'live-session', agent_id: 'claude-code', name: 'Claude Code', provider: 'claude-code', transport: 'claude-stream-json', cwd: '/repo', connected: true,
      current_model: 'claude-sonnet-4-6', current_model_name: 'Claude Sonnet 4.6',
      models: [{ id: 'claude-sonnet-4-6', name: 'Claude Sonnet 4.6' }, { id: 'claude-opus-4-6', name: 'Claude Opus 4.6' }]
    }
    const req = vi.fn(async (m: string, p?: Record<string, unknown>) => {
      if (m === 'model.options') return options
      if (m === 'model.models') return { models: ['k3'], source: 'remote' }
      if (m === 'acp.agents') return sampleAcpAgents
      if (m === 'acp.connect') return ++connectAttempts === 1
        ? ({ ok: false, auth_required: true, error: 'Claude Code authentication required', auth_methods: [{ id: 'anthropic-oauth', name: 'Anthropic OAuth', type: 'agent' }] } satisfies AcpConnectResponse)
        : ({ ok: true, binding: claudeBinding } satisfies AcpConnectResponse)
      if (m === 'acp.authenticate') { expect(p).toEqual({ session_id: 'live-session', agent_id: 'claude-code', method_id: 'anthropic-oauth' }); return { ok: true, mode: 'agent' } }
      if (m === 'acp.catalog') return acpCatalog(claudeBinding)
      if (m === 'acp.disconnect') return { ok: true, disconnected: true, binding: null }
      return unexpected(m)
    })
    await withPicker(req, async ({ screen }) => {
      await waitForFrame(screen, 'Claude-ACP')
      await pressKeys(screen, [{ arrow: 'down' }, 'RETURN'])
      expectFrame(await waitForFrame(screen, 'Sign in: Anthropic OAuth'), ['Sign in: Anthropic OAuth'])
      await pressKey(screen, 'RETURN')
      expectFrame(await waitForFrame(screen, 'Claude Sonnet 4.6'), ['Claude Sonnet 4.6', 'Disconnect ACP (return to native Xerxes)'])
      await pressKeys(screen, [{ arrow: 'down', repeat: 2 }, 'RETURN'])
      expect(req).toHaveBeenCalledWith('acp.disconnect', { session_id: 'live-session' })
      expect(getUiState().acpBinding).toBeNull()
      expectFrame(await waitForFrame(screen, 'acp · disabled'), ['acp · disabled'])
    }, { width: 110 })
  })
})
