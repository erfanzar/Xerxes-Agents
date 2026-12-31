// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createElement, type ReactElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { AcpActiveBanner, AcpConfigOptionPicker, MissingFolderBanner, activeAcpConfigOptionLabel, extraAcpConfigOptions } from '../src/desktop/renderer/AcpRuntimePicker.js'
import { ApprovalCard, QuestionCard, UrlConsentCard } from '../src/desktop/renderer/App.js'
import { BlockBuilder } from '../src/desktop/renderer/blocks.js'
import { AGY_SCHEDULE_READ_ONLY_NOTICE, AcpCustomizePanel, ScheduleActivity } from '../src/desktop/renderer/DesktopPanels.js'
import { ExecutionDetails, ToolCallRow } from '../src/desktop/renderer/Execution.js'
import { FileToolRow, fileToolOf, fileToolStats } from '../src/desktop/renderer/FileToolRow.js'
import { ANTIGRAVITY_COMMIT_AND_PUSH_PROMPT, ANTIGRAVITY_PULL_REQUEST_PROMPT, ANTIGRAVITY_REVIEW_PROMPT, isAntigravityAcpSession, prefillComposerPrompt } from '../src/desktop/renderer/GitPanel.js'
import { Store, parseAcpSessionBinding, type AcpSessionBinding, type PickerProfile, type Snapshot } from '../src/desktop/renderer/store.js'
import { T3ModelPicker } from '../src/desktop/renderer/T3ModelPicker.js'
import { toolImagesOf } from '../src/desktop/renderer/toolImages.js'
import type { ToolItem } from '../src/desktop/renderer/types.js'
import { SHEETS, VscodeChat } from '../src/vscode/ui/VscodeApp.js'
import { FakeDesktopBridge, expectMarkupContainsAll } from './support/desktopHarness.js'

const HEX_COLOR_RE = /#[0-9a-fA-F]{6}\b/g
const render = (el: ReactElement): string => renderToStaticMarkup(el)
const tick = async (n = 16): Promise<void> => { for (let i = 0; i < n; i += 1) await Promise.resolve() }
const readSrc = (rel: string): string => readFileSync(join(import.meta.dir, rel), 'utf8')

function createBridge(handlers: Record<string, (params: Record<string, unknown>) => Record<string, unknown> | Promise<Record<string, unknown>>> = {}): FakeDesktopBridge {
  return new FakeDesktopBridge(async (method, params) => {
    if (handlers[method]) return await handlers[method]!(params)
    if (method === 'initialize') {
      return {
        ok: true, session_id: 'sess-compat-1', session_key: String(params.session_key ?? 'desktop-compat'),
        cwd: '/workspace/xerxes', model: 'claude-opus-4-6',
        session: { id: 'sess-compat-1', title: 'ACP Compat Session', cwd: '/workspace/xerxes', model: 'claude-opus-4-6', messages: [] },
      }
    }
    if (method === 'session.list') return { ok: true, sessions: [], active: [] }
    if (method === 'commands.catalog') return { ok: true, commands: [] }
    if (method === 'acp.agents') return { ok: true, agents: [], active: null }
    if (method === 'provider_list') return { ok: true, providers: [] }
    if (method === 'turn.submit') return { ok: true, session_id: 'sess-compat-1' }
    return { ok: true }
  })
}

const winFor = (bridge: FakeDesktopBridge) => ({ xerxes: { call: bridge.call.bind(bridge), onEvent: (h: (e: { type: string; payload: Record<string, unknown> }) => void) => bridge.subscribe(h) } })

async function setupStore(handlers: Record<string, (params: Record<string, unknown>) => Record<string, unknown> | Promise<Record<string, unknown>>> = {}) {
  const bridge = createBridge(handlers)
  ;(globalThis as { window?: unknown }).window = winFor(bridge)
  const store = new Store()
  store.start(bridge)
  for (let i = 0; i < 40 && store.getSnapshot().connection !== 'online'; i += 1) await tick(4)
  await tick()
  return { store, bridge }
}

const agyBinding: AcpSessionBinding = {
  session_id: 'sess-compat-1', agent_id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp',
  cwd: '/workspace/xerxes', external_session_id: 'agy-ext-99887766', connected: true, agent_version: '1.5.15',
  current_model: 'gemini-4-neon', current_model_name: 'Gemini 4 Neon', models: [{ id: 'gemini-4-neon', name: 'Gemini 4 Neon' }],
  current_mode: 'turbo', current_mode_name: 'Turbo', modes: [{ id: 'default', name: 'Default' }, { id: 'auto', name: 'Auto' }, { id: 'turbo', name: 'Turbo' }],
  config_options: [
    { id: 'sandbox', name: 'Sandbox', description: 'Run commands inside sandbox', type: 'boolean', current_value: true, options: [] },
    { id: 'profile', name: 'Execution Profile', type: 'select', current_value: 'fast', options: [{ value: 'fast', name: 'Fast', group: 'Standard' }, { value: 'balanced', name: 'Balanced', group: 'Standard' }, { value: 'deep', name: 'Deep Audit', group: 'Advanced' }] },
  ],
  capabilities: {
    prompt: { image: true, audio: false, embedded_context: true },
    session: { load: true, resume: true, list: true, fork: true, close: true, additional_directories: true },
    mcp: { http: true, sse: true },
    auth_methods: [{ id: 'oauth-personal', name: 'Google Sign-In', type: 'terminal', args: ['acp', '--login'] }],
  },
  available_commands: [{ name: 'compact', description: 'Compact context', kind: 'command' }],
  discovered_skills: [{ name: 'run-workflow', description: 'Run workflow', slash_command: '/run-workflow' }],
}

const sampleSnap = (overrides: Partial<Snapshot> = {}): Snapshot => ({
  ...new Store().getSnapshot(),
  connection: 'online', noWorkspace: false, cwd: '/workspace/xerxes', model: 'claude-opus-4-6', branch: 'main',
  currentId: 'sess-compat-1', currentTitle: 'ACP Compat Session', sessionKey: 'desktop-compat',
  mcpStatus: {}, permissionMode: 'auto', snippets: {}, acpAgents: [], acpBinding: null, savedAcpBinding: null,
  acpConnecting: false, acpError: null, acpAuthRequired: false, acpAuthMethods: [],
  ...overrides,
})

const realWindow = globalThis.window
const realDocument = globalThis.document
afterEach(() => {
  if (realWindow === undefined) delete (globalThis as Record<string, unknown>).window
  else (globalThis as { window?: unknown }).window = realWindow
  if (realDocument === undefined) delete (globalThis as Record<string, unknown>).document
  else (globalThis as { document?: unknown }).document = realDocument
})

describe('Desktop & VS Code ACP Compatibility + Antigravity Wire Hygiene', () => {
  test('picker lists every account, keeps partial results, and applies the exact route to this conversation only', async () => {
    const { store, bridge } = await setupStore({
      provider_list: () => ({ ok: true, profiles: [
        { name: 'a', label: 'Work', model: 'shared', provider: 'openai' },
        { name: 'b', label: 'Personal', model: 'shared', provider: 'openai', active: true },
        { name: 'slow', model: 'fallback', provider: 'local' },
      ] }),
      fetch_models: p => p.profile_name === 'slow' ? { ok: false, error: 'Timed out' }
        : { ok: true, models: ['shared', 'shared', 'large'], catalog: [{ id: 'large', display_name: 'Large model' }] },
      set_model: p => ({ ok: true, model: p.model }),
    })
    const updates: (readonly PickerProfile[])[] = []
    const read = () => store.loadPickerProfiles(new AbortController().signal, rows => updates.push(rows))
    await read()
    expect(updates[0]).toEqual([])
    const rows = updates.at(-1)!
    expect(rows.map(p => p.name)).toEqual(['b', 'a'])
    expect(rows[1]?.models.map(m => m.id)).toEqual(['shared', 'large'])
    expect(rows[1]?.models[1]?.label).toBe('Large model')
    expect(rows.some(p => p.warning)).toBe(false)
    expect(bridge.calls.some(c => ['provider_select', 'set_model', 'acp.connect', 'acp.disconnect'].includes(c.method))).toBe(false)
    await read()
    expect(bridge.calls.filter(c => c.method === 'fetch_models' && c.params?.profile_name).map(c => c.params?.profile_name)).toEqual(['a', 'b', 'slow', 'a', 'b', 'slow'])
    expect(await store.pickProfileModel(rows[1]!, 'shared')).toBe(true)
    expect(bridge.calls.find(c => c.method === 'set_model')?.params).toEqual({ session_key: store.getSnapshot().sessionKey, provider_profile: 'a', model: 'shared', session_only: true, remember: true })
    expect(store.getSnapshot().model).toBe('shared')
  })

  test('picker only lists approved local relay routes and skips discovery after closing', async () => {
    const { store, bridge } = await setupStore({
      provider_list: p => ({ ok: true, local_setup: p.for_model_selection === true, profiles: ['one', 'two'].map(model => ({ name: 'approved', model, active: true })) }),
    })
    const updates: (readonly PickerProfile[])[] = []
    const before = bridge.calls.length, closing = new AbortController()
    const pending = store.loadPickerProfiles(closing.signal, rows => updates.push(rows))
    closing.abort()
    await pending
    expect(updates).toHaveLength(0)
    await store.loadPickerProfiles(new AbortController().signal, rows => updates.push(rows))
    expect(updates.at(-1)?.[0]?.models.map(m => m.id)).toEqual(['one', 'two'])
    expect(bridge.calls.slice(before).map(c => c.method)).toEqual(['provider_list', 'provider_list'])
  })

  test('A.1 Antigravity schedule rows never submit manage_task kill prompts and render read-only notice', () => {
    const panelsSrc = readSrc('../src/desktop/renderer/DesktopPanels.tsx')
    expect(panelsSrc).not.toContain('Cancel background task')
    expect(panelsSrc).not.toContain('manage_task(Action: "kill"')
    const html = render(createElement(ScheduleActivity, {
      row: { id: 'agy-task:sched-1', kind: 'schedule', source: 'antigravity', synthetic: true, title: 'Check build status', state: 'scheduled', detail: 'Antigravity timer · 5m' },
      online: true, busy: false, readOnlyNotice: AGY_SCHEDULE_READ_ONLY_NOTICE,
    }))
    expect(html).toContain('Check build status')
    expect(html).not.toContain('>Cancel<')
  })

  test('A.2 retryFailed submits plain "Continue" on Antigravity/ACP without Xerxes boilerplate, keeping native behavior', async () => {
    const { store, bridge } = await setupStore({ 'acp.connect': () => ({ ok: true, binding: agyBinding }) })
    expect(await store.connectAcpAgent('antigravity')).toBe(true)
    bridge.push('turn_begin', { session_id: 'sess-compat-1', text: 'Fix the parser bug' })
    bridge.push('notification', { session_id: 'sess-compat-1', severity: 'error', body: 'upstream timeout' })
    bridge.push('turn_end', { session_id: 'sess-compat-1' })
    expect(store.getSnapshot().failed?.lastUser).toBe('Fix the parser bug')

    bridge.calls.length = 0
    store.retryFailed()
    await tick()
    const agyRetry = bridge.calls.find(c => c.method === 'turn.submit')
    expect(agyRetry?.params.text).toBe('Continue')
    expect(agyRetry?.params.display_text).toBeUndefined()
    expect(String(agyRetry?.params.text)).not.toContain('cut off by an error')

    expect(await store.disconnectAcpAgent()).toBe(true)
    bridge.push('turn_begin', { session_id: 'sess-compat-1', text: 'Run checks' })
    bridge.push('notification', { session_id: 'sess-compat-1', severity: 'error', body: 'network drop' })
    bridge.push('turn_end', { session_id: 'sess-compat-1' })
    bridge.calls.length = 0
    store.retryFailed()
    await tick()
    const nativeRetry = bridge.calls.find(c => c.method === 'turn.submit')
    expect(String(nativeRetry?.params.text)).toContain('Your previous reply was cut off by an error')
    expect(nativeRetry?.params.display_text).toBe('Continue')
  })

  test('A.3 Antigravity git actions prefill plain composer prompts instead of submitting Xerxes Workflow prompts', () => {
    expect(isAntigravityAcpSession({ acpBinding: agyBinding })).toBe(true)
    expect(isAntigravityAcpSession({ acpBinding: null })).toBe(false)
    const dispatched: Array<{ type: string; detail: unknown }> = []
    ;(globalThis as { window?: unknown }).window = { dispatchEvent: (event: CustomEvent<unknown>) => { dispatched.push({ type: event.type, detail: event.detail }); return true } }
    prefillComposerPrompt(ANTIGRAVITY_PULL_REQUEST_PROMPT)
    prefillComposerPrompt(ANTIGRAVITY_REVIEW_PROMPT)
    prefillComposerPrompt(ANTIGRAVITY_COMMIT_AND_PUSH_PROMPT)
    expect(dispatched).toEqual([
      { type: 'xerxes:prefill-prompt', detail: 'Create a pull request for the current changes.' },
      { type: 'xerxes:prefill-prompt', detail: 'Review the current git changes.' },
      { type: 'xerxes:prefill-prompt', detail: 'Commit and push the current changes.' },
    ])
    expect(readSrc('../src/desktop/renderer/GitPanel.tsx')).toContain('prefillComposerPrompt(ANTIGRAVITY_REVIEW_PROMPT)')
    expectMarkupContainsAll(readSrc('../src/desktop/renderer/ThreadDetailsCard.tsx'), ['prefillComposerPrompt(ANTIGRAVITY_COMMIT_AND_PUSH_PROMPT)', 'prefillComposerPrompt(ANTIGRAVITY_PULL_REQUEST_PROMPT)'])
    expectMarkupContainsAll(readSrc('../src/desktop/renderer/App.tsx'), ['prefillComposerPrompt(ANTIGRAVITY_PULL_REQUEST_PROMPT)', "'xerxes:prefill-prompt'"])
  })

  test('A.4 ExitPlanMode 3-minute auto-approve timer is disabled when connected to Antigravity', async () => {
    const { store, bridge } = await setupStore({ 'acp.connect': () => ({ ok: true, binding: agyBinding }) })
    expect(await store.connectAcpAgent('antigravity')).toBe(true)
    bridge.push('approval_request', { id: 'plan-exit-agy', tool_name: 'ExitPlanMode', action: 'ExitPlanMode' })
    expect(store.getSnapshot().approval?.id).toBe('plan-exit-agy')
    expect(store.getSnapshot().approval).not.toHaveProperty('autoAcceptAt')

    bridge.push('approval_response', { request_id: 'plan-exit-agy' })
    expect(await store.disconnectAcpAgent()).toBe(true)
    bridge.push('approval_request', { id: 'plan-exit-native', tool_name: 'ExitPlanMode', action: 'ExitPlanMode' })
    expect(store.getSnapshot().approval?.id).toBe('plan-exit-native')
    expect(store.getSnapshot().approval).not.toHaveProperty('autoAcceptAt')
  })

  test('Codex shows all seven native effort choices and sends the selected configuration id', async () => {
    const levels = ['low', 'medium', 'high', 'xhigh', 'max', 'ultra', 'persistent']
    const binding = {
      session_id: 'sess-compat-1', agent_id: 'codex', name: 'Codex', provider: 'codex', transport: 'acp', connected: true, cwd: '/workspace', current_model: 'gpt-6.3-astra',
      models: [{ id: 'gpt-6.3-astra', name: '6.3 Astra' }, { id: 'gpt-6.2-sol', name: '6.2 Sol' }],
      config_options: [{ id: 'reasoning_effort', name: 'Reasoning effort', type: 'select', current_value: 'xhigh', options: levels.map(v => ({ value: v, name: v[0]!.toUpperCase() + v.slice(1) })) }],
    }
    const { store, bridge } = await setupStore({ 'acp.connect': () => ({ ok: true, binding }), 'acp.set_config_option': () => ({ ok: true, binding: { ...binding, thought_level: 'persistent' } }) })
    expect(await store.connectAcpAgent('codex')).toBe(true)
    const snap = store.getSnapshot()
    expect(snap.acpBinding?.thought_levels?.map(l => l.id)).toEqual(levels)
    const html = render(createElement(T3ModelPicker, { defaultOpen: true, snap }))
    expect(html.match(/role="radio"/g)).toHaveLength(7)
    expectMarkupContainsAll(html, ['Extra high', 'Persistent'])
    expect(await store.setAcpThoughtLevel('persistent')).toBe(true)
    expect(bridge.calls.find(c => c.method === 'acp.set_config_option')?.params).toMatchObject({ config_id: 'reasoning_effort', value: 'persistent' })
    expect(store.getSnapshot().acpBinding?.thought_level).toBe('persistent')
  })

  test('unavailable Codex model opens the picker without submitting or quoting native provider notes', async () => {
    const binding = {
      session_id: 'sess-compat-1', agent_id: 'codex', name: 'Codex', provider: 'codex', transport: 'acp', connected: true, cwd: '/workspace', current_model: 'gpt-6.3-astra', current_model_unavailable: true,
      models: [{ id: 'gpt-6.3-astra', name: '6.3 Astra' }, { id: 'gpt-6.2-sol', name: '6.2 Sol' }],
    }
    const { store, bridge } = await setupStore({ 'acp.connect': () => ({ ok: true, binding }) })
    expect(await store.connectAcpAgent('codex')).toBe(true)
    expect(await store.submit('retain this draft')).toBe(false)
    expect(bridge.calls.some(c => c.method === 'turn.submit')).toBe(false)
    expect(store.getSnapshot().pickerOpen).toBe(true)
    const html = render(createElement(T3ModelPicker, { defaultOpen: true, snap: { ...store.getSnapshot(), reasoningNote: 'native model note' } }))
    expectMarkupContainsAll(html, ['unavailable in your Codex session', '6.2 Sol'])
    expect(html).not.toContain('native model note')
    expect(html.match(/role="option"/g)).toHaveLength(2)
    expect(html).toMatch(/role="option"[^>]*disabled=""[^>]*title="gpt-6\.3-astra"[^>]*>.*?6\.3 Astra<\/span><span[^>]*>Unavailable<\/span>/)
  })

  test('Codex picker offers an idle runtime update for stale model lists, including after switching to Sol', () => {
    const renderPicker = (daemonWarning: string | null, runtimeUpdate?: 'waiting') => render(createElement(T3ModelPicker, {
      defaultOpen: true,
      snap: sampleSnap({ daemonWarning, ...(runtimeUpdate ? { runtimeUpdate } : {}), acpBinding: { session_id: 'sess-compat-1', agent_id: 'codex', name: 'Codex', provider: 'codex', transport: 'acp', connected: true, cwd: '/workspace', current_model: 'gpt-6.2-sol', models: [{ id: 'gpt-6.2-sol', name: '6.2 Sol' }] } }),
    }))
    const stale = 'Daemon is older than the app — restart it.'
    expect(renderPicker(stale)).toContain('Update runtime')
    expect(renderPicker(stale, 'waiting')).toContain('Update queued')
    expect(renderPicker(null)).not.toContain('Update runtime')
    expect(renderPicker('The app is older than the daemon')).not.toContain('Update runtime')
  })

  test('reconnecting after a runtime update keeps the Codex thread and reloads the live model list', async () => {
    const saved = { session_id: 'sess-compat-1', agent_id: 'codex', name: 'Codex', provider: 'codex', transport: 'acp', connected: false, cwd: '/workspace', current_model: 'gpt-6.2-sol', external_session_id: 'codex-original', thought_level: 'xhigh', models: [{ id: 'gpt-6.2-sol', name: '6.2 Sol' }] }
    const { store, bridge } = await setupStore({
      initialize: () => ({ ok: true, session_id: saved.session_id, session_key: 'desktop-compat', cwd: saved.cwd, session: { id: saved.session_id, cwd: saved.cwd, messages: [] }, saved_acp_binding: saved }),
      'acp.connect': () => ({ ok: true, binding: { ...saved, connected: true, models: [{ id: 'gpt-6.3-astra', name: '6.3 Astra' }, ...saved.models] } }),
    })
    const picker = () => render(createElement(T3ModelPicker, { defaultOpen: true, snap: store.getSnapshot() }))
    expect(picker()).toContain('Reconnect Codex')
    expect(picker()).not.toContain('No models discovered')
    expect(await store.reconnectSavedAcp()).toBe(true)
    expect(bridge.calls.find(c => c.method === 'acp.connect')?.params).toMatchObject({ agent_id: 'codex', resume_session_id: saved.external_session_id })
    expect(picker()).toContain('6.3 Astra')
    expect(store.getSnapshot().acpBinding?.thought_level).toBe('xhigh')
    expect(bridge.calls.some(c => c.method === 'turn.submit')).toBe(false)
  })

  test('Codex keeps Astra visible on Sol and exposes Default and Plan together without a nested menu', () => {
    const renderMode = (mode: string, turnActive = false) => render(createElement(T3ModelPicker, {
      defaultOpen: true,
      snap: sampleSnap({
        turnActive,
        acpBinding: {
          session_id: 'sess-compat-1', agent_id: 'codex', name: 'Codex', provider: 'codex', transport: 'acp', connected: true, cwd: '/workspace', current_model: 'gpt-6.2-sol',
          models: [{ id: 'gpt-6.3-astra', name: '6.3 Astra' }, { id: 'gpt-6.2-sol', name: '6.2 Sol' }],
          config_options: [{ id: 'collaboration_mode', name: 'Collaboration mode', type: 'select', current_value: mode, options: [{ value: 'default', name: 'Default' }, { value: 'plan', name: 'Plan' }] }],
        },
      }),
    }))
    const plan = renderMode('plan')
    expectMarkupContainsAll(plan, ['6.3 Astra', 'role="radiogroup" aria-label="Collaboration mode"'])
    expect(plan).not.toContain('t3-mpop__extra-menu')
    expect(plan).toMatch(/<input [^>]*checked=""[^>]*value="plan"/)
    expect(renderMode('default')).toMatch(/<input [^>]*checked=""[^>]*value="default"/)
    expect(renderMode('plan', true).match(/<input type="radio"[^>]*disabled=""/g)).toHaveLength(2)
  })

  test('B.5 Boolean & grouped configOptions preserve native booleans, fix duplicate row bug, render Fork cap, and expose sessions/fork/authenticate RPCs', async () => {
    const parsed = parseAcpSessionBinding({
      ...agyBinding,
      config_options: [
        { id: 'sandbox', name: 'Sandbox', type: 'boolean', current_value: false, options: [] },
        { id: 'profile', name: 'Execution Profile', type: 'select', current_value: 'fast', options: [{ group: 'Standard', options: [{ value: 'fast', name: 'Fast' }] }, { group: 'Advanced', options: [{ value: 'deep', name: 'Deep Audit' }] }] },
      ],
      capabilities: {
        prompt: { image: true, audio: false, embedded_context: true },
        session: { load: true, resume: true, list: true, fork: true, close: true, additional_directories: true },
        mcp: { http: true, sse: false },
        auth_methods: [{ id: 'term-login', name: 'CLI Sign-In', type: 'terminal', args: ['acp', '--login'], env: { AGY_MODE: 'interactive' }, _meta: { 'terminal-auth': { command: 'agy', args: ['acp', '--login'] } } }],
      },
    })
    expect(parsed?.config_options?.[0]?.current_value).toBe(false)
    expect(typeof parsed?.config_options?.[0]?.current_value).toBe('boolean')
    expect(parsed?.config_options?.[1]?.options).toEqual([{ value: 'fast', name: 'Fast', group: 'Standard' }, { value: 'deep', name: 'Deep Audit', group: 'Advanced' }])
    expect(parsed?.capabilities?.session.fork).toBe(true)
    expect(parsed?.capabilities?.auth_methods[0]).toMatchObject({ id: 'term-login', type: 'terminal', args: ['acp', '--login'], env: { AGY_MODE: 'interactive' } })

    const extras = extraAcpConfigOptions(agyBinding)
    expect(extras.map(o => o.id)).toEqual(['sandbox', 'profile'])
    expect(activeAcpConfigOptionLabel(extras[0]!)).toBe('On')

    const { store, bridge } = await setupStore({
      'acp.connect': () => ({ ok: true, binding: agyBinding }),
      'acp.set_config_option': () => ({ ok: true }),
      'acp.sessions': () => ({ ok: true, sessions: [{ session_id: 'ext-1', cwd: '/workspace/xerxes', title: 'Prior task' }], next_cursor: 'cur-2' }),
      'acp.fork': () => ({ ok: true, binding: { ...agyBinding, external_session_id: 'agy-fork-2' } }),
      'acp.authenticate': p => (p.method_id === 'term-login' ? { ok: true, mode: 'terminal', command: 'agy', args: ['acp', '--login'], label: 'CLI Sign-In' } : { ok: true, mode: 'agent' }),
    })
    expect(await store.connectAcpAgent('antigravity')).toBe(true)
    bridge.calls.length = 0
    expect(await store.setAcpConfigOption('sandbox', false)).toBe(true)
    expect(bridge.calls.find(c => c.method === 'acp.set_config_option')?.params).toMatchObject({ config_id: 'sandbox', value: false, type: 'boolean' })
    expect(store.getSnapshot().acpBinding?.config_options?.find(o => o.id === 'sandbox')?.current_value).toBe(false)

    bridge.calls.length = 0
    expect(await store.setAcpConfigOption('profile', 'deep')).toBe(true)
    const selectParams = bridge.calls.find(c => c.method === 'acp.set_config_option')?.params
    expect(selectParams?.value).toBe('deep')
    expect(selectParams?.type).toBeUndefined()

    const listed = await store.acpSessions({ cwd: '/workspace/xerxes' })
    expect(listed.ok).toBe(true)
    expect(listed.sessions).toHaveLength(1)
    expect(listed.next_cursor).toBe('cur-2')
    expect(await store.forkAcpSession()).toBe(true)
    expect(store.getSnapshot().acpBinding?.external_session_id).toBe('agy-fork-2')
    expect(await store.authenticateAcp('term-login')).toMatchObject({ ok: true, mode: 'terminal', command: 'agy', args: ['acp', '--login'] })
    expect(await store.authenticateAcp('oauth-agent')).toEqual({ ok: true, mode: 'agent' })

    ;(globalThis as { window?: unknown }).window = winFor(bridge)
    const agySnap = sampleSnap({ acpBinding: agyBinding })
    const capsHtml = render(createElement(AcpCustomizePanel, { snap: agySnap, binding: agyBinding, initialTab: 'capabilities' }))
    expect((capsHtml.match(/data-config-id="sandbox"/g) ?? []).length).toBe(1)
    expectMarkupContainsAll(capsHtml, ['role="switch"', 'aria-checked="true"', '<optgroup label="Standard">', '<optgroup label="Advanced">', 'Fork'])
    expect(capsHtml.match(HEX_COLOR_RE) ?? []).toEqual([])
    expectMarkupContainsAll(render(createElement(T3ModelPicker, { snap: agySnap, defaultOpen: true, defaultOpenExtraConfigId: 'profile' })), ['role="switch"', 'aria-haspopup="listbox"', 'Standard', 'Advanced', 'Deep Audit'])
    expectMarkupContainsAll(render(createElement(AcpConfigOptionPicker, { snap: agySnap, option: agyBinding.config_options![0]! })), ['role="switch"', 'Sandbox: On'])
    expectMarkupContainsAll(render(createElement(AcpConfigOptionPicker, { snap: agySnap, option: agyBinding.config_options![1]!, defaultOpen: true })), ['acp-optpop__group', 'Standard', 'Advanced'])
  })

  test('B.6 ToolApprovalCard renders all granular approval.options + multi-file diffs and approveWithOption sends exact option_id', async () => {
    const { store, bridge } = await setupStore()
    bridge.push('approval_request', {
      id: 'appr-granular-1', tool_name: 'edit_file', action: 'edit_file',
      options: [
        { option_id: 'allow_once', name: 'Allow once', kind: 'allow_once' },
        { option_id: 'allow_file', name: 'Always allow this file', kind: 'allow_always' },
        { option_id: 'allow_repo', name: 'Always allow in repo', kind: 'allow_always' },
        { option_id: 'reject_always', name: 'Always reject', kind: 'reject_always' },
      ],
      diffs: [{ path: 'src/first.ts', old_text: 'const a = 1\n', new_text: 'const a = 2\n' }, { path: 'src/second.ts', old_text: 'const b = 1\n', new_text: 'const b = 3\n' }],
    })
    const approval = store.getSnapshot().approval
    expect(approval?.options).toHaveLength(4)
    expect(approval?.diffs).toHaveLength(2)

    const cardHtml = render(createElement(ApprovalCard, { approval: approval!, policy: 'default' }))
    expectMarkupContainsAll(cardHtml, ['data-option-id="allow_once"', 'data-option-id="allow_file"', 'data-option-id="allow_repo"', 'data-option-id="reject_always"', 'Always allow this file', 'Always allow in repo', 'Always reject', 'src/first.ts', 'src/second.ts'])
    expect(cardHtml.match(HEX_COLOR_RE) ?? []).toEqual([])

    bridge.calls.length = 0
    store.approveWithOption('appr-granular-1', 'allow_repo')
    await tick()
    expect(bridge.calls.find(c => c.method === 'permission_response')?.params).toEqual({ request_id: 'appr-granular-1', response: 'approve_for_session', option_id: 'allow_repo' })

    bridge.push('approval_request', { id: 'appr-granular-2', tool_name: 'run_command', action: 'run_command', options: [{ option_id: 'allow_once', name: 'Allow', kind: 'allow_once' }, { option_id: 'reject_always', name: 'Never allow', kind: 'reject_always' }] })
    bridge.calls.length = 0
    store.approveWithOption('appr-granular-2', 'reject_always')
    await tick()
    expect(bridge.calls.find(c => c.method === 'permission_response')?.params).toEqual({ request_id: 'appr-granular-2', response: 'reject', option_id: 'reject_always' })

    expectMarkupContainsAll(render(createElement(ApprovalCard, { approval: { id: 'appr-fallback', action: 'run_command', description: 'ls', allowPermanent: true }, policy: 'default' })), ['Allow once', 'This session', 'Deny'])
  })

  test('B.7 URL-mode elicitation renders full visible URL consent card and auto-dismisses on question_resolved', async () => {
    const { store, bridge } = await setupStore()
    bridge.push('question_request', {
      id: 'q-url-1', tool_call_id: 'tc-url-1', mode: 'url', url: 'https://accounts.example.com/oauth/device?user_code=XYZZ-1234', elicitation_id: 'elic-99',
      message: 'Complete sign-in in your browser to authorize MCP access.',
      questions: [{ id: 'url_consent', question: 'Complete sign-in in your browser to authorize MCP access.', options: ['Open link & continue', 'Decline'], allow_free_form: false }],
    })
    const q = store.getSnapshot().question
    expect(q?.mode).toBe('url')
    expect(q?.url).toBe('https://accounts.example.com/oauth/device?user_code=XYZZ-1234')
    expect(q?.elicitationId).toBe('elic-99')

    const html = render(createElement(QuestionCard, { question: q!, plan: null }))
    expectMarkupContainsAll(html, ['https://accounts.example.com/oauth/device?user_code=XYZZ-1234', 'Open link', 'Continue / Done', 'Decline'])
    expect(html.match(HEX_COLOR_RE) ?? []).toEqual([])
    expect(render(createElement(UrlConsentCard, { question: q! }))).toContain('data-elicitation-url="https://accounts.example.com/oauth/device?user_code=XYZZ-1234"')
    bridge.push('question_resolved', { session_id: 'sess-compat-1', elicitation_id: 'elic-99', reason: 'complete' })
    expect(store.getSnapshot().question).toBeNull()
  })

  test('B.8 AcpActiveBanner scopes agy auth hint strictly to Antigravity and renders structured auth_methods from connect failure', async () => {
    const claudeAuthHtml = render(createElement(AcpActiveBanner, { snap: sampleSnap({ acpError: 'Authentication required (-32000) for Claude Code' }) }))
    expect(claudeAuthHtml).toContain('Authentication required')
    expect(claudeAuthHtml).not.toContain('agy acp --login')
    expect(render(createElement(AcpActiveBanner, { snap: sampleSnap({ acpError: 'Unauthenticated (-32000)' }) }))).not.toContain('agy acp --login')

    const { store } = await setupStore({
      'acp.connect': () => ({ ok: false, error: 'Authentication required (-32000)', auth_required: true, auth_methods: [{ id: 'oauth-browser', name: 'Sign in with Browser', type: 'agent' }, { id: 'cli-login', name: 'Terminal Login', type: 'terminal', args: ['login'] }] }),
    })
    expect(await store.connectAcpAgent('custom-agent')).toBe(false)
    expect(store.getSnapshot().acpAuthRequired).toBe(true)
    expect(store.getSnapshot().acpAuthMethods).toHaveLength(2)

    const bannerHtml = render(createElement(AcpActiveBanner, { snap: store.getSnapshot() }))
    expectMarkupContainsAll(bannerHtml, ['data-auth-method-id="oauth-browser"', 'data-auth-method-type="agent"', 'data-auth-method-id="cli-login"', 'data-auth-method-type="terminal"', 'Sign in with Browser', 'Terminal Login'])
    expect(bannerHtml).not.toContain('agy acp --login')
    store.clearAcpError()
    expect(store.getSnapshot().acpAuthRequired).toBe(false)
    expect(store.getSnapshot().acpAuthMethods).toEqual([])
  })

  test('B.8b a missing project folder is named and located, never retried', async () => {
    const { store, bridge } = await setupStore({ 'acp.connect': () => ({ ok: false, code: 'project-missing', error: "This thread's folder is missing: /workspace/xerxes" }) })
    expect(await store.connectAcpAgent('antigravity')).toBe(false)
    expect(store.getSnapshot()).toMatchObject({ cwdMissing: true, acpError: null, acpConnecting: false })
    expect(render(createElement(MissingFolderBanner, { cwd: '/work/old name' }))).toMatch(/role="alert"[^]*<strong>old name<\/strong> is missing[^]*\/work\/old name/)
    expect(render(createElement(MissingFolderBanner, { cwd: '/work/old name' }))).not.toContain('Retry')

    bridge.push('status_update', { cwd_missing: false })
    expect(store.getSnapshot().cwdMissing).toBe(false)
    bridge.push('status_update', { cwd_missing: true })
    expect(store.getSnapshot().cwdMissing).toBe(true)

    expect(store.canLocateFolder()).toBe(false)
    const asked: string[] = []
    const host = { relocateWorkspace: async (dir: string) => { asked.push(dir); if (asked.length > 1) throw new Error('Work is still running in this project. Stop it, then try again'); return '/new' } }
    Object.assign(bridge, host); Object.assign((globalThis as unknown as { window: { xerxes: object } }).window.xerxes, host)
    expect(store.canLocateFolder()).toBe(true)
    expect(await store.locateFolder()).toBe('')
    expect(await store.locateFolder()).toContain('still running')
    expect(asked).toEqual([store.getSnapshot().cwd, store.getSnapshot().cwd])
  })

  test('B.9 Live tool_update, multi-file diffs[], rich content_blocks, and ACP usage cost', async () => {
    const builder = new BlockBuilder()
    builder.push('tool_call', { id: 'tc-live-1', name: 'workspace_batch', title: 'Analyzing files', arguments: { step: 1 } })
    builder.push('tool_update', {
      tool_call_id: 'tc-live-1', title: 'Applying 2 edits', status: 'in_progress', inputs: { step: 2 }, output: 'Editing src/a.ts and src/b.ts',
      diffs: [{ path: 'src/a.ts', old_text: 'const a = 1\n', new_text: 'const a = 2\n' }, { path: 'src/b.ts', old_text: 'const b = 1\n', new_text: 'const b = 3\nconst c = 4\n' }],
    })
    const liveTools = builder.snapshot(true).find(b => b.kind === 'tools')
    expect(liveTools?.kind).toBe('tools')
    if (liveTools?.kind === 'tools') {
      const liveItem = liveTools.items[0]!
      expect(liveItem.state).toBe('working')
      expect(liveItem.title).toBe('Applying 2 edits')
      expect(liveItem.output).toContain('Editing src/a.ts')
      expect(liveItem.diffs).toHaveLength(2)
      expect(liveItem.diff?.adds).toBe(3)
      expect(liveItem.diff?.dels).toBe(2)
      const fileTool = fileToolOf(liveItem)
      expect(fileTool?.kind).toBe('patch')
      if (fileTool?.kind === 'patch') expect(fileTool.files.map(f => f.path)).toEqual(['src/a.ts', 'src/b.ts'])
      expect(fileToolStats(liveItem)).toEqual({ adds: 3, dels: 2 })
      expectMarkupContainsAll(render(createElement(FileToolRow, { item: liveItem, tool: fileTool!, failed: false, defaultExpanded: true })), ['src/a.ts', 'src/b.ts'])
    }

    const mediaItem: ToolItem = {
      id: 'tc-media-1', verb: 'capture', arg: 'screenshot', dur: '0.3s', state: 'done', name: 'capture_screen', input: '{}', output: '',
      contentBlocks: [
        { type: 'image', data: 'iVBORw0KGgo=', mime_type: 'image/png', uri: 'shot.png' },
        { type: 'resource_link', uri: 'https://example.com/report', title: 'Build Report' },
        { type: 'resource', uri: 'file:///workspace/log.txt', mime_type: 'text/plain', text: 'All tests green' },
        { type: 'terminal', terminal_id: 'term-7' },
      ],
    }
    expect(toolImagesOf(mediaItem)).toEqual([{ src: 'data:image/png;base64,iVBORw0KGgo=', alt: 'shot.png' }])
    const detailsHtml = render(createElement(ExecutionDetails, { item: mediaItem }))
    expectMarkupContainsAll(detailsHtml, ['Build Report', 'All tests green', 'Terminal · term-7'])
    expect(detailsHtml).not.toContain('No output')
    expect(render(createElement(ToolCallRow, { item: { ...mediaItem, title: 'Capture view' }, label: 'capture_screen' }))).toContain('Capture view')

    const { store, bridge } = await setupStore()
    bridge.push('tool_call', { id: 'tc-multi', name: 'batch_edit', arguments: {} })
    bridge.push('tool_update', { tool_call_id: 'tc-multi', title: 'Patching files…', status: 'in_progress', output: 'Working…' })
    bridge.push('tool_result', { tool_call_id: 'tc-multi', name: 'batch_edit', output: 'ok', diffs: [{ path: 'src/one.ts', old_text: 'x\n', new_text: 'x2\n' }, { path: 'src/two.ts', old_text: 'y\n', new_text: 'y2\n' }] })
    expect(store.getSnapshot().changes.map(c => c.path)).toEqual(['src/one.ts', 'src/two.ts'])
    bridge.push('usage', { session_id: 'sess-compat-1', used: 12_000, size: 200_000, cost: { amount: 0.042, currency: 'USD' } })
    expect(store.getSnapshot().contextTokens).toBe(12_000)
    expect(store.getSnapshot().contextMax).toBe(200_000)
    expect(store.getSnapshot().costUsd).toBe(0.042)
    bridge.push('status_update', { session_id: 'sess-compat-1', cost: { amount: 0.125, currency: 'USD' } })
    expect(store.getSnapshot().costUsd).toBe(0.125)
  })

  test('B.10 VS Code adds extensions sheet rendering AcpCustomizePanel and header ACP pill opens sheet instead of disconnecting', () => {
    expect(SHEETS.has('extensions')).toBe(true)
    const vscodeSheetHtml = render(createElement(VscodeChat, { snap: sampleSnap({ acpBinding: agyBinding }), initialSheet: 'extensions' }))
    expectMarkupContainsAll(vscodeSheetHtml, ['studio-sheet', 'acp-customize', 'run-workflow', 'Switch to Xerxes', 'xv-pill--acp', 'aria-haspopup="dialog"', 'inspect runtime &amp; customize'])
    expect(vscodeSheetHtml).not.toContain('click to switch back to Xerxes')
    expect(readSrc('../src/vscode/ui/VscodeApp.tsx')).not.toContain('onClick={() => void store.disconnectAcpAgent()}')
  })
})

test('a native question offers Superagent only when the daemon allows delegation', () => {
  const question = { requestId: 'native', toolCallId: 'ask', items: [{ id: 'format', question: 'Format?', options: ['Plain', 'Rich'], allowFreeform: true }] }
  expect(render(createElement(QuestionCard, { question: { ...question, canDelegate: true }, plan: null }))).toContain('Ask Superagent')
  expect(render(createElement(QuestionCard, { question, plan: null }))).not.toContain('Ask Superagent')
})
