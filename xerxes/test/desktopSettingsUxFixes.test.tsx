// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createElement, type ReactElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { initialHubState, initialSupervisorConfig, type HubState } from '../src/client/hubStore.js'
import { AgentIntelligenceCard } from '../src/desktop/renderer/AgentIntelligenceCard.js'
import { ChannelsCard } from '../src/desktop/renderer/ChannelsPanel.js'
import { EMPTY_STATUS, HubPhoneView, deviceStatusText } from '../src/desktop/renderer/HubPhonePanel.js'
import { LearnedPanel, ProposalCard, formatOutcomeEntries } from '../src/desktop/renderer/LearnedPanel.js'
import { isMemoryGuardDraftUnchanged } from '../src/desktop/renderer/MemoryGuardSetting.js'
import { CommandPalette, ModelsCard, ProviderForm, SettingsModal, handleSettingsModalKey } from '../src/desktop/renderer/Overlays.js'
import { AgyCredentialCard, ProviderAccountsCenter, accountKindLabel, agyModeLabel } from '../src/desktop/renderer/ProviderAccountsCenter.js'
import { RelayBadge } from '../src/desktop/renderer/RelayBadge.js'
import { RunModeSection } from '../src/desktop/renderer/RunModeSection.js'
import { localMachineLabel, localMachineNoun, runModeChoices } from '../src/desktop/renderer/runModeView.js'
import { shouldShowSetup } from '../src/desktop/renderer/Setup.js'
import { Store, type Snapshot } from '../src/desktop/renderer/store.js'
import { SupervisorView } from '../src/desktop/renderer/SupervisorPage.js'
import type { StoredReflectionProposal } from '../src/runtime/reflection.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const rendererDir = join(import.meta.dir, '../src/desktop/renderer')
const readR = (f: string): string => readFileSync(join(rendererDir, f), 'utf8')
const render = (el: ReactElement): string => renderToStaticMarkup(el)
const noop = (): void => {}

const origDoc = Object.getOwnPropertyDescriptor(globalThis, 'document')
const origWin = Object.getOwnPropertyDescriptor(globalThis, 'window')
const origNav = Object.getOwnPropertyDescriptor(globalThis, 'navigator')

afterEach(() => {
  for (const [k, d] of [['document', origDoc], ['window', origWin], ['navigator', origNav]] as const) {
    if (d) Object.defineProperty(globalThis, k, d)
    else Reflect.deleteProperty(globalThis, k)
  }
})

const setNavigatorPlatform = (platform: string, userAgent: string) =>
  Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { platform, userAgent } })

const makeSnapshot = (overrides: Partial<Snapshot> = {}): Snapshot => ({
  ...new Store().getSnapshot(),
  connection: 'online', noWorkspace: false, cwd: '/workspace/xerxes', storageScope: 'local', model: 'claude-opus-4-6',
  currentAgentPreset: 'default', channelsAvailable: true, channelsConfigured: true, branch: 'main', mcpStatus: {},
  currentId: 'sess-1', currentTitle: 'Test task', sessionKey: 'sk-local', permissionMode: 'auto', snippets: {},
  ...overrides,
})

describe('Desktop Settings, Dialogs & Copy UX fixes', () => {
  test('Fix 1: SettingsModal wires Escape, ⌘,/Ctrl+, toggle, backdrop click, tabFilter reset, honors snap.settingsTab, and tolerates missing window.xerxes', () => {
    expectMarkupContainsAll(readR('Overlays.tsx'), [
      'handleSettingsModalKey(event, () => store.closeSettings(), { isTopDialog, ownsFocus })',
      'handleDialogEscape(event, close, true)', 'onMouseDown={closeOnBackdrop}', "if (!snap.settingsOpen) setTabFilter('')",
    ])
    const makeKeyEvent = (patch: Partial<{ key: string; metaKey: boolean; ctrlKey: boolean; altKey: boolean; shiftKey: boolean; defaultPrevented: boolean }>) => {
      let prevented = false, stopped = false, immediate = false
      return {
        event: { key: 'Escape', metaKey: false, ctrlKey: false, altKey: false, shiftKey: false, defaultPrevented: false, ...patch, preventDefault: () => { prevented = true }, stopPropagation: () => { stopped = true }, stopImmediatePropagation: () => { immediate = true } },
        state: () => ({ prevented, stopped, immediate }),
      }
    }
    for (const mod of [{ metaKey: true }, { ctrlKey: true }]) {
      let closed = 0
      const { event, state } = makeKeyEvent({ key: ',', ...mod })
      expect(handleSettingsModalKey(event, () => { closed += 1 }, { isTopDialog: true, ownsFocus: true })).toBe(true)
      expect(closed).toBe(1)
      expect(state()).toEqual({ prevented: true, stopped: true, immediate: true })
    }
    for (const patch of [{ key: ',', metaKey: true }, { key: 'Escape' }]) {
      let closed = 0
      expect(handleSettingsModalKey(makeKeyEvent(patch).event, () => { closed += 1 }, { isTopDialog: false, ownsFocus: false })).toBe(false)
      expect(closed).toBe(0)
    }
    let escClosed = 0
    const esc = makeKeyEvent({ key: 'Escape' })
    expect(handleSettingsModalKey(esc.event, () => { escClosed += 1 }, { isTopDialog: true, ownsFocus: true })).toBe(true)
    expect(escClosed).toBe(1)
    expect(esc.state().immediate).toBe(true)

    let modClosed = 0
    expect(handleSettingsModalKey(makeKeyEvent({ key: ',', metaKey: true, shiftKey: true }).event, () => { modClosed += 1 }, { isTopDialog: true, ownsFocus: true })).toBe(false)
    expect(handleSettingsModalKey(makeKeyEvent({ key: ',', metaKey: true, altKey: true }).event, () => { modClosed += 1 }, { isTopDialog: true, ownsFocus: true })).toBe(false)
    expect(modClosed).toBe(0)

    Object.defineProperty(globalThis, 'window', { configurable: true, value: {} })
    expectMarkupContainsAll(render(createElement(SettingsModal, { snap: makeSnapshot({ settingsOpen: true, settingsTab: 'models', storageScope: 'ssh:devbox' }) })), ['Models &amp; providers', 'Provider source for this conversation'])

    Object.defineProperty(globalThis, 'document', { configurable: true, value: { documentElement: { dataset: { host: 'vscode' } } } })
    const vscodeHtml = render(createElement(SettingsModal, { snap: makeSnapshot({ settingsOpen: true, settingsTab: 'permissions' }) }))
    expectMarkupContainsAll(vscodeHtml, ['data-active-tab="permissions"', 'data-settings-section="models"', 'data-settings-section="intelligence"', 'data-settings-section="permissions"'])
    expect(vscodeHtml).not.toContain('mtab')
  })

  test('Fix 2: ProviderForm is keyed per provider, keeps required Base URL open, and removes the 24-model cap', () => {
    const overlaysSrc = readR('Overlays.tsx')
    expect(overlaysSrc).toContain("key={typeof form === 'string' ? form : 'new'}")
    expect(overlaysSrc).not.toContain('profileModels.slice(0, 24)')

    const openai = { name: 'openai', baseUrl: 'https://api.openai.com/v1', apiKeyEnv: 'OPENAI_API_KEY' }
    const customHtml = render(createElement(ProviderForm, { snap: makeSnapshot({ providerTypes: [openai, { name: 'custom', baseUrl: '', apiKeyEnv: '' }] }), editing: { name: 'local-vllm', provider: 'custom', model: '', active: false, baseUrl: '' }, onCancel: noop }))
    expect(customHtml).toMatch(/<details class="provform__custom" open="">/)
    expectMarkupContainsAll(customHtml, ['Required for custom or OpenAI-compatible endpoints.', 'aria-label="Use Responses API"'])

    const responsesHtml = render(createElement(ProviderForm, { snap: makeSnapshot({ providerTypes: [openai] }), editing: { name: 'my-responses', provider: 'openai', model: 'nemotron', active: true, baseUrl: '', responsesApi: true }, onCancel: noop }))
    expect(responsesHtml).toMatch(/<details class="provform__custom" open="">/)
    expect(responsesHtml).toContain('aria-checked="true" aria-label="Use Responses API"')

    expect(render(createElement(ProviderForm, { snap: makeSnapshot({ providerTypes: [{ name: 'anthropic', baseUrl: 'https://api.anthropic.com', apiKeyEnv: 'ANTHROPIC_API_KEY' }] }), editing: { name: 'claude', provider: 'anthropic', model: 'claude-sonnet-4-6', active: false, baseUrl: '' }, onCancel: noop }))).not.toContain('Use Responses API')

    const knownHtml = render(createElement(ProviderForm, { snap: makeSnapshot({ providerTypes: [openai] }), editing: { name: 'my-openai', provider: 'openai', model: 'gpt-5', active: true, baseUrl: '' }, onCancel: noop }))
    expect(knownHtml).not.toMatch(/<details class="provform__custom" open="">/)
    expect(knownHtml).toContain('Leave blank to use the default for openai.')

    const models = Array.from({ length: 35 }, (_, i) => `model-${String(i + 1).padStart(2, '0')}`)
    const manyHtml = render(createElement(ProviderForm, { snap: makeSnapshot({ providerModels: { openrouter: models } }), editing: { name: 'openrouter', provider: 'openrouter', model: 'model-35', active: true, baseUrl: 'https://openrouter.ai/api/v1' }, onCancel: noop }))
    expectMarkupContainsAll(manyHtml, ['Models · 35 discovered', 'model-35', 'Filter discovered models…', 'role="combobox"'])
    expect(manyHtml).not.toContain('showing 24 of')
  })

  test('Fix 3: ProviderAccountsCenter is keyed by workspace/session scope and reloads across local↔SSH switches', () => {
    expect(readR('Overlays.tsx')).toContain("key={`${snap.storageScope || 'local'}:${snap.cwd || ''}:${snap.sessionKey}`}")
    expectMarkupContainsAll(readR('ProviderAccountsCenter.tsx'), ['[accounts,sessionKey]', 'loadEpoch.current!==epoch'])
  })

  test('Fix 4: Setup checklist reopens via explicit Open… even when readiness is already satisfied', () => {
    expect(shouldShowSetup({ visible: true, manualOpen: false, noWorkspace: false, settingsOpen: false, ready: true })).toBe(false)
    expect(shouldShowSetup({ visible: true, manualOpen: true, noWorkspace: false, settingsOpen: false, ready: true })).toBe(true)
    expect(shouldShowSetup({ visible: true, manualOpen: true, noWorkspace: false, settingsOpen: true, ready: true })).toBe(false)
    expect(shouldShowSetup({ visible: true, manualOpen: true, noWorkspace: true, settingsOpen: false, ready: true })).toBe(false)
  })

  test('Fix 5: MemoryGuardSetting handles float drift with epsilon equality and locks inputs while busy or offline', () => {
    for (const [draft, saved, eq] of [['11.7', 11981, true], ['11.7', 12000, true], ['11.75', 12032, true], ['12', 11981, false], ['11.8', 11981, false], ['', 11981, false], ['abc', 11981, false]] as const) {
      expect(isMemoryGuardDraftUnchanged(draft, saved)).toBe(eq)
    }
    expectMarkupContainsAll(readR('MemoryGuardSetting.tsx'), ['const locked = busy || !online', 'disabled={locked}', 'disabled={locked || !draft.trim() || unchanged}'])
  })

  test('Fix 6: Monitors & Deliveries remove duplicate dialog headers and conflicting footer button bars inside ActionDialog', () => {
    const monitorsSrc = readR('Monitors.tsx'), deliveriesSrc = readR('Deliveries.tsx')
    expect(monitorsSrc).not.toContain('<h4>Create monitor</h4>')
    expect(monitorsSrc).not.toContain('<h4>Monitor details</h4>')
    expectMarkupContainsAll(monitorsSrc, ['createFormRef', 'done={dialogDone}', 'confirmLabel={dialogConfirmLabel}'])
    expect(deliveriesSrc).not.toContain('role="group" aria-label="Confirm delivery action"')
    expectMarkupContainsAll(deliveriesSrc, ['done={confirm===null}', 'confirmLabel={dialogConfirmLabel}'])
  })

  test('Fix 7: SupervisorPage unconfigured model chips open the Model controls dialog instead of silently no-oping', () => {
    expectMarkupContainsAll(readR('SupervisorPage.tsx'), ["props.chooserOpen && supervisor.phase !== 'unsupported' ? 'model' : undefined", "if (tab === 'model' && !props.chooserOpen) props.onChooserChange(true)"])
    const unconfiguredState: HubState = { ...initialHubState(), connection: { state: 'live' }, supervisor: { phase: 'ready', busy: false, messages: [], confirmations: [] }, supervisorConfig: { ...initialSupervisorConfig(), phase: 'ready', status: 'unconfigured', canEdit: true } }
    const renderSup = (state: HubState, chooserOpen: boolean) => render(createElement(SupervisorView, { state, hubLabel: 'hub.test', now: Date.now(), onSend: async () => true, onRespond: noop, onReopen: noop, onOpenSettings: noop, chooserOpen, onChooserChange: noop, onChooserShown: noop, onOptions: noop, onSaveModel: async () => true }))
    expectMarkupContainsAll(renderSup(unconfiguredState, false), ['title="Choose a model for Superagent"', '>Choose model<'])
    expect(renderSup(unconfiguredState, true)).toContain('aria-label="Superagent model"')
    const unsupported = renderSup({ ...unconfiguredState, supervisor: { phase: 'unsupported', busy: false, messages: [], confirmations: [] } }, true)
    expect(unsupported).toContain('>Controls<')
    for (const s of ['aria-label="Superagent model"', '>Choose model<', 'supervisor__model-btn']) expect(unsupported).not.toContain(s)
  })

  test('Fix 8: Command Palette displays accurate New task wizard shortcut hint (not New window)', () => {
    const busy = render(createElement(CommandPalette, { snap: makeSnapshot({ paletteOpen: true, turnActive: true }) }))
    expect(busy).toContain('New blank task')
    expect(busy).not.toContain('New task…')
    const html = render(createElement(CommandPalette, { snap: makeSnapshot({ paletteOpen: true }) }))
    const mac = process.platform === 'darwin'
    expectMarkupContainsAll(html, [`<span class="command-palette__label">New task…</span><span class="prow__kbd">${mac ? '⌥⌘N' : 'Ctrl+Alt+N'}</span>`, `<span class="command-palette__label">New blank task</span><span class="prow__kbd">${mac ? '⌘N' : 'Ctrl+N'}</span>`, `<span class="command-palette__label">Settings…</span><span class="prow__kbd">${mac ? '⌘,' : 'Ctrl+,'}</span>`])
    expect(html).not.toContain(`<span class="command-palette__label">New task…</span><span class="prow__kbd">${mac ? '⇧⌘N' : 'Ctrl+Shift+N'}</span>`)
  })

  test('Fix 9: Destructive & bulk actions use inline two-step confirmation without blocking window.confirm', () => {
    expect(readR('HubPhonePanel.tsx')).toContain('Confirm forget')
    expect(readR('RemoteProviders.tsx')).toContain('Confirm revoke')
    expectMarkupContainsAll(readR('LearnedPanel.tsx'), ['Confirm approve ({lessons.length})', 'Confirm approve ({loadedPendingProposals})'])
    const overlaysSrc = readR('Overlays.tsx')
    expect(overlaysSrc).toContain('Confirm delete')
    expect(overlaysSrc).not.toContain('window.confirm(')
  })

  test('Fix 10: GeneralCard has clear sections & non-contradictory copy, HubPhonePanel uses h2.modal__title, and static tags avoid .chipbtn', () => {
    Object.defineProperty(globalThis, 'window', { configurable: true, value: { xerxes: {} } })
    const generalHtml = render(createElement(SettingsModal, { snap: makeSnapshot({ settingsOpen: true, settingsTab: 'general' }) }))
    expectMarkupContainsAll(generalHtml, ['>Appearance</h3>', '>Start and alerts</h3>', '<span>More appearance options</span>', '<span>Chat details and limits</span>', 'Plan this task <span class="provcard__badge provcard__badge--quiet">This chat</span>'])
    expect(generalHtml).not.toContain('nothing here is per-task')

    expect(render(createElement(HubPhoneView, { available: true, status: EMPTY_STATUS, address: '', onAddress: noop, saving: false, onSave: noop, onForget: noop, link: { phase: 'idle' }, onLink: noop, machines: { phase: 'idle', machines: [] }, onRefreshMachines: noop, pair: { phase: 'idle' }, onPair: noop, onConfirm: noop }))).toContain('<h2 id="hubphone-title" class="modal__title">Hub &amp; phone</h2>')

    const presetsHtml = render(createElement(SettingsModal, { snap: makeSnapshot({ settingsOpen: true, settingsTab: 'agents', currentAgentPreset: 'default', agentPresets: [{ id: 'default', name: 'Default', description: 'Main', trust: 'system', isDefault: true, manageable: false }] }) }))
    expectMarkupContainsAll(presetsHtml, ['class="provcard__badge provcard__badge--accent">Default</span>', 'class="provcard__badge provcard__badge--quiet">This session</span>'])
    expect(presetsHtml).not.toMatch(/<span class="chipbtn"/)

    const modelsHtml = render(createElement(ModelsCard, { snap: makeSnapshot({ settingsOpen: true, settingsTab: 'models', models: [{ id: 'gpt-5', provider: 'openai' }], providers: [{ name: 'openai', provider: 'openai', model: 'gpt-5', active: true, signsIn: false }] }) }))
    expect(modelsHtml).toContain('class="provcard__badge provcard__badge--quiet">1 model</span>')
    expect(modelsHtml).not.toMatch(/<span class="chipbtn"/)

    const channelsHtml = render(createElement(ChannelsCard, { snap: makeSnapshot({ channels: [{ name: 'telegram', adapterName: 'telegram-bot', enabled: true }] }) }))
    expect(channelsHtml).toContain('class="settings-source">telegram-bot</span>')
    expect(channelsHtml).not.toMatch(/<span class="chipbtn"/)
  })

  test('Fix 11: Humanizes developer tokens, structured Learned outcomes, LspPanel copy, RunMode copy, and cross-platform labels', () => {
    expect(accountKindLabel('api_key')).toBe('API key')
    expect(accountKindLabel('claude')).toBe('Claude sign-in')
    expect(agyModeLabel('gemini_api_key')).toBe('Gemini API key')
    expect(agyModeLabel('adc')).toBe('Google Cloud ADC')
    expect(deviceStatusText('active')).toBe('Active')
    expect(deviceStatusText('needs_review')).toBe('Needs review')

    const agyHtml = render(createElement(AgyCredentialCard, {
      status: { agyInstalled: true, sources: [{ mode: 'gemini_api_key', label: 'Gemini API key', available: true, detail: 'Ready', headlessSafe: true }], recommendedMode: 'gemini_api_key', canSync: true, destination: 'devbox', syncedDestination: 'devbox', syncedMode: 'gemini_api_key' },
      selectedMode: 'gemini_api_key', onSelectMode: noop, busy: false, onSync: noop,
    }))
    expect(agyHtml).toContain('Synced · Gemini API key')
    expect(agyHtml).not.toContain('gemini_api_key')

    const lspSrc = readR('LspPanel.tsx')
    expect(lspSrc).toContain('>Stop server<')
    expect(lspSrc).not.toContain('Release host')

    expect(formatOutcomeEntries({ ok: false, error: 'Missing frontmatter', file_path: '.xerxes/skills/foo/SKILL.md' })).toEqual([{ label: 'Result', value: 'Failed' }, { label: 'Error', value: 'Missing frontmatter' }, { label: 'Path', value: '.xerxes/skills/foo/SKILL.md' }])
    const storedProposal: StoredReflectionProposal = {
      id: 'p-out', workspace: '/repo', status: 'failed', createdAt: 1, updatedAt: 2,
      outcome: { ok: false, error: 'Missing frontmatter', path: '.xerxes/skills/foo/SKILL.md' },
      proposal: { kind: 'skill_create', target: 'foo', rationale: '[OBSERVATION] repeat check', evidence: ['[OBSERVATION] repeat check'], skill: { description: 'desc', instructions: 'inst' } },
    }
    const actions = { refreshLearning: async () => {}, reviewLearning: async () => {}, reviewAllLearning: async () => ({ approved: 0, failed: 0 }), openLearning: noop }
    const outcomeHtml = render(createElement(ProposalCard, { stored: storedProposal, snap: makeSnapshot(), actions }))
    expectMarkupContainsAll(outcomeHtml, ['class="learning-outcome"', '<dt>Result</dt><dd>Failed</dd>', '<dt>Error</dt><dd>Missing frontmatter</dd>'])
    expect(outcomeHtml).not.toContain('&quot;ok&quot;')

    const runModeHtml = render(createElement(RunModeSection, {
      snap: makeSnapshot({
        runMode: { mode: 'hybrid', worker: { profile: 'claude-code', model: 'opus', local: false }, restartPending: false, lockedBy: [] },
        localSetup: { status: { ready: true, engine: { name: 'llama-server', label: 'llama.cpp', found: true, version: '1.0', newEnough: true }, model: { id: 'qwen-local', label: 'Qwen 3 14B', bytes: 8_000_000_000, downloaded: false }, server: { running: false, port: null, contextLength: null }, memoryBytes: 17_179_869_184, blocker: null }, job: null, error: '', loading: false },
      }),
    }))
    expect(runModeHtml).not.toContain('local-model')
    expect(runModeHtml).not.toContain('Prism')
    expectMarkupContainsAll(runModeHtml, ['Download 8.0 GB and set up local model', 'Downloaded from Hugging Face and verified by SHA-256.'])

    setNavigatorPlatform('Linux x86_64', 'Mozilla/5.0 (X11; Linux x86_64)')
    expect(localMachineLabel()).toBe('this computer')
    expect(localMachineLabel(true)).toBe('This computer')
    expect(localMachineNoun(true)).toBe('Computer')
    expect(runModeChoices()[0]?.summary).toContain('this computer')
    expect(runModeChoices()[0]?.summary).not.toContain('Mac')

    const linuxRelayLive = render(createElement(RelayBadge, { relay: { bound: true, live: true, destination: 'devbox', profile: 'codex', model: 'gpt-5', requests: 1, inFlight: 0 } }))
    expect(linuxRelayLive).toContain('via this computer')
    expect(linuxRelayLive).not.toContain('Mac')
    const linuxRelayEnded = render(createElement(RelayBadge, { relay: { bound: true, live: false, destination: 'devbox', profile: 'codex', model: 'gpt-5', requests: 1, inFlight: 0 } }))
    expect(linuxRelayEnded).toContain('Computer not connected')
    expect(linuxRelayEnded).not.toContain('Mac')

    const linuxHub = render(createElement(HubPhoneView, {
      available: true,
      status: { target: 'xerxes@203.0.113.10', origin: 'https://hub.example.ts.net', wsUrl: 'wss://hub.example.ts.net/api/hub/v1/ws', fingerprint: 'SHA256:abc', hubVersion: '1.0.0', linkedMachineId: null, hasSession: false },
      address: 'xerxes@203.0.113.10', onAddress: noop, saving: false, onSave: noop, onForget: noop, link: { phase: 'idle' }, onLink: noop, machines: { phase: 'idle', machines: [] }, onRefreshMachines: noop, pair: { phase: 'idle' }, onPair: noop, onConfirm: noop,
      devices: { phase: 'ready', devices: [{ id: 'd1', userId: 'u1', displayName: 'Alex', label: 'Phone', status: 'active', createdAt: '2026-10-01T00:00:00Z', lastSeenAt: null, revokedAt: null }] },
    }))
    expectMarkupContainsAll(linuxHub, ['<strong>This computer</strong>', '>Link this computer<', '>Active<'])
    expect(linuxHub).not.toContain('this Mac')
    expect(linuxHub).not.toContain('This Mac')

    const linuxAccounts = render(createElement(ProviderAccountsCenter, { accounts: async () => ({ accounts: [] }), sessionKey: 'sk-1', turnActive: false, changed: noop }))
    expect(linuxAccounts).toContain('One account center for this computer and every SSH workspace')
    expect(linuxAccounts).not.toContain('this Mac')

    expect(render(createElement(LearnedPanel, { snap: makeSnapshot({ learningCounts: { pending_proposals: 1, pending_lessons: 0 }, learning: { workspace: '/repo', proposals: [{ ...storedProposal, status: 'pending', outcome: undefined }], lessons: [], counts: { pending_proposals: 1, pending_lessons: 0 } } }), actions }))).toContain('Approve all (1)')

    const intelSrc = readR('AgentIntelligenceCard.tsx')
    expect(intelSrc).toContain('localMachineLabel()')
    expect(intelSrc).not.toContain('local-model')
    expect(intelSrc).not.toContain('this Mac')
    expect(AgentIntelligenceCard).toBeDefined()

    setNavigatorPlatform('MacIntel', 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)')
    expect(localMachineLabel()).toBe('this Mac')
    expect(localMachineLabel(true)).toBe('This Mac')
    expect(localMachineNoun(true)).toBe('Mac')
  })
})
