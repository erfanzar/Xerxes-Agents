// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createElement, type ReactElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { AcpActiveBanner, AcpConfigOptionPicker, AcpExtraConfigPickers, AcpModePicker, AcpModelPicker, AcpRuntimePicker, AcpThinkingPicker, extraAcpConfigOptions } from '../src/desktop/renderer/AcpRuntimePicker.js'
import { QuestionCard, Shell, formatQuestionAnswers, toggleQuestionOption } from '../src/desktop/renderer/App.js'
import { AcpCustomizePanel, DesktopPage, RailAddMenu } from '../src/desktop/renderer/DesktopPanels.js'
import { LearnedBadge, ReflectionCard } from '../src/desktop/renderer/LearnedPanel.js'
import { ArtifactsSection } from '../src/desktop/renderer/RailSections.js'
import { Store, parseAcpCatalogResult, parseAcpSessionBinding, resolveExternalAcpCatalog, shouldForwardSlashToAcp, type AcpExternalAgentInfo, type AcpSessionBinding, type ReflectionNotice, type Snapshot } from '../src/desktop/renderer/store.js'
import { VscodeChat } from '../src/vscode/ui/VscodeApp.js'
import { FakeDesktopBridge, expectMarkupContainsAll } from './support/desktopHarness.js'

const HEX_COLOR_RE = /#[0-9a-fA-F]{6}\b/
const noop = (): void => {}
const render = (el: ReactElement): string => renderToStaticMarkup(el)
const expectNone = (html: string, needles: readonly string[]): void => { for (const n of needles) expect(html).not.toContain(n) }
const tick = async (n = 16): Promise<void> => { for (let i = 0; i < n; i += 1) await Promise.resolve() }

const sampleAgents: readonly AcpExternalAgentInfo[] = [
  { id: 'xerxes', name: 'Xerxes', provider: 'xerxes', transport: 'native', available: true, description: 'Native multi-agent runtime & Immortals' },
  { id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp', available: true, command: '/usr/local/bin/agy', description: 'Google Antigravity via ACP stdio' },
]

const fullAgyBinding: AcpSessionBinding = {
  session_id: 'sess-agy-full', agent_id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp',
  cwd: '/workspace/xerxes', external_session_id: 'agy-ext-9f8e7d6c', connected: true, agent_title: 'Antigravity ACP Server', agent_version: '1.5.14',
  capabilities: {
    prompt: { image: true, audio: false, embedded_context: true },
    session: { load: true, resume: true, list: true, close: true, additional_directories: true },
    mcp: { http: true, sse: false },
    auth_methods: [{ id: 'google-oauth', name: 'Google Sign-In', description: 'Authenticate with your Google account' }],
    meta: { antigravity: { tier: true } },
  },
  current_model: 'gemini-4-carbon', current_model_name: 'Gemini 4 Carbon',
  models: [
    { id: 'gemini-4-carbon', name: 'Gemini 4 Carbon' },
    { id: 'gemini-pro-orchestrator', name: 'Orchestrator', description: 'High-depth coding model' },
    { id: 'gemini-3-flash', name: 'Gemini 3 Flash' }, { id: 'claude-sonnet-4-6', name: 'Claude Sonnet 4.6' },
    { id: 'claude-opus-4-6', name: 'Claude Opus 4.6' }, { id: 'gemini-4-neon', name: 'Gemini 4 Neon' }, { id: 'gemini-4-ultra', name: 'Gemini 4 Ultra' },
  ],
  thought_level: 'high', thought_levels: [{ id: 'low', name: 'Low' }, { id: 'medium', name: 'Medium' }, { id: 'high', name: 'High' }],
  current_mode: 'planning', current_mode_name: 'Planning',
  modes: [{ id: 'planning', name: 'Planning', description: 'Plan before editing files' }, { id: 'fast', name: 'Fast', description: 'Execute directly' }],
  config_options: [
    { id: 'model', name: 'Model', category: 'model', type: 'select', current_value: 'gemini-4-carbon', options: [{ value: 'gemini-4-carbon', name: 'Gemini 4 Carbon' }, { value: 'gemini-pro-orchestrator', name: 'Orchestrator', description: 'High-depth coding model' }] },
    { id: 'thought_level', name: 'Thinking Level', category: 'thought_level', type: 'select', current_value: 'high', options: [{ value: 'low', name: 'Low' }, { value: 'high', name: 'High' }] },
    { id: 'mode', name: 'Mode', category: 'mode', type: 'select', current_value: 'planning', options: [{ value: 'planning', name: 'Planning' }, { value: 'fast', name: 'Fast' }] },
    { id: 'sandbox_profile', name: 'Sandbox', category: 'security', type: 'select', current_value: 'workspace-write', options: [{ value: 'read-only', name: 'Read only', description: 'Inspect workspace without writes' }, { value: 'workspace-write', name: 'Workspace write', description: 'Edit files inside project' }] },
    { id: 'web_grounding', name: 'Web Search', type: 'boolean', current_value: 'true', options: [] },
  ],
  available_commands: [
    { name: 'compact', description: 'Compact the Antigravity conversation context', kind: 'command', source: 'Antigravity' },
    { name: 'goal', description: 'Run an overnight autonomous goal in Antigravity', kind: 'command', source: 'Antigravity' },
    { name: 'plan', description: 'Enter Antigravity step-by-step planning mode', kind: 'command', source: 'Antigravity' },
    { name: 'swarm', description: 'Coordinate an Antigravity multi-agent swarm', kind: 'command', source: 'Antigravity' },
    { name: 'boost', description: 'Boost reasoning depth for the next Antigravity step', kind: 'command', source: 'Antigravity' },
  ],
  discovered_skills: [
    { name: 'academic-cv-builder', description: 'Format CVs for academic positions with publications and grants', source: 'Workspace', path: '.agents/skills/academic-cv-builder/SKILL.md', slash_command: '/academic-cv-builder' },
    { name: 'run-workflow', description: 'Run a dynamic Python workflow script with parallel agents', source: 'Antigravity', path: '~/.gemini/antigravity/builtin/skills/run-workflow/SKILL.md', slash_command: '/run-workflow' },
    { name: 'immortals-coordinator', description: 'Xerxes native coordinator skill', source: 'Xerxes bundled' },
  ],
}

function createBridge(overrides: Partial<Record<string, (params: Record<string, unknown>) => Record<string, unknown>>> = {}): FakeDesktopBridge {
  return new FakeDesktopBridge((method, params) => {
    if (overrides[method]) return overrides[method]!(params)
    switch (method) {
      case 'initialize':
        return { ok: true, session_id: 'sess-agy-full', session_key: String(params.session_key ?? 'desktop-test'), cwd: '/workspace/xerxes', model: 'claude-opus-4-6', session: { id: 'sess-agy-full', title: 'Claude UI & ACP Discovery', cwd: '/workspace/xerxes', model: 'claude-opus-4-6', messages: [] } }
      case 'runtime.status': return { ok: true, model: 'claude-opus-4-6', permission_mode: 'accept-all' }
      case 'session.list': return { ok: true, sessions: [] }
      case 'acp.agents': return { ok: true, agents: sampleAgents, active: null }
      case 'acp.connect': return { ok: true, binding: fullAgyBinding }
      case 'acp.disconnect': return { ok: true, disconnected: true, binding: null }
      case 'acp.catalog':
        return { ok: true, connected: true, binding: fullAgyBinding, commands: fullAgyBinding.available_commands, skills: fullAgyBinding.discovered_skills, capabilities: fullAgyBinding.capabilities, config_options: fullAgyBinding.config_options }
      case 'acp.set_config_option':
        return { ok: true, binding: { ...fullAgyBinding, config_options: fullAgyBinding.config_options?.map(opt => (opt.id === String(params.config_id) ? { ...opt, current_value: String(params.value) } : opt)) } }
      default: return { ok: true }
    }
  })
}

function createMemoryStorage(): Storage {
  const map = new Map<string, string>()
  return { get length() { return map.size }, clear() { map.clear() }, getItem: k => map.get(k) ?? null, key: i => Array.from(map.keys())[i] ?? null, removeItem: k => { map.delete(k) }, setItem: (k, v) => { map.set(k, String(v)) } }
}

const originalWindow = (globalThis as Record<string, unknown>).window
const originalLocalStorage = (globalThis as Record<string, unknown>).localStorage

const winFor = (bridge: FakeDesktopBridge) => ({ xerxes: { call: bridge.call.bind(bridge), onEvent: (h: (e: { type: string; payload: Record<string, unknown> }) => void) => bridge.subscribe(h) } })

async function setupConnectedStore(overrides: Partial<Record<string, (params: Record<string, unknown>) => Record<string, unknown>>> = {}) {
  const bridge = createBridge(overrides)
  ;(globalThis as Record<string, unknown>).localStorage = createMemoryStorage()
  ;(globalThis as Record<string, unknown>).window = winFor(bridge)
  const store = new Store()
  store.start(bridge)
  for (let i = 0; i < 40 && store.getSnapshot().connection !== 'online'; i += 1) await tick(4)
  await tick()
  return { store, bridge }
}

const sampleSnapshot = (overrides: Partial<Snapshot> = {}): Snapshot => ({
  ...new Store().getSnapshot(),
  connection: 'online', noWorkspace: false, cwd: '/workspace/xerxes', branch: 'main',
  currentId: 'sess-agy-full', currentTitle: 'Claude UI & ACP Discovery', sessionKey: 'desktop-test',
  model: 'claude-opus-4-6', models: [{ id: 'claude-opus-4-6', provider: 'Anthropic', label: 'Claude Opus 4.6' }],
  acpAgents: sampleAgents, acpBinding: null, acpConnecting: false, acpError: null,
  ...overrides,
})

afterEach(() => {
  if (originalWindow === undefined) delete (globalThis as Record<string, unknown>).window
  else (globalThis as Record<string, unknown>).window = originalWindow
  if (originalLocalStorage === undefined) delete (globalThis as Record<string, unknown>).localStorage
  else (globalThis as Record<string, unknown>).localStorage = originalLocalStorage
})

describe('Part 1 — Claude Code Visual Language & Popover Polish', () => {
  test('CSS eliminates double-bordered embedded inputs, thick blue focus rings, and noisy blue active pills', () => {
    const rendererDir = join(import.meta.dir, '../src/desktop/renderer')
    const [vibesCss, layoutCss, appCss, atelierCss] = ['vibes.css', 'layout.css', 'app.css', 'atelier.css'].map(f => readFileSync(join(rendererDir, f), 'utf8'))
    expectMarkupContainsAll(vibesCss!, [
      ':not(#vibes):not(#embedded-input-reset)', '.acp-optpop__filter', '.modelpop .palette__in', '.rsec__search input',
      '.settings-search input', '.swarm-model-picker__filter', '.btw-model-pop__filter', '.findbar__in',
      '.side-question__input', '.acp-catalog__search input', '.acp-chip.is-external{border-color:transparent;background:transparent',
    ])
    expect(layoutCss).toContain('.acp-optpop__filter')
    expect(appCss).toMatch(/\.acp-chip\.is-external\s*\{[^}]*border-color:\s*transparent;[^}]*background:\s*transparent/)
    expect(appCss).toMatch(/\.acp-optpop__search\s*\{[^}]*height:\s*36px;[^}]*border-bottom:\s*1px solid var\(--x-hairline\)/)
    expect(appCss).toMatch(/\.acp-opt-row\.is-active\s*\{[^}]*background:\s*color-mix\(in srgb,\s*var\(--x-selected\)/)
    expectMarkupContainsAll(atelierCss!, [
      '.swarm-model-picker__search{display:flex;align-items:center;gap:8px;padding:0 12px;height:36px;border:0;border-bottom:1px solid var(--x-hairline)',
      '.btw-model-pop__search{display:flex;align-items:center;gap:8px;padding:0 12px;height:36px;border:0;border-bottom:1px solid var(--x-hairline)',
    ])
  })

  test('ACP popovers drop competing .modelpop & clunky headers, hide redundant slug IDs, and stay calm when connected', () => {
    const agySnap = sampleSnapshot({ acpBinding: fullAgyBinding })
    expect(render(createElement(AcpActiveBanner, { snap: agySnap }))).toBe('')

    const modelHtml = render(createElement(AcpModelPicker, { snap: agySnap, defaultOpen: true }))
    expect(modelHtml).not.toMatch(/["\s]modelpop["\s]/)
    expectNone(modelHtml, ['acp-optpop__head', '<span class="acp-opt-row__id">gemini-4-carbon</span>'])
    expectMarkupContainsAll(modelHtml, ['acp-optpop__search', 'Filter models…', 'Gemini 4 Carbon', 'title="gemini-4-carbon"', 'High-depth coding model'])
    expect(modelHtml).not.toMatch(HEX_COLOR_RE)

    const thinkingHtml = render(createElement(AcpThinkingPicker, { snap: agySnap, defaultOpen: true }))
    expect(thinkingHtml).not.toMatch(/["\s]modelpop["\s]/)
    expect(thinkingHtml).not.toContain('acp-optpop__head')
    expect(thinkingHtml).toContain('High')

    const modeHtml = render(createElement(AcpModePicker, { snap: agySnap, defaultOpen: true }))
    expect(modeHtml).not.toMatch(/["\s]modelpop["\s]/)
    expect(modeHtml).not.toContain('acp-optpop__head')
    expect(modeHtml).toContain('Planning')

    const runtimeHtml = render(createElement(AcpRuntimePicker, { snap: agySnap, defaultOpen: true }))
    expect(runtimeHtml).not.toMatch(/["\s]modelpop["\s]/)
    expectNone(runtimeHtml, ['acp-pop__head', 'acp-pop__foot', 'acp-row__transport', 'acp-row__dot', 'stdio JSON-RPC', 'xerxes-glyph-spin'])
    expectMarkupContainsAll(runtimeHtml, ['Antigravity', 'Antigravity CLI', 'Built-in runtime', 'Custom ACP…'])
  })

  test('Dynamic extra select & boolean configOptions render via AcpConfigOptionPicker in Desktop Shell and VS Code', async () => {
    const extras = extraAcpConfigOptions(fullAgyBinding)
    expect(extras.map(o => o.id)).toEqual(['sandbox_profile', 'web_grounding'])
    expect(extras[1]?.options.map(o => o.value)).toEqual(['true', 'false'])

    const agySnap = sampleSnapshot({ acpBinding: fullAgyBinding })
    const configHtml = render(createElement(AcpConfigOptionPicker, { snap: agySnap, option: extras[0]!, defaultOpen: true }))
    expectMarkupContainsAll(configHtml, ['Workspace write', 'Read only', 'Inspect workspace without writes'])
    expect(configHtml).not.toMatch(HEX_COLOR_RE)
    expectMarkupContainsAll(render(createElement(AcpExtraConfigPickers, { snap: agySnap })), ['Workspace write', 'On'])

    ;(globalThis as Record<string, unknown>).window = winFor(createBridge())
    expectMarkupContainsAll(render(createElement(Shell, { snap: agySnap })), ['composer__acp-config', 'Workspace write'])
    const vscodeHtml = render(createElement(VscodeChat, { snap: agySnap }))
    expectMarkupContainsAll(vscodeHtml, ['xv-pill--acp', 'Workspace write'])
    expect(vscodeHtml).not.toContain('Connected via')

    const { store, bridge } = await setupConnectedStore()
    await store.connectAcpAgent('antigravity')
    bridge.calls.length = 0
    expect(await store.setAcpConfigOption('sandbox_profile', 'read-only')).toBe(true)
    expect(bridge.calls.find(c => c.method === 'acp.set_config_option')?.params).toMatchObject({ config_id: 'sandbox_profile', value: 'read-only' })
  })
})

describe('Part 2 — Automatic ACP Skill & Runtime Feature Discovery + Strict Isolation', () => {
  test('resolveExternalAcpCatalog & parseAcpCatalogResult strip Xerxes native skills and preserve ACP capabilities', () => {
    const resolved = resolveExternalAcpCatalog(fullAgyBinding)
    expect(resolved.commands.map(c => c.name)).toEqual(['compact', 'goal', 'plan', 'swarm', 'boost'])
    expect(resolved.skills.map(s => s.name)).toEqual(['academic-cv-builder', 'run-workflow'])
    expect(resolved.skills.some(s => s.name.includes('immortals'))).toBe(false)

    const parsed = parseAcpCatalogResult({ ok: true, connected: true, binding: fullAgyBinding, commands: fullAgyBinding.available_commands, skills: fullAgyBinding.discovered_skills, capabilities: fullAgyBinding.capabilities, config_options: fullAgyBinding.config_options })
    expect(parsed?.connected).toBe(true)
    expect(parsed?.commands).toHaveLength(5)
    expect(parsed?.skills.map(s => s.name)).toEqual(['academic-cv-builder', 'run-workflow'])
    expect(parsed?.capabilities?.prompt.image).toBe(true)
    expect(parsed?.capabilities?.session.additional_directories).toBe(true)
  })

  test('store.loadAcpCatalog calls acp.catalog and falls back cleanly to snap.acpBinding on error', async () => {
    const { store, bridge } = await setupConnectedStore()
    await store.connectAcpAgent('antigravity')
    bridge.calls.length = 0
    const liveCatalog = await store.loadAcpCatalog()
    expect(bridge.calls.some(c => c.method === 'acp.catalog')).toBe(true)
    expect(liveCatalog.connected).toBe(true)
    expect(liveCatalog.skills.map(s => s.name)).toEqual(['academic-cv-builder', 'run-workflow'])
    expect(liveCatalog.commands.map(c => c.name)).toEqual(['compact', 'goal', 'plan', 'swarm', 'boost'])

    const fallbackSetup = await setupConnectedStore({ 'acp.catalog': () => { throw new Error('method not found') } })
    await fallbackSetup.store.connectAcpAgent('antigravity')
    const fallbackCatalog = await fallbackSetup.store.loadAcpCatalog()
    expect(fallbackCatalog.connected).toBe(true)
    expect(fallbackCatalog.skills.map(s => s.name)).toEqual(['academic-cv-builder', 'run-workflow'])
  })

  test('Strict `/` completion isolation & slash routing on external ACP — restores Xerxes immediately on disconnect', async () => {
    const nativeCompletions = [
      { value: '/goal', label: '/goal', meta: 'Manage Xerxes goal' }, { value: '/compact', label: '/compact', meta: 'Compact Xerxes session' },
      { value: '/immortals', label: '/immortals', meta: 'Launch Xerxes Immortals swarm' }, { value: '/swarm', label: '/swarm', meta: 'Native Xerxes swarm' },
      { value: '/provider', label: '/provider', meta: 'Switch Xerxes provider' }, { value: '/memory', label: '/memory', meta: 'Xerxes tiered memory' },
      { value: '/skills', label: '/skills', meta: 'Xerxes native skills' }, { value: '/acp', label: '/acp', meta: 'Manage external ACP runtime' },
      { value: '/new', label: '/new', meta: 'Start a fresh session' },
    ]
    const nativeSkillCompletions = [
      { value: '/skill immortals-coordinator', label: 'immortals-coordinator', meta: 'Native Xerxes skill' },
      { value: '/skill immortals-monitor', label: 'immortals-monitor', meta: 'Native Xerxes skill' },
    ]
    const acpSubs = ['status', 'catalog', 'model', 'mode', 'thinking', 'disconnect'].map(s => ({ value: `/acp ${s}`, label: `/acp ${s}`, meta: `ACP ${s}` }))

    const { store, bridge } = await setupConnectedStore({
      complete: params => {
        const text = String(params.text ?? '')
        if (text.startsWith('/skill')) return { ok: true, completions: nativeSkillCompletions }
        if (/^\/acp\s/i.test(text)) {
          const sub = text.slice(5).trim().toLowerCase()
          return { ok: true, completions: acpSubs.filter(item => !sub || item.value.toLowerCase().includes(sub)) }
        }
        return { ok: true, completions: nativeCompletions }
      },
    })

    await store.connectAcpAgent('antigravity')
    const acpHints = await store.completeText('/')
    const values = acpHints.map(h => h.value)
    for (const v of ['/compact', '/goal', '/plan', '/swarm', '/boost', '/academic-cv-builder', '/run-workflow', '/acp']) expect(values).toContain(v)
    expect(acpHints.find(h => h.value === '/acp')?.badge).toBe('Host')
    expect(acpHints.find(h => h.value === '/academic-cv-builder')?.badge).toBe('Workspace')
    expect(acpHints.find(h => h.value === '/run-workflow')?.badge).toBe('Antigravity')
    for (const forbidden of ['/immortals', '/provider', '/memory', '/skills', '/skill', '/reflect', '/hooks']) expect(values).not.toContain(forbidden)
    expect(values.some(v => v.includes('immortals'))).toBe(false)

    const acpSkillHints = await store.completeText('/skill ')
    expect(acpSkillHints.map(h => h.value)).toEqual(['/academic-cv-builder', '/run-workflow'])
    expect(acpSkillHints.some(h => h.label.includes('immortals'))).toBe(false)
    expect((await store.completeText('/new')).find(h => h.value === '/new')?.badge).toBe('Host')

    const acpSubHints = await store.completeText('/acp ')
    expect(acpSubHints.map(h => h.value)).toEqual(['/acp status', '/acp catalog', '/acp model', '/acp mode', '/acp thinking', '/acp disconnect'])
    expect(acpSubHints.every(h => h.badge === 'Host')).toBe(true)
    expect((await store.completeText('/acp cat')).map(h => h.value)).toEqual(['/acp catalog'])
    expect(await store.completeText('/provider ')).toEqual([])

    for (const cmd of ['/compact', '/goal build app', '/swarm fix tests', '/plan refactor auth', '/academic-cv-builder update publications', '/run-workflow analyze']) {
      expect(shouldForwardSlashToAcp(cmd, fullAgyBinding)).toBe(true)
    }
    expect(shouldForwardSlashToAcp('/acp status', fullAgyBinding)).toBe(false)

    for (const cmd of ['/compact', '/swarm audit files', '/academic-cv-builder draft CV']) {
      bridge.calls.length = 0
      expect(await store.submit(cmd)).toBe(true)
      expect(bridge.calls.some(c => c.method === 'turn.submit')).toBe(true)
      expect(bridge.calls.some(c => c.method === 'slash')).toBe(false)
      expect(bridge.calls.some(c => c.method === 'swarm.activate')).toBe(false)
      bridge.push('turn_end', { session_id: store.getSnapshot().currentId })
    }

    bridge.calls.length = 0
    await store.submit('/acp status')
    expect(bridge.calls.some(c => c.method === 'slash')).toBe(true)
    expect(bridge.calls.some(c => c.method === 'turn.submit')).toBe(false)

    expect(await store.disconnectAcpAgent()).toBe(true)
    const restoredValues = (await store.completeText('/')).map(h => h.value)
    for (const v of ['/immortals', '/provider', '/skills']) expect(restoredValues).toContain(v)
    expect((await store.completeText('/skill ')).map(h => h.label)).toContain('immortals-coordinator')
  })

  test('Customize page swaps to runtime-aware AcpCustomizePanel with zero Xerxes native skills, and restores on disconnect', () => {
    ;(globalThis as Record<string, unknown>).window = winFor(createBridge())
    const agySnap = sampleSnapshot({ acpBinding: fullAgyBinding })

    const acpCustomizeHtml = render(createElement(AcpCustomizePanel, { snap: agySnap, binding: fullAgyBinding }))
    expectMarkupContainsAll(acpCustomizeHtml, ['Customize', 'Antigravity', '1.5.14', 'Switch to Xerxes', 'Skills', 'Commands', 'Capabilities', 'academic-cv-builder', 'run-workflow', 'Use in chat'])
    expectNone(acpCustomizeHtml, ['immortals-coordinator', 'Trust all', 'Learned'])
    expect(acpCustomizeHtml).not.toMatch(HEX_COLOR_RE)

    const commandsHtml = render(createElement(AcpCustomizePanel, { snap: agySnap, binding: fullAgyBinding, initialTab: 'commands' }))
    expectMarkupContainsAll(commandsHtml, ['/compact', '/boost', 'Use in chat'])
    expect(commandsHtml).not.toMatch(HEX_COLOR_RE)

    const capsHtml = render(createElement(AcpCustomizePanel, { snap: agySnap, binding: fullAgyBinding, initialTab: 'capabilities' }))
    expectMarkupContainsAll(capsHtml, ['Prompt capabilities', 'Images', 'Embedded context', 'Google Sign-In', 'Sandbox'])
    expect(capsHtml).not.toMatch(HEX_COLOR_RE)

    const acpPageHtml = render(createElement(DesktopPage, { snap: agySnap, panel: 'extensions', onClose: noop }))
    expectMarkupContainsAll(acpPageHtml, ['acp-customize-page', 'academic-cv-builder'])
    expectNone(acpPageHtml, ['catalog-page', 'immortals-coordinator', 'Trust all'])

    const nativePageHtml = render(createElement(DesktopPage, { snap: sampleSnapshot({ acpBinding: null }), panel: 'extensions', onClose: noop }))
    expectMarkupContainsAll(nativePageHtml, ['catalog-page', '>Skills<', '>Tools<', '>Plugins<', '>Learned<', 'MCP servers', 'Featured connectors', '>Linear<', 'Search plugins'])
    expectNone(acpPageHtml, ['plugins-library', 'Featured connectors'])
    expect(nativePageHtml).not.toContain('acp-customize-page')
  })

  test('Capability-gated attach, Right Rail Environment section, and Xerxes-native chrome isolation (Immortals & Learned)', () => {
    ;(globalThis as Record<string, unknown>).window = winFor(createBridge())
    const noImageBinding: AcpSessionBinding = { ...fullAgyBinding, capabilities: { ...fullAgyBinding.capabilities!, prompt: { image: false, audio: false, embedded_context: true } } }
    expectMarkupContainsAll(render(createElement(Shell, { snap: sampleSnapshot({ acpBinding: noImageBinding }) })), ['data-images-supported="false"', 'does not support image attachments'])
    const imgShellHtml = render(createElement(Shell, { snap: sampleSnapshot({ acpBinding: fullAgyBinding }) }))
    expect(imgShellHtml).toContain('data-images-supported="true"')
    expect(imgShellHtml).not.toContain('aria-label="Open Immortals"')

    const sampleReflection: ReflectionNotice = { id: 'refl-1', kind: 'skill', target: 'code-review', rationale: 'Drafted a new lesson', evidence_count: 2 }
    const agySnapWithLearned = sampleSnapshot({ acpBinding: fullAgyBinding, learningCounts: { pending_proposals: 2, pending_lessons: 1 } })
    expect(render(createElement(LearnedBadge, { snap: agySnapWithLearned }))).toBe('')
    expect(render(createElement(ReflectionCard, { snap: agySnapWithLearned, reflection: sampleReflection }))).toBe('')
    const nativeSnapWithLearned = sampleSnapshot({ acpBinding: null, learningCounts: { pending_proposals: 2, pending_lessons: 1 } })
    expect(render(createElement(LearnedBadge, { snap: nativeSnapWithLearned }))).toContain('3')
    expect(render(createElement(ReflectionCard, { snap: nativeSnapWithLearned, reflection: sampleReflection }))).toContain('code-review')

    expect(render(createElement(RailAddMenu, { onPick: noop, hideSwarm: true, defaultOpen: true }))).not.toContain('Immortals')
    expect(render(createElement(RailAddMenu, { onPick: noop, hideSwarm: false, defaultOpen: true }))).toContain('Immortals')

    const railHtml = render(createElement(Shell, { snap: sampleSnapshot({ acpBinding: fullAgyBinding, railOpen: true, railTab: 'activity' }) }))
    expectMarkupContainsAll(railHtml, ['railcard--environment', 'Environment', 'Antigravity', '1.5.14', '2 skills · 5 commands', 'Images', 'Context', 'Resume', 'Load', 'MCP'])
    expect(railHtml).not.toContain('rail-env__cap">Audio<')
    expect(railHtml).not.toMatch(HEX_COLOR_RE)
  })

  test('ACP elicitation/create multi_select & single-select questions parse in Store and render checkbox/radio controls in QuestionCard', async () => {
    const { store, bridge } = await setupConnectedStore()
    bridge.push('question_request', {
      id: 'q-req-1', tool_call_id: 'tc-ask-1',
      questions: [
        { id: 'q1', question: 'Favorite color?', options: ['(Recommended) Blue', 'Green'], allow_free_form: true },
        { id: 'q2', question: 'Which agents should get custom artwork?', options: ['Core roster: Xerxes, Coder, Reviewer', 'Immortals sprites', 'MCP helpers'], allow_free_form: true, multi_select: true },
      ],
    })
    const q = store.getSnapshot().question
    expect(q?.requestId).toBe('q-req-1')
    expect(q?.items).toHaveLength(2)
    expect(q?.items[0]?.multiSelect).toBeUndefined()
    expect(q?.items[1]?.multiSelect).toBe(true)

    expect(toggleQuestionOption(['(Recommended) Blue'], 'Green', false)).toEqual(['Green'])
    expect(toggleQuestionOption(['Core roster: Xerxes, Coder, Reviewer'], 'Immortals sprites', true)).toEqual(['Core roster: Xerxes, Coder, Reviewer', 'Immortals sprites'])
    expect(toggleQuestionOption(['Core roster: Xerxes, Coder, Reviewer', 'Immortals sprites'], 'Immortals sprites', true)).toEqual(['Core roster: Xerxes, Coder, Reviewer'])
    expect(formatQuestionAnswers(q!.items, { q1: ['(Recommended) Blue'], q2: ['Core roster: Xerxes, Coder, Reviewer', 'Immortals sprites'] }, { q2: 'Custom mascot' })).toEqual({
      q1: '(Recommended) Blue', q2: 'Core roster: Xerxes, Coder, Reviewer\nImmortals sprites\nCustom mascot',
    })

    const qHtmlStep1 = render(createElement(Shell, { snap: sampleSnapshot({ question: q! }) }))
    expectMarkupContainsAll(qHtmlStep1, ['Question 1 of 2', 'role="radiogroup"', 'role="radio"'])
    expect(qHtmlStep1).not.toContain('Immortals sprites')
    expect(qHtmlStep1).not.toMatch(HEX_COLOR_RE)

    const qHtmlStep2 = render(createElement(QuestionCard, { question: q!, plan: null, initialIndex: 1 }))
    expectMarkupContainsAll(qHtmlStep2, ['Question 2 of 2', 'role="group"', 'role="checkbox"', 'Select all that apply'])
    expect(qHtmlStep2).not.toMatch(HEX_COLOR_RE)
  })

  test('AcpCustomizePanel exposes official agy acp launch options, parses launch metadata, forwards flags on connect, and ArtifactsSection renders read-only brain images', async () => {
    const parsed = parseAcpSessionBinding({ ...fullAgyBinding, additional_directories: ['/workspace/shared', '/workspace/docs'], sandbox: true, agent_override: 'architect', mcp_server_names: ['playwright', 'github'] })
    expect(parsed?.additional_directories).toEqual(['/workspace/shared', '/workspace/docs'])
    expect(parsed?.sandbox).toBe(true)
    expect(parsed?.agent_override).toBe('architect')
    expect(parsed?.mcp_server_names).toEqual(['playwright', 'github'])

    const capsHtml = render(createElement(AcpCustomizePanel, { snap: sampleSnapshot({ acpBinding: parsed }), binding: parsed!, initialTab: 'capabilities' }))
    expectMarkupContainsAll(capsHtml, ['Launch options', 'Terminal sandbox', 'aria-checked="true"', '/workspace/shared', '/workspace/docs', 'Agent override', 'value="architect"', 'Apply &amp; reconnect', '2 passed through (playwright, github)', 'agy plugin'])
    expect(capsHtml).not.toMatch(HEX_COLOR_RE)

    const { store, bridge } = await setupConnectedStore()
    await store.connectAcpAgent('antigravity', undefined, { modeId: 'turbo', resumeSessionId: 'agy-ext-42', additionalDirectories: ['/workspace/shared'], sandbox: true, agent: 'architect' })
    expect(bridge.calls.find(c => c.method === 'acp.connect')?.params).toMatchObject({ agent_id: 'antigravity', mode_id: 'turbo', resume_session_id: 'agy-ext-42', additional_directories: ['/workspace/shared'], sandbox: true, agent: 'architect' })

    const pngDataUrl = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII='
    const artHtml = render(createElement(ArtifactsSection, { sessionKey: 's1', online: true, initialDocument: { row: { id: 'agy:hero_render.png', title: 'Hero Render', kind: 'image', size: 68, createdAt: '2026-11-25T00:00:00Z', updatedAt: '2026-11-25T00:00:00Z', pinned: false, version: 1 }, content: pngDataUrl } }))
    expectMarkupContainsAll(artHtml, ['rsec__image-stage', 'Hero Render', 'Image', pngDataUrl])
    expectNone(artHtml, ['aria-label="Edit artifact"', 'aria-label="Copy artifact"'])

    const authBannerHtml = render(createElement(AcpActiveBanner, { snap: sampleSnapshot({ acpError: 'Antigravity is not signed in. Click Login with Antigravity (or run `agy acp --login`), then retry.', acpAuthRequired: true }) }))
    expect(authBannerHtml).toContain('Login with Antigravity')
    expectNone(authBannerHtml, ['Transfer from this Mac', 'Transfer Google Cloud ADC'])

    expect((await store.startAcpLogin('antigravity')).phase).toBeDefined()
    await store.submitAcpLoginCode('login-1', '4/0A-code')
    await store.cancelAcpLogin('login-1')
    expect(bridge.calls.filter(c => c.method === 'acp.login').map(c => c.params.action)).toEqual(['start', 'submit', 'cancel'])
  })
})
