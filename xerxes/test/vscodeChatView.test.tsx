// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { composerImages } from '../src/desktop/renderer/App.js'
import { CommandPalette, SettingsModal } from '../src/desktop/renderer/Overlays.js'
import type { Snapshot } from '../src/desktop/renderer/store.js'
import { historyRows, navigateInVscode, VscodeChat } from '../src/vscode/ui/VscodeApp.js'
import { expectMarkupContainsAll, makeSessionRow } from './support/desktopHarness.js'

const snapshot = (o: Partial<Snapshot> = {}): Snapshot => ({
  connection: 'online', cwd: '/repo', model: 'kimi', currentAgentPreset: 'default', agentPresets: [], models: [],
  reasoningLevels: [], contextTokens: null, contextMax: null, ttftMs: null, tokensPerSecond: null, llmDurationMs: 0,
  llmSteps: 0, toolDurationMs: 0, toolSteps: 0, inputTokens: 0, outputTokens: 0, metricPhase: null, metricPhaseStartedAt: null,
  cacheHitRate: null, sessions: [], live: [], fleet: [], skillSuggestions: [], creatorTrace: [], backgroundJobs: [],
  currentId: '', currentTitle: '', sessionKey: '', branch: '', daemonWarning: null, costUsd: null, mcpStatus: {}, goal: '',
  approval: null, question: null, interactionHidden: false, planMode: false, turnActive: false, turnFailed: false,
  turnSeconds: 0, blocks: [], error: null, tab: 'activity', turnCount: 0, queue: [], changes: [], plan: null, log: [],
  failed: null, settingsOpen: false, settingsTab: 'general', paletteOpen: false, commands: [], pickerOpen: false,
  wsMenuOpen: false, sessionMenu: null, streamThinking: true, taskModalOpen: false, providers: [], providerModels: {},
  providerModelLoading: [], providerModelWarnings: {}, providerTypes: [], permissionMode: '', snippets: {},
  runMode: null, runModeKnown: true, runModeSaving: false, featuredModels: [], heldMessages: [], unfinishedLocal: null, pickerTab: null, localSetup: { status: null, job: null, then: null, last: null, error: '', loading: false }, ...o,
})
const renderChat = (o?: Partial<Snapshot>, extra?: { initialSheet?: 'artifacts' }) =>
  renderToStaticMarkup(createElement(VscodeChat, { snap: snapshot(o), ...extra }))
const renderSettings = (o?: Partial<Snapshot>) => renderToStaticMarkup(createElement(SettingsModal, { snap: snapshot({ settingsOpen: true, ...o }) }))
const setDoc = (dataset: Record<string, string>, attrs?: Record<string, string>) => {
  const map = attrs ?? Object.fromEntries(Object.entries(dataset).map(([k, v]) => [`data-${k.replace(/[A-Z]/g, c => `-${c.toLowerCase()}`)}`, v]))
  ;(globalThis as { document?: unknown }).document = { documentElement: { dataset, getAttribute: (n: string) => map[n] ?? null } }
}
const notContainsAll = (html: string, items: readonly string[]) => { for (const s of items) expect(html).not.toContain(s) }
const readRel = (rel: string) => readFileSync(join(import.meta.dir, rel), 'utf8')

const realWindow = globalThis.window, realDocument = globalThis.document
afterEach(() => {
  ;(globalThis as { window?: unknown }).window = realWindow
  ;(globalThis as { document?: unknown }).document = realDocument
})

test('renders one conversation column with a history title, not the desktop sidebar or rails', () => {
  const html = renderChat({ currentId: 's1', currentTitle: 'Fix the parser', changes: [{ path: 'a.ts', adds: 3, dels: 1 }] as unknown as Snapshot['changes'] })
  expectMarkupContainsAll(html, ['class="app atelier xv"', 'Fix the parser', 'aria-label="Message"', '+3'])
  notContainsAll(html, ['session-sidebar', 'desktop-rail'])
})

test('an older shared runtime is visible, with what its update waits for and a restart', () => {
  const waiting = renderChat({
    daemonWarning: 'Daemon is older than the app — restart it.', runtimeUpdate: 'waiting',
    runtimeUpdateMessage: 'Update queued. It will install automatically when all running work finishes.', runtimeBlockers: ['Work in “Fix the parser”'],
  })
  expectMarkupContainsAll(waiting, ['class="xv-runtime"', 'Update queued.', 'Waiting for: Work in “Fix the parser”', 'Restart now'])
  const newer = renderChat({ daemonWarning: 'The app is older than the daemon — update and restart Xerxes.' })
  expect(newer).toContain('Update the extension')
  expect(newer).not.toContain('Restart now')
  expect(renderChat({ daemonWarning: null })).not.toContain('xv-runtime')
})

test('in VS Code, settings is one page of providers, agent intelligence and approvals with no section tabs', () => {
  setDoc({ host: 'vscode' })
  const html = renderSettings()
  expectMarkupContainsAll(html, ['modal--single', 'Models', 'Permissions'])
  expect(html.indexOf('Agent intelligence')).toBeGreaterThan(html.indexOf('Models'))
  expect(html.indexOf('Agent intelligence')).toBeLessThan(html.lastIndexOf('Permissions'))
  notContainsAll(html, ['mtab', 'Channels', 'Language servers'])
})

test('Desktop permissions show Plan first separately from the saved Accept all selection', () => {
  const render = (planMode: boolean) => renderSettings({ settingsTab: 'permissions', permissionMode: 'accept-all', planMode })
  expectMarkupContainsAll(render(true), ['Effective policy: Plan first', 'Accept all does not override Plan first'])
  expect(render(false)).not.toContain('Effective policy: Plan first')
})

test('Desktop and VS Code offer the same two styles, and a saved Shading opens as Vibes', () => {
  const radios = (html: string) => [...html.matchAll(/<button[^>]*role="radio"[^>]*>(Vibes|Neo|Classic|Shading)<\/button>/g)].map(m => m[1])
  ;(globalThis as { document?: unknown }).document = undefined
  expect(radios(renderSettings())).toEqual(['Vibes', 'Neo'])
  setDoc({ host: 'vscode', styleChoice: 'shading' })
  const vscode = renderSettings()
  expect(radios(vscode)).toEqual(['Vibes', 'Neo'])
  expect(vscode).toMatch(/<button[^>]*aria-checked="true"[^>]*>Vibes<\/button>/)
})

test('Vibes Settings offers real backgrounds, off by default', () => {
  setDoc({}, { 'data-style': 'vibes' })
  const html = renderSettings()
  notContainsAll(html, ['never shows a background', 'colours only'])
  expectMarkupContainsAll(html, ['own solid surfaces', 'Artwork'])
})

test('a folder without VS Code open asks to open one instead of showing a conversation', () => {
  const html = renderChat({ noWorkspace: true })
  expect(html).toContain('Open Folder')
  expect(html).not.toContain('aria-label="Message"')
})

test('links go to VS Code: editor, diff, Source Control and the file quick pick; the rest open as sheets', async () => {
  const calls: string[] = [], events: string[] = [], sheets: Array<string | null> = []
  ;(globalThis as { window?: unknown }).window = { dispatchEvent: (e: CustomEvent<string>) => { events.push(`${e.type}:${e.detail}`); return true } }
  const bridge = {
    openInEditor: async (p: string) => { calls.push(`open:${p}`); return true },
    openDiff: async (p: string) => { calls.push(`diff:${p}`); return true },
    pickFiles: async () => { calls.push('pick'); return ['src/a.ts', 'docs/b c.md'] },
    showSourceControl: async () => { calls.push('scm'); return true },
  }
  for (const [k, p] of [['files', 'src/a.ts'], ['review', 'src/a.ts'], ['review'], ['files'], ['agents'], [null]] as const) {
    await navigateInVscode(bridge, s => sheets.push(s), k as never, p)
  }
  expect(calls).toEqual(['open:src/a.ts', 'diff:src/a.ts', 'scm', 'pick'])
  expect(events).toEqual(['xerxes:add-context:@"src/a.ts" @"docs/b c.md"'])
  expect(sheets).toEqual(['agents', null])
})

test('a cancelled file pick adds nothing to the message', async () => {
  const events: unknown[] = []
  ;(globalThis as { window?: unknown }).window = { dispatchEvent: (e: unknown) => { events.push(e); return true } }
  await navigateInVscode({ pickFiles: async () => [] }, () => {}, 'files')
  expect(events).toEqual([])
})

test('history lists main tasks in this folder, the open one included, newest first, filtered by title', () => {
  const snap = snapshot({
    currentId: 'open', currentTitle: 'Open task', cwd: '/repo',
    sessions: [
      makeSessionRow({ id: 'old', title: 'Old parser work', age: '1d', activeAt: 1_000 }),
      makeSessionRow({ id: 'new', title: 'New lexer work', age: '1d', activeAt: 3_000 }),
      makeSessionRow({ id: 'elsewhere', cwd: '/other', age: '1d', activeAt: 4_000 }),
      makeSessionRow({ id: 'child', kind: 'subagent', age: '1d', activeAt: 5_000 }),
      makeSessionRow({ id: 'open', title: 'stale title', age: '1d', activeAt: 2_000 }),
    ],
  })
  expect(historyRows(snap, '').map(e => e.id)).toEqual(['new', 'open', 'old'])
  expect(historyRows(snap, '').find(e => e.id === 'open')?.title).toBe('Open task')
  expect(historyRows(snap, 'PARSER').map(e => e.id)).toEqual(['old'])
})

test('a pasted screenshot becomes base64 for the runtime, and other files are ignored', async () => {
  const images = await composerImages([new File([new Uint8Array([0x89, 0x50, 0x4e, 0x47])], 'shot.png', { type: 'image/png' }), new File(['hello'], 'notes.txt', { type: 'text/plain' })])
  expect(images).toHaveLength(1)
  expect(images[0]).toMatchObject({ mediaType: 'image/png', data: 'iVBORw==', name: 'shot.png' })
})

test('an attached image shows whole above the message bubble, not inside it', () => {
  const png = 'data:image/png;base64,iVBORw0KGgo='
  const html = renderChat({ blocks: [{ kind: 'user', id: 1, text: 'trash tbh', images: [png] }] as unknown as Snapshot['blocks'] })
  const image = html.indexOf('class="msg__images"'), bubble = html.indexOf('class="msg msg--user"')
  expect(image).toBeGreaterThan(-1)
  expect(bubble).toBeGreaterThan(image)
  expect(html.slice(bubble, html.indexOf('</div></div>', bubble))).not.toContain('<img')
  expect(html.slice(bubble)).not.toContain(png)
})

test('VS Code settings wraps sections in classed containers immune to layout.css div:not([class]) flex rule', () => {
  setDoc({ host: 'vscode', style: 'vibes' })
  const html = renderSettings({ settingsTab: 'intelligence' })
  expect(html).not.toMatch(/<div\s+data-settings-section=/)
  expectMarkupContainsAll(html, [
    'class="xv-settings-body"', 'class="xv-settings-section" data-settings-section="general"',
    'class="xv-settings-section" data-settings-section="models"', 'class="xv-settings-section" data-settings-section="intelligence"',
    'class="xv-settings-section" data-settings-section="permissions"', 'class="rowlist settings-group"',
    'class="xv-settings-jump"', 'class="settings-topbar__close"', 'aria-current="location">Intelligence</button>',
  ])
})

test('VS Code Vibes composer uses Desktop unified toolbar with T3ModelPicker and compact Ask-aside icon (no Dictation)', () => {
  setDoc({ host: 'vscode', style: 'vibes' })
  const html = renderChat({ currentId: 's1', currentTitle: 'Check composer', model: 'gpt-6.2-astra' })
  expectMarkupContainsAll(html, ['t3-composer-toolbar', 't3-model-trigger', 'composer__aside-icon'])
  notContainsAll(html, ['aria-label="Dictate"', 'dictation__btn'])
})

test('VS Code command palette hides Desktop-only layout and integration actions', () => {
  setDoc({ host: 'vscode', style: 'vibes' })
  const html = renderToStaticMarkup(createElement(CommandPalette, { snap: snapshot({ paletteOpen: true }) }))
  expectMarkupContainsAll(html, ['Agent intelligence settings', 'Models &amp; Providers settings', 'Use the light theme', 'Use the dark theme', 'Permissions settings', 'Artifacts', 'Subagents', 'Immortals Board', 'Skills &amp; tools', 'Scheduled jobs'])
  notContainsAll(html, ['Follow the system theme', 'Toggle bottom terminal drawer', 'Toggle right panel', 'Channels settings', 'Terminals settings', 'Toggle thread details card', 'Switch sidebar to Inbox'])
})

test('vscode.css preserves narrow-pane layout, unified Vibes/Neo composer, and responsive Settings rules', () => {
  expectMarkupContainsAll(readRel('../src/vscode/ui/vscode.css'), [
    '.composer-wrap>.composer-dock>.composer{display:flex;flex-direction:row;flex-wrap:nowrap;',
    '.composer__input{flex:1 1 auto;width:auto;min-width:0;',
    '.composer__input:is(:focus,:focus-visible){outline:none !important}',
    "data-host='vscode'][data-style='vibes']:not([data-high-contrast]):not(#vscode-host):not(#vscode-layer) .atelier.xv .composer-wrap:not(.agent-dock){",
    'grid-template-columns:minmax(0,1fr) auto;',
    ".composer-wrap:not(.agent-dock)>.composer-dock>.composer::before{content:'❯';grid-column:auto;grid-row:auto;",
    '.welcome__logo--compact{width:38px;height:38px;border-radius:10px;overflow:hidden;',
    '@container (max-width:560px){', '.xv-settings-jump{flex:none;display:flex;flex-wrap:wrap;',
    '@media (max-width:540px){', '.t3-mpop__cols{flex-direction:column;overflow-y:auto}', '.atelier.xv .setup-backdrop{position:fixed;inset:0;z-index:160;',
  ])
})

test('VS Code Neo and high contrast wrap the full-width image strip without collapsing the draft', () => {
  const scope = ":root[data-host='vscode']:is([data-style='neo'],[data-high-contrast]:not([data-style])):not(#vscode-host):not(#vscode-layer) .atelier.xv .composer-wrap:not(.agent-dock)>.composer-dock>.composer:has(>.composer__images)"
  const css = readRel('../src/vscode/ui/vscode.css')
  expect(css).toContain(`${scope}{flex-wrap:wrap}`)
  expect(css).toContain(`${scope}>.composer__input{flex-basis:0}`)
})

test('extension loads chat.js as a classic defer IIFE script (no CORS module-script trap) and Stream renders offline cleanly', () => {
  const extSrc = readRel('../src/vscode/extension.ts')
  expect(extSrc).toContain(`<script defer src="\${asset('chat.js')}"></script>`)
  expect(extSrc).not.toContain(`type="module" src="\${asset('chat.js')}"`)
  expect(readRel('../scripts/buildVscode.ts')).toContain("naming: 'chat.[ext]', target: 'browser', format: 'iife'")
  expect(renderChat({ connection: 'connecting' })).toContain('Connecting…')
  expect(renderChat({ connection: 'offline', error: 'Runtime stopped' })).toContain('Not connected')
})

test('VS Code Settings exposes full Appearance controls (Theme, text size, Sidebar layout, UI scale, density, Terminal font, and all 25 Colour themes)', () => {
  setDoc(
    { host: 'vscode', styleChoice: 'vibes', themeChoice: 'system', font: '13', uiScale: '100', sessionDensity: 'comfortable', paletteChoice: 'xerxes' },
    { 'data-host': 'vscode', 'data-style': 'vibes', 'data-style-choice': 'vibes', 'data-theme': 'dark', 'data-theme-choice': 'system', 'data-font': '13', 'data-ui-scale': '100', 'data-session-density': 'comfortable', 'data-palette-choice': 'xerxes' },
  )
  const html = renderSettings()
  expectMarkupContainsAll(html, ['Style', 'Theme', 'Interface text size', 'Sidebar layout', 'UI scale', 'Session list density', 'Terminal font', 'Glyph preview', 'Colour theme'])
  expectMarkupContainsAll(html, ['Vibes', 'Neo', 'System', 'Dark', 'Light', 'XS', 'S', 'M', 'L', 'XL', 'Projects', 'Inbox', '90%', '100%', '110%', '125%', '150%', '175%', 'Compact', 'Comfortable', 'Detailed'].map(l => `>${l}</button>`))
  expectMarkupContainsAll(html, ['Xerxes', 'Paseo', 'Zinc', 'Obsidian', 'Rose', 'Grove', 'Ocean', 'Copper', 'Iris', 'Claude', 'Nous', 'GitHub', 'Catppuccin', 'Everforest', 'Solarized', 'Nous Alt', 'Midnight', 'Ember', 'Mono', 'Slate', 'Cyberpunk', 'Toxic Forest', 'Electric Night', 'Afterglow', 'Mahogany'].map(t => `>${t}</span>`))
  expect(readRel('../src/vscode/ui/main.tsx')).toContain('installPerfPauseListeners(window, document)')
})

test('VS Code defaults to Vibes + System + S (12px) + Inbox + 100% + Comfortable + Xerxes (pure black) and uses a left-aligned workspace nav bar', () => {
  expectMarkupContainsAll(readRel('../scripts/buildVscode.ts'), ["['artifacts', 'Artifacts']", "artifacts: '$(layers)'", "default: 'xerxes'", "default: '12'", "default: 'inbox'"])
  const chatHtml = renderChat({ currentId: 's1', currentTitle: 'Demo' })
  const headerHtml = chatHtml.slice(chatHtml.indexOf('<header'), chatHtml.indexOf('</header>'))
  notContainsAll(headerHtml, ['aria-label="Artifacts"', 'aria-label="Workspace panels"'])
  expectMarkupContainsAll(chatHtml, ['class="xv-nav"', 'aria-label="Artifacts"', 'aria-label="Activity"', 'aria-label="Workspace panels"'])
  expectMarkupContainsAll(renderChat({ currentId: 's1' }, { initialSheet: 'artifacts' }), ['class="xv-sheet-host"', 'aria-label="Artifacts"', 'class="studio-sheet"', 'class="artifacts-page__footer"'])
})
