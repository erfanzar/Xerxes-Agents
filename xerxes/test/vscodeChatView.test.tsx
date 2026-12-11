// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { CommandPalette, SettingsModal } from '../src/desktop/renderer/Overlays.js'
import type { Snapshot } from '../src/desktop/renderer/store.js'
import type { SessionRow } from '../src/desktop/renderer/types.js'
import { historyRows, navigateInVscode, VscodeChat } from '../src/vscode/ui/VscodeApp.js'
import { composerImages } from '../src/desktop/renderer/App.js'

/**
 * The VS Code chat view: one conversation column with VS Code's own homes
 * for files, diffs, Git and pickers, instead of the desktop window's
 * sidebar and rails.
 */

const snapshot = (overrides: Partial<Snapshot>): Snapshot => ({
  connection: 'online', cwd: '/repo', model: 'kimi', currentAgentPreset: 'default', agentPresets: [], models: [],
  reasoningLevels: [], contextTokens: null, contextMax: null, ttftMs: null, tokensPerSecond: null, llmDurationMs: 0,
  llmSteps: 0, toolDurationMs: 0, toolSteps: 0, inputTokens: 0, outputTokens: 0, metricPhase: null,
  metricPhaseStartedAt: null, cacheHitRate: null, sessions: [], live: [], fleet: [], skillSuggestions: [],
  creatorTrace: [], backgroundJobs: [], currentId: '', currentTitle: '', sessionKey: '', branch: '', daemonWarning: null,
  costUsd: null, mcpStatus: {}, goal: '', approval: null, question: null, interactionHidden: false, planMode: false,
  turnActive: false, turnFailed: false, turnSeconds: 0, blocks: [], error: null, tab: 'activity', turnCount: 0, queue: [],
  changes: [], plan: null, log: [], failed: null, settingsOpen: false, settingsTab: 'general', paletteOpen: false,
  commands: [], pickerOpen: false, wsMenuOpen: false, sessionMenu: null, streamThinking: true, taskModalOpen: false,
  providers: [], providerModels: {}, providerModelLoading: [], providerModelWarnings: {}, providerTypes: [],
  permissionMode: '', snippets: {},
  ...overrides,
})

const row = (id: string, overrides: Partial<SessionRow> = {}): SessionRow => ({
  id, key: id, title: id, status: 'idle', age: '1d', current: false, kind: 'main', turns: 1, messages: 2,
  cwd: '/repo', untitled: false, ...overrides,
})

const realWindow = globalThis.window
const realDocument = globalThis.document
afterEach(() => {
  ;(globalThis as { window?: unknown }).window = realWindow
  ;(globalThis as { document?: unknown }).document = realDocument
})

test('renders one conversation column with a history title, not the desktop sidebar or rails', () => {
  const html = renderToStaticMarkup(createElement(VscodeChat, { snap: snapshot({
    currentId: 's1', currentTitle: 'Fix the parser', changes: [{ path: 'a.ts', adds: 3, dels: 1 }] as unknown as Snapshot['changes'],
  }) }))
  expect(html).toContain('class="app atelier xv"')
  expect(html).toContain('Fix the parser')
  expect(html).toContain('aria-label="Message"')
  expect(html).toContain('+3')
  expect(html).not.toContain('session-sidebar')
  expect(html).not.toContain('desktop-rail')
})

test('an older shared runtime is visible, with what its update waits for and a restart', () => {
  // The runtime is shared, so a reloaded window reconnects to the one an older
  // install launched. An update that waited on running work was invisible here,
  // and every fix in the new extension silently never ran.
  const waiting = renderToStaticMarkup(createElement(VscodeChat, { snap: snapshot({
    connection: 'online', daemonWarning: 'Daemon is older than the app — restart it.',
    runtimeUpdate: 'waiting', runtimeUpdateMessage: 'Update queued. It will install automatically when all running work finishes.',
    runtimeBlockers: ['Work in “Fix the parser”'],
  }) }))
  expect(waiting).toContain('class="xv-runtime"')
  expect(waiting).toContain('Update queued.')
  expect(waiting).toContain('Waiting for: Work in “Fix the parser”')
  expect(waiting).toContain('Restart now')

  const newer = renderToStaticMarkup(createElement(VscodeChat, { snap: snapshot({
    connection: 'online', daemonWarning: 'The app is older than the daemon — update and restart Xerxes.',
  }) }))
  expect(newer).toContain('Update the extension')
  expect(newer).not.toContain('Restart now')

  const current = renderToStaticMarkup(createElement(VscodeChat, { snap: snapshot({ connection: 'online', daemonWarning: null }) }))
  expect(current).not.toContain('xv-runtime')
})

test('in VS Code, settings is one page of providers, agent intelligence and approvals with no section tabs', () => {
  ;(globalThis as { document?: unknown }).document = { documentElement: { dataset: { host: 'vscode' } } }
  const html = renderToStaticMarkup(createElement(SettingsModal, { snap: snapshot({ settingsOpen: true }) }))
  expect(html).toContain('modal--single')
  expect(html).toContain('Models')
  expect(html).toContain('Permissions')
  expect(html.indexOf('Agent intelligence')).toBeGreaterThan(html.indexOf('Models'))
  expect(html.indexOf('Agent intelligence')).toBeLessThan(html.lastIndexOf('Permissions'))
  expect(html).not.toContain('mtab')
  expect(html).not.toContain('Channels')
  expect(html).not.toContain('Language servers')
})

test('Desktop permissions show Plan first separately from the saved Accept all selection', () => {
  const render = (planMode: boolean) => renderToStaticMarkup(createElement(SettingsModal, { snap: snapshot({
    settingsOpen: true, settingsTab: 'permissions', permissionMode: 'accept-all', planMode,
  }) }))
  expect(render(true)).toContain('Effective policy: Plan first')
  expect(render(true)).toContain('Accept all does not override Plan first')
  expect(render(false)).not.toContain('Effective policy: Plan first')
})

test('Desktop and VS Code offer the same two styles, and a saved Shading opens as Vibes', () => {
  const snap = snapshot({ settingsOpen: true })
  const radios = (html: string) => [...html.matchAll(/<button[^>]*role="radio"[^>]*>(Vibes|Neo|Classic|Shading)<\/button>/g)].map(match => match[1])
  ;(globalThis as { document?: unknown }).document = undefined
  const desktop = renderToStaticMarkup(createElement(SettingsModal, { snap }))
  expect(radios(desktop)).toEqual(['Vibes', 'Neo'])

  ;(globalThis as { document?: unknown }).document = { documentElement: { dataset: { host: 'vscode', styleChoice: 'shading' } } }
  const vscode = renderToStaticMarkup(createElement(SettingsModal, { snap }))
  expect(radios(vscode)).toEqual(['Vibes', 'Neo'])
  expect(vscode).toMatch(/<button[^>]*aria-checked="true"[^>]*>Vibes<\/button>/)
})

test('Vibes Settings offers real backgrounds, off by default', () => {
  ;(globalThis as { document?: unknown }).document = {
    documentElement: { dataset: {}, getAttribute: (name: string) => name === 'data-style' ? 'vibes' : null },
  }
  const html = renderToStaticMarkup(createElement(SettingsModal, { snap: snapshot({ settingsOpen: true }) }))
  expect(html).not.toContain('never shows a background')
  expect(html).not.toContain('colours only')
  expect(html).toContain('own solid surfaces')
  expect(html).toContain('Artwork')
})

test('a folder without VS Code open asks to open one instead of showing a conversation', () => {
  const html = renderToStaticMarkup(createElement(VscodeChat, { snap: snapshot({ noWorkspace: true }) }))
  expect(html).toContain('Open Folder')
  expect(html).not.toContain('aria-label="Message"')
})

test('links go to VS Code: editor, diff, Source Control and the file quick pick; the rest open as sheets', async () => {
  const calls: string[] = []
  const events: string[] = []
  ;(globalThis as { window?: unknown }).window = { dispatchEvent: (event: CustomEvent<string>) => { events.push(`${event.type}:${event.detail}`); return true } }
  const bridge = {
    openInEditor: async (path: string) => { calls.push(`open:${path}`); return true },
    openDiff: async (path: string) => { calls.push(`diff:${path}`); return true },
    pickFiles: async () => { calls.push('pick'); return ['src/a.ts', 'docs/b c.md'] },
    showSourceControl: async () => { calls.push('scm'); return true },
  }
  const sheets: Array<string | null> = []
  const open = (sheet: string | null) => { sheets.push(sheet) }
  await navigateInVscode(bridge, open, 'files', 'src/a.ts')
  await navigateInVscode(bridge, open, 'review', 'src/a.ts')
  await navigateInVscode(bridge, open, 'review')
  await navigateInVscode(bridge, open, 'files')
  await navigateInVscode(bridge, open, 'agents')
  await navigateInVscode(bridge, open, null)
  expect(calls).toEqual(['open:src/a.ts', 'diff:src/a.ts', 'scm', 'pick'])
  expect(events).toEqual(['xerxes:add-context:@"src/a.ts" @"docs/b c.md"'])
  expect(sheets).toEqual(['agents', null])
})

test('a cancelled file pick adds nothing to the message', async () => {
  const events: unknown[] = []
  ;(globalThis as { window?: unknown }).window = { dispatchEvent: (event: unknown) => { events.push(event); return true } }
  await navigateInVscode({ pickFiles: async () => [] }, () => {}, 'files')
  expect(events).toEqual([])
})

test('history lists main tasks in this folder, the open one included, newest first, filtered by title', () => {
  const snap = snapshot({
    currentId: 'open', currentTitle: 'Open task', cwd: '/repo',
    sessions: [
      row('old', { title: 'Old parser work', activeAt: 1_000 }),
      row('new', { title: 'New lexer work', activeAt: 3_000 }),
      row('elsewhere', { cwd: '/other', activeAt: 4_000 }),
      row('child', { kind: 'subagent', activeAt: 5_000 }),
      row('open', { title: 'stale title', activeAt: 2_000 }),
    ],
  })
  expect(historyRows(snap, '').map(entry => entry.id)).toEqual(['new', 'open', 'old'])
  expect(historyRows(snap, '').find(entry => entry.id === 'open')?.title).toBe('Open task')
  expect(historyRows(snap, 'PARSER').map(entry => entry.id)).toEqual(['old'])
})

test('a pasted screenshot becomes base64 for the runtime, and other files are ignored', async () => {
  const png = new File([new Uint8Array([0x89, 0x50, 0x4e, 0x47])], 'shot.png', { type: 'image/png' })
  const text = new File(['hello'], 'notes.txt', { type: 'text/plain' })
  const images = await composerImages([png, text])
  expect(images).toHaveLength(1)
  expect(images[0]).toMatchObject({ mediaType: 'image/png', data: 'iVBORw==', name: 'shot.png' })
})

test('an attached image shows whole above the message bubble, not inside it', () => {
  const png = 'data:image/png;base64,iVBORw0KGgo='
  const html = renderToStaticMarkup(createElement(VscodeChat, { snap: snapshot({
    blocks: [{ kind: 'user', id: 1, text: 'trash tbh', images: [png] }] as unknown as Snapshot['blocks'],
  }) }))
  const image = html.indexOf('class="msg__images"'), bubble = html.indexOf('class="msg msg--user"')
  expect(image).toBeGreaterThan(-1)
  expect(bubble).toBeGreaterThan(image)
  const bubbleEnd = html.indexOf('</div></div>', bubble)
  expect(html.slice(bubble, bubbleEnd)).not.toContain('<img')
  expect(html.slice(bubble)).not.toContain(png)
})

test('VS Code settings wraps sections in classed containers immune to layout.css div:not([class]) flex rule', () => {
  ;(globalThis as { document?: unknown }).document = {
    documentElement: { dataset: { host: 'vscode', style: 'vibes' }, getAttribute: (name: string) => (name === 'data-style' ? 'vibes' : name === 'data-host' ? 'vscode' : null) },
  }
  const html = renderToStaticMarkup(createElement(SettingsModal, { snap: snapshot({ settingsOpen: true, settingsTab: 'intelligence' }) }))
  // Regression guard: unclassed <div data-settings-section="..."> matched layout.css's
  // .modal__main>:is(div:not([class])) horizontal flex rule and shoved cards off-screen.
  expect(html).not.toMatch(/<div\s+data-settings-section=/)
  expect(html).toContain('class="xv-settings-body"')
  expect(html).toContain('class="xv-settings-section" data-settings-section="general"')
  expect(html).toContain('class="xv-settings-section" data-settings-section="models"')
  expect(html).toContain('class="xv-settings-section" data-settings-section="intelligence"')
  expect(html).toContain('class="xv-settings-section" data-settings-section="permissions"')
  expect(html).toContain('class="rowlist settings-group"')
  expect(html).toContain('class="xv-settings-jump"')
  expect(html).toContain('class="settings-topbar__close"')
  expect(html).toContain('aria-current="location">Intelligence</button>')
})

test('VS Code Vibes composer uses Desktop unified toolbar with T3ModelPicker and compact Ask-aside icon (no Dictation)', () => {
  ;(globalThis as { document?: unknown }).document = {
    documentElement: {
      dataset: { host: 'vscode', style: 'vibes' },
      getAttribute: (name: string) => (name === 'data-style' ? 'vibes' : name === 'data-host' ? 'vscode' : null),
    },
  }
  const html = renderToStaticMarkup(createElement(VscodeChat, { snap: snapshot({
    currentId: 's1', currentTitle: 'Check composer', model: 'gpt-6.2-astra',
  }) }))
  expect(html).toContain('t3-composer-toolbar')
  expect(html).toContain('t3-model-trigger')
  expect(html).toContain('composer__aside-icon')
  expect(html).not.toContain('aria-label="Dictate"')
  expect(html).not.toContain('dictation__btn')
})

test('VS Code command palette hides Desktop-only layout and integration actions', () => {
  ;(globalThis as { document?: unknown }).document = {
    documentElement: {
      dataset: { host: 'vscode', style: 'vibes' },
      getAttribute: (name: string) => (name === 'data-style' ? 'vibes' : name === 'data-host' ? 'vscode' : null),
    },
  }
  const html = renderToStaticMarkup(createElement(CommandPalette, { snap: snapshot({ paletteOpen: true }) }))
  expect(html).toContain('Agent intelligence settings')
  expect(html).toContain('Models &amp; Providers settings')
  // Typing "theme" finds a command: one entry per theme the app is not following now.
  expect(html).toContain('Use the light theme')
  expect(html).toContain('Use the dark theme')
  expect(html).not.toContain('Follow the system theme')
  expect(html).toContain('Permissions settings')
  expect(html).toContain('Artifacts')
  expect(html).toContain('Subagents')
  expect(html).toContain('Immortals Board')
  expect(html).toContain('Skills &amp; tools')
  expect(html).toContain('Scheduled jobs')
  expect(html).not.toContain('Toggle bottom terminal drawer')
  expect(html).not.toContain('Toggle right panel')
  expect(html).not.toContain('Channels settings')
  expect(html).not.toContain('Terminals settings')
  expect(html).not.toContain('Toggle thread details card')
  expect(html).not.toContain('Switch sidebar to Inbox')
})

test('vscode.css preserves narrow-pane layout, unified Vibes/Neo composer, and responsive Settings rules', () => {
  const css = readFileSync(join(import.meta.dir, '../src/vscode/ui/vscode.css'), 'utf8')
  // Prevent send button from wrapping underneath the textarea.
  expect(css).toContain('.composer-wrap>.composer-dock>.composer{display:flex;flex-direction:row;flex-wrap:nowrap;')
  expect(css).toContain('.composer__input{flex:1 1 auto;width:auto;min-width:0;')
  expect(css).toContain('.composer__input:is(:focus,:focus-visible){outline:none !important}')
  // Unified Desktop Vibes composer grid + calm focus border.
  expect(css).toContain("data-host='vscode'][data-style='vibes']:not([data-high-contrast]):not(#vscode-host):not(#vscode-layer) .atelier.xv .composer-wrap:not(.agent-dock){")
  expect(css).toContain('grid-template-columns:minmax(0,1fr) auto;')
  // Neo aligned prompt glyph & square composer.
  expect(css).toContain(".composer-wrap:not(.agent-dock)>.composer-dock>.composer::before{content:'❯';grid-column:auto;grid-row:auto;")
  // Clean flat logo clipping + responsive Settings & ModelPicker stacking.
  expect(css).toContain('.welcome__logo--compact{width:38px;height:38px;border-radius:10px;overflow:hidden;')
  expect(css).toContain('@container (max-width:560px){')
  expect(css).toContain('.xv-settings-jump{flex:none;display:flex;flex-wrap:wrap;')
  expect(css).toContain('@media (max-width:540px){')
  expect(css).toContain('.t3-mpop__cols{flex-direction:column;overflow-y:auto}')
  expect(css).toContain('.atelier.xv .setup-backdrop{position:fixed;inset:0;z-index:160;')
})

test('extension loads chat.js as a classic defer IIFE script (no CORS module-script trap) and Stream renders offline cleanly', () => {
  const extSrc = readFileSync(join(import.meta.dir, '../src/vscode/extension.ts'), 'utf8')
  const buildSrc = readFileSync(join(import.meta.dir, '../scripts/buildVscode.ts'), 'utf8')
  expect(extSrc).toContain(`<script defer src="\${asset('chat.js')}"></script>`)
  expect(extSrc).not.toContain(`type="module" src="\${asset('chat.js')}"`)
  expect(buildSrc).toContain("naming: 'chat.[ext]', target: 'browser', format: 'iife'")

  // Verify Stream renders both connecting and offline cleanly (regression for hooks-after-early-return React error #300).
  const connecting = renderToStaticMarkup(createElement(VscodeChat, { snap: snapshot({ connection: 'connecting' }) }))
  const offline = renderToStaticMarkup(createElement(VscodeChat, { snap: snapshot({ connection: 'offline', error: 'Runtime stopped' }) }))
  expect(connecting).toContain('Connecting…')
  expect(offline).toContain('Not connected')
})

test('VS Code Settings exposes full Appearance controls (Theme, text size, Sidebar layout, UI scale, density, Terminal font, and all 25 Colour themes)', () => {
  ;(globalThis as { document?: unknown }).document = {
    documentElement: {
      dataset: { host: 'vscode', styleChoice: 'vibes', themeChoice: 'system', font: '13', uiScale: '100', sessionDensity: 'comfortable', paletteChoice: 'xerxes' },
      getAttribute: (name: string) => ({
        'data-host': 'vscode',
        'data-style': 'vibes',
        'data-style-choice': 'vibes',
        'data-theme': 'dark',
        'data-theme-choice': 'system',
        'data-font': '13',
        'data-ui-scale': '100',
        'data-session-density': 'comfortable',
        'data-palette-choice': 'xerxes',
      }[name] ?? null),
    },
  }
  const html = renderToStaticMarkup(createElement(SettingsModal, { snap: snapshot({ settingsOpen: true }) }))
  for (const heading of ['Style', 'Theme', 'Interface text size', 'Sidebar layout', 'UI scale', 'Session list density', 'Terminal font', 'Glyph preview', 'Colour theme']) {
    expect(html).toContain(heading)
  }
  for (const label of ['Vibes', 'Neo', 'System', 'Dark', 'Light', 'XS', 'S', 'M', 'L', 'XL', 'Projects', 'Inbox', '90%', '100%', '110%', '125%', '150%', '175%', 'Compact', 'Comfortable', 'Detailed']) {
    expect(html).toContain(`>${label}</button>`)
  }
  for (const themeName of ['Xerxes', 'Paseo', 'Zinc', 'Obsidian', 'Rose', 'Grove', 'Ocean', 'Copper', 'Iris', 'Claude', 'Nous', 'GitHub', 'Catppuccin', 'Everforest', 'Solarized', 'Nous Alt', 'Midnight', 'Ember', 'Mono', 'Slate', 'Cyberpunk', 'Toxic Forest', 'Electric Night', 'Afterglow', 'Mahogany']) {
    expect(html).toContain(`>${themeName}</span>`)
  }
  // main.tsx must install visibility-only perf pause listeners so spinners stay active when unfocused.
  const mainSrc = readFileSync(join(import.meta.dir, '../src/vscode/ui/main.tsx'), 'utf8')
  expect(mainSrc).toContain('installPerfPauseListeners(window, document)')
})

test('VS Code defaults to Vibes + System + S (12px) + Inbox + 100% + Comfortable + Xerxes (pure black) and uses a left-aligned workspace nav bar', () => {
  const buildSrc = readFileSync(join(import.meta.dir, '../scripts/buildVscode.ts'), 'utf8')
  expect(buildSrc).toContain("['artifacts', 'Artifacts']")
  expect(buildSrc).toContain("artifacts: '$(layers)'")
  expect(buildSrc).toContain("default: 'xerxes'")
  expect(buildSrc).toContain("default: '12'")
  expect(buildSrc).toContain("default: 'inbox'")

  const chatHtml = renderToStaticMarkup(createElement(VscodeChat, { snap: snapshot({ currentId: 's1', currentTitle: 'Demo' }) }))
  // Header stays clean without static right-side icon buttons; views live in `.xv-nav`.
  const headerHtml = chatHtml.slice(chatHtml.indexOf('<header'), chatHtml.indexOf('</header>'))
  expect(headerHtml).not.toContain('aria-label="Artifacts"')
  expect(headerHtml).not.toContain('aria-label="Workspace panels"')
  expect(chatHtml).toContain('class="xv-nav"')
  expect(chatHtml).toContain('aria-label="Artifacts"')
  expect(chatHtml).toContain('aria-label="Activity"')
  expect(chatHtml).toContain('aria-label="Workspace panels"')

  const artifactsSheet = renderToStaticMarkup(createElement(VscodeChat, { snap: snapshot({ currentId: 's1' }), initialSheet: 'artifacts' }))
  expect(artifactsSheet).toContain('class="xv-sheet-host"')
  expect(artifactsSheet).toContain('aria-label="Artifacts"')
  expect(artifactsSheet).toContain('class="studio-sheet"')
  expect(artifactsSheet).toContain('class="artifacts-page__footer"')
})
