// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, spyOn, test } from 'bun:test'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { createElement, type ReactElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { ActivityDetails, AgentsCard, NotificationToastStack, SessionDiagnostics, Shell, replyEnds } from '../src/desktop/renderer/App.js'
import { BlockBuilder } from '../src/desktop/renderer/blocks.js'
import { DesktopPage, DesktopRail, frontMatter, keepUnsavedFile, rendersAsDocument, unsavedFile } from '../src/desktop/renderer/DesktopPanels.js'
import { RailStatus } from '../src/desktop/renderer/RailStatus.js'
import { isMacPlatform } from '../src/desktop/renderer/runModeView.js'
import { Store, type Snapshot } from '../src/desktop/renderer/store.js'
import type { SessionRow } from '../src/desktop/renderer/types.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const DESKTOP = join(import.meta.dir, '..', 'src', 'desktop')
const read = (relative: string): Promise<string> => readFile(join(DESKTOP, relative), 'utf8')
const htmlOf = (el: ReactElement): string => renderToStaticMarkup(el)
const expectNone = (html: string, needles: readonly string[]): void => { for (const n of needles) expect(html).not.toContain(n) }
const agentRow = (id: string, title: string, status: string, extra: Partial<SessionRow> = {}): SessionRow => ({
  id, key: id, title, status, age: '', current: false, kind: 'subagent', turns: 0, messages: 0, cwd: '', untitled: false, ...extra,
})

const BASE_SNAP: Snapshot = {
  ...new Store().getSnapshot(),
  connection: 'online', noWorkspace: false, cwd: '/repo', model: 'kimi', currentAgentPreset: 'default',
  currentId: '', currentTitle: '', sessionKey: '', branch: '', mcpStatus: {}, permissionMode: '',
  tab: 'activity', streamThinking: true, snippets: {},
}
const snapshot = (overrides: Partial<Snapshot> = {}): Snapshot => ({ ...BASE_SNAP, ...overrides })
const render = (snap: Snapshot): string => htmlOf(createElement(Shell, { snap }))
const renderStats = (snap: Snapshot): string => htmlOf(createElement(SessionDiagnostics, { snap }))
const renderRail = (snap: Snapshot): string => htmlOf(createElement(DesktopRail, { panel: 'activity', snap, close: () => {}, activityDetails: createElement(ActivityDetails, { snap }) }))

test('provider configuration failures retain their error and expose a settings action', () => {
  for (const error of ['Authentication failed: invalid credential', 'Certificate verification failed']) {
    const html = render(snapshot({ failed: { error, turn: 2, lastUser: 'Continue the task' } }))
    expectMarkupContainsAll(html, [error, 'Provider settings'])
    expect(html).toMatch(/<button class="btn"[^>]*>.*?Retry<\/button>/)
  }
})

test('the contour belongs only to a pending response and the waiting composer keeps its live grid', () => {
  const request = { requestId: 'q1', toolCallId: '', items: [{ id: 'a', question: 'Continue?', options: ['Yes', 'No'], allowFreeform: true }] }
  const approval = { id: 'a1', action: 'read', description: 'Read the file' }
  for (const turnActive of [false, true]) {
    expect(render(snapshot({ turnActive }))).not.toContain('decision-edge')
    for (const decision of [{ question: request }, { approval }]) {
      const html = render(snapshot({ turnActive, ...decision }))
      expect(html.match(/class="decision-edge"/g)).toHaveLength(1)
      if (turnActive) {
        const status = html.split('streamstatus composer-status')[1]?.split('streamstatus__clock')[0] ?? ''
        expectMarkupContainsAll(status, ['Waiting for you', 'data-state="needs"', 'data-tone="waiting"', 'xerxes-dot-grid xerxes-mark-spin'])
        expect(status).not.toContain('decision-edge')
      }
    }
  }
})

test('the shell renders the right state in every connectivity mode', () => {
  const cases: Array<[string, Snapshot, string[]]> = [
    ['offline', snapshot({ connection: 'offline' }), ['Runtime offline', 'Not connected']],
    ['connecting', snapshot({ connection: 'connecting' }), ['Connecting…']],
    ['online-empty', snapshot(), ['Describe what you need']],
    ['online-turn', snapshot({ turnActive: true, turnSeconds: 12, blocks: [
      { kind: 'user', id: 1, text: 'map the repo' },
      { kind: 'tools', id: 2, running: true, items: [{ id: 't', verb: 'grep', arg: 'x', dur: '', state: 'working' }] },
      { kind: 'agent', id: 3, text: 'here it is', streaming: true },
    ] }), ['Working', 'Stop', 'map the repo', 'here it is', 'streamstatus__clock">12s<', 'streamstatus__phrase">Searching for x<', 'data-state="searching"']],
  ]
  for (const [label, snap, needles] of cases) {
    const html = render(snap)
    for (const needle of needles) expect({ label, needle, found: html.includes(needle) }).toEqual({ label, needle, found: true })
  }
})

test('active-turn chrome shows a safe retry reason, attempt, and remaining delay', () => {
  const now = spyOn(Date, 'now').mockReturnValue(10_000)
  try {
    const snap = snapshot({ turnActive: true, networkRetrying: true, retryProgress: { reason: 'Empty reply', attempt: 3, delayMs: 4_000, receivedAt: 10_000 } })
    expect(render(snap)).toContain('streamstatus__phrase">Empty reply · retry 3 in 4s<')
    now.mockReturnValue(12_001)
    expect(render(snap)).toContain('streamstatus__phrase">Empty reply · retry 3 in 2s<')
    now.mockReturnValue(20_000)
    expect(render(snap)).toContain('streamstatus__phrase">Empty reply · retry 3<')
    expect(render({ ...snap, retryProgress: null })).toContain('streamstatus__phrase">Retrying connection…<')
    expect(render({ ...snap, turnActive: false })).not.toContain('Empty reply')
  } finally { now.mockRestore() }
})

test('a runtime newer than the app offers an app update, not a restart that cannot work', async () => {
  const app = await read('renderer/App.tsx')
  const panel = app.slice(app.indexOf("snap.daemonWarning?.startsWith('The app is older')"), app.indexOf("{!snap.daemonWarning && snap.connection !== 'online'"))
  expect(panel.length).toBeGreaterThan(0)
  expectMarkupContainsAll(panel, ["store.appUpdateAction('check')", 'Check for app updates'])
  expect(panel.slice(0, panel.indexOf(': snap.daemonWarning &&'))).not.toContain('restartDaemon')
})

test('a stale daemon handshake renders the actionable restart warning', () => {
  const html = render(snapshot({ daemonWarning: 'Daemon is older than the app — restart it.' }))
  expectMarkupContainsAll(html, ['Workspace runtime: Runtime update available', 'aria-haspopup="dialog"'])
  expectNone(html, ['Runtime update needed', 'daemon connected'])
})

test('a running turn shows live state and a Stop affordance', () => {
  expectMarkupContainsAll(render(snapshot({ turnActive: true, turnSeconds: 8 })), ['Working', 'Stop'])
})

test('an approval request renders the three explicit responses', () => {
  expectMarkupContainsAll(render(snapshot({ approval: { id: 'a1', action: 'bash', description: 'rm -rf tmp/' } })), ['Run this command?', 'Allow once', 'This session', 'Deny'])
})

test('a mid-turn approval flips the header to needs-input even while acting', () => {
  expectMarkupContainsAll(render(snapshot({ turnActive: true, approval: { id: 'a1', action: 'bash', description: 'rm -rf tmp/' } })), ['Needs input · acting paused', '>Review request</button>', 'Stop'])
})

test('the main window does not render a diagnostic footer', () => {
  const html = render(snapshot({ contextTokens: 0, contextMax: 262000 }))
  expectMarkupContainsAll(html, ['<dl class="session-diagnostics session-diagnostics__values" aria-label="Session statistics">', '<button role="tab" aria-selected="true" class="desktop-rail__tabmain" tabindex="0" aria-label="Activity" title="Activity">', 'class="rail-add__trigger"', 'Workspace runtime: Connected'])
  expectNone(html, ['class="status"', 'ctx 0k/262k', 'daemon connected', 'build-notice'])
})

test('session statistics align metrics and omit duplicate context and connection status', () => {
  const html = renderStats(snapshot({
    planMode: true, model: 'kimi-for-coding', contextTokens: 61_000, contextMax: 262_000, turnCount: 39,
    llmDurationMs: 515 * 60_000 + 47_000, llmSteps: 1_200, toolDurationMs: 120_100, toolSteps: 906,
    inputTokens: 142_000, ttftMs: 8_500, tokensPerSecond: 43, cacheHitRate: 0.98,
  }))
  expectMarkupContainsAll(html, ['<dl class="session-diagnostics session-diagnostics__values" aria-label="Session statistics">', '<dt>Turns</dt><dd>39</dd>', '<dt>Calls</dt><dd>2106</dd>', '<dd>8h 35m</dd>', '2m', '8.5s', '43.0 tokens/s', '<dt>Cache hit</dt><dd>98%</dd>', '142K', 'kimi-for-coding'])
  const acting = renderStats(snapshot({ turnActive: true }))
  expectNone(acting, ['connected', 'Context:', 'Unavailable', '<dt>Cache hit</dt>'])
  expect(acting).toContain('<dt>Turns</dt>')
})

test('the optional session statistics shows the git branch and cost only when the wire reports them', () => {
  expectNone(renderStats(snapshot()), ['⎇', '$'])
  expectMarkupContainsAll(renderStats(snapshot({ branch: 'feat/cancel-safe', costUsd: 0.4123 })), ['<dt>Branch</dt><dd>feat/cancel-safe</dd>', '$0.41'])
  expect(renderStats(snapshot({ costUsd: 0.0041 }))).toContain('$0.0041')
  expect(renderStats(snapshot({ costUsd: 0 }))).not.toContain('$')
})

test('no colour is hard-coded past the generated palette', () => {
  const html = render(snapshot({ blocks: [{ kind: 'user', id: 1, text: 'x' }, { kind: 'tools', id: 2, running: false, items: [{ id: 't', verb: 'read', arg: 'f', dur: '1s', state: 'done' }] }] }))
  expect(html.match(/#[0-9a-fA-F]{6}\b/g) ?? []).toEqual([])
})

test('session edits, the plan and the log each render as a view with a way back', () => {
  const tabs = render(snapshot({
    changes: [{ path: 'src/a.ts', adds: 12, dels: 4, isNew: false, hunks: [{ kind: 'add', text: '+ new' }], turn: 1 }],
    plan: { markdown: '# Plan\n- [ ] one\n- [x] two', items: [{ text: 'one', done: false }, { text: 'two', done: true }], turn: 1 },
    log: [{ id: 1, turn: 1, type: 'text_part', summary: 'text=hi' }],
    tab: 'changes',
  }))
  expectMarkupContainsAll(tabs, ['Activity', 'Session edits', 'Back to conversation', 'src/a.ts', 'Keep all', 'Event log', '+12', '1 of 2 steps'])
  expect(render(snapshot({ tab: 'plan', planMode: true, plan: { markdown: '- [ ] one', items: [{ text: 'one', done: false }], turn: 1 } }))).toContain('Working plan')
  expectMarkupContainsAll(render(snapshot({ tab: 'log', log: [{ id: 1, turn: 2, type: 'tool_call', summary: 'name=read' }] })), ['tool_call', 'name=read'])
})

test('a failed turn renders the error body with retry and resolve affordances', () => {
  expectMarkupContainsAll(render(snapshot({ failed: { error: 'provider 429: quota exceeded', turn: 3, lastUser: 'fix it' }, turnFailed: true })), ['Turn 3 failed', 'provider 429: quota exceeded', 'Retry', 'Dismiss'])
})

test('offline describes the shared daemon and selected workspace', () => {
  expectMarkupContainsAll(render(snapshot({ connection: 'offline', cwd: '/workspace/Xerxes-Agents' })), ['Connecting to the shared daemon', 'Retry now', 'Workspace:'])
})

test('the palette surfaces the daemon slash catalog with descriptions', () => {
  expectMarkupContainsAll(render(snapshot({ paletteOpen: true, commands: [{ name: 'undo', description: 'revert the last turn' }, { name: 'usage', description: 'token and cost usage' }] })), ['/undo', 'revert the last turn', '/usage', 'token and cost usage'])
})

test('a follow-up stays in full in its own bubble and only shows delivery status while queued', () => {
  const text = 'also cover the replay path\n' + 'Long follow-up with context.\n'.repeat(70)
  const blocks = [{ kind: 'user' as const, id: 42, text, followUp: true }]
  const waiting = render(snapshot({ turnActive: true, blocks, queue: [{ id: 1, text, blockId: 42 }] }))
  const received = render(snapshot({ turnActive: true, blocks, queue: [] }))
  for (const html of [waiting, received]) {
    expect(html.split('also cover the replay path')).toHaveLength(2)
    expect(html).not.toContain('composer-queue')
    expect(html).not.toContain('Steer now')
    expect(html).not.toContain('msg__text--preview')
  }
  expect(waiting).toContain('Queued for next step')
  expect(received).not.toContain('Queued for next step')
  expect(received).not.toContain('use this queued message')
})

test('the settings modal opens on its cards and reads daemon state', () => {
  expectMarkupContainsAll(render(snapshot({ settingsOpen: true, settingsTab: 'general' })), ['Settings', 'General', 'Theme', 'Models &amp; providers', 'Permissions'])
  const models = render(snapshot({
    settingsOpen: true, settingsTab: 'models', model: 'kimi-for-coding',
    models: [{ id: 'kimi-for-coding', provider: 'kimi' }, { id: 'z-ai/glm-5.2', provider: 'z-ai' }],
    providers: [
      { name: 'kimi', provider: 'kimi', model: 'kimi-for-coding', active: true, baseUrl: 'https://api.moonshot.cn/v1' },
      { name: 'zai', provider: 'z-ai', model: 'glm-5.2', active: false, baseUrl: 'https://api.z.ai/api/coding/paas/v4' },
    ],
  }))
  expectMarkupContainsAll(models, ['kimi-for-coding', 'Discovered models<span class="settings-section__count">2</span>', 'z-ai/glm-5.2', 'Providers</div>', '>Use</button>', 'title="make zai the active profile"', '>Add provider profile<', 'title="Remove profile: zai"', 'title="Edit kimi"'])
  expect(models).not.toContain('title="Remove profile: kimi"')
  const unavailable = render(snapshot({ settingsOpen: true, settingsTab: 'models', providerError: 'Profile file is unreadable' }))
  expectMarkupContainsAll(unavailable, ['Profile file is unreadable', 'Retry loading providers'])
  expect(unavailable).not.toContain('No saved provider profiles')
  const permissions = render(snapshot({ settingsOpen: true, settingsTab: 'permissions', permissionMode: 'auto' }))
  expect(permissions).toMatch(/aria-pressed="true"[^>]*><span class="opt__label">Auto</)
  expect(permissions).toContain('Accept all')
})

test('SSH provider settings offer host sign-in before a Mac relay exists and keep switching guards', async () => {
  const { SettingsModal } = await import('../src/desktop/renderer/Overlays.js')
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'window')
  Object.defineProperty(globalThis, 'window', { configurable: true, value: { xerxes: {} } })
  try {
    for (const name of ['codex', 'claude-code']) {
      const provider = { name, provider: name === 'codex' ? 'openai-codex' : name, model: 'host-model', active: false, signsIn: true, ready: true }
      const renderProviders = (overrides: Partial<Snapshot> = {}) => htmlOf(createElement(SettingsModal, { snap: snapshot({ settingsOpen: true, settingsTab: 'models', storageScope: 'ssh:fixture-host', providers: [provider], providerRelay: null, ...overrides }) }))
      expect(renderProviders()).toContain('Run on the server')
      const relay = { bound: true, live: true, profile: name, model: provider.model, requests: 0, inFlight: 0 }
      expect(renderProviders({ providerRelay: relay })).toContain('Run on the server')
      expect(renderProviders({ providerRelay: { ...relay, profile: 'another-provider' } })).toContain('Run on the server')
      expect(renderProviders({ providers: [{ ...provider, active: true }] })).not.toContain('Run on the server')
      expect(renderProviders({ storageScope: 'local' })).not.toContain('Run on the server')
      expect(renderProviders({ providers: [{ ...provider, signsIn: false }] })).not.toContain('Run on the server')
      for (const readiness of [{ ready: false }, {}]) {
        const { ready: _ready, ...withoutReadiness } = provider
        const html = renderProviders({ providers: [{ ...withoutReadiness, ...readiness }] })
        expect(html).not.toContain('Run on the server')
        expect(html).toContain(isMacPlatform() ? 'Use via Mac' : 'Use via this computer')
      }
      expect(renderProviders({ turnActive: true })).not.toContain('Run on the server')
      expect(renderProviders({ providerSwitching: name })).toMatch(/<button class="btn" disabled=""[^>]*>Run on the server<\/button>/)
    }
  } finally {
    if (previous) Object.defineProperty(globalThis, 'window', previous)
    else Reflect.deleteProperty(globalThis, 'window')
  }
})

test('agent preset settings mirror the DSH roster and creator entry point', () => {
  expectMarkupContainsAll(render(snapshot({
    settingsOpen: true, settingsTab: 'agents',
    agentPresets: [
      { id: 'default', name: 'Default', description: 'Full coding agent', trust: 'system', isDefault: true, manageable: false },
      { id: 'creator', name: 'Creator', description: 'Authors presets', trust: 'system', isDefault: false, manageable: false },
      { id: 'my-agent', name: 'My Agent', description: 'Custom', trust: 'user', isDefault: false, manageable: true },
    ],
  })), ['Agent presets', 'Draft a custom preset with Creator mode', 'Built-in', 'Custom', 'Set default', 'Duplicate', 'Open folder', 'Delete'])
})

test('a plan-review question renders markdown with approve / keep-planning', () => {
  expectMarkupContainsAll(render(snapshot({
    planMode: true,
    plan: { markdown: '# Cancel-safe loop\n- [ ] reproduce', items: [{ text: 'reproduce', done: false }], turn: 1 },
    question: { requestId: 'q1', toolCallId: '', items: [{ id: 'answer', question: 'Review the plan before acting on it', options: ['Approve plan — start acting', 'Keep planning'], allowFreeform: true }] },
  })), ['Plan review', 'Cancel-safe loop', 'Approve plan — start acting', 'Keep planning', 'feedback for the next revision'])
})

test('checkpoint markers and edit stats render in the activity feed', () => {
  const html = render(snapshot({ blocks: [
    { kind: 'tools', id: 1, running: false, items: [{ id: 't1', verb: 'edit', arg: 'src/a.ts', dur: '0.7s', state: 'done', path: 'src/a.ts', diff: { adds: 21, dels: 6 } }] },
    { kind: 'checkpoint', id: 2, turn: 1, adds: 21, dels: 6 },
  ] }))
  expect(html).toContain('<details class="activity-group">')
  expectNone(html, ['Checkpoint', 'turn 1 end'])
})

test('a turn that edited files ends with a Files changed card listing only that turn', () => {
  const html = render(snapshot({
    blocks: [
      { kind: 'tools', id: 1, running: false, items: [{ id: 't1', verb: 'edit', arg: 'src/a.ts', dur: '0.7s', state: 'done', path: 'src/a.ts', diff: { adds: 21, dels: 6 } }] },
      { kind: 'checkpoint', id: 2, turn: 2, adds: 21, dels: 6 },
    ],
    changes: [{ path: 'src/a.ts', adds: 21, dels: 6, isNew: false, hunks: [], turn: 2 }, { path: 'src/old.ts', adds: 3, dels: 1, isNew: false, hunks: [], turn: 1 }],
  }))
  const card = /<section class="fileschanged"[\s\S]*?<\/section>/.exec(html)?.[0] ?? ''
  expect(card).not.toBe('')
  expectMarkupContainsAll(card, ['src/a.ts', '+21'])
  expect(card).not.toContain('src/old.ts')
})

test('the feed groups live reasoning and tools without constructing collapsed execution details', () => {
  const html = render(snapshot({
    turnActive: true, turnSeconds: 75,
    blocks: [
      { kind: 'thinking', id: 1, text: 'Let me trace how the cursor is rendered\nand cleared, end to end.', streaming: true },
      { kind: 'tools', id: 2, running: false, items: [{ id: 't1', verb: 'bash', arg: 'grep -rn caret src/', dur: '0.4s', state: 'done' }] },
      { kind: 'agent', id: 3, text: 'The caret tails only the live run now.', streaming: false },
    ],
  }))
  expectMarkupContainsAll(html, ['<details class="activity-group is-running">', 'Working', 'Thinking', 'streamstatus__phrase">Thinking…<', 'streamstatus__clock">1m 15s<', '<span class="agent-orb" data-state="solving"'])
  expectNone(html, ['and cleared, end to end.', 'grep -rn caret src/', 'execution-row'])
})

test('the first tool call has a collapsed section before any result or later activity arrives', () => {
  const builder = new BlockBuilder()
  builder.push('tool_call', { id: 'call-1', name: 'exec_command', arguments: { cmd: 'bun test' } })
  const html = render(snapshot({ turnActive: true, blocks: builder.snapshot(true) }))
  expectMarkupContainsAll(html, ['<details class="activity-group is-running">', 'Working', 'Running bun test'])
  expectNone(html, ['Ran 1 command', 'execution-row'])
})

test('completed, failed, and cancelled calls stay collapsed with outcomes visible', () => {
  for (const error of ['', 'Permission denied', 'Cancelled by user']) {
    const builder = new BlockBuilder()
    builder.push('tool_call', { id: 'call-1', name: 'exec_command', arguments: { cmd: 'bun test' } })
    builder.push('tool_result', { tool_call_id: 'call-1', return_value: 'large output', error })
    const html = render(snapshot({ blocks: builder.snapshot(true) }))
    expectMarkupContainsAll(html, ['<details class="activity-group">', 'Ran 1 command'])
    expect(html.includes('1 failed')).toBe(Boolean(error))
    expect(html).not.toContain('large output')
  }
})

test('a pending tool approval stays visible outside the collapsed activity section', () => {
  const builder = new BlockBuilder()
  builder.push('tool_call', { id: 'call-1', name: 'exec_command', arguments: { cmd: 'bun test' } })
  const html = render(snapshot({ blocks: builder.snapshot(true), approval: { id: 'approval-1', toolCallId: 'call-1', action: 'exec_command', description: 'Run tests' } }))
  expectMarkupContainsAll(html, ['<details class="activity-group is-running">', 'Run tests'])
  expect(html).not.toContain('execution-row')
})

test('a nonzero command result is visible as failed in the collapsed group header', () => {
  const builder = new BlockBuilder()
  builder.push('tool_call', { id: 'call-1', name: 'exec_command', arguments: { cmd: 'bun test' } })
  builder.push('tool_result', { tool_call_id: 'call-1', return_value: { exitCode: 2, stderr: 'Test failed' } })
  const html = render(snapshot({ blocks: builder.snapshot(true) }))
  expectMarkupContainsAll(html, ['<details class="activity-group">', '1 failed'])
  expect(html).not.toContain('execution-row')
})

test('the first thinking delta creates a closed working group', () => {
  const html = render(snapshot({ turnActive: true, blocks: [{ kind: 'thinking', id: 1, text: 'private reasoning body', streaming: true }] }))
  expectMarkupContainsAll(html, ['<details class="activity-group is-running">', 'Working', 'Thinking'])
  expect(html).not.toContain('private reasoning body')
})

test('the sidebar and composer expose the current workspace', () => {
  expectMarkupContainsAll(render(snapshot({ cwd: '/workspace/EasyDeL' })), ['studio-side-bottom', 'EasyDeL'])
})

test('a blank composer chooses a target for a new thread, an existing conversation switches workspaces', () => {
  const home = render(snapshot({ cwd: '/EasyDeL', blocks: [], wsMenuOpen: true, wsMenuIntent: 'new-thread', workspaceDirectories: ['/Xerxes-Agents'] }))
  expectMarkupContainsAll(home, ['Choose a workspace for this new thread', 'Choose workspace for new thread', 'New thread in /Xerxes-Agents', 'New workspace…'])
  const active = render(snapshot({ cwd: '/EasyDeL', turnActive: true, wsMenuOpen: true, workspaceDirectories: ['/Xerxes-Agents'] }))
  expect(active).not.toContain('Choose a workspace for this new thread')
  expect(active).toContain('Switch to /Xerxes-Agents')
})

test('the workspace menu lists known folders current-first with an add row', () => {
  const html = render(snapshot({
    cwd: '/repo', wsMenuOpen: true,
    sessions: [
      { id: 's1', key: 'k1', title: 'a', cwd: '/other', status: 'idle', turns: 1, messages: 2, age: '2h', untitled: false, current: false, kind: 'main' },
      { id: 's2', key: 'k2', title: 'b', cwd: '/repo', status: 'idle', turns: 2, messages: 4, age: '1h', untitled: false, current: true, kind: 'main' },
    ],
  }))
  expectMarkupContainsAll(html, ['wsmenu', 'Switch workspace', 'Search workspaces', 'New workspace…'])
  const menu = html.slice(html.indexOf('<div class="wsmenu"'))
  expectMarkupContainsAll(menu, ['<div class="wsrow is-cur" aria-current="true" title="/repo">', '<span class="kbd" aria-hidden="true"><svg'])
  expect(menu.indexOf('/repo')).toBeLessThan(menu.indexOf('Switch to /other'))
})

test('nonempty plans appear only in the pinned composer summary', () => {
  const html = render(snapshot({ turnActive: true, plan: { markdown: '- [x] one\n- [ ] two\n- [ ] three', items: [{ text: 'one', done: true }, { text: 'two', done: false }, { text: 'three', done: false }], turn: 2 } }))
  expectMarkupContainsAll(html, ['aria-label="Current task"', '2 left · 1/3</span>'])
  expect(html).not.toContain('class="todos"')
  expect(html.indexOf('aria-label="Current task"')).toBeGreaterThan(html.indexOf('class="composer-wrap"'))
  expect(html.indexOf('aria-label="Current task"')).toBeLessThan(html.indexOf('class="composer-dock"'))
})

test('the live subagent roster is the Activity rail’s Agents card', () => {
  const fleet = [agentRow('f1', 'Analyze libs/eyvan', 'working'), agentRow('f2', 'Analyze the OCI pipeline', 'completed')]
  expectMarkupContainsAll(render(snapshot({ currentId: 'c1', currentTitle: 'T', fleet })), ['aria-label="Agents"', '1 working'])
  expectMarkupContainsAll(htmlOf(createElement(ActivityDetails, { snap: snapshot({ fleet }) })), ['Analyze libs/eyvan', 'Analyze the OCI pipeline'])
})

test('the rail surfaces skill suggestions with observed tool telemetry', () => {
  expectMarkupContainsAll(renderRail(snapshot({ skillSuggestions: [{ skillName: 'release-checklist', description: 'Repeat the verified release sequence.', version: '0.1.0', sourcePath: '/tmp/release/SKILL.md', toolCount: 4, uniqueTools: ['Read', 'Bash'] }] })), ['Skills this task used · 1', 'release-checklist', '4 tool calls · Read, Bash'])
})

test('the rail separates legacy template-forge traces from Creator mode', () => {
  expectMarkupContainsAll(renderRail(snapshot({ creatorTrace: [{ action: 'define', name: 'briefing', version: '0.1.0', status: 'ok', detail: '', at: '2026-03-24T10:00:00.000Z' }] })), ['Template forge · legacy', 'define · briefing@0.1.0', 'data-state="ok"'])
})

test('agents stay visible in the conversation when the tool calls around them are folded', () => {
  const html = render(snapshot({
    currentId: 'c1', currentTitle: 'T', backgroundJobs: [{ id: 'bg-1', title: 'summarize the week', status: 'working' }],
    blocks: [
      { kind: 'tools', id: 1, running: false, items: [{ id: 't1', verb: 'spawn agents', arg: '2 agents', dur: '', state: 'done' }] },
      { kind: 'agents', id: 2, members: [{ key: 't1:0', title: 'Map entry points', status: 'working' }, { key: 't1:1', title: 'Map hot paths', status: 'failed' }] },
    ],
  }))
  expectMarkupContainsAll(html, ['<details class="activity-group">', 'Started 2 agents', 'awaiting runtime status'])
  const conversation = html.slice(0, html.indexOf('</main>'))
  expectMarkupContainsAll(conversation, ['Map entry points', 'Running 2 agents…'])
  expect(conversation.indexOf('Map entry points')).toBeGreaterThan(conversation.indexOf('</details>'))
  expect(html.indexOf('Map entry points')).toBeLessThan(html.indexOf('Map hot paths'))
  expect(html).not.toContain('agent-roster__history')
})

test('the current session stays in the sidebar with live status, not excluded', () => {
  const html = render(snapshot({
    cwd: '/repo', currentId: 'cur123', currentTitle: 'Ship cancel-safe loop', turnActive: true, turnSeconds: 9, turnCount: 3,
    sessions: [{ id: 's1', key: 'k1', title: 'Old chat', cwd: '/repo', status: 'idle', turns: 4, messages: 8, age: '1d', untitled: false, current: false, kind: 'main' }],
  }))
  expectMarkupContainsAll(html, ['Ship cancel-safe loop', 'Working', 'is-current', 'Old chat'])
})

test('session rows show active state without repetitive idle turn counts', () => {
  expectMarkupContainsAll(render(snapshot({ cwd: '/repo', currentId: 'c1', currentTitle: 'T', turnActive: true, turnSeconds: 4, turnCount: 1 })), ['acting', 'sess__age'])
  expect(render(snapshot({ cwd: '/repo', currentId: 'c1', currentTitle: 'T', turnActive: false, turnCount: 2 }))).not.toContain('2 turns')
})

test('the session context menu offers open, rename, copy id and delete', () => {
  const html = render(snapshot({ sessionMenu: { id: 'aa19f402', key: 'aa19f402', title: 'Ship loop', x: 40, y: 60 } }))
  expectMarkupContainsAll(html, ['Session actions', 'Open', 'Rename…', 'Copy ID', 'Export as Markdown', 'Delete…'])
  expect(html).not.toContain('Move to worktree')
})

test('the session context menu sits above its own dismiss scrim, so its items receive clicks', async () => {
  const css = await read('renderer/app.css')
  const zIndex = (selector: string): number => {
    const value = (css.match(new RegExp(`^${selector.replace('.', '\\.')} \\{([^}]*)\\}`, 'm'))?.[1] ?? '').match(/z-index:\s*(\d+)/)?.[1]
    if (value === undefined) throw new Error(`no z-index for ${selector}`)
    return Number(value)
  }
  expect(zIndex('.menu')).toBeGreaterThan(zIndex('.backdrop--clear'))
  expect(zIndex('.menu')).toBeGreaterThan(zIndex('.backdrop'))
  const html = render(snapshot({ sessionMenu: { id: 'aa19f402', key: 'aa19f402', title: 'Ship loop', x: 40, y: 60 } }))
  expect(html.indexOf('backdrop--clear')).toBeGreaterThanOrEqual(0)
  expect(html.indexOf('backdrop--clear')).toBeLessThan(html.indexOf('aria-label="Session actions"'))
})

test('session delete confirms inside the menu, not with window.confirm (blocked in VS Code webviews)', async () => {
  const app = await read('renderer/App.tsx')
  const menu = app.slice(app.indexOf('function SessionMenu('), app.indexOf('// ── Statusline'))
  expect(menu.length).toBeGreaterThan(0)
  expect(menu).not.toContain('window.confirm')
  expect(menu).toContain('Delete permanently')
  expectMarkupContainsAll(app, ['navigator.clipboard', "document.execCommand('copy')"])
  expectMarkupContainsAll(render(snapshot({ sessionMenu: { id: 'aa19f402', key: 'aa19f402', title: 'Ship loop', x: 40, y: 60, pending: true } })), ['Deleting…', 'removed permanently'])
})

test('the session context menu rename mode renders an inline field', () => {
  expect(render(snapshot({ sessionMenu: { id: 'aa19f402', key: 'aa19f402', title: 'Ship loop', x: 40, y: 60 } }))).not.toContain('menu__rename')
})

test('the general card renders creator policy and the stream-thinking switch', () => {
  expectMarkupContainsAll(render(snapshot({ settingsOpen: true })), ['Creator mode', 'Create and manage presets for future sessions', 'Stream thinking', 'switch is-on'])
})

test('streamThinking off hides live thinking blocks but keeps the tool runs', () => {
  const blocks = [
    { kind: 'thinking' as const, id: 1, text: 'secret plan', streaming: true },
    { kind: 'tools' as const, id: 2, running: false, items: [{ id: 't1', verb: 'grep', arg: 'x', dur: '', state: 'done' as const }] },
    { kind: 'agent' as const, id: 3, text: 'answer' },
  ]
  const on = render(snapshot({ blocks }))
  expect(on).toContain('Working')
  expect(on).not.toContain('secret plan')
  const off = render(snapshot({ blocks, streamThinking: false }))
  expect(off).not.toContain('secret plan')
  expectMarkupContainsAll(off, ['Ran 1 search', 'answer'])
})

test('specialized creation is removed from primary session navigation', () => {
  const html = render(snapshot({ currentAgentPreset: 'creator' }))
  expectMarkupContainsAll(html, ['Creator mode', 'Plugins', 'Scheduled jobs'])
  expect(html).not.toContain('Start a fresh DSH-style Creator mode session')
})

test('the new-task modal renders accessible editable controls', () => {
  const html = render(snapshot({ taskModalOpen: true, permissionMode: 'auto' }))
  expectMarkupContainsAll(html, ['New task', 'Objective', 'Review plan before changes', 'Start task', 'select aria-label="Model"', 'Cancel', 'switch is-on', 'Approvals for this task: auto', '<button class="linkish">change</button>', 'Create worktree…'])
  expectNone(html, ['Change the model from the composer chip once the task starts', 'approvals in this workspace', '· main'])
})

test('the task modal stays closed by default and keeps worktree wording out', () => {
  expect(render(snapshot())).not.toContain('Start task')
})

test('the changes tab offers per-file and whole-list undo', () => {
  expectMarkupContainsAll(render(snapshot({ tab: 'changes', changes: [{ path: 'src/a.ts', adds: 2, dels: 1, isNew: false, hunks: [{ kind: 'add', text: 'new' }] }] })), ['Undo all', '>undo<', 'Reverse this session&#x27;s recorded edits to this file'])
})

test('the MCP card shows saved, connected, and disabled states alongside redacted warnings', () => {
  const html = render(snapshot({
    settingsOpen: true, settingsTab: 'mcp', sessionKey: 'fixture',
    mcpConfig: { path: '/fixture/.xerxes/mcp.json', warnings: ['Fix invalid entries in mcp.json.'], reloadBlocked: false, hasManager: true, rows: [
      { name: 'HNG', saved: true, enabled: true, live: true, pending: false, connected: true, tools: 11, resources: 2, prompts: 1 },
      { name: 'hinge-mcp', saved: true, enabled: false, live: false, pending: true, connected: false, tools: 0, resources: 0, prompts: 0, lastError: 'secret-runtime-stderr' },
    ] },
  }))
  expectMarkupContainsAll(html, ['MCP servers', 'HNG', 'hinge-mcp', 'Saved · enabled · connected · 11 tools · 2 resources · 1 prompts', 'Saved · disabled · not connected · Reconnect to apply saved changes', 'Fix invalid entries in mcp.json.', '/fixture/.xerxes/mcp.json', 'Reconnect all servers', 'Add server'])
  expectNone(html, ['secret-runtime-stderr', 'No MCP servers configured', '~/.xerxes/mcp.json'])
})

test('the MCP page renders management rows without a selected chat and explains external chat restarts', () => {
  const base = { saved: true, enabled: true, live: true, pending: false, connected: false, tools: 0, resources: 0, prompts: 0 }
  const html = render(snapshot({
    settingsOpen: true, settingsTab: 'mcp', sessionKey: '', currentId: '',
    mcpConfig: { revision: 'a'.repeat(64), path: '/fixture/mcp.json', warnings: [], reloadBlocked: false, hasManager: true, rows: [
      { ...base, name: 'mine', source: 'user' }, { ...base, name: 'off', source: 'user', enabled: false },
      { ...base, name: 'team', source: 'project' }, { ...base, name: 'extra', source: 'runtime', saved: false },
    ] },
  }))
  expectMarkupContainsAll(html, ['>Edit<', 'aria-checked="true" aria-label="Enable mine"', 'aria-checked="false" aria-label="Enable off"', '>Remove<', '>Project .mcp.json</span>', '>Runtime</span>', 'Claude Code', 'Codex', 'start a new chat'])
  expect(html.match(/class="settings-row-actions"><button[^>]*>Edit</g)).toHaveLength(2)
  expect(html.match(/Read-only ·/g)).toHaveLength(2)
  expectNone(html, ['Connect to the workspace daemon', 'No MCP servers configured'])
})

test('the offline MCP card disables adding servers without claiming an empty configuration', () => {
  const html = render(snapshot({ settingsOpen: true, settingsTab: 'mcp', connection: 'offline' }))
  expect(html).toContain('Connect to the workspace daemon to manage MCP servers')
  expect(html).toMatch(/disabled="">Add server/)
  expectNone(html, ['Checking server status', 'No MCP servers configured'])
})

test('the MCP card waits for status before declaring an empty configuration', () => {
  const html = render(snapshot({ settingsOpen: true, settingsTab: 'mcp', sessionKey: 'fixture' }))
  expect(html).toContain('Checking server status')
  expectNone(html, ['No MCP servers configured', '~/.xerxes/mcp.json'])
})

test('the older daemon MCP card reports runtime state without write actions or a false empty file', () => {
  const html = render(snapshot({ settingsOpen: true, settingsTab: 'mcp', sessionKey: 'fixture', mcpConfig: null }))
  expect(html).toContain('This daemon only reports runtime status')
  expect(html).toMatch(/<button[^>]*disabled[^>]*>Add server<\/button>/)
  expectNone(html, ['No MCP servers configured', '~/.xerxes/mcp.json'])
})

test('the composer goal badge follows parseGoal, not raw goal-text truthiness', () => {
  expectNone(render(snapshot({ goal: 'No goal is currently set.\nUsage: /goal [<objective>|clear|edit <objective>|pause|resume]' })), ['goal set</span>', '◎ goal set'])
  expectMarkupContainsAll(render(snapshot({ goal: 'Goal created\nStatus: active\nObjective: ship the release\nRounds: 0/20\nActivation: armed' })), ['aria-label="Current task"', 'ship the release'])
})

test('feed rows are scoped (.frow) and provider rows stack name over detail', async () => {
  const [css, app] = await Promise.all([read('renderer/app.css'), read('renderer/App.tsx')])
  expect(css).toMatch(/^\.frow \{/m)
  expect(app).toContain('<ToolCallRow')
  expect(app).not.toContain('className="row row--tool"')
  const models = render(snapshot({ settingsOpen: true, settingsTab: 'models', providers: [{ name: 'zai', provider: 'zhipu', model: 'glm-5.2', active: true, baseUrl: 'https://api.z.ai/api/coding/paas/v4' }] }))
  expectMarkupContainsAll(models, ['provcard__main', '<span class="provcard__model">zai · glm-5.2</span>', 'in use', 'title="Edit zai"'])
  expect(models).not.toContain('title="Delete zai"')
})

test('the provider form is wire-fed: registry dropdown, env fallback, default endpoint', async () => {
  expectMarkupContainsAll(await read('renderer/Overlays.tsx'), ['snap.providerTypes', '<select', 'leave blank to use $', 'Provider default —', 'leave blank to keep the stored key'])
  const { ProviderForm } = await import('../src/desktop/renderer/Overlays.js')
  const form = htmlOf(createElement(ProviderForm, {
    snap: snapshot({ providerTypes: [{ name: 'zhipu', baseUrl: 'https://api.z.ai/api/coding/paas/v4', apiKeyEnv: 'ZHIPU_API_KEY' }, { name: 'custom', baseUrl: '', apiKeyEnv: 'CUSTOM_API_KEY' }] }),
    editing: null, onCancel: () => {},
  }))
  expectMarkupContainsAll(form, ['<select', '>zhipu</option>', '>custom</option>', 'Customized settings'])
  const editing = { name: 'zai', provider: 'zhipu', model: 'glm-5.2', active: true, baseUrl: '' }
  expectMarkupContainsAll(htmlOf(createElement(ProviderForm, { snap: snapshot({ providers: [editing], providerModels: { zai: ['glm-5.3-flash', 'glm-5.2'] } }), editing, onCancel: () => {} })), ['Models · 2 discovered', 'glm-5.3-flash', 'Fetch this provider’s models'])
})

test('editing a saved provider retains an unlisted type and associates every editable field label', async () => {
  const { ProviderForm } = await import('../src/desktop/renderer/Overlays.js')
  for (const providerTypes of [[], [{ name: 'openai', baseUrl: 'https://api.openai.com/v1', apiKeyEnv: 'OPENAI_API_KEY' }]]) {
    const form = htmlOf(createElement(ProviderForm, {
      snap: snapshot({ providerTypes }),
      editing: { name: 'Saved custom', provider: 'custom-adapter', model: 'custom-model', active: false, baseUrl: 'http://localhost:1234/v1' },
      onCancel: () => {},
    }))
    expect(form).toContain(providerTypes.length ? 'value="custom-adapter" selected="">custom-adapter (saved type)</option>' : 'value="custom-adapter"')
    for (const label of ['Name', 'Provider', 'API key', 'Model', 'Base URL']) {
      const id = new RegExp('<label for="([^"]+)">' + label + '(?: <span class="field__optional">optional</span>)?</label>').exec(form)?.[1]
      expect(id).toBeDefined()
      expect(form).toContain('id="' + id + '"')
    }
  }
})

test('main.ts wires the preload through an intact security posture', async () => {
  const [main, ipc] = await Promise.all([read('main.ts'), read('main/ipc.ts')])
  expectMarkupContainsAll(main, ['preload:', 'registerDaemonBridge', 'contextIsolation: true', 'nodeIntegration: false', 'sandbox: true', "const APP_NAME = 'Xerxes Agents'", 'app.setName(APP_NAME)', 'title: APP_NAME'])
  expectMarkupContainsAll(ipc, ["'daemon:call'", "'daemon:event'"])
})

test('desktop launch metadata names the product instead of the Electron runtime', async () => {
  const [builder, packager, runner, html, packageJson] = await Promise.all([
    readFile(join(DESKTOP, '..', '..', 'scripts', 'buildDesktop.ts'), 'utf8'),
    readFile(join(DESKTOP, '..', '..', 'scripts', 'packageDesktopMac.ts'), 'utf8'),
    readFile(join(DESKTOP, '..', '..', 'scripts', 'runDesktop.ts'), 'utf8'),
    read('renderer/index.html'),
    readFile(join(DESKTOP, '..', '..', 'package.json'), 'utf8'),
  ])
  expectMarkupContainsAll(builder, ["productName: 'Xerxes Agents'", "main: 'main.js'"])
  expectMarkupContainsAll(packager, ["replacePlistString(plist, 'CFBundleDisplayName', productName)", "replacePlistString(plist, 'CFBundleExecutable', productName)", "replacePlistString(plist, 'CFBundleIdentifier', 'dev.xerxes.agents')", 'brandHelperBundles', '`${productName} Helper${suffix}`'])
  expect(runner).toContain("'Xerxes Agents.app'")
  expect(html).toContain('<title>Xerxes Agents</title>')
  expect(packageJson).toContain('bun scripts/runDesktop.ts')
  expect(packageJson).not.toContain('bunx electron dist/desktop')
})

test('the event channel ships one frame object the preload can parse', async () => {
  const [ipc, bridge] = await Promise.all([read('main/ipc.ts'), read('bridgeApi.ts')])
  expect(ipc).toMatch(/send\('daemon:event',\s*\{\s*type,\s*payload\s*\}\)/)
  expect(bridge).toContain('const { type, payload } = frame as')
})

test('the preload exposes narrow validated capabilities, never raw ipcRenderer', async () => {
  const [preload, bridge, main] = await Promise.all([read('preload.ts'), read('bridgeApi.ts'), read('main.ts')])
  expect(preload).toContain("contextBridge.exposeInMainWorld('xerxes', createBridge(")
  expect(preload).not.toMatch(/exposeInMainWorld\(\s*'xerxes'\s*,\s*ipcRenderer/)
  expectMarkupContainsAll(bridge, ['call<', 'onEvent(', 'openPath(path: unknown)'])
  expect(bridge).not.toContain('ipcRenderer')
  expectMarkupContainsAll(main, ["handle('native:preset:open-path'", 'relative(root, candidate)'])
})

test('the renderer actually starts the store in production', async () => {
  expect(await read('renderer/App.tsx')).toContain('store.start()')
})

test('settings notices stay above the blank Code composer while errors replace the home screen', () => {
  const notice = { kind: 'notice' as const, id: 901, error: false, text: 'Thinking: medium.' }
  const home = render(snapshot({ blocks: [notice] }))
  expectMarkupContainsAll(home, ['data-code-home="true"', 'Thinking: medium.', 'welcome-notices', 'aria-live="polite"'])
  expect(home.indexOf('Thinking: medium.')).toBeLessThan(home.indexOf('composer__input'))
  expect(home).not.toContain('welcome__wordmark')
  const error = render(snapshot({ blocks: [{ ...notice, error: true, text: 'Provider failed' }] }))
  expectMarkupContainsAll(error, ['Provider failed', 'tool-timeline__inline-error'])
  expectNone(error, ['data-code-home', 'welcome__wordmark', 'Runtime error', 'tool-timeline__pill--failed'])
})

test('skills and agents are durable pages, task context is nonmodal', () => {
  const snap = snapshot()
  for (const panel of ['agents', 'extensions'] as const) {
    const html = htmlOf(createElement(DesktopPage, { panel, snap }))
    expect(html).not.toContain('aria-modal')
    expect(html).toContain(panel === 'agents' ? 'Draft agent' : 'Search plugins')
  }
  for (const panel of ['files', 'review', 'activity'] as const) {
    const html = htmlOf(createElement(DesktopRail, { panel, snap, close() {}, activityDetails: null }))
    expectMarkupContainsAll(html, ['aria-label="Task context"', 'Close task context'])
    expect(html).not.toContain('aria-modal')
  }
})

test('unsaved Files edits survive the rail closing, switching tab or changing chat', () => {
  const file = { path: './src/notes.md', content: 'saved line\n', version: 'v1', truncated: false }
  keepUnsavedFile('/work/drafts', file, 'saved line\nedited line\n')
  expectMarkupContainsAll(htmlOf(createElement(DesktopRail, { panel: 'files', snap: snapshot({ cwd: '/work/drafts', sessionKey: 'another-chat' }), close() {}, activityDetails: null })), ['./src/notes.md', 'title="Unsaved changes"', '>Save<'])
  expect(unsavedFile('/work/drafts', './src/notes.md')?.draft).toBe('saved line\nedited line\n')
  expect(htmlOf(createElement(DesktopRail, { panel: 'files', snap: snapshot({ cwd: '/work/drafts', storageScope: 'ssh:other:' }), close() {}, activityDetails: null }))).not.toContain('edited line')
  expect(htmlOf(createElement(DesktopRail, { panel: 'files', snap: snapshot({ cwd: '/work/other' }), close() {}, activityDetails: null }))).not.toContain('./src/notes.md')
  keepUnsavedFile('/work/drafts', file, file.content)
  expect(unsavedFile('/work/drafts', './src/notes.md')).toBeUndefined()
})

test('Scheduled jobs is a full page like Agents, Plugins and Artifacts, never a modal sheet', () => {
  const snap = snapshot()
  for (const [panel, label] of [['schedules', 'Scheduled jobs'], ['artifacts', 'Artifacts'], ['agents', 'Agents'], ['extensions', 'Plugins']] as const) {
    const html = htmlOf(createElement(DesktopPage, { panel, snap }))
    expectMarkupContainsAll(html, [`aria-label="${label}"`, 'id="workspace-page-description"', panel === 'extensions' ? 'class="plugins-library"' : 'class="desktop-page__note"'])
    expectNone(html, ['desktop-page__bar', 'aria-modal'])
  }
})

test('agents page exposes its project scope and workspace switch', () => {
  const html = htmlOf(createElement(DesktopPage, { panel: 'agents', snap: snapshot({ cwd: '/work/project-a' }) }))
  expectMarkupContainsAll(html, ['/work/project-a', 'Change workspace…', 'aria-label="Agents"', 'class="specialists"', '<h2>Project agents</h2>', 'Write instructions'])
  expectNone(html, ['agents-hero__eyebrow', 'simurgh-mark'])
})

test('opening any session resets independent pages to Tasks, including the same session', async () => {
  const app = await read('renderer/App.tsx')
  expect(app).toContain('[snap.cwd, snap.currentId, snap.sessionOpenRevision]')
  expect(app).not.toContain('[snap.cwd, snap.sessionKey]')
})

test('navigation remains available while a turn starts, streams, fails, or completes', () => {
  for (const state of [{ sessionKey: '' }, { sessionKey: 'new-session', turnActive: true }, { sessionKey: 'new-session', turnActive: true, turnSeconds: 30 }, { sessionKey: 'new-session', turnActive: false, turnFailed: true }, { sessionKey: 'new-session', turnActive: false, turnCount: 1 }]) {
    const html = render(snapshot(state))
    expectMarkupContainsAll(html, ['id="session-sidebar"', 'aria-expanded="true" aria-controls="session-sidebar"'])
    expect(html).not.toContain('atelier--focus')
  }
})

test('blank native Code starts with a single composer and one workspace and branch line below it', () => {
  const html = render(snapshot({ cwd: '/workspace/EasyDeL', branch: 'main' }))
  expectNone(html, ['welcome__wordmark', 'welcome__project', 'welcome__signature', 'aria-label="Task starters"', 'repobar__where', 'factory-mode-trigger'])
  expectMarkupContainsAll(html, ['data-code-home="true"', 'aria-label="Where this task runs"', 'class="rail-add__trigger"', 'aria-label="Close Activity"', 'aria-label="Toggle sidebar"', 'aria-hidden="true"'])
  expect(html.match(/class="composer__input"/g)).toHaveLength(1)
  expect(html.match(/aria-label="Switch branch, current branch main"/g)).toHaveLength(1)
  expect(html.indexOf('composer__toolbar')).toBeLessThan(html.indexOf('aria-label="Where this task runs"'))
  expectMarkupContainsAll(html.slice(html.indexOf('aria-label="Where this task runs"')), ['EasyDeL', 'Switch branch, current branch main'])
  const noProject = render(snapshot({ cwd: '' }))
  expect(noProject).toContain('Choose workspace')
  expect(noProject).not.toContain('welcome__wordmark')
})

test('external ACP threads retain the existing welcome, including when saved but disconnected', () => {
  const acpBinding = { session_id: 's', agent_id: 'codex', name: 'Codex', provider: 'codex', transport: 'acp', cwd: '/repo', connected: true } as const
  for (const binding of [{ acpBinding }, { savedAcpBinding: { ...acpBinding, connected: false } }]) {
    const html = render(snapshot(binding))
    expectMarkupContainsAll(html, ['welcome__wordmark', 'What should we work on in', 'welcome__project'])
    expectNone(html, ['data-code-home', 'factory-mode-trigger'])
  }
})

test('saved work with an empty transcript offers continuation instead of a new-task welcome', () => {
  const html = render(snapshot({ goal: 'Status: active\nObjective: Compare research findings', blocks: [] }))
  expectMarkupContainsAll(html, ['Continue this task', 'Review activity'])
  expect(html).not.toContain('A place to think, build, and finish.')
})

test('rejected session is not presented as a stopped per-project daemon', () => {
  const html = render(snapshot({ connection: 'offline', error: 'rpc -32000: Validation error for session_id: belongs to a main session from a different project' }))
  expectMarkupContainsAll(html, ['Session belongs to another workspace', 'Workspace needs attention'])
  expectNone(html, ['retrying automatically', 'Runtime offline'])
})

test('empty todo lists and absent goals produce no task section', () => {
  expectNone(render(snapshot({ todos: [], goal: null })), ['0/0 completed', 'No todos in this session', 'aria-label="Current task"'])
})

test('the rail status head names the state and offers Stop only while stoppable', () => {
  const cases: Array<[Partial<Snapshot>, string, boolean]> = [
    [{ turnActive: true, turnSeconds: 88 }, 'working', true],
    [{ submissionPending: true } as Partial<Snapshot>, 'working', true],
    [{ approval: { id: 'a', action: 'bash', description: 'rm -rf' } }, 'needs', false],
    [{ failed: { error: 'boom', turn: 1, lastUser: 'go' } }, 'failed', false],
    [{ planMode: true }, 'plan', false],
    [{}, 'idle', false],
  ]
  for (const [overrides, tone, stoppable] of cases) {
    const html = htmlOf(createElement(RailStatus, { snap: snapshot(overrides) }))
    expect({ tone, found: html.includes(`data-tone="${tone}"`) }).toEqual({ tone, found: true })
    expect({ tone, stop: html.includes('railstatus__stop') }).toEqual({ tone, stop: stoppable })
  }
  expect(htmlOf(createElement(RailStatus, { snap: snapshot({ turnActive: true, turnSeconds: 88 }) }))).toContain('1m 28s')
})

test('the status head shows the running tool and omits unreported measurements', () => {
  const html = htmlOf(createElement(RailStatus, { snap: snapshot({
    turnActive: true, contextTokens: 128_000, contextMax: 256_000, costUsd: 0.42,
    todos: [{ id: '1', content: 'one', status: 'completed' }, { id: '2', content: 'two', status: 'in_progress' }],
    blocks: [{ kind: 'tools', id: 1, running: true, items: [{ id: 't', verb: 'exec_command', arg: 'bun test', dur: '', state: 'working' }] }],
  } as Partial<Snapshot>) }))
  expectMarkupContainsAll(html, ['Running bun test', '>50%</span>', '1 of 2 steps', 'aria-label="Run progress"', 'aria-valuenow="50"'])
  // Context and memory, further down the panel, shows this.
  expect(html).not.toContain('Context used')
  expect(html.match(/role="progressbar"/g)).toHaveLength(1)
  const head = (markup: string) => markup.slice(0, markup.indexOf('</div>'))
  expect(head(html)).not.toContain('$0.42')
  expect(head(htmlOf(createElement(RailStatus, { snap: snapshot({ costUsd: 0.42 }) })))).toContain('$0.42')
  expectNone(htmlOf(createElement(RailStatus, { snap: snapshot({ turnActive: true, contextMax: 256_000 }) })), ['progressbar', 'Context used'])
})

test('the current run shows a percentage only for steps that belong to it', () => {
  const rail = (overrides: Partial<Snapshot>) => htmlOf(createElement(RailStatus, { snap: snapshot(overrides) }))
  const steps = (done: number, total: number) => Array.from({ length: total }, (_, i) => ({ id: `${i}`, content: `Step ${i + 1}`, status: i < done ? 'completed' as const : 'pending' as const }))
  const ask = (id: number) => ({ kind: 'user' as const, id, text: 'Go' })
  const wrote = { kind: 'tools' as const, id: 2, running: false, items: [{ id: 't', verb: 'Update to-dos', name: 'TodoWriteTool', arg: '', dur: '', state: 'done' as const }] }
  // No plan, no number.
  expectNone(rail({ turnActive: true, todos: null }), ['runprogress', '%'])
  // Rounds down: 100% means every step is finished.
  expect(rail({ turnActive: true, todos: steps(199, 200) })).toContain('>99%</span>')
  // A finished list from an earlier run does not open the next one at 100%.
  expectNone(rail({ turnActive: true, todos: steps(4, 4), blocks: [ask(1), wrote, ask(3)] }), ['runprogress', 'Step 1'])
  expect(rail({ turnActive: true, todos: steps(4, 4), blocks: [ask(1), wrote] })).toContain('>100%</span>')
  // A message still waiting in the queue has not started a run.
  expect(rail({ turnActive: true, todos: steps(4, 4), blocks: [ask(1), wrote, ask(3)], queue: [{ id: 3, blockId: 3, text: 'Go' }] } as Partial<Snapshot>)).toContain('>100%</span>')
  expectMarkupContainsAll(rail({ turnActive: false, todos: steps(4, 4), blocks: [ask(1), wrote] }), ['<strong>Finished</strong>', '4 of 4 steps'])
  expect(rail({ turnActive: false, todos: steps(2, 4) })).toContain('<strong>Idle</strong>')
  // Finished steps fold, so what is left comes first.
  expectMarkupContainsAll(rail({ turnActive: true, todos: steps(6, 10) }), ['>60%</span>', '6 finished</summary>', 'aria-label="Steps"'])
})

test('the header view buttons keep one line beside a long task title', async () => {
  const css = await read('renderer/atelier.css')
  expectMarkupContainsAll(/:root\[data-layout='claude'\] \.atelier \.chat__view\{([^}]*)\}/.exec(css)?.[1] ?? '', ['flex:none', 'white-space:nowrap'])
  expect(/:root\[data-layout='claude'\] \.atelier \.chat__head--minimal \.chat__title\{([^}]*)\}/.exec(css)?.[1] ?? '').toContain('flex:0 1 auto')
})

test('the rail shows monitors, context and memory without opening anything', () => {
  const html = renderRail(snapshot({ changes: [{ path: 'src/a.ts', adds: 5, dels: 2, isNew: false, hunks: [] }] } as Partial<Snapshot>))
  expectMarkupContainsAll(html, ['<h3>Monitors</h3>', 'New monitor', '<h3>Context and memory</h3>', 'Appears after your first message', 'Event log', 'Export log', 'Terminals', '<dl class="session-diagnostics session-diagnostics__values" aria-label="Session statistics">', '>Touched</span>', '1 file', '>a.ts</span>', '+5', '−2'])
  expectNone(html, ['rail-drawer', 'Terminals, monitors and diagnostics', 'Conversation usage'])
  const inChat = renderRail(snapshot({ currentId: 'session-1', sessionKey: 'session-1' }))
  // Sizes come from the runtime, so the first paint says it is loading instead of showing empty rows.
  const context = inChat.slice(inChat.indexOf('context-inspector'))
  expect(context).toContain('role="status">Loading…</p>')
  expectNone(context, ['context-section__row', 'Not assembled yet', 'Compaction'])
  expectMarkupContainsAll(renderRail(snapshot({ connection: 'offline' })), ['Reconnect to see monitors', 'Reconnect to see what the agent has in context'])
})

test('the rail lists agents as rows, ordered by urgency, never folded away', () => {
  const html = renderRail(snapshot({ fleet: [agentRow('a', 'Finished one', 'completed'), agentRow('b', 'Broken one', 'failed'), agentRow('c', 'Live one', 'running')] }))
  expectNone(html, ['agent-roster__history', '<details class="agent-record"'])
  expect(html.indexOf('Live one')).toBeLessThan(html.indexOf('Broken one'))
  expect(html.indexOf('Broken one')).toBeLessThan(html.indexOf('Finished one'))
  expect(html).toContain('1 working · 1 failed · 3')
})

test('the rail caps its lists and offers the remainder instead of scrolling forever', () => {
  const html = renderRail(snapshot({ fleet: Array.from({ length: 9 }, (_, i) => agentRow(`a${i}`, `Agent ${i}`, 'completed')) }))
  expectMarkupContainsAll(html, ['3 more', 'Agent 5', 'class="raillist__more" aria-expanded="false"'])
  expect(html).not.toContain('Agent 8')
})

test('each agent row says what it runs on: profile/model[effort], only as reported', () => {
  const withDetails = (id: string, details: Partial<NonNullable<SessionRow['agentDetails']>>) =>
    agentRow(id, `Agent ${id}`, 'running', { agentDetails: { summary: '', error: '', model: '', filesRead: [], filesWritten: [], ...details } })
  const rail = renderRail(snapshot({ fleet: [withDetails('a', { model: 'gpt-5', providerProfile: 'openai', reasoningEffort: 'xhigh' }), withDetails('b', { model: 'claude-code/opus', providerProfile: 'claude-code' }), withDetails('c', {})] }))
  expectMarkupContainsAll(rail, ['(openai/gpt-5[xhigh])', '(claude-code/opus)'])
  expectNone(rail, ['claude-code/claude-code', '()'])
})

test('the rail orders touched files by how much changed, not by write order', () => {
  const file = (path: string, adds: number, dels: number) => ({ path, adds, dels, isNew: false, hunks: [], turn: 1 })
  const html = renderRail(snapshot({ changes: [file('small.ts', 1, 0), file('huge.ts', 200, 40), file('mid.ts', 12, 3)] } as Partial<Snapshot>))
  expect(html.indexOf('huge.ts')).toBeLessThan(html.indexOf('mid.ts'))
  expect(html.indexOf('mid.ts')).toBeLessThan(html.indexOf('small.ts'))
  expectMarkupContainsAll(html, ['+213', '−43'])
})

test('each rail group is its own card and the status head is the only hero', () => {
  const html = renderRail(snapshot({ turnActive: true, fleet: [agentRow('a', 'Live one', 'running'), agentRow('b', 'Done one', 'completed')], changes: [{ path: 'src/a.ts', adds: 5, dels: 2, isNew: false, hunks: [], turn: 1 }] } as Partial<Snapshot>))
  expect(html).toContain('railcard railcard--status')
  expect((html.match(/class="railcard/g) ?? []).length).toBeGreaterThanOrEqual(3)
  expect((html.match(/railcard--status/g) ?? []).length).toBe(1)
})

test('every agent row carries a state word so the column edge stays straight', () => {
  const html = renderRail(snapshot({ fleet: [agentRow('a', 'Live one', 'running'), agentRow('b', 'Done one', 'completed'), agentRow('c', 'Bad one', 'failed')] }))
  expect((html.match(/class="railrow__meta"/g) ?? []).length).toBe(3)
  expectMarkupContainsAll(html, ['>working<', '>completed<', '>failed<', 'data-state="failed"'])
  expect(html).not.toContain('railrow__dot')
})

test('Usage separates the overview, accounts and models while task statistics stay in Activity', () => {
  const snap = snapshot({ connection: 'online', model: 'gpt-5.3-codex', turnCount: 3, llmSteps: 4, toolSteps: 5, llmDurationMs: 42_000, toolDurationMs: 7_000, ttftMs: 640, tokensPerSecond: 58.4, cacheHitRate: 0.82, cacheReadTokens: 240_000, cacheWriteTokens: 12_000, inputTokens: 51_000, costUsd: 0.37, contextTokens: 64_000, contextMax: 256_000 } as Partial<Snapshot>)
  const usage = htmlOf(createElement(DesktopRail, { panel: 'usage', snap, close: () => {}, activityDetails: null }))
  expectMarkupContainsAll(usage, ['<button role="tab" aria-selected="true" class="desktop-rail__tabmain" tabindex="0" aria-label="Usage" title="Usage">', 'role="group" aria-label="Usage view"', 'aria-pressed="true">Overview</button>', 'aria-pressed="false">Accounts</button>', 'aria-pressed="false">Models</button>', 'aria-label="Refresh usage"'])
  expectNone(usage, ['title="Activity"', 'This session', 'Cache written'])
  expectMarkupContainsAll(htmlOf(createElement(RailStatus, { snap })), ['Session statistics', 'Turns', '>3<', 'Calls', '>9<', 'Model time', 'First response', '640ms', '58.4 tokens/s', 'Cache hit', '79%', 'Cache read', '240K', 'Cache written', '12K', 'Uncached input', '51K'])
})

test('a Usage plan card shows its windows with reset countdowns, a balance, or the reason there is nothing', async () => {
  const { ProfileCard } = await import('../src/desktop/renderer/UsagePanel.js')
  const now = 1_800_000_000_000
  const card = (profile: Record<string, unknown>) => htmlOf(createElement(ProfileCard, { now, profile: { windows: [], active: false, model: 'm', provider: 'p', ...profile } as never }))
  expectMarkupContainsAll(card({ profile: 'codex', provider: 'openai-codex', source: 'codex', status: 'ok', plan: 'pro', active: true, fetchedAt: now, windows: [{ label: '5-hour', usedPercent: 18, resetAfterSeconds: 11_520 }, { label: 'weekly', usedPercent: 92, resetsAt: now + (3 * 1_440 + 23 * 60) * 60_000, detail: 'opus' }] }), ['ChatGPT · pro', 'In use', '5-hour', 'Resets in 3h 12m', 'Weekly · opus', 'data-level="full"', 'Resets in 3d 23h'])
  expect(card({ profile: 'router', source: 'openrouter', status: 'ok', balance: '$7.50 left' })).toContain('$7.50 left')
  expect(card({ profile: 'zai', source: 'zai', status: 'error', message: 'The provider rejected the saved key or sign-in (401).' })).toContain('rejected the saved key')
  expect(card({ profile: 'local', provider: 'ollama', status: 'unsupported' })).toContain("doesn&#x27;t publish usage limits")
})

test('the model picker shows each model as its provider names it, grouped under the profile label', async () => {
  const { ModelPicker } = await import('../src/desktop/renderer/Overlays.js')
  const models = [{ id: 'claude-code/opus[1m]', provider: 'Claude Code', label: 'Opus (1M context)', hint: 'Opus 5.5 with 1M context' }, { id: 'claude-code/claude-fable-5-1[1m]', provider: 'Claude Code', label: 'Fable', hint: 'Fable 5.1 · Most capable' }, { id: 'gpt-5', provider: 'codex' }]
  expectMarkupContainsAll(htmlOf(createElement(ModelPicker, { snap: snapshot({ models, model: 'claude-code/opus[1m]' } as Partial<Snapshot>), onClose: () => {} })), ['>Claude Code</div>', '>Opus (1M context)</span>', '>Fable</span>', 'Fable 5.1 · Most capable', '>gpt-5</span>', 'title="claude-code/claude-fable-5-1[1m]"'])
})

test('a reply gets one copy row under its last paragraph, copying the whole reply, and none while it runs', () => {
  const blocks = [
    { id: 1, kind: 'user', text: 'first' }, { id: 2, kind: 'agent', text: 'Looking.', streaming: false }, { id: 3, kind: 'tools', items: [] },
    { id: 4, kind: 'agent', text: 'Done.', streaming: false }, { id: 5, kind: 'user', text: 'second' }, { id: 6, kind: 'agent', text: 'Working on it', streaming: true },
  ] as unknown as Snapshot['blocks']
  expect([...replyEnds(blocks, true).entries()]).toEqual([[4, { text: 'Looking.\n\nDone.', latest: true }]])
  const settled = replyEnds(blocks.map(b => (b.kind === 'agent' ? { ...b, streaming: false } : b)) as Snapshot['blocks'], false)
  expect([...settled.keys()]).toEqual([4, 6])
  expect(settled.get(4)!.latest).toBe(false)
  expect(settled.get(6)).toEqual({ text: 'Working on it', latest: true, prompt: { text: 'second' } })
  const html = render(snapshot({ blocks: blocks.slice(0, 4) }))
  expect(html.match(/aria-label="Copy reply"/g)?.length).toBe(1)
  expect(html).not.toContain('>Copy reply<')
})

test('only the newest answered reply to a plain typed message offers Retry', () => {
  const user = (id: number, text: string, extra: Record<string, unknown> = {}) => ({ id, kind: 'user', text, ...extra })
  const agent = (id: number, text: string) => ({ id, kind: 'agent', text, streaming: false })
  const ends = (blocks: unknown[], active = false) => replyEnds(blocks as Snapshot['blocks'], active)
  expect(ends([user(1, 'fix it', { messageIndex: 4 }), agent(2, 'Done.')]).get(2)).toEqual({ text: 'Done.', latest: true, prompt: { text: 'fix it', messageIndex: 4 } })
  expect(ends([user(1, 'fix it'), agent(2, 'Done.'), user(3, 'and this')]).get(2)!.prompt).toBeUndefined()
  expect(ends([user(1, 'fix it'), user(2, 'summary', { contextSummary: true }), agent(3, 'Done.')]).get(3)!.prompt).toEqual({ text: 'fix it' })
  for (const extra of [{ images: ['data:image/png;base64,AA=='] }, { followUp: true }]) expect(ends([user(1, 'look', extra), agent(2, 'Seen.')]).get(2)!.prompt).toBeUndefined()
  expect(ends([user(1, '/compact'), agent(2, 'ok')]).get(2)!.prompt).toBeUndefined()
  expect(render(snapshot({ blocks: [user(1, 'fix it'), agent(2, 'Done.')] as unknown as Snapshot['blocks'] }))).toContain('aria-label="Retry reply"')
  expect(render(snapshot({ blocks: [user(1, 'fix it'), agent(2, 'Done.'), user(3, 'and this')] as unknown as Snapshot['blocks'] }))).not.toContain('aria-label="Retry reply"')
})

test('Markdown files open rendered with their front matter as a table; other files stay source', () => {
  expect(rendersAsDocument('docs/DESIGN.md')).toBe(true)
  expect(rendersAsDocument('README.MDX')).toBe(true)
  expect(rendersAsDocument('src/a.ts')).toBe(false)
  expect(frontMatter('---\nname: Xerxes Desktop\ndescription: Compact\n  workspace\ncolors:\n  x-screen: "#111"\n---\n# Title\n')).toEqual({ fields: [['name', 'Xerxes Desktop'], ['description', 'Compact workspace'], ['colors', 'x-screen: "#111"']], body: '# Title\n' })
  expect(frontMatter('# No front matter\n---\n')).toEqual({ fields: [], body: '# No front matter\n---\n' })
})

test('the Claude layout header is the task title and agent kind, with Session edits and a needs-input signal', () => {
  const html = render(snapshot({ currentTitle: 'Review vnext', currentAgentPreset: 'default', changes: [{ path: 'a.ts', adds: 3, dels: 1 }] as unknown as Snapshot['changes'], approval: { id: 'a1', action: 'bash', description: 'rm -rf tmp/' }, turnActive: true }))
  const head = html.slice(html.indexOf('chat__head--minimal'), html.indexOf('</header>', html.indexOf('chat__head--minimal')))
  expectMarkupContainsAll(head, ['Review vnext', 'chat__kind', 'Session edits', 'Needs input · acting paused'])
  expectNone(head, ['Plan &amp; todos', '>Log<', 'Session log', 'subagent', 'Standard mode'])
})

test('the header counts the task’s sub-agents in a switcher, as DeepSeek Harness does', () => {
  const fleet = [agentRow('f1', 'Analyze libs/eyvan', 'working'), agentRow('f2', 'Analyze the OCI pipeline', 'completed')]
  const html = render(snapshot({ currentTitle: 'Review vnext', fleet }))
  const head = html.slice(html.indexOf('chat__head--minimal'), html.indexOf('</header>', html.indexOf('chat__head--minimal')))
  expectMarkupContainsAll(head, ['agent-menu--count', '2 agents', '1 working', 'title="Open a sub-agent"'])
  expect(head).not.toContain('agent-crumb')
  expect(html).not.toContain('class="agent-inspector agent-pane"')
  expect(render(snapshot({ currentTitle: 'Review vnext', fleet: [] }))).not.toContain('agent-menu--count')
})

test('steps live in the Current run block of the Activity rail', () => {
  expectMarkupContainsAll(render(snapshot({ todos: [{ id: '1', content: 'Read the diff', status: 'completed' }, { id: '2', content: 'Patch the guard', status: 'in_progress' }] as unknown as Snapshot['todos'] })), ['aria-label="Current run"', 'aria-label="Steps"', 'Patch the guard', '1 of 2 steps'])
})

test('the subagents card shows progress, each agent’s model kind, and why one failed', () => {
  const html = htmlOf(createElement(AgentsCard, { members: [
    { key: 'c:0', title: 'S02 eSurge review', status: 'failed', model: 'k3-256k', providerProfile: 'kimi-for-coding', reasoningEffort: 'high', error: 'Subagent provider request failed\nstack' },
    { key: 'c:1', title: 'R6-S6 layers review', status: 'working', model: 'gpt-6-sol', providerProfile: 'codex', reasoningEffort: 'high' },
    { key: 'c:2', title: 'R6-S8 CI review', status: 'completed' },
  ] }))
  expectMarkupContainsAll(html, ['Running 3 agents…', 'role="progressbar"', 'codex/gpt-6-sol[high]', 'Subagent provider request failed', '>Subagent provider request failed</span>'])
  expect(html.indexOf('R6-S6 layers review')).toBeLessThan(html.indexOf('S02 eSurge review'))
  expect(html.indexOf('S02 eSurge review')).toBeLessThan(html.indexOf('R6-S8 CI review'))
})

test('an agent summary drops its own stray tags and blank runs but keeps generics in prose', async () => {
  const { agentProse } = await import('../src/desktop/renderer/AgentInspector.js')
  expect(agentProse("I'll read the brief.\n\n\n\n\nNow the diff of Array<string>.\n<diagnostics>\n")).toBe("I'll read the brief.\n\nNow the diff of Array<string>.")
})

test('the Touched card lists the biggest edits, expands in place, and opens the chosen file', async () => {
  const { RailFiles } = await import('../src/desktop/renderer/RailLists.js')
  const files = Array.from({ length: 9 }, (_, i) => ({ path: `src/dir/file${i}.ts`, adds: i * 10, dels: 1, hunks: [], isNew: false }))
  const html = htmlOf(createElement(RailFiles, { files, onOpen: () => {} }))
  expect(html.indexOf('file8.ts')).toBeLessThan(html.indexOf('file7.ts'))
  expectMarkupContainsAll(html, ['aria-expanded="false"', "show this file&#x27;s edits"])
  expect(html).toMatch(/\d+ more/)
  const store = new Store()
  store.openChange('src/dir/file8.ts')
  expect(store.getSnapshot().tab).toBe('changes')
  expect(store.getSnapshot().changesFocus?.path).toBe('src/dir/file8.ts')
})

test('the composer shows the Agents chip beside Plan, auto by default', () => {
  const html = render(snapshot({ currentId: 'c1', currentTitle: 'T' }))
  expect(html).toContain('Agents · Auto')
  expect(html.indexOf('>Plan<')).toBeLessThan(html.indexOf('Agents · Auto'))
  expect(render(snapshot({ currentId: 'c1', currentTitle: 'T', delegationMode: 'eager' }))).toContain('Agents · Eager')
})

test('composer renders expandable steps checklist with remaining count and live focus status', () => {
  const html = render(snapshot({
    turnActive: true, liveFocus: 'Inspecting Antigravity steps bridge',
    todos: [{ id: 'plan-1', content: 'Audit daemon', status: 'completed' }, { id: 'plan-2', content: 'Wire live focus', status: 'in_progress' }, { id: 'plan-3', content: 'Verify release', status: 'pending' }] as unknown as Snapshot['todos'],
  }))
  expectMarkupContainsAll(html, ['Inspecting Antigravity steps bridge', '2 left · 1/3', 'aria-label="Steps"', 'aria-label="Hide steps"', 'Audit daemon', 'Wire live focus', 'Verify release'])
  const doneHtml = render(snapshot({ todos: [{ id: 'plan-1', content: 'Audit daemon', status: 'completed' }, { id: 'plan-2', content: 'Wire live focus', status: 'completed' }] as unknown as Snapshot['todos'] }))
  expectMarkupContainsAll(doneHtml, ['All tasks completed', '>2/2<', 'aria-label="Show steps"'])
  expect(doneHtml).not.toContain('composer-task-summary__steps')
})

test('NotificationToastStack renders clickable artifact, attention, failed, and finished alerts', () => {
  expectMarkupContainsAll(htmlOf(createElement(NotificationToastStack, {
    toasts: [
      { id: 't1', title: 'New artifact', body: 'implementation plan — click to read it', kind: 'artifact', surfaceId: 2, target: { sessionId: 's1', panel: 'docs', artifactId: 'agy:implementation_plan.md' } },
      { id: 't2', title: 'Approval needed', body: 'Deploy fix — Run bun test', kind: 'attention', surfaceId: 3, target: { sessionId: 's2' } },
      { id: 't3', title: 'Task failed', body: 'Provider 500', kind: 'failed', target: { sessionId: 's3' } },
    ],
    onActivate: () => {}, onDismiss: () => {},
  })), ['aria-label="Notifications"', 'data-kind="artifact"', 'Open →', 'data-kind="attention"', 'role="alert"', 'View →', 'data-kind="failed"', 'aria-label="Dismiss New artifact"'])
})
