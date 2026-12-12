// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'

import { Shell, ActivityDetails, AgentsCard, NotificationToastStack, SessionDiagnostics, replyEnds } from '../src/desktop/renderer/App.js'
import { RailStatus } from '../src/desktop/renderer/RailStatus.js'
import { DesktopPage, DesktopRail, frontMatter, keepUnsavedFile, rendersAsDocument, unsavedFile } from '../src/desktop/renderer/DesktopPanels.js'
import { isMacPlatform } from '../src/desktop/renderer/runModeView.js'
import type { Snapshot } from '../src/desktop/renderer/store.js'
import type { SessionRow } from '../src/desktop/renderer/types.js'
import { BlockBuilder } from '../src/desktop/renderer/blocks.js'

test('provider configuration failures retain their error and expose a settings action', () => {
  for (const error of ['Authentication failed: invalid credential', 'Certificate verification failed']) {
    const html = renderToStaticMarkup(createElement(Shell, { snap: snapshot({
      failed: { error, turn: 2, lastUser: 'Continue the task' },
    }) }))
    expect(html).toContain(error)
    expect(html).toContain('Provider settings')
    expect(html).toMatch(/<button class="btn"[^>]*>.*?Retry<\/button>/)
  }
})

/**
 * Renders the presentational shell across connectivity states (SSR, no
 * browser) and guards the composition root: the preload, the security flags,
 * and the store's production start must all be wired, per
 * compositionRoot.test.ts precedent — injected-socket tests prove mechanism,
 * not wiring.
 */

const snapshot = (overrides: Partial<Snapshot>): Snapshot => ({
  connection: 'online',
  cwd: '/repo',
  model: 'kimi',
  currentAgentPreset: 'default',
  agentPresets: [],
  models: [],
  reasoningLevels: [],
  contextTokens: null,
  contextMax: null,
  ttftMs: null,
  tokensPerSecond: null,
  llmDurationMs: 0,
  llmSteps: 0,
  toolDurationMs: 0,
  toolSteps: 0,
  inputTokens: 0,
  outputTokens: 0,
  metricPhase: null,
  metricPhaseStartedAt: null,
  cacheHitRate: null,
  sessions: [],
  live: [],
  fleet: [],
  skillSuggestions: [],
  creatorTrace: [],
  backgroundJobs: [],
  currentId: '',
  currentTitle: '',
  sessionKey: '',
  branch: '',
  daemonWarning: null,
  costUsd: null,
  mcpStatus: {},
  goal: '',
  approval: null,
  question: null,
  interactionHidden: false,
  planMode: false,
  turnActive: false,
  turnFailed: false,
  turnSeconds: 0,
  blocks: [],
  error: null,
  tab: 'activity',
  turnCount: 0,
  queue: [],
  changes: [],
  plan: null,
  log: [],
  failed: null,
  settingsOpen: false,
  settingsTab: 'general',
  paletteOpen: false,
  commands: [],
  pickerOpen: false,
  wsMenuOpen: false,
  sessionMenu: null,
  streamThinking: true,
  taskModalOpen: false,
  providers: [],
  providerModels: {},
  providerModelLoading: [],
  providerModelWarnings: {},
  providerTypes: [],
  permissionMode: '',
  snippets: {},
  ...overrides,
})

const render = (snap: Snapshot): string =>
  renderToStaticMarkup(createElement(Shell, { snap }))

test('the shell renders the right state in every connectivity mode', () => {
  const cases: Array<[string, Snapshot, string[]]> = [
    ['offline', snapshot({ connection: 'offline' }), ['Runtime offline', 'Not connected']],
    ['connecting', snapshot({ connection: 'connecting' }), ['Connecting…']],
    ['online-empty', snapshot({}), ['Describe what you need']],
    [
      'online-turn',
      snapshot({
        turnActive: true,
        turnSeconds: 12,
        blocks: [
          { kind: 'user', id: 1, text: 'map the repo' },
          { kind: 'tools', id: 2, running: true, items: [{ id: 't', verb: 'grep', arg: 'x', dur: '', state: 'working' }] },
          { kind: 'agent', id: 3, text: 'here it is', streaming: true },
        ],
      }),
      ['Working', 'Stop', 'map the repo', 'here it is', 'streamstatus__clock">12s<', 'streamstatus__phrase">Searching for x<', 'data-state="searching"'],
    ],
  ]
  for (const [label, snap, needles] of cases) {
    const html = render(snap)
    for (const needle of needles) {
      expect({ label, needle, found: html.includes(needle) }).toEqual({ label, needle, found: true })
    }
  }
})

test('a runtime newer than the app offers an app update, not a restart that cannot work', async () => {
  const app = await read('renderer/App.tsx')
  const panel = app.slice(app.indexOf("snap.daemonWarning?.startsWith('The app is older')"), app.indexOf("{!snap.daemonWarning && snap.connection !== 'online'"))
  expect(panel.length).toBeGreaterThan(0)
  expect(panel).toContain("store.appUpdateAction('check')")
  expect(panel).toContain('Check for app updates')
  // The restart button stays only in the branch for a runtime older than the app.
  expect(panel.slice(0, panel.indexOf(': snap.daemonWarning &&'))).not.toContain('restartDaemon')
})

test('a stale daemon handshake renders the actionable restart warning', () => {
  const html = render(snapshot({ daemonWarning: 'Daemon is older than the app — restart it.' }))
  expect(html).toContain('Workspace runtime: Runtime update available')
  expect(html).toContain('aria-haspopup="dialog"')
  expect(html).not.toContain('Runtime update needed')
  expect(html).not.toContain('daemon connected')

})

test('a running turn shows live state and a Stop affordance', () => {
  const html = render(snapshot({ turnActive: true, turnSeconds: 8 }))
  expect(html).toContain('Working')
  expect(html).toContain('Stop')
})

test('an approval request renders the three explicit responses', () => {
  const html = render(
    snapshot({ approval: { id: 'a1', action: 'bash', description: 'rm -rf tmp/' } }),
  )
  for (const needle of ['Run this command?', 'Allow once', 'This session', 'Deny']) {
    expect(html).toContain(needle)
  }
})

test('a mid-turn approval flips the header to needs-input even while acting', () => {
  // The card lives in the Activity stream; on Changes/Plan/Log it is not
  // mounted, so the header badge is the only cross-tab signal.
  const html = render(
    snapshot({
      turnActive: true,
      approval: { id: 'a1', action: 'bash', description: 'rm -rf tmp/' },
    }),
  )
  expect(html).toContain('Needs input · acting paused')
  expect(html).toContain('>Review request</button>')
  expect(html).toContain('Stop')
})

const renderStats = (snap: Snapshot): string => renderToStaticMarkup(createElement(SessionDiagnostics, {snap}))
/**
 * The rail as the Shell actually composes it: the snapshot-driven half
 * (status head, goal, agents, touched files) plus the fetching half
 * (background rows and the diagnostics drawer). Asserting against one half
 * alone lets a section silently move out of the rail entirely.
 */
const renderRail = (snap: Snapshot): string => renderToStaticMarkup(createElement(DesktopRail, {
  panel: 'activity', snap, close: () => {}, activityDetails: createElement(ActivityDetails, { snap }),
}))

test('the main window does not render a diagnostic footer', () => {
 const html = render(snapshot({contextTokens:0,contextMax:262000}))
 expect(html).not.toContain('class="status"')
 expect(html).not.toContain('ctx 0k/262k')
  // Statistics live in the Activity card, collapsed; the rail opens on Activity.
  expect(html).toContain('<dl class="session-diagnostics session-diagnostics__values" aria-label="Session statistics">')
 // The rail opens on an Activity tab; every other view is one menu away.
 expect(html).toContain('<button role="tab" aria-selected="true" class="desktop-rail__tabmain" tabindex="0" aria-label="Activity" title="Activity">')
 expect(html).toContain('class="rail-add__trigger"')
 expect(html).toContain('Workspace runtime: Connected')
 expect(html).not.toContain('daemon connected')
 expect(html).not.toContain('build-notice')
})

test('session statistics align metrics and omit duplicate context and connection status', () => {
  const html = renderStats(
    snapshot({
      planMode: true,
      model: 'kimi-for-coding',
      contextTokens: 61_000,
      contextMax: 262_000,
      turnCount: 39,
      llmDurationMs: 515 * 60_000 + 47_000,
      llmSteps: 1_200,
      toolDurationMs: 120_100,
      toolSteps: 906,
      inputTokens: 142_000,
      ttftMs: 8_500,
      tokensPerSecond: 43,
      cacheHitRate: 0.98,
    }),
  )
  expect(html).toContain('<dl class="session-diagnostics session-diagnostics__values" aria-label="Session statistics">')
  for (const needle of ['<dt>Turns</dt><dd>39</dd>', '<dt>Steps</dt><dd>2106</dd>', '<dd>8h 35m</dd>', '2m', '8.5s', '43.0 tokens/s', '<dt>Cache hit</dt><dd>98%</dd>', '142K', 'kimi-for-coding']) {
    expect(html).toContain(needle)
  }
  const acting = renderStats(snapshot({ turnActive: true }))
  expect(acting).not.toContain('connected')
  expect(acting).not.toContain('Context:')
  // A row reading "Unavailable" spends a line to say nothing; an
  // unreported metric is simply absent.
  expect(acting).not.toContain('Unavailable')
  expect(acting).not.toContain('<dt>Cache hit</dt>')
  expect(acting).toContain('<dt>Turns</dt>')
})

test('the optional session statistics shows the git branch and cost only when the wire reports them', () => {
  const bare = renderStats(snapshot({}))
  expect(bare).not.toContain('⎇')
  expect(bare).not.toContain('$')
  const full = renderStats(snapshot({ branch: 'feat/cancel-safe', costUsd: 0.4123 }))
  expect(full).toContain('<dt>Branch</dt><dd>feat/cancel-safe</dd>')
  expect(full).toContain('$0.41')
  // Sub-cent costs keep four decimals; nothing is shown for a free run.
  const tiny = renderStats(snapshot({ costUsd: 0.0041 }))
  expect(tiny).toContain('$0.0041')
  const free = renderStats(snapshot({ costUsd: 0 }))
  expect(free).not.toContain('$')
})

test('no colour is hard-coded past the generated palette', () => {
  const html = render(
    snapshot({
      blocks: [
        { kind: 'user', id: 1, text: 'x' },
        { kind: 'tools', id: 2, running: false, items: [{ id: 't', verb: 'read', arg: 'f', dur: '1s', state: 'done' }] },
      ],
    }),
  )
  expect(html.match(/#[0-9a-fA-F]{6}\b/g) ?? []).toEqual([])
})

// ── Workspace tabs ──────────────────────────────────────────────────────

test('session edits, the plan and the log each render as a view with a way back', () => {
  const changes = [
    { path: 'src/a.ts', adds: 12, dels: 4, isNew: false, hunks: [{ kind: 'add' as const, text: '+ new' }], turn: 1 },
  ]
  const tabs = render(
    snapshot({
      changes,
      plan: { markdown: '# Plan\n- [ ] one\n- [x] two', items: [{ text: 'one', done: false }, { text: 'two', done: true }], turn: 1 },
      log: [{ id: 1, turn: 1, type: 'text_part', summary: 'text=hi' }],
      tab: 'changes',
    }),
  )
  // The rail opens on its Activity tab; Changes is reached through the + menu.
  for (const needle of ['Activity', 'Session edits', 'Conversation', 'src/a.ts', 'Keep all', 'Event log']) {
    expect(tabs).toContain(needle)
  }
  expect(tabs).toContain('+12')
  // The plan's to-dos are an Activity card.
  expect(tabs).toContain('>1/2<')

  const plan = render(snapshot({ tab: 'plan', planMode: true, plan: { markdown: '- [ ] one', items: [{ text: 'one', done: false }], turn: 1 } }))
  expect(plan).toContain('Working plan')

  const log = render(snapshot({ tab: 'log', log: [{ id: 1, turn: 2, type: 'tool_call', summary: 'name=read' }] }))
  expect(log).toContain('tool_call')
  expect(log).toContain('name=read')
})

test('a failed turn renders the error body with retry and resolve affordances', () => {
  const html = render(
    snapshot({ failed: { error: 'provider 429: quota exceeded', turn: 3, lastUser: 'fix it' }, turnFailed: true }),
  )
  for (const needle of ['Turn 3 failed', 'provider 429: quota exceeded', 'Retry', 'Dismiss']) {
    expect(html).toContain(needle)
  }
})

test('offline describes the shared daemon and selected workspace', () => {
  const html = render(snapshot({ connection: 'offline', cwd: '/Users/erfan/Documents/Projects/Xerxes-Agents' }))
  for (const needle of ['Connecting to the shared daemon', 'Retry now', 'Workspace:']) {
    expect(html).toContain(needle)
  }
})

test('the palette surfaces the daemon slash catalog with descriptions', () => {
  const html = render(
    snapshot({
      paletteOpen: true,
      commands: [
        { name: 'undo', description: 'revert the last turn' },
        { name: 'usage', description: 'token and cost usage' },
      ],
    }),
  )
  expect(html).toContain('/undo')
  expect(html).toContain('revert the last turn')
  expect(html).toContain('/usage')
  expect(html).toContain('token and cost usage')
})

test('a steering queue renders visibly above the composer', () => {
  const html = render(snapshot({ turnActive: true, queue: [{ id: 1, text: 'also cover the replay path' }] }))
  expect(html).toContain('Queued messages')
  expect(html).toContain('Hide queued message from view')
  expect(html).toContain('also cover the replay path')
})

test('the settings modal opens on its cards and reads daemon state', () => {
  const general = render(snapshot({ settingsOpen: true, settingsTab: 'general' }))
  for (const needle of ['Settings', 'General', 'Theme', 'Models &amp; providers', 'Permissions']) {
    expect(general).toContain(needle)
  }
  const models = render(
    snapshot({
      settingsOpen: true,
      settingsTab: 'models',
      model: 'kimi-for-coding',
      models: [{ id: 'kimi-for-coding', provider: 'kimi' }, { id: 'z-ai/glm-5.2', provider: 'z-ai' }],
      providers: [
        { name: 'kimi', provider: 'kimi', model: 'kimi-for-coding', active: true, baseUrl: 'https://api.moonshot.cn/v1' },
        { name: 'zai', provider: 'z-ai', model: 'glm-5.2', active: false, baseUrl: 'https://api.z.ai/api/coding/paas/v4' },
      ],
    }),
  )
  expect(models).toContain('kimi-for-coding')
  expect(models).toContain('Discovered models<span class="settings-section__count">2</span>')
  expect(models).toContain('z-ai/glm-5.2')
  // Provider rows are live switches, not a static list.
  expect(models).toContain('Providers</div>')
  expect(models).toContain('>Use</button>')
  expect(models).toContain('title="make zai the active profile"')
  // TUI parity: the profile CRUD surface the /provider flow offers.
  expect(models).toContain('>Add provider profile<')
  expect(models).toContain('title="Remove profile: zai"')
  // The active profile offers Edit but no Delete — switch away first.
  expect(models).toContain('title="Edit kimi"')
  expect(models).not.toContain('title="Remove profile: kimi"')
  const unavailable = render(snapshot({ settingsOpen: true, settingsTab: 'models', providerError: 'Profile file is unreadable' }))
  expect(unavailable).toContain('Profile file is unreadable')
  expect(unavailable).toContain('Retry loading providers')
  expect(unavailable).not.toContain('No saved provider profiles')
  const permissions = render(snapshot({ settingsOpen: true, settingsTab: 'permissions', permissionMode: 'auto' }))
  // The reported mode is the pressed option, not a caption restating it.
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
      const renderProviders = (overrides: Partial<Snapshot> = {}) => renderToStaticMarkup(createElement(SettingsModal, { snap: snapshot({
        settingsOpen: true, settingsTab: 'models', storageScope: 'ssh:fixture-host', providers: [provider], providerRelay: null, ...overrides,
      }) }))
      // An unused profile is selectable on the host without first creating a relay.
      expect(renderProviders()).toContain('Run on the server')
      const relay = { bound: true, live: true, profile: name, model: provider.model, requests: 0, inFlight: 0 }
      expect(renderProviders({ providerRelay: relay })).toContain('Run on the server')
      expect(renderProviders({ providerRelay: { ...relay, profile: 'another-provider' } })).toContain('Run on the server')
      // Already using host credentials needs no second switch. Local and keyed rows never get one.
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
  const html = render(snapshot({
    settingsOpen: true,
    settingsTab: 'agents',
    agentPresets: [
      { id: 'default', name: 'Default', description: 'Full coding agent', trust: 'system', isDefault: true, manageable: false },
      { id: 'creator', name: 'Creator', description: 'Authors presets', trust: 'system', isDefault: false, manageable: false },
      { id: 'my-agent', name: 'My Agent', description: 'Custom', trust: 'user', isDefault: false, manageable: true },
    ],
  }))
  for (const needle of ['Agent presets', 'Draft a custom preset with Creator mode', 'Built-in', 'Custom', 'Set default', 'Duplicate', 'Open folder', 'Delete']) {
    expect(html).toContain(needle)
  }
})

test('a plan-review question renders markdown with approve / keep-planning', () => {
  const html = render(
    snapshot({
      planMode: true,
      plan: { markdown: '# Cancel-safe loop\n- [ ] reproduce', items: [{ text: 'reproduce', done: false }], turn: 1 },
      question: {
        requestId: 'q1',
        toolCallId: '',
        items: [{ id: 'answer', question: 'Review the plan before acting on it', options: ['Approve plan — start acting', 'Keep planning'], allowFreeform: true }],
      },
    }),
  )
  for (const needle of ['Plan review', 'Cancel-safe loop', 'Approve plan — start acting', 'Keep planning', 'feedback for the next revision']) {
    expect(html).toContain(needle)
  }
})

test('checkpoint markers and edit stats render in the activity feed', () => {
  const html = render(
    snapshot({
      blocks: [
        {
          kind: 'tools',
          id: 1,
          running: false,
          items: [{ id: 't1', verb: 'edit', arg: 'src/a.ts', dur: '0.7s', state: 'done', path: 'src/a.ts', diff: { adds: 21, dels: 6 } }],
        },
        { kind: 'checkpoint', id: 2, turn: 1, adds: 21, dels: 6 },
      ],
    }),
  )
  expect(html).toContain('<details class="activity-group">')
  expect(html).not.toContain('Checkpoint')
  expect(html).not.toContain('turn 1 end')
})

test('a turn that edited files ends with a Files changed card listing only that turn', () => {
  const html = render(
    snapshot({
      blocks: [
        { kind: 'tools', id: 1, running: false, items: [{ id: 't1', verb: 'edit', arg: 'src/a.ts', dur: '0.7s', state: 'done', path: 'src/a.ts', diff: { adds: 21, dels: 6 } }] },
        { kind: 'checkpoint', id: 2, turn: 2, adds: 21, dels: 6 },
      ],
      changes: [
        { path: 'src/a.ts', adds: 21, dels: 6, isNew: false, hunks: [], turn: 2 },
        { path: 'src/old.ts', adds: 3, dels: 1, isNew: false, hunks: [], turn: 1 },
      ],
    }),
  )
  // The inspector also lists every touched file; check only inside the card.
  const card = /<section class="fileschanged"[\s\S]*?<\/section>/.exec(html)?.[0] ?? ''
  expect(card).not.toBe('')
  expect(card).toContain('src/a.ts')
  expect(card).not.toContain('src/old.ts')
  expect(card).toContain('+21')
})

test('the feed groups live reasoning and tools without constructing collapsed execution details', () => {
  const html = render(
    snapshot({
      turnActive: true,
      turnSeconds: 75,
      blocks: [
        {
          kind: 'thinking' as const,
          id: 1,
          text: 'Let me trace how the cursor is rendered\nand cleared, end to end.',
          streaming: true,
        },
        {
          kind: 'tools' as const,
          id: 2,
          running: false,
          items: [{ id: 't1', verb: 'bash', arg: 'grep -rn caret src/', dur: '0.4s', state: 'done' as const }],
        },
        { kind: 'agent' as const, id: 3, text: 'The caret tails only the live run now.', streaming: false },
      ],
    }),
  )
  expect(html).toContain('<details class="activity-group is-running">')
  expect(html).toContain('Working')
  // Nothing is running inside the group; the live reasoning explains the wait.
  expect(html).toContain('Thinking')
  expect(html).not.toContain('and cleared, end to end.')
  expect(html).not.toContain('grep -rn caret src/')
  expect(html).not.toContain('execution-row')
  // The live status line names what the model is doing and carries the turn clock.
  expect(html).toContain('streamstatus__phrase">Thinking…<')
  expect(html).toContain('streamstatus__clock">1m 15s<')
  expect(html).toContain('<span class="agent-orb" data-state="solving"')
})

test('the first tool call has a collapsed section before any result or later activity arrives', () => {
  const builder = new BlockBuilder()
  builder.push('tool_call', { id: 'call-1', name: 'exec_command', arguments: { cmd: 'bun test' } })
  const html = render(snapshot({ turnActive: true, blocks: builder.snapshot(true) }))
  expect(html).toContain('<details class="activity-group is-running">')
  expect(html).toContain('Working')
  // The header says what is happening, not which registry entry is running.
  expect(html).toContain('Running bun test')
  expect(html).not.toContain('Ran 1 command')
  expect(html).not.toContain('execution-row')
})

test('completed, failed, and cancelled calls stay collapsed with outcomes visible', () => {
  for (const error of ['', 'Permission denied', 'Cancelled by user']) {
    const builder = new BlockBuilder()
    builder.push('tool_call', { id: 'call-1', name: 'exec_command', arguments: { cmd: 'bun test' } })
    builder.push('tool_result', { tool_call_id: 'call-1', return_value: 'large output', error })
    const html = render(snapshot({ blocks: builder.snapshot(true) }))
    expect(html).toContain('<details class="activity-group">')
    expect(html).toContain('Ran 1 command')
    expect(html.includes('1 failed')).toBe(Boolean(error))
    expect(html).not.toContain('large output')
  }
})

test('a pending tool approval stays visible outside the collapsed activity section', () => {
  const builder = new BlockBuilder()
  builder.push('tool_call', { id: 'call-1', name: 'exec_command', arguments: { cmd: 'bun test' } })
  const html = render(snapshot({ blocks: builder.snapshot(true), approval: { id: 'approval-1', toolCallId: 'call-1', action: 'exec_command', description: 'Run tests' } }))
  expect(html).toContain('<details class="activity-group is-running">')
  expect(html).not.toContain('execution-row')
  expect(html).toContain('Run tests')
})

test('a nonzero command result is visible as failed in the collapsed group header', () => {
  const builder = new BlockBuilder()
  builder.push('tool_call', { id: 'call-1', name: 'exec_command', arguments: { cmd: 'bun test' } })
  builder.push('tool_result', { tool_call_id: 'call-1', return_value: { exitCode: 2, stderr: 'Test failed' } })
  const html = render(snapshot({ blocks: builder.snapshot(true) }))
  expect(html).toContain('<details class="activity-group">')
  expect(html).toContain('1 failed')
  expect(html).not.toContain('execution-row')
})

// ── Workspace switcher (mockup 16) ──────────────────────────────────────

test('the first thinking delta creates a closed working group', () => {
  const html = render(snapshot({ turnActive: true, blocks: [{kind:'thinking',id:1,text:'private reasoning body',streaming:true}] }))
  expect(html).toContain('<details class="activity-group is-running">')
  expect(html).toContain('Working')
  expect(html).toContain('Thinking')
  expect(html).not.toContain('private reasoning body')
})

test('the sidebar and composer expose the current workspace', () => {
  const html = render(snapshot({ cwd: '/Users/erfan/Documents/Projects/EasyDeL' }))
  expect(html).toContain('studio-side-bottom')
  expect(html).toContain('EasyDeL')
})

test('the workspace menu lists known folders current-first with an add row', () => {
  const html = render(
    snapshot({
      cwd: '/repo',
      wsMenuOpen: true,
      sessions: [
        { id: 's1', key: 'k1', title: 'a', cwd: '/other', status: 'idle', turns: 1, messages: 2, age: '2h', untitled: false, current: false, kind: 'main' },
        { id: 's2', key: 'k2', title: 'b', cwd: '/repo', status: 'idle', turns: 2, messages: 4, age: '1h', untitled: false, current: true, kind: 'main' },
      ],
    }),
  )
  for (const needle of ['wsmenu', 'Workspaces', 'Add workspace…']) {
    expect(html).toContain(needle)
  }
  // Current workspace is marked, and the home group leads the list.
  const menu = html.slice(html.indexOf('<div class="wsmenu"'))
  expect(menu).toContain('<div class="wsrow is-cur" aria-current="true">')
  expect(menu.indexOf('/repo')).toBeLessThan(menu.indexOf('Switch to /other'))
  // The tick used to be a literal '✓'; it is an SVG icon now, so assert on
  // the marker element rather than on a character the icon set owns.
  expect(menu).toContain('<span class="kbd" aria-hidden="true"><svg')
})

// ── Right rail run list (mockup 01) ─────────────────────────────────────

test('nonempty plans appear only in the pinned composer summary', () => {
  const html = render(
    snapshot({
      turnActive: true,
      plan: {
        markdown: '- [x] one\n- [ ] two\n- [ ] three',
        items: [{ text: 'one', done: true }, { text: 'two', done: false }, { text: 'three', done: false }],
        turn: 2,
      },
    }),
  )
  expect(html).toContain('aria-label="Current task"')
  expect(html).toContain('>1/3</span>')
  expect(html).not.toContain('class="todos"')
  // Pinned inside the composer area, above the input card (Claude Code's stack).
  expect(html.indexOf('aria-label="Current task"')).toBeGreaterThan(html.indexOf('class="composer-wrap"'))
  expect(html.indexOf('aria-label="Current task"')).toBeLessThan(html.indexOf('class="composer-dock"'))
})

test('the live subagent roster is the Activity rail’s Agents card', () => {
  const fleet = [
    { id: 'f1', key: 'f1', title: 'Analyze libs/eyvan', status: 'working', age: '', current: false, kind: 'subagent' as const, turns: 0, messages: 0, cwd: '', untitled: false },
    { id: 'f2', key: 'f2', title: 'Analyze the OCI pipeline', status: 'completed', age: '', current: false, kind: 'subagent' as const, turns: 0, messages: 0, cwd: '', untitled: false },
  ]
  const html = render(snapshot({ currentId: 'c1', currentTitle: 'T', fleet }))
  expect(html).toContain('aria-label="Agents"')
  expect(html).toContain('1 working')
  const details = renderToStaticMarkup(createElement(ActivityDetails, {snap:snapshot({fleet})}))
  expect(details).toContain('Analyze libs/eyvan')
  expect(details).toContain('Analyze the OCI pipeline')
})

test('the rail surfaces skill suggestions with observed tool telemetry', () => {
  const html = renderRail(snapshot({
    skillSuggestions: [{
      skillName: 'release-checklist',
      description: 'Repeat the verified release sequence.',
      version: '0.1.0',
      sourcePath: '/tmp/release/SKILL.md',
      toolCount: 4,
      uniqueTools: ['Read', 'Bash'],
    }],
  }))
  expect(html).toContain('Skills this task used · 1')
  expect(html).toContain('release-checklist')
  expect(html).toContain('4 tool calls · Read, Bash')
})

test('the rail separates legacy template-forge traces from Creator mode', () => {
  const html = renderRail(snapshot({
    creatorTrace: [{
      action: 'define',
      name: 'briefing',
      version: '0.1.0',
      status: 'ok',
      detail: '',
      at: '2026-03-24T10:00:00.000Z',
    }],
  }))
  expect(html).toContain('Template forge · legacy')
  expect(html).toContain('define · briefing@0.1.0')
  expect(html).toContain('data-state="ok"')
})

test('agents stay visible in the conversation when the tool calls around them are folded', () => {
  const html = render(
    snapshot({
      currentId: 'c1',
      currentTitle: 'T',
      backgroundJobs: [{ id: 'bg-1', title: 'summarize the week', status: 'working' }],
      blocks: [
        { kind: 'tools' as const, id: 1, running: false, items: [{ id: 't1', verb: 'spawn agents', arg: '2 agents', dur: '', state: 'done' as const }] },
        {
          kind: 'agents' as const,
          id: 2,
          members: [
            { key: 't1:0', title: 'Map entry points', status: 'working' },
            { key: 't1:1', title: 'Map hot paths', status: 'failed' },
          ],
        },
      ],
    }),
  )
  // The spawn call folds into its work group; the agents it started do not.
  // Claude Code never hides running agents behind a collapsed tool list.
  expect(html).toContain('<details class="activity-group">')
  expect(html).toContain('Started 2 agents')
  const conversation = html.slice(0, html.indexOf('</main>'))
  expect(conversation).toContain('Map entry points')
  expect(conversation.indexOf('Map entry points')).toBeGreaterThan(conversation.indexOf('</details>'))
  expect(conversation).toContain('Running 2 agents…')
  // The rail lists agents as flat rows sorted by urgency, so a provisional
  // spawn is still named and a finished one never outranks a live one.
  expect(html).toContain('awaiting runtime status')
  expect(html.indexOf('Map entry points')).toBeLessThan(html.indexOf('Map hot paths'))
  expect(html).not.toContain('agent-roster__history')
})

// ── Sidebar keeps the current task in its group (mockup 07) ─────────────

test('the current session stays in the sidebar with live status, not excluded', () => {
  const html = render(
    snapshot({
      cwd: '/repo',
      currentId: 'cur123',
      currentTitle: 'Ship cancel-safe loop',
      turnActive: true,
      turnSeconds: 9,
      turnCount: 3,
      sessions: [
        { id: 's1', key: 'k1', title: 'Old chat', cwd: '/repo', status: 'idle', turns: 4, messages: 8, age: '1d', untitled: false, current: false, kind: 'main' },
      ],
    }),
  )
  // The open session renders as a row with its live acting state…
  expect(html).toContain('Ship cancel-safe loop')
  expect(html).toContain('Working')
  expect(html).toContain('is-current')
  // …inside the current workspace group, next to the folder's history.
  expect(html).toContain('Old chat')
})

test('session rows show active state without repetitive idle turn counts', () => {
  const acting = render(snapshot({ cwd: '/repo', currentId: 'c1', currentTitle: 'T', turnActive: true, turnSeconds: 4, turnCount: 1 }))
  // The status subline and the right-aligned age ride separate spans.
  expect(acting).toContain('acting')
  expect(acting).toContain('sess__age')
  const idle = render(snapshot({ cwd: '/repo', currentId: 'c1', currentTitle: 'T', turnActive: false, turnCount: 2 }))
  expect(idle).not.toContain('2 turns')
})

// ── Session context menu (mockup 08) ────────────────────────────────────

test('the session context menu offers open, rename, copy id and delete', () => {
  const html = render(
    snapshot({ sessionMenu: { id: 'aa19f402', key: 'aa19f402', title: 'Ship loop', x: 40, y: 60 } }),
  )
  for (const needle of ['Session actions', 'Open', 'Rename…', 'Copy ID', 'Export as Markdown', 'Delete…']) {
    expect(html).toContain(needle)
  }
  // Delete is backed by session.delete; items with no wire capability stay absent.
  expect(html).not.toContain('Move to worktree')
})

test('the session context menu sits above its own dismiss scrim, so its items receive clicks', async () => {
  // The menu renders after a clear .backdrop that closes it on click. When the
  // menu's z-index was below the scrim's, every click on Copy ID or Delete hit
  // the scrim and only closed the menu.
  const css = await read('renderer/app.css')
  const zIndex = (selector: string): number => {
    const block = css.match(new RegExp(`^${selector.replace('.', '\\.')} \\{([^}]*)\\}`, 'm'))?.[1] ?? ''
    const value = block.match(/z-index:\s*(\d+)/)?.[1]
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
  // Copy ID prefers the async Clipboard API and keeps the execCommand fallback.
  expect(app).toContain('navigator.clipboard')
  expect(app).toContain("document.execCommand('copy')")
  // A pending delete renders the confirm step with its progress label.
  const pending = render(snapshot({ sessionMenu: { id: 'aa19f402', key: 'aa19f402', title: 'Ship loop', x: 40, y: 60, pending: true } }))
  expect(pending).toContain('Deleting…')
  expect(pending).toContain('removed permanently')
})

test('the session context menu rename mode renders an inline field', () => {
  const html = render(
    snapshot({ sessionMenu: { id: 'aa19f402', key: 'aa19f402', title: 'Ship loop', x: 40, y: 60 } }),
  )
  // SSR renders the closed state; the rename input mounts on user action.
  expect(html).not.toContain('menu__rename')
})

// ── Stream thinking switch (mockup 10) ──────────────────────────────────

test('the general card renders creator policy and the stream-thinking switch', () => {
  const html = render(snapshot({ settingsOpen: true }))
  expect(html).toContain('Creator mode')
  expect(html).toContain('Create and manage presets for future sessions')
  expect(html).toContain('Stream thinking')
  expect(html).toContain('switch is-on')
})

test('streamThinking off hides live thinking blocks but keeps the tool runs', () => {
  const blocks = [
    { kind: 'thinking' as const, id: 1, text: 'secret plan', streaming: true },
    { kind: 'tools' as const, id: 2, running: false, items: [{ id: 't1', verb: 'grep', arg: 'x', dur: '', state: 'done' }] },
    { kind: 'agent' as const, id: 3, text: 'answer' },
  ]
  const on = render(snapshot({ blocks }))
  expect(on).toContain('Working')
  expect(on).not.toContain('secret plan')
  const off = render(snapshot({ blocks, streamThinking: false }))
  expect(off).not.toContain('secret plan')
  expect(off).toContain('Ran 1 search')
  expect(off).toContain('answer')
})

// ── New-task modal (mockup 18) ──────────────────────────────────────────

test('specialized creation is removed from primary session navigation', () => {
  const html = render(snapshot({ currentAgentPreset: 'creator' }))
  expect(html).toContain('Creator mode')
  expect(html).not.toContain('Start a fresh DSH-style Creator mode session')
  expect(html).toContain('Skills &amp; tools')
  expect(html).toContain('Scheduled jobs')
})

test('the new-task modal renders accessible editable controls', () => {
  const html = render(snapshot({ taskModalOpen: true, permissionMode: 'auto' }))
  expect(html).toContain('New task')
  expect(html).toContain('Objective')
  expect(html).toContain('Review plan before changes')
  expect(html).toContain('Start task')
  expect(html).toContain('select aria-label="Model"')
  expect(html).not.toContain('Change the model from the composer chip once the task starts')
  expect(html).toContain('Cancel')
  expect(html).toContain('switch is-on')
  // Per TASK, not per workspace: the daemon pins the mode to the session,
  // so "in this workspace" promised the next task would inherit it.
  expect(html).toContain('Approvals for this task: auto')
  expect(html).not.toContain('approvals in this workspace')
  // The "change" affordance is a real control, not a bare <u>.
  expect(html).toContain('<button class="linkish">change</button>')
  // No fabricated worktree slots: the current folder, the folder picker,
  // and the worktree creator only — never a pretend list of slots.
  expect(html).not.toContain('· main')
  expect(html).toContain('Create worktree…')
})

test('the task modal stays closed by default and keeps worktree wording out', () => {
  const html = render(snapshot({}))
  expect(html).not.toContain('Start task')
})

// ── Changes undo (mockup 03) ────────────────────────────────────────────

test('the changes tab offers per-file and whole-list undo', () => {
  const html = render(
    snapshot({
      tab: 'changes',
      changes: [{ path: 'src/a.ts', adds: 2, dels: 1, isNew: false, hunks: [{ kind: 'add', text: 'new' }] }],
    }),
  )
  expect(html).toContain('Undo all')
  expect(html).toContain('>undo<')
  expect(html).toContain('Reverse this session&#x27;s recorded edits to this file')
})

// ── MCP settings card (mockup 19) ───────────────────────────────────────

test('the MCP card renders connected and failed servers from the daemon', () => {
  const html = render(
    snapshot({
      settingsOpen: true,
      settingsTab: 'mcp',
      mcpStatus: {
        filesystem: { connected: true, tools: 11, resources: 2, prompts: 1 },
        sqlite: { connected: false, tools: 0, resources: 0, prompts: 0, lastError: 'connect ECONNREFUSED' },
      },
    }),
  )
  expect(html).toContain('MCP servers')
  expect(html).toContain('filesystem')
  expect(html).toContain('connected · 11 tools · 2 resources · 1 prompts')
  expect(html).toContain('not connected — connect ECONNREFUSED')
  expect(html).toContain('Reconnect all servers')
  expect(html).toContain('~/.xerxes/mcp.json')
})

test('the MCP card waits for status before declaring an empty configuration', () => {
  const html = render(snapshot({ settingsOpen: true, settingsTab: 'mcp' }))
  expect(html).toContain('Checking server status')
  expect(html).not.toContain('No MCP servers configured')
  expect(html).toContain('~/.xerxes/mcp.json')
})

test('the composer goal badge follows parseGoal, not raw goal-text truthiness', () => {
  // The daemon answers an empty /goal query with prose and the store keeps
  // that string verbatim — truthiness alone lit the badge with no goal set.
  const none = render(snapshot({ goal: 'No goal is currently set.\nUsage: /goal [<objective>|clear|edit <objective>|pause|resume]' }))
  expect(none).not.toContain('goal set</span>')
  expect(none).not.toContain('◎ goal set')

  const armed = render(snapshot({ goal: 'Goal created\nStatus: active\nObjective: ship the release\nRounds: 0/20\nActivation: armed' }))
  expect(armed).toContain('aria-label="Current task"')
  expect(armed).toContain('ship the release')
})

// ── Composition-root wiring ─────────────────────────────────────────────

test('feed rows are scoped (.frow) and provider rows stack name over detail', async () => {
  // The feed's flat-row classes must not collide with the settings lists'
  // `.row` grammar — an unscoped `.row` restyle ran provider names and their
  // detail lines together on one baseline.
  const [css, app] = await Promise.all([read('renderer/app.css'), read('renderer/App.tsx')])
  expect(css).toMatch(/^\.frow \{/m)
  expect(app).toContain('<ToolCallRow')
  expect(app).not.toContain('className="row row--tool"')

  const models = render(
    snapshot({
      settingsOpen: true,
      settingsTab: 'models',
      providers: [{ name: 'zai', provider: 'zhipu', model: 'glm-5.2', active: true, baseUrl: 'https://api.z.ai/api/coding/paas/v4' }],
    }),
  )
  // Provider cards: name over model over detail, Edit, and no Delete on the
  // active profile.
  expect(models).toContain('provcard__main')
  expect(models).toContain('<span class="provcard__model">zai · glm-5.2</span>')
  expect(models).toContain('in use')
  expect(models).toContain('title="Edit zai"')
  expect(models).not.toContain('title="Delete zai"')
})

test('the provider form is wire-fed: registry dropdown, env fallback, default endpoint', async () => {
  // The sheet mounts on local state (not SSR-visible), so guard the wiring
  // at the source: the dropdown reads providerTypes, the key placeholder
  // names the registry's env var, and Base URL shows the registry default.
  const overlays = await read('renderer/Overlays.tsx')
  expect(overlays).toContain('snap.providerTypes')
  expect(overlays).toContain('<select')
  expect(overlays).toContain('leave blank to use $')
  expect(overlays).toContain('Provider default —')
  expect(overlays).toContain('leave blank to keep the stored key')

  // Rendered for real: the dropdown lists the daemon's registry, and the
  // env fallback + registry default ride the selected type.
  const { ProviderForm } = await import('../src/desktop/renderer/Overlays.js')
  const form = renderToStaticMarkup(
    createElement(ProviderForm, {
      snap: snapshot({
        providerTypes: [
          { name: 'zhipu', baseUrl: 'https://api.z.ai/api/coding/paas/v4', apiKeyEnv: 'ZHIPU_API_KEY' },
          { name: 'custom', baseUrl: '', apiKeyEnv: 'CUSTOM_API_KEY' },
        ],
      }),
      editing: null,
      onCancel: () => {},
    }),
  )
  expect(form).toContain('<select')
  expect(form).toContain('>zhipu</option>')
  expect(form).toContain('>custom</option>')
  expect(form).toContain('Customized settings')

  const editing = { name: 'zai', provider: 'zhipu', model: 'glm-5.2', active: true, baseUrl: '' }
  const editForm = renderToStaticMarkup(
    createElement(ProviderForm, {
      snap: snapshot({
        providers: [editing],
        providerModels: { zai: ['glm-5.3-flash', 'glm-5.2'] },
      }),
      editing,
      onCancel: () => {},
    }),
  )
  expect(editForm).toContain('Models · 2 discovered')
  expect(editForm).toContain('glm-5.3-flash')
  expect(editForm).toContain('Fetch this provider’s models')
})

test("editing a saved provider retains an unlisted type and associates every editable field label", async () => {
  const { ProviderForm } = await import("../src/desktop/renderer/Overlays.js")
  for (const providerTypes of [[], [{ name: "openai", baseUrl: "https://api.openai.com/v1", apiKeyEnv: "OPENAI_API_KEY" }]]) {
    const form = renderToStaticMarkup(createElement(ProviderForm, {
      snap: snapshot({ providerTypes }),
      editing: { name: "Saved custom", provider: "custom-adapter", model: "custom-model", active: false, baseUrl: "http://localhost:1234/v1" },
      onCancel: () => {},
    }))
    if (providerTypes.length) expect(form).toContain('value="custom-adapter" selected="">custom-adapter (saved type)</option>')
    else expect(form).toContain('value="custom-adapter"')
    for (const label of ["Name", "Provider", "API key", "Model", "Base URL"]) {
      const id = new RegExp('<label for="([^"]+)">' + label + '(?: <span class="field__optional">optional</span>)?</label>').exec(form)?.[1]
      expect(id).toBeDefined()
      expect(form).toContain('id="' + id + '"')
    }
  }
})

const DESKTOP = join(import.meta.dir, '..', 'src', 'desktop')
const read = (relative: string): Promise<string> => readFile(join(DESKTOP, relative), 'utf8')

test('main.ts wires the preload through an intact security posture', async () => {
  const [main, ipc] = await Promise.all([read('main.ts'), read('main/ipc.ts')])
  expect(main).toContain('preload:')
  expect(main).toContain('registerDaemonBridge')
  // The single call channel lives on the bridge surface.
  expect(ipc).toContain("'daemon:call'")
  expect(ipc).toContain("'daemon:event'")
  expect(main).toContain('contextIsolation: true')
  expect(main).toContain('nodeIntegration: false')
  expect(main).toContain('sandbox: true')
  expect(main).toContain("const APP_NAME = 'Xerxes Agents'")
  expect(main).toContain('app.setName(APP_NAME)')
  expect(main).toContain('title: APP_NAME')
})

test('desktop launch metadata names the product instead of the Electron runtime', async () => {
  const [builder, packager, runner, html, packageJson] = await Promise.all([
    readFile(join(DESKTOP, '..', '..', 'scripts', 'buildDesktop.ts'), 'utf8'),
    readFile(join(DESKTOP, '..', '..', 'scripts', 'packageDesktopMac.ts'), 'utf8'),
    readFile(join(DESKTOP, '..', '..', 'scripts', 'runDesktop.ts'), 'utf8'),
    read('renderer/index.html'),
    readFile(join(DESKTOP, '..', '..', 'package.json'), 'utf8'),
  ])
  expect(builder).toContain("productName: 'Xerxes Agents'")
  expect(builder).toContain("main: 'main.js'")
  expect(packager).toContain("replacePlistString(plist, 'CFBundleDisplayName', productName)")
  expect(packager).toContain("replacePlistString(plist, 'CFBundleExecutable', productName)")
  expect(packager).toContain("replacePlistString(plist, 'CFBundleIdentifier', 'dev.xerxes.agents')")
  expect(packager).toContain('brandHelperBundles')
  expect(packager).toContain('`${productName} Helper${suffix}`')
  expect(runner).toContain("'Xerxes Agents.app'")
  expect(html).toContain('<title>Xerxes Agents</title>')
  expect(packageJson).toContain('bun scripts/runDesktop.ts')
  expect(packageJson).not.toContain('bunx electron dist/desktop')
})

test('the event channel ships one frame object the preload can parse', async () => {
  // ipc sends; preload's cleanEvent validates a single {type, payload} frame.
  // Sending (type, payload) as two args once made cleanEvent parse the type
  // STRING as a frame and silently drop every daemon event.
  // The bridge methods live in bridgeApi.ts, shared by the preload and the VS Code webview.
  const [ipc, bridge] = await Promise.all([read('main/ipc.ts'), read('bridgeApi.ts')])
  expect(ipc).toMatch(/send\('daemon:event',\s*\{\s*type,\s*payload\s*\}\)/)
  expect(bridge).toContain('const { type, payload } = frame as')
})

test('the preload exposes narrow validated capabilities, never raw ipcRenderer', async () => {
  const [preload, bridge, main] = await Promise.all([read('preload.ts'), read('bridgeApi.ts'), read('main.ts')])
  expect(preload).toContain("contextBridge.exposeInMainWorld('xerxes', createBridge(")
  expect(bridge).toContain('call<')
  expect(bridge).toContain('onEvent(')
  expect(bridge).toContain('openPath(path: unknown)')
  expect(bridge).not.toContain('ipcRenderer')
  expect(main).toContain("handle('native:preset:open-path'")
  expect(main).toContain("relative(root, candidate)")
  expect(preload).not.toMatch(/exposeInMainWorld\(\s*'xerxes'\s*,\s*ipcRenderer/)
})

test('the renderer actually starts the store in production', async () => {
  const app = await read('renderer/App.tsx')
  expect(app).toContain('store.start()')
})


test('settings notices preserve the welcome screen while errors and real conversation replace it', () => {
  const notice = { kind: 'notice' as const, id: 901, error: false, text: 'Thinking: medium.' }
  const html = render(snapshot({ blocks: [notice] }))
  expect(html).toContain('welcome__wordmark')
  expect(html).toContain('Thinking: medium.')
  expect(html).toContain('welcome-notices')
  const error = render(snapshot({ blocks: [{ ...notice, error: true, text: 'Provider failed' }] }))
  expect(error).not.toContain('welcome__wordmark')
  expect(error).toContain('Provider failed')
  expect(error).toContain('tool-timeline__inline-error')
  expect(error).not.toContain('Runtime error')
  expect(error).not.toContain('tool-timeline__pill--failed')
})


test('skills and agents are durable pages, task context is nonmodal', () => {
  const snap = snapshot({})
  for (const panel of ['agents', 'extensions'] as const) {
    const html = renderToStaticMarkup(createElement(DesktopPage, { panel, snap }))
    expect(html).not.toContain('aria-modal')
    expect(html).toContain(panel === 'agents' ? 'Draft agent' : 'Search skills and tools')
  }
  for (const panel of ['files', 'review', 'activity'] as const) {
    const html = renderToStaticMarkup(createElement(DesktopRail, { panel, snap, close() {}, activityDetails: null }))
    expect(html).toContain('aria-label="Task context"')
    expect(html).not.toContain('aria-modal')
    expect(html).toContain('Close task context')
  }
})

test('unsaved Files edits survive the rail closing, switching tab or changing chat', () => {
  // What the editor keeps as the person types; the rail then unmounts.
  const file = { path: './src/notes.md', content: 'saved line\n', version: 'v1', truncated: false }
  keepUnsavedFile('/work/drafts', file, 'saved line\nedited line\n')
  // Reopened later, from another chat in the same workspace.
  const html = renderToStaticMarkup(createElement(DesktopRail, { panel: 'files', snap: snapshot({ cwd: '/work/drafts', sessionKey: 'another-chat' }), close() {}, activityDetails: null }))
  expect(html).toContain('./src/notes.md')
  expect(html).toContain('title="Unsaved changes"')
  expect(html).toContain('>Save<')
  expect(unsavedFile('/work/drafts', './src/notes.md')?.draft).toBe('saved line\nedited line\n')
  // Another workspace's rail does not inherit it, and a revert forgets it.
  const elsewhere = renderToStaticMarkup(createElement(DesktopRail, { panel: 'files', snap: snapshot({ cwd: '/work/other' }), close() {}, activityDetails: null }))
  expect(elsewhere).not.toContain('./src/notes.md')
  keepUnsavedFile('/work/drafts', file, file.content)
  expect(unsavedFile('/work/drafts', './src/notes.md')).toBeUndefined()
})

test('Scheduled jobs is a full page like Agents, Skills & tools and Artifacts, never a modal sheet', () => {
  const snap = snapshot({})
  for (const [panel, label] of [['schedules', 'Scheduled jobs'], ['artifacts', 'Artifacts'], ['agents', 'Agents'], ['extensions', 'Skills &amp; tools']] as const) {
    const html = renderToStaticMarkup(createElement(DesktopPage, { panel, snap }))
    expect(html).toContain(`aria-label="${label}"`)
    expect(html).toContain('class="desktop-page__note"')
    expect(html).not.toContain('desktop-page__bar')
    expect(html).not.toContain('aria-modal')
  }
})

test("agents page exposes its project scope and workspace switch", () => {
  const html = renderToStaticMarkup(createElement(DesktopPage, { panel: "agents", snap: snapshot({ cwd: "/work/project-a" }) }))
  expect(html).toContain("/work/project-a")
  expect(html).toContain("Change workspace…")
  expect(html).toContain('aria-label="Agents"')
  expect(html).toContain('class="specialists"')
  expect(html).toContain('<h2>Project agents</h2>')
  expect(html).not.toContain('agents-hero__eyebrow')
  expect(html).not.toContain('simurgh-mark')
  expect(html).toContain('Write instructions')
})

test('opening any session resets independent pages to Tasks, including the same session', async () => {
  const app = await Bun.file(new URL('../src/desktop/renderer/App.tsx', import.meta.url)).text()
  expect(app).toContain('[snap.cwd, snap.currentId, snap.sessionOpenRevision]')
  expect(app).not.toContain('[snap.cwd, snap.sessionKey]')
})

test('navigation remains available while a turn starts, streams, fails, or completes', () => {
  for (const state of [
    { sessionKey: '' },
    { sessionKey: 'new-session', turnActive: true },
    { sessionKey: 'new-session', turnActive: true, turnSeconds: 30 },
    { sessionKey: 'new-session', turnActive: false, turnFailed: true },
    { sessionKey: 'new-session', turnActive: false, turnCount: 1 },
  ]) {
    const html = render(snapshot(state))
    expect(html).toContain('id="session-sidebar"')
    expect(html).toContain('aria-expanded="true" aria-controls="session-sidebar"')
    expect(html).not.toContain('atelier--focus')
  }
})

test('welcome asks one question, then shows where the task runs under the composer', () => {
  const html = render(snapshot({}))
  expect(html).toMatch(/<h1 class="welcome__wordmark">What (should we work on in <span class="welcome__project">[^<]+<\/span>\?|are we working on\?)<\/h1>/)
  expect(html).not.toContain('welcome__signature')
  expect(html).not.toContain('aria-label="Task starters"')
  expect(html).toContain('aria-label="Where this task runs"')
  expect(html).toContain('class="rail-add__trigger"')
  expect(html.indexOf('welcome__wordmark')).toBeLessThan(html.indexOf('chat__composer-host'))
  expect(html.indexOf('chat__composer-host')).toBeLessThan(html.indexOf('aria-label="Where this task runs"'))
  expect(html).toContain('aria-label="Close Activity"')
  expect(html).toContain('aria-label="Toggle sidebar"')
  expect(html).toContain('aria-hidden="true"')
})

test('saved work with an empty transcript offers continuation instead of a new-task welcome', () => {
  const html = render(snapshot({ goal: 'Status: active\nObjective: Compare research findings', blocks: [] }))
  expect(html).toContain('Continue this task')
  expect(html).toContain('Review activity')
  expect(html).not.toContain('A place to think, build, and finish.')
})

test('rejected session is not presented as a stopped per-project daemon', () => {
  const html = render(snapshot({ connection: 'offline', error: 'rpc -32000: Validation error for session_id: belongs to a main session from a different project' }))
  expect(html).toContain('Session belongs to another workspace')
  expect(html).toContain('Workspace needs attention')
  expect(html).not.toContain('retrying automatically')
  expect(html).not.toContain('Runtime offline')
})

 test('empty todo lists and absent goals produce no task section',()=>{const html=render(snapshot({todos:[],goal:null}));expect(html).not.toContain('0/0 completed');expect(html).not.toContain('No todos in this session');expect(html).not.toContain('aria-label="Current task"')})

/**
 * The rail's status head is the fix for a panel that used to look
 * identical whether the agent was idle, working, or had failed. Each state
 * has to reach the head, and nothing may claim a number the runtime has
 * not actually reported.
 */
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
    const html = renderToStaticMarkup(createElement(RailStatus, { snap: snapshot(overrides) }))
    expect({ tone, found: html.includes(`data-tone="${tone}"`) }).toEqual({ tone, found: true })
    expect({ tone, stop: html.includes('railstatus__stop') }).toEqual({ tone, stop: stoppable })
  }
  expect(renderToStaticMarkup(createElement(RailStatus, { snap: snapshot({ turnActive: true, turnSeconds: 88 }) }))).toContain('1m 28s')
})

test('the status head shows the running tool and omits unreported measurements', () => {
  const working = snapshot({
    turnActive: true,
    contextTokens: 128_000,
    contextMax: 256_000,
    costUsd: 0.42,
    todos: [
      { id: '1', content: 'one', status: 'completed' },
      { id: '2', content: 'two', status: 'in_progress' },
    ],
    blocks: [{ kind: 'tools', id: 1, running: true, items: [{ id: 't', verb: 'exec_command', arg: 'bun test', dur: '', state: 'working' }] }],
  } as Partial<Snapshot>)
  const html = renderToStaticMarkup(createElement(RailStatus, { snap: working }))
  // The rail and the feed header share one phrase for the running call.
  expect(html).toContain('Running bun test')
  expect(html).toContain('1 of 2')
  // To-dos are named as such; "Steps" is the statistics' model and tool step count.
  expect(html).toContain('<dt>To-dos</dt><dd>1 of 2</dd>')
  expect(html).not.toContain('<dt>Steps</dt><dd>1 of 2</dd>')
  expect(html).toContain('50%')
  // Cost rides the header only once the turn is over — mid-turn that slot
  // belongs to the elapsed clock and Stop. (The collapsed statistics below
  // may list it; the rule is about the header line.)
  const head = (markup: string) => markup.slice(0, markup.indexOf('</div>'))
  expect(head(html)).not.toContain('$0.42')
  expect(head(renderToStaticMarkup(createElement(RailStatus, { snap: snapshot({ costUsd: 0.42 }) })))).toContain('$0.42')

  // Context the runtime has not reported must not render as "0 of 256K",
  // which asserts an untouched context rather than an unknown one.
  const unknown = renderToStaticMarkup(createElement(RailStatus, { snap: snapshot({ turnActive: true, contextMax: 256_000 }) }))
  expect(unknown).not.toContain('railstatus__track')
  expect(unknown).not.toContain('context')
})

test('the header view buttons keep one line beside a long task title', async () => {
  // Squeezed by a long title, "Session edits" wrapped onto two lines with its
  // +/− count stacked inside the 28px button.
  const css = await Bun.file(new URL('../src/desktop/renderer/atelier.css', import.meta.url)).text()
  const rule = /:root\[data-layout='claude'\] \.atelier \.chat__view\{([^}]*)\}/.exec(css)?.[1] ?? ''
  expect(rule).toContain('flex:none')
  expect(rule).toContain('white-space:nowrap')
  const title = /:root\[data-layout='claude'\] \.atelier \.chat__head--minimal \.chat__title\{([^}]*)\}/.exec(css)?.[1] ?? ''
  expect(title).toContain('flex:0 1 auto')
})

test('the rail folds its utilities into one drawer instead of six siblings', () => {
  const html = renderRail(snapshot({ changes: [{ path: 'src/a.ts', adds: 5, dels: 2, isNew: false, hunks: [] }] } as Partial<Snapshot>))
  expect(html).toContain('Terminals, monitors and diagnostics')
  // Everything that used to be a top-level section is still reachable.
  for (const needle of ['Open terminals', 'Conversation usage', 'Monitors']) {
    expect(html).toContain(needle)
  }
  // Session statistics sit in the status card, collapsed by default.
  expect(html).toContain('<dl class="session-diagnostics session-diagnostics__values" aria-label="Session statistics">')
  // The touched-files row is a live count that hands off to the edits tab;
  // it must not grow a second diff viewer inside the rail.
  // The count heads the list; the rows carry the per-file deltas.
  expect(html).toContain('>Touched</span>')
  expect(html).toContain('1 file')
  expect(html).toContain('>a.ts</span>')
  expect(html).toContain('+5')
  expect(html).toContain('−2')
})

/**
 * The rail lists agents and touched files as flat rows. AgentRoster's
 * per-agent `<details>`, and its "Past agents" wrapper, turned the rail
 * back into the stack of collapsed triangles this redesign removed.
 */
test('the rail lists agents as rows, ordered by urgency, never folded away', () => {
  const agent = (id: string, title: string, status: string): SessionRow =>
    ({ id, key: id, title, status, age: '', current: false, kind: 'subagent', turns: 0, messages: 0, cwd: '', untitled: false })
  const html = renderRail(snapshot({
    fleet: [
      agent('a', 'Finished one', 'completed'),
      agent('b', 'Broken one', 'failed'),
      agent('c', 'Live one', 'running'),
    ],
  }))
  expect(html).not.toContain('agent-roster__history')
  expect(html).not.toContain('<details class="agent-record"')
  // Working, then failed, then completed.
  expect(html.indexOf('Live one')).toBeLessThan(html.indexOf('Broken one'))
  expect(html.indexOf('Broken one')).toBeLessThan(html.indexOf('Finished one'))
  expect(html).toContain('1 working · 1 failed · 3')
})

test('the rail caps its lists and offers the remainder instead of scrolling forever', () => {
  const agent = (index: number): SessionRow =>
    ({ id: `a${index}`, key: `a${index}`, title: `Agent ${index}`, status: 'completed', age: '', current: false, kind: 'subagent', turns: 0, messages: 0, cwd: '', untitled: false })
  const html = renderRail(snapshot({ fleet: Array.from({ length: 9 }, (_, index) => agent(index)) }))
  expect(html).toContain('3 more')
  expect(html).toContain('Agent 5')
  expect(html).not.toContain('Agent 8')
  // "N more" expands the card in place; it used to navigate to the tab the
  // card already sits on, and so did nothing.
  expect(html).toContain('class="raillist__more" aria-expanded="false"')
})

test('each agent row says what it runs on: profile/model[effort], only as reported', () => {
  const agent = (id: string, details: Partial<NonNullable<SessionRow['agentDetails']>>): SessionRow =>
    ({ id, key: id, title: `Agent ${id}`, status: 'running', age: '', current: false, kind: 'subagent', turns: 0, messages: 0, cwd: '', untitled: false,
      agentDetails: { summary: '', error: '', model: '', filesRead: [], filesWritten: [], ...details } })
  const fleet = [
    agent('a', { model: 'gpt-5', providerProfile: 'openai', reasoningEffort: 'xhigh' }),
    agent('b', { model: 'claude-code/opus', providerProfile: 'claude-code' }),
    agent('c', {}),
  ]
  const rail = renderRail(snapshot({ fleet }))
  expect(rail).toContain('(openai/gpt-5[xhigh])')
  // A profile already in the model id is not repeated; no effort, no bracket.
  expect(rail).toContain('(claude-code/opus)')
  expect(rail).not.toContain('claude-code/claude-code')
  // Nothing reported yet: no empty "()" placeholder.
  expect(rail).not.toContain('()')
})

test('the rail orders touched files by how much changed, not by write order', () => {
  const file = (path: string, adds: number, dels: number) => ({ path, adds, dels, isNew: false, hunks: [], turn: 1 })
  const html = renderRail(snapshot({
    changes: [file('small.ts', 1, 0), file('huge.ts', 200, 40), file('mid.ts', 12, 3)],
  } as Partial<Snapshot>))
  expect(html.indexOf('huge.ts')).toBeLessThan(html.indexOf('mid.ts'))
  expect(html.indexOf('mid.ts')).toBeLessThan(html.indexOf('small.ts'))
  expect(html).toContain('+213')
  expect(html).toContain('−43')
})

/**
 * The rail groups into cards with one emphasised surface. The flat
 * caption-and-rows stack gave three identically-weighted blocks with no
 * focal point, and a status dot on every row in every list turned into
 * texture rather than signal.
 */
test('each rail group is its own card and the status head is the only hero', () => {
  const agent = (id: string, title: string, status: string): SessionRow =>
    ({ id, key: id, title, status, age: '', current: false, kind: 'subagent', turns: 0, messages: 0, cwd: '', untitled: false })
  const html = renderRail(snapshot({
    turnActive: true,
    fleet: [agent('a', 'Live one', 'running'), agent('b', 'Done one', 'completed')],
    changes: [{ path: 'src/a.ts', adds: 5, dels: 2, isNew: false, hunks: [], turn: 1 }],
  } as Partial<Snapshot>))
  expect(html).toContain('railcard railcard--status')
  // Status, agents and touched files each get their own surface.
  expect((html.match(/class="railcard/g) ?? []).length).toBeGreaterThanOrEqual(3)
  // Exactly one hero.
  expect((html.match(/railcard--status/g) ?? []).length).toBe(1)
})

test('every agent row carries a state word so the column edge stays straight', () => {
  const agent = (id: string, title: string, status: string): SessionRow =>
    ({ id, key: id, title, status, age: '', current: false, kind: 'subagent', turns: 0, messages: 0, cwd: '', untitled: false })
  const html = renderRail(snapshot({
    fleet: [agent('a', 'Live one', 'running'), agent('b', 'Done one', 'completed'), agent('c', 'Bad one', 'failed')],
  }))
  // Colour separates them, not presence — omitting the happy path left a
  // gap-toothed right edge.
  expect((html.match(/class="railrow__meta"/g) ?? []).length).toBe(3)
  expect(html).toContain('>working<')
  expect(html).toContain('>completed<')
  expect(html).toContain('>failed<')
  // The dot column is gone; tone lives on the row for the colour rule.
  expect(html).not.toContain('railrow__dot')
  expect(html).toContain('data-state="failed"')
})

test('Usage separates the overview, accounts and models while task statistics stay in Activity', () => {
  const snap = snapshot({ connection: 'online', model: 'gpt-5.3-codex', turnCount: 3, llmSteps: 4, toolSteps: 5, llmDurationMs: 42_000, toolDurationMs: 7_000, ttftMs: 640, tokensPerSecond: 58.4, cacheHitRate: 0.82, cacheReadTokens: 240_000, cacheWriteTokens: 12_000, inputTokens: 51_000, costUsd: 0.37, contextTokens: 64_000, contextMax: 256_000 } as Partial<Snapshot>)
  const usage = renderToStaticMarkup(createElement(DesktopRail, { panel: 'usage', snap, close: () => {}, activityDetails: null }))
  expect(usage).toContain('<button role="tab" aria-selected="true" class="desktop-rail__tabmain" tabindex="0" aria-label="Usage" title="Usage">')
  expect(usage).not.toContain('title="Activity"')
  expect(usage).toContain('role="group" aria-label="Usage view"')
  expect(usage).toContain('aria-pressed="true">Overview</button>')
  expect(usage).toContain('aria-pressed="false">Accounts</button>')
  expect(usage).toContain('aria-pressed="false">Models</button>')
  expect(usage).toContain('aria-label="Refresh usage"')
  // No second copy of the session numbers to drift out of step.
  expect(usage).not.toContain('This session')
  expect(usage).not.toContain('Cache written')
  const card = renderToStaticMarkup(createElement(RailStatus, { snap }))
  for (const needle of ['Session statistics', 'Turns', '>3<', 'Steps', '>9<', 'Model time', 'First response', '640ms', '58.4 tokens/s', 'Cache hit', '79%', 'Cache read', '240K', 'Cache written', '12K', 'Uncached input', '51K', 'Context']) {
    expect(card).toContain(needle)
  }
})

test('a Usage plan card shows its windows with reset countdowns, a balance, or the reason there is nothing', async () => {
  const { ProfileCard } = await import('../src/desktop/renderer/UsagePanel.js')
  const now = 1_800_000_000_000
  const card = (profile: Record<string, unknown>) => renderToStaticMarkup(createElement(ProfileCard, { now, profile: { windows: [], active: false, model: 'm', provider: 'p', ...profile } as never }))
  const codex = card({ profile: 'codex', provider: 'openai-codex', source: 'codex', status: 'ok', plan: 'pro', active: true, fetchedAt: now, windows: [{ label: '5-hour', usedPercent: 18, resetAfterSeconds: 11_520 }, { label: 'weekly', usedPercent: 92, resetsAt: now + (3 * 1_440 + 23 * 60) * 60_000, detail: 'opus' }] })
  expect(codex).toContain('ChatGPT · pro')
  expect(codex).toContain('In use')
  expect(codex).toContain('5-hour')
  expect(codex).toContain('Resets in 3h 12m')
  expect(codex).toContain('Weekly · opus')
  expect(codex).toContain('data-level="full"')
  expect(codex).toContain('Resets in 3d 23h')
  expect(card({ profile: 'router', source: 'openrouter', status: 'ok', balance: '$7.50 left' })).toContain('$7.50 left')
  expect(card({ profile: 'zai', source: 'zai', status: 'error', message: 'The provider rejected the saved key or sign-in (401).' })).toContain('rejected the saved key')
  expect(card({ profile: 'local', provider: 'ollama', status: 'unsupported' })).toContain("doesn&#x27;t publish usage limits")
})

test('the model picker shows each model as its provider names it, grouped under the profile label', async () => {
  const { ModelPicker } = await import('../src/desktop/renderer/Overlays.js')
  const models = [
    { id: 'claude-code/opus[1m]', provider: 'Claude Code', label: 'Opus (1M context)', hint: 'Opus 5.5 with 1M context' },
    { id: 'claude-code/claude-fable-5-1[1m]', provider: 'Claude Code', label: 'Fable', hint: 'Fable 5.1 · Most capable' },
    { id: 'gpt-5', provider: 'codex' },
  ]
  const html = renderToStaticMarkup(createElement(ModelPicker, { snap: snapshot({ models, model: 'claude-code/opus[1m]' } as Partial<Snapshot>), onClose: () => {} }))
  expect(html).toContain('>Claude Code</div>')
  expect(html).toContain('>Opus (1M context)</span>')
  expect(html).toContain('>Fable</span>')
  expect(html).toContain('Fable 5.1 · Most capable')
  // A provider that names nothing shows its id, not an invented name.
  expect(html).toContain('>gpt-5</span>')
  expect(html).toContain('title="claude-code/claude-fable-5-1[1m]"')
})

test('a reply gets one copy row under its last paragraph, copying the whole reply, and none while it runs', () => {
  const blocks = [
    { id: 1, kind: 'user', text: 'first' },
    { id: 2, kind: 'agent', text: 'Looking.', streaming: false },
    { id: 3, kind: 'tools', items: [] },
    { id: 4, kind: 'agent', text: 'Done.', streaming: false },
    { id: 5, kind: 'user', text: 'second' },
    { id: 6, kind: 'agent', text: 'Working on it', streaming: true },
  ] as unknown as Snapshot['blocks']
  const running = replyEnds(blocks, true)
  expect([...running.entries()]).toEqual([[4, { text: 'Looking.\n\nDone.', latest: true }]])
  const settled = replyEnds(blocks.map(block => block.kind === 'agent' ? { ...block, streaming: false } : block) as Snapshot['blocks'], false)
  expect([...settled.keys()]).toEqual([4, 6])
  expect(settled.get(4)!.latest).toBe(false)
  expect(settled.get(6)).toEqual({ text: 'Working on it', latest: true })
  const html = render(snapshot({ blocks: blocks.slice(0, 4) }))
  expect(html.match(/aria-label="Copy reply"/g)?.length).toBe(1)
  expect(html).not.toContain('>Copy reply<')
})

test('Markdown files open rendered with their front matter as a table; other files stay source', () => {
  expect(rendersAsDocument('docs/DESIGN.md')).toBe(true)
  expect(rendersAsDocument('README.MDX')).toBe(true)
  expect(rendersAsDocument('src/a.ts')).toBe(false)
  expect(frontMatter('---\nname: Xerxes Desktop\ndescription: Compact\n  workspace\ncolors:\n  x-screen: "#111"\n---\n# Title\n')).toEqual({
    fields: [['name', 'Xerxes Desktop'], ['description', 'Compact workspace'], ['colors', 'x-screen: "#111"']],
    body: '# Title\n',
  })
  expect(frontMatter('# No front matter\n---\n')).toEqual({ fields: [], body: '# No front matter\n---\n' })
})

test('the Claude layout header is the task title and agent kind, with Session edits and a needs-input signal', () => {
  const html = render(snapshot({
    currentTitle: 'Review vnext',
    currentAgentPreset: 'default',
    changes: [{ path: 'a.ts', adds: 3, dels: 1 }] as unknown as Snapshot['changes'],
    approval: { id: 'a1', action: 'bash', description: 'rm -rf tmp/' },
    turnActive: true,
  }))
  const head = html.slice(html.indexOf('chat__head--minimal'), html.indexOf('</header>', html.indexOf('chat__head--minimal')))
  expect(head).toContain('Review vnext')
  expect(head).toContain('chat__kind')
  expect(head).toContain('Session edits')
  expect(head).toContain('Needs input · acting paused')
  for (const gone of ['Plan &amp; todos', '>Log<', 'Session log', 'subagent', 'Standard mode']) expect(head).not.toContain(gone)
})

test('the header counts the task’s sub-agents in a switcher, as DeepSeek Harness does', () => {
  const fleet = [
    { id: 'f1', key: 'f1', title: 'Analyze libs/eyvan', status: 'working', age: '', current: false, kind: 'subagent' as const, turns: 0, messages: 0, cwd: '', untitled: false },
    { id: 'f2', key: 'f2', title: 'Analyze the OCI pipeline', status: 'completed', age: '', current: false, kind: 'subagent' as const, turns: 0, messages: 0, cwd: '', untitled: false },
  ]
  const html = render(snapshot({ currentTitle: 'Review vnext', fleet }))
  const head = html.slice(html.indexOf('chat__head--minimal'), html.indexOf('</header>', html.indexOf('chat__head--minimal')))
  expect(head).toContain('agent-menu--count')
  expect(head).toContain('2 agents')
  expect(head).toContain('1 working')
  expect(head).toContain('title="Open a sub-agent"')
  // No agent is open: the conversation and composer are shown, no breadcrumb.
  expect(head).not.toContain('agent-crumb')
  expect(html).not.toContain('class="agent-inspector agent-pane"')
  const empty = render(snapshot({ currentTitle: 'Review vnext', fleet: [] }))
  expect(empty).not.toContain('agent-menu--count')
})

test('to-dos live in the Activity rail in the Claude layout', () => {
  const html = render(snapshot({ todos: [
    { id: '1', content: 'Read the diff', status: 'completed' },
    { id: '2', content: 'Patch the guard', status: 'in_progress' },
  ] as unknown as Snapshot['todos'] }))
  expect(html).toContain('aria-label="To-dos"')
  expect(html).toContain('Patch the guard')
  expect(html).toContain('>1/2<')
})

test('the subagents card shows progress, each agent’s model kind, and why one failed', () => {
  const html = renderToStaticMarkup(createElement(AgentsCard, { members: [
      { key: 'c:0', title: 'S02 eSurge review', status: 'failed', model: 'k3-256k', providerProfile: 'kimi-for-coding', reasoningEffort: 'high', error: 'Subagent provider request failed\nstack' },
      { key: 'c:1', title: 'R6-S6 layers review', status: 'working', model: 'gpt-6-sol', providerProfile: 'codex', reasoningEffort: 'high' },
      { key: 'c:2', title: 'R6-S8 CI review', status: 'completed' },
  ] }))
  expect(html).toContain('Running 3 agents…')
  expect(html).toContain('role="progressbar"')
  expect(html).toContain('codex/gpt-6-sol[high]')
  expect(html).toContain('Subagent provider request failed')
  expect(html).toContain('>Subagent provider request failed</span>')
  // Working first, then failed, then done.
  expect(html.indexOf('R6-S6 layers review')).toBeLessThan(html.indexOf('S02 eSurge review'))
  expect(html.indexOf('S02 eSurge review')).toBeLessThan(html.indexOf('R6-S8 CI review'))
})

test('an agent summary drops its own stray tags and blank runs but keeps generics in prose', async () => {
  const { agentProse } = await import('../src/desktop/renderer/AgentInspector.js')
  expect(agentProse("I'll read the brief.\n\n\n\n\nNow the diff of Array<string>.\n<diagnostics>\n")).toBe("I'll read the brief.\n\nNow the diff of Array<string>.")
})

test('the Touched card lists the biggest edits, expands in place, and opens the chosen file', async () => {
  const { RailFiles } = await import('../src/desktop/renderer/RailLists.js')
  const files = Array.from({ length: 9 }, (_, index) => ({ path: `src/dir/file${index}.ts`, adds: index * 10, dels: 1, hunks: [], isNew: false }))
  const opened: string[] = []
  const html = renderToStaticMarkup(createElement(RailFiles, { files, onOpen: (path: string) => { opened.push(path) } }))
  // Biggest first, the rest behind an in-place "more" (it used to jump away).
  expect(html.indexOf('file8.ts')).toBeLessThan(html.indexOf('file7.ts'))
  expect(html).toContain('aria-expanded="false"')
  expect(html).toMatch(/\d+ more/)
  expect(html).toContain("show this file&#x27;s edits")

  const { Store } = await import('../src/desktop/renderer/store.js')
  const store = new Store()
  store.openChange('src/dir/file8.ts')
  const snap = store.getSnapshot()
  expect(snap.tab).toBe('changes')
  expect(snap.changesFocus?.path).toBe('src/dir/file8.ts')
})

test('the composer shows the Agents chip beside Plan, auto by default', () => {
  const html = render(snapshot({ currentId: 'c1', currentTitle: 'T' }))
  expect(html).toContain('Agents · Auto')
  expect(html.indexOf('>Plan<')).toBeLessThan(html.indexOf('Agents · Auto'))
  expect(render(snapshot({ currentId: 'c1', currentTitle: 'T', delegationMode: 'eager' }))).toContain('Agents · Eager')
})

test('composer renders expandable steps checklist with remaining count and live focus status', () => {
  const html = render(snapshot({
    turnActive: true,
    liveFocus: 'Inspecting Antigravity steps bridge',
    todos: [
      { id: 'plan-1', content: 'Audit daemon', status: 'completed' },
      { id: 'plan-2', content: 'Wire live focus', status: 'in_progress' },
      { id: 'plan-3', content: 'Verify release', status: 'pending' },
    ] as unknown as Snapshot['todos'],
  }))
  expect(html).toContain('Inspecting Antigravity steps bridge')
  expect(html).toContain('2 left · 1/3')
  expect(html).toContain('aria-label="Steps"')
  expect(html).toContain('aria-label="Hide steps"')
  expect(html).toContain('Audit daemon')
  expect(html).toContain('Wire live focus')
  expect(html).toContain('Verify release')

  const doneHtml = render(snapshot({
    todos: [
      { id: 'plan-1', content: 'Audit daemon', status: 'completed' },
      { id: 'plan-2', content: 'Wire live focus', status: 'completed' },
    ] as unknown as Snapshot['todos'],
  }))
  expect(doneHtml).toContain('All tasks completed')
  expect(doneHtml).toContain('>2/2<')
  expect(doneHtml).toContain('aria-label="Show steps"')
  expect(doneHtml).not.toContain('aria-label="Steps"')
})

test('NotificationToastStack renders clickable artifact, attention, failed, and finished alerts', () => {
  const html = renderToStaticMarkup(createElement(NotificationToastStack, {
    toasts: [
      {
        id: 't1',
        title: 'New artifact',
        body: 'implementation plan — click to read it',
        kind: 'artifact',
        surfaceId: 2,
        target: { sessionId: 's1', panel: 'docs', artifactId: 'agy:implementation_plan.md' },
      },
      {
        id: 't2',
        title: 'Approval needed',
        body: 'Deploy fix — Run bun test',
        kind: 'attention',
        surfaceId: 3,
        target: { sessionId: 's2' },
      },
      {
        id: 't3',
        title: 'Task failed',
        body: 'Provider 500',
        kind: 'failed',
        target: { sessionId: 's3' },
      },
    ],
    onActivate: () => {},
    onDismiss: () => {},
  }))
  expect(html).toContain('aria-label="Notifications"')
  expect(html).toContain('data-kind="artifact"')
  expect(html).toContain('Open →')
  expect(html).toContain('data-kind="attention"')
  expect(html).toContain('role="alert"')
  expect(html).toContain('View →')
  expect(html).toContain('data-kind="failed"')
  expect(html).toContain('aria-label="Dismiss New artifact"')
})
