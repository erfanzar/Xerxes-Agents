// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { PANEL_SIZES, panelWidthOf, parsePanelLayout, PanelDivider } from '../src/desktop/renderer/layout.js'
import { ActivityDetails } from '../src/desktop/renderer/App.js'
import { BackgroundActivity } from '../src/desktop/renderer/DesktopPanels.js'
import { Store } from '../src/desktop/renderer/store.js'

test('panel preferences validate persisted data and bound widths', () => {
  expect(parsePanelLayout(null)).toEqual({ sidebarWidth: 272, inspectorWidth: 340, sidebarHidden: false, panelWidths: {} })
  expect(parsePanelLayout({ sidebarWidth: -1, inspectorWidth: 5000, sidebarHidden: true })).toEqual({ sidebarWidth: 180, inspectorWidth: 1400, sidebarHidden: true, panelWidths: {} })
  // A wide rail is kept (it used to be capped at 520px).
  expect(parsePanelLayout({ inspectorWidth: 900 }).inspectorWidth).toBe(900)
  expect(parsePanelLayout({ sidebarWidth: NaN, inspectorWidth: '500', sidebarHidden: 'false' })).toEqual(parsePanelLayout(null))
})
test('each side panel keeps its own width, with its own default and minimum', () => {
  const fresh = parsePanelLayout(null)
  // Activity opens at the width Erfan chose; Files, Changes, Terminal and Browser at Claude's.
  expect(panelWidthOf(fresh, 'activity')).toBe(366)
  // Immortals opens wide enough for its Graph tab: a 560px map floor plus the stage padding.
  expect(panelWidthOf(fresh, 'swarm')).toBeGreaterThanOrEqual(560 + 24)
  expect(panelWidthOf(fresh, 'files')).toBe(PANEL_SIZES.files.width)
  expect(panelWidthOf(fresh, 'review')).toBe(PANEL_SIZES.review.width)
  // An old single saved width still opens Activity where it was.
  expect(panelWidthOf(parsePanelLayout({ inspectorWidth: 402 }), 'activity')).toBe(402)
  expect(panelWidthOf(parsePanelLayout({ inspectorWidth: 402 }), 'files')).toBe(PANEL_SIZES.files.width)
  // Resizing one panel never moves another; a width below a panel's minimum is raised to it.
  const saved = parsePanelLayout({ panelWidths: { files: 900, terminal: 10, bogus: 500 } })
  expect(panelWidthOf(saved, 'files')).toBe(900)
  expect(panelWidthOf(saved, 'activity')).toBe(366)
  expect(panelWidthOf(saved, 'terminal')).toBe(PANEL_SIZES.terminal.min)
  expect(Object.keys(saved.panelWidths).sort()).toEqual(['files', 'terminal'])
  for (const size of Object.values(PANEL_SIZES)) expect(size.width).toBeGreaterThanOrEqual(size.min)
})
test('a compact Changes list remembers a separate width from the open preview', () => {
  const layout = parsePanelLayout({ reviewListWidth: 375, panelWidths: { review: 1080 } })
  expect(layout.reviewListWidth).toBe(375)
  expect(panelWidthOf(layout, 'review')).toBe(1080)
  expect(parsePanelLayout({ reviewListWidth: 40 }).reviewListWidth).toBe(300)
  expect(parsePanelLayout({ reviewListWidth: Infinity }).reviewListWidth).toBeUndefined()
})
test('resizable panels expose keyboard-operable separator values', () => {
  const html = renderToStaticMarkup(createElement(PanelDivider, { label: 'Resize sessions', min: 180, max: 360, value: 240, onChange() {} }))
  expect(html).toContain('role="separator"')
  expect(html).toContain('aria-valuenow="240"')
  expect(html).toContain('tabindex="0"')
})
test('long goals and eight agents retain all content without zero-turn noise', () => {
  const store = new Store()
  const objective = 'Preserve every integration while making conversation, code review and task navigation readable. '.repeat(8)
  const snap = { ...store.getSnapshot(), goal: `Objective: ${objective}\nStatus: active`, fleet: Array.from({ length: 8 }, (_, i) => ({ id: `${i}`, key: `${i}`, title: `Agent ${i}: investigate cancellation and transport recovery`, status: 'working', age: '', current: false, kind: 'subagent', turns: 0, messages: 0, cwd: '/repo', untitled: false })) }
  const html = renderToStaticMarkup(createElement(ActivityDetails, { snap }))
  expect(html).toContain(objective.trim())
  expect(html).toContain('Show full goal')
  // The rail lists agents as flat rows; eight working agents are all
  // visible, because only a finished tail is ever capped.
  expect(html.match(/class="railrow"/g)).toHaveLength(8)
  expect(html).not.toContain('more<')
  // Statistics sit in the status card as plain rows, like context — a question you
  // have after the fact, not while eight agents are running.
  expect(html).toContain('<dl class="session-diagnostics session-diagnostics__values" aria-label="Session statistics">')
  expect(html).not.toContain('0 turns')
  // All non-agent sections (Status, To-dos, Goal, Touched, Environment) stay above Agents.
  expect(html.indexOf('aria-label="Goal"')).toBeLessThan(html.indexOf('aria-label="Agents"'))
})

test('ActivityDetails renders all non-agent cards above Workflows and Agents', () => {
  const store = new Store()
  const snap = {
    ...store.getSnapshot(),
    todos: [{ id: '1', content: 'Verify layout', status: 'in_progress' as const }],
    goal: 'Objective: Ship clean rail ordering\nStatus: active',
    swarm: {
      active: true,
      title: 'Immortals',
      members: [{ name: 'worker-1', role: 'worker' as const, state: 'working' as const, model: 'test' }],
      messages: [],
      artifacts: [],
      nextSeq: 1,
      updatedAt: '2026-01-01T00:00:00Z',
    },
    changes: [{ path: 'src/desktop/renderer/App.tsx', adds: 10, dels: 4, status: 'M', diff: '' }],
    acpBinding: {
      session_id: 'sess-1',
      provider: 'antigravity',
      agent_id: 'antigravity',
      name: 'Antigravity',
      transport: 'acp' as const,
      cwd: '/repo',
      connected: true,
      external_session_id: 'abcdef123456',
      capabilities: {
        prompt: { image: true, audio: false, embedded_context: true },
        session: { resume: true, load: false, list: false, close: false, additional_directories: false },
        mcp: { http: false, sse: false },
        auth_methods: [],
        meta: {},
      },
    },
    fleet: [
      { id: 'wf-1', key: 'wf-1', title: 'Workflow worker', status: 'working', age: '', current: false, kind: 'subagent' as const, turns: 1, messages: 1, cwd: '/repo', untitled: false, agentDetails: { group: { id: 'g1', label: 'Review run', phase: 'Audit' } } },
      { id: 'ag-1', key: 'ag-1', title: 'Standalone worker', status: 'working', age: '', current: false, kind: 'subagent' as const, turns: 1, messages: 1, cwd: '/repo', untitled: false },
    ],
  }
  const html = renderToStaticMarkup(createElement(ActivityDetails, { snap }))
  const statusIdx = html.indexOf('aria-label="Task status"')
  const todosIdx = html.indexOf('aria-label="To-dos"')
  const goalIdx = html.indexOf('aria-label="Goal"')
  const swarmIdx = html.indexOf('aria-label="Immortals"')
  const touchedIdx = html.indexOf('aria-label="Files this task changed"')
  const envIdx = html.indexOf('aria-label="Environment"')
  const workflowsIdx = html.indexOf('aria-label="Workflows"')
  const agentsIdx = html.indexOf('aria-label="Agents"')
  expect(statusIdx).toBeGreaterThan(-1)
  expect(todosIdx).toBeGreaterThan(statusIdx)
  expect(goalIdx).toBeGreaterThan(todosIdx)
  expect(swarmIdx).toBeGreaterThan(goalIdx)
  expect(touchedIdx).toBeGreaterThan(swarmIdx)
  expect(envIdx).toBeGreaterThan(touchedIdx)
  expect(workflowsIdx).toBeGreaterThan(envIdx)
  expect(agentsIdx).toBeGreaterThan(workflowsIdx)
})

test('appearance preferences validate stored choices independently of session state', async () => {
  const { parseAppearance } = await import('../src/desktop/renderer/appearance.js')
  expect(parseAppearance({ theme: 'light', font: '13' })).toEqual({ theme: 'light', font: '13', style: 'vibes' })
  // Classic was retired: a saved Classic opens as Vibes.
  expect(parseAppearance({ theme: 'light', font: '13', style: 'classic' })).toEqual({ theme: 'light', font: '13', style: 'vibes' })
  // Unreadable choices fall back to a fresh install's defaults (M 13px text, Vibes, Dark).
  expect(parseAppearance({ theme: 'invalid', font: 90, style: 'retro' })).toEqual({ theme: 'dark', font: '13', style: 'vibes' })
})

test('background history is collapsed while active and unknown states remain visible', () => {
  const rows = [
    { id: 'live', state: 'running', title: 'Live watch' },
    { id: 'future', state: 'waiting_for_input', title: 'Needs input' },
    { id: 'old', state: 'archived', title: 'Archived watch' },
    { id: 'failed', state: 'failed', title: 'Failed command' },
  ]
  const html = renderToStaticMarkup(createElement(BackgroundActivity, { rows, renderRow: row => createElement('p', { key: String(row.id) }, String(row.title)) }))
  // Claude Code's grouping: a "Running" fold, then a "Finished" fold.
  const finishedFold = html.indexOf('aria-label="Finished background tasks"')
  expect(html).toContain('aria-label="Running background tasks"')
  expect(html.indexOf('Live watch')).toBeLessThan(finishedFold)
  expect(html.indexOf('Needs input')).toBeLessThan(finishedFold)
  expect(html.indexOf('Archived watch')).toBeGreaterThan(finishedFold)
  expect(html).toContain('2 · 1 failed')
  expect(renderToStaticMarkup(createElement(BackgroundActivity, { rows: [], renderRow: () => createElement('p') }))).toBe('')
})

test('the agent message box stays centred under the agent conversation, not pinned to the left edge', async () => {
  const css = await Bun.file(new URL('../src/desktop/renderer/layout.css', import.meta.url)).text()
  const rule = css.match(/\.composer-wrap\.agent-dock\{([^}]*)\}/)?.[1] ?? ''
  expect(rule).toContain('display:block')
  // `margin:0` here cancelled the composer's `margin-inline:auto` and left the box at the pane's left edge.
  expect(rule).toMatch(/margin:0 auto(;|$)/)
})

test('in Vibes and Neo the jump button is a sleek centered pill, the agent box spans the conversation column, and XERXES chat is clean and flush-aligned', async () => {
  const css = await Bun.file(new URL('../src/desktop/renderer/vibes.css', import.meta.url)).text()
  const rule = (selector: string): string => css.match(new RegExp(`${selector.replace(/[.[\]()]/g, '\\$&')}\\{([^}]*)\\}`))?.[1] ?? ''
  // Centered compact "Scroll to end" pill hovering cleanly above the composer.
  expect(rule('.atelier .jump-latest-dock')).toContain('justify-content:center')
  expect(rule('.atelier .jump-latest')).toContain('height:28px')
  expect(rule('.atelier .jump-latest__label')).toContain('clip-path:none')
  expect(rule('.atelier .composer-wrap.agent-dock')).toContain('max-width:calc(var(--conversation-width) + 48px)')
  // XERXES super-agent replies sit flush with the conversation column with calm neutral typography (no neon left bar or blue gradient title).
  expect(rule('.atelier .supervisor__message--xerxes')).toContain('padding-left:0')
  expect(rule('.atelier .xmsg__who')).toContain('color:var(--x-title)')
  expect(rule('.atelier .xmsg__who')).not.toContain('background-clip:text')
  expect(rule('.atelier .composer-wrap.supervisor__dock')).toContain('max-width:768px')
})
