// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { ActivityDetails } from '../src/desktop/renderer/App.js'
import { parseAppearance } from '../src/desktop/renderer/appearance.js'
import { BackgroundActivity } from '../src/desktop/renderer/DesktopPanels.js'
import { PANEL_SIZES, PanelDivider, panelWidthOf, parsePanelLayout } from '../src/desktop/renderer/layout.js'
import { Store } from '../src/desktop/renderer/store.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

test('panel preferences validate persisted data and bound widths', () => {
  expect(parsePanelLayout(null)).toEqual({ sidebarWidth: 272, inspectorWidth: 340, sidebarHidden: false, panelWidths: {} })
  expect(parsePanelLayout({ sidebarWidth: -1, inspectorWidth: 5000, sidebarHidden: true })).toEqual({ sidebarWidth: 180, inspectorWidth: 1400, sidebarHidden: true, panelWidths: {} })
  expect(parsePanelLayout({ inspectorWidth: 900 }).inspectorWidth).toBe(900)
  expect(parsePanelLayout({ sidebarWidth: NaN, inspectorWidth: '500', sidebarHidden: 'false' })).toEqual(parsePanelLayout(null))
})

test('each side panel keeps its own width, with its own default and minimum', () => {
  const fresh = parsePanelLayout(null)
  expect(panelWidthOf(fresh, 'activity')).toBe(366)
  expect(panelWidthOf(fresh, 'swarm')).toBeGreaterThanOrEqual(560 + 24)
  expect(panelWidthOf(fresh, 'files')).toBe(PANEL_SIZES.files.width)
  expect(panelWidthOf(fresh, 'review')).toBe(PANEL_SIZES.review.width)
  expect(panelWidthOf(parsePanelLayout({ inspectorWidth: 402 }), 'activity')).toBe(402)
  expect(panelWidthOf(parsePanelLayout({ inspectorWidth: 402 }), 'files')).toBe(PANEL_SIZES.files.width)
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
  expectMarkupContainsAll(renderToStaticMarkup(createElement(PanelDivider, { label: 'Resize sessions', min: 180, max: 360, value: 240, onChange() {} })), ['role="separator"', 'aria-valuenow="240"', 'tabindex="0"'])
})

test('long goals and eight agents retain all content without zero-turn noise', () => {
  const objective = 'Preserve every integration while making conversation, code review and task navigation readable. '.repeat(8)
  const snap = { ...new Store().getSnapshot(), goal: `Objective: ${objective}\nStatus: active`, fleet: Array.from({ length: 8 }, (_, i) => ({ id: `${i}`, key: `${i}`, title: `Agent ${i}: investigate cancellation and transport recovery`, status: 'working', age: '', current: false, kind: 'subagent' as const, turns: 0, messages: 0, cwd: '/repo', untitled: false })) }
  const html = renderToStaticMarkup(createElement(ActivityDetails, { snap }))
  expectMarkupContainsAll(html, [objective.trim(), 'Show full goal', '<dl class="session-diagnostics session-diagnostics__values" aria-label="Session statistics">'])
  expect(html.match(/class="railrow"/g)).toHaveLength(8)
  expect(html).not.toContain('more<')
  expect(html).not.toContain('0 turns')
  expect(html.indexOf('aria-label="Goal"')).toBeLessThan(html.indexOf('aria-label="Agents"'))
})

test('ActivityDetails renders all non-agent cards above Workflows and Agents', () => {
  const snap = {
    ...new Store().getSnapshot(),
    todos: [{ id: '1', content: 'Verify layout', status: 'in_progress' as const }],
    goal: 'Objective: Ship clean rail ordering\nStatus: active',
    swarm: { active: true, title: 'Immortals', members: [{ name: 'worker-1', role: 'worker' as const, state: 'working' as const, model: 'test' }], messages: [], artifacts: [], nextSeq: 1, updatedAt: '2026-01-01T00:00:00Z' },
    changes: [{ path: 'src/desktop/renderer/App.tsx', adds: 10, dels: 4, status: 'M', diff: '' }],
    acpBinding: { session_id: 'sess-1', provider: 'antigravity', agent_id: 'antigravity', name: 'Antigravity', transport: 'acp' as const, cwd: '/repo', connected: true, external_session_id: 'abcdef123456', capabilities: { prompt: { image: true, audio: false, embedded_context: true }, session: { resume: true, load: false, list: false, close: false, additional_directories: false }, mcp: { http: false, sse: false }, auth_methods: [], meta: {} } },
    fleet: [
      { id: 'wf-1', key: 'wf-1', title: 'Workflow worker', status: 'working', age: '', current: false, kind: 'subagent' as const, turns: 1, messages: 1, cwd: '/repo', untitled: false, agentDetails: { group: { id: 'g1', label: 'Review run', phase: 'Audit' } } },
      { id: 'ag-1', key: 'ag-1', title: 'Standalone worker', status: 'working', age: '', current: false, kind: 'subagent' as const, turns: 1, messages: 1, cwd: '/repo', untitled: false },
    ],
  }
  const html = renderToStaticMarkup(createElement(ActivityDetails, { snap }))
  const idxs = ['Task status', 'To-dos', 'Goal', 'Immortals', 'Files this task changed', 'Environment', 'Workflows', 'Agents'].map(l => html.indexOf(`aria-label="${l}"`))
  expect(idxs[0]).toBeGreaterThan(-1)
  for (let i = 1; i < idxs.length; i++) expect(idxs[i]).toBeGreaterThan(idxs[i - 1]!)
})

test('appearance preferences validate stored choices independently of session state', () => {
  expect(parseAppearance({ theme: 'light', font: '13' })).toEqual({ theme: 'light', font: '13', style: 'vibes' })
  expect(parseAppearance({ theme: 'light', font: '13', style: 'classic' })).toEqual({ theme: 'light', font: '13', style: 'vibes' })
  expect(parseAppearance({ theme: 'invalid', font: 90, style: 'retro' })).toEqual({ theme: 'dark', font: '13', style: 'vibes' })
})

test('background history is collapsed while active and unknown states remain visible', () => {
  const rows = [{ id: 'live', state: 'running', title: 'Live watch' }, { id: 'future', state: 'waiting_for_input', title: 'Needs input' }, { id: 'old', state: 'archived', title: 'Archived watch' }, { id: 'failed', state: 'failed', title: 'Failed command' }]
  const html = renderToStaticMarkup(createElement(BackgroundActivity, { rows, renderRow: r => createElement('p', { key: String(r.id) }, String(r.title)) }))
  const finishedFold = html.indexOf('aria-label="Finished background tasks"')
  expectMarkupContainsAll(html, ['aria-label="Running background tasks"', '2 · 1 failed'])
  expect(html.indexOf('Live watch')).toBeLessThan(finishedFold)
  expect(html.indexOf('Needs input')).toBeLessThan(finishedFold)
  expect(html.indexOf('Archived watch')).toBeGreaterThan(finishedFold)
  expect(renderToStaticMarkup(createElement(BackgroundActivity, { rows: [], renderRow: () => createElement('p') }))).toBe('')
})

test('the agent message box stays centred under the agent conversation, not pinned to the left edge', async () => {
  const rule = (await Bun.file(new URL('../src/desktop/renderer/layout.css', import.meta.url)).text()).match(/\.composer-wrap\.agent-dock\{([^}]*)\}/)?.[1] ?? ''
  expect(rule).toContain('display:block')
  expect(rule).toMatch(/margin:0 auto(;|$)/)
})

test('in Vibes and Neo the jump button is a sleek centered pill, the agent box spans the conversation column, and XERXES chat is clean and flush-aligned', async () => {
  const css = await Bun.file(new URL('../src/desktop/renderer/vibes.css', import.meta.url)).text()
  const rule = (s: string) => css.match(new RegExp(`${s.replace(/[.[\]()]/g, '\\$&')}\\{([^}]*)\\}`))?.[1] ?? ''
  expect(rule('.atelier .jump-latest-dock')).toContain('justify-content:center')
  expect(rule('.atelier .jump-latest')).toContain('height:28px')
  expect(rule('.atelier .jump-latest__label')).toContain('clip-path:none')
  expect(rule('.atelier .composer-wrap.agent-dock')).toContain('max-width:calc(var(--conversation-width) + 48px)')
  expect(rule('.atelier .supervisor__message--xerxes')).toContain('padding-left:0')
  expect(rule('.atelier .xmsg__who')).toContain('color:var(--x-title)')
  expect(rule('.atelier .xmsg__who')).not.toContain('background-clip:text')
  expect(rule('.atelier .composer-wrap.supervisor__dock')).toContain('max-width:768px')
})
