// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createElement, type ReactElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { BROWSER_OVERLAY_SELECTOR, browserOverlayVisible } from '../src/desktop/renderer/BrowserPanel.js'
import { DesktopRail, FilesPanel, WorkspacePanel } from '../src/desktop/renderer/DesktopPanels.js'
import { FileActions } from '../src/desktop/renderer/FilePreview.js'
import { primaryAction } from '../src/desktop/renderer/GitPanel.js'
import { GoalInspector } from '../src/desktop/renderer/GoalInspector.js'
import { ArtifactsSection, SubagentsSection, artifactDraftKey, unsavedArtifactDrafts, type ArtifactRow } from '../src/desktop/renderer/RailSections.js'
import { RightPanelLauncher, isEditableEventTarget } from '../src/desktop/renderer/RightPanelLauncher.js'
import { SIDE_QUESTION_SCROLL_PIN_THRESHOLD, isSideQuestionNearBottom } from '../src/desktop/renderer/SideQuestion.js'
import { Store, type Snapshot } from '../src/desktop/renderer/store.js'
import { SwarmBoard, shouldEnableSwarmFeedScroll, swarmLiveBadgeState } from '../src/desktop/renderer/SwarmBoard.js'
import { SwarmGraph } from '../src/desktop/renderer/SwarmGraph.js'
import type { SwarmBoardMessage, SwarmStatusSnapshot } from '../src/desktop/renderer/swarmState.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const rendererDir = join(import.meta.dir, '../src/desktop/renderer')
const readR = (f: string): string => readFileSync(join(rendererDir, f), 'utf8')
const render = (el: ReactElement): string => renderToStaticMarkup(el)
const expectNone = (html: string, needles: readonly string[]): void => { for (const n of needles) expect(html).not.toContain(n) }
const noop = () => undefined

const makeSnap = (overrides: Partial<Snapshot> = {}): Snapshot => ({
  ...new Store().getSnapshot(),
  connection: 'online', noWorkspace: false, cwd: '/repo/demo', model: 'claude-opus-4-6', branch: 'main', mcpStatus: {},
  models: [{ id: 'claude-opus-4-6', provider: 'anthropic', label: 'Claude Opus 4.6' }, { id: 'claude-sonnet-4-6', provider: 'anthropic', label: 'Claude Sonnet 4.6' }],
  currentId: 'sess-ux-1', currentTitle: 'UX Fixes', sessionKey: 'desktop-ux-1', turnCount: 1, permissionMode: 'auto', snippets: {},
  ...overrides,
})

const sampleSwarmStatus: SwarmStatusSnapshot = {
  active: true, session_id: 'sess-ux-1', title: 'Parallel Audit', board: 'local', open_board: '', head: 3, overview: null,
  channels: [{ name: 'main', topic: '', created_by: 'coordinator', archived: false, subscriber_count: 3 }],
  members: [
    { name: 'coordinator', role: 'coordinator', model: 'claude-opus-4-6', model_display_name: 'Claude Opus 4.6', workspace: 'inherit', channels: ['*'], state: 'waiting', killed: false, last_read_seq: 3, last_post_seq: 1 },
    { name: 'worker-a', group: 'backend', role: 'worker', added_by: 'coordinator', model: 'claude-sonnet-4-6', model_display_name: 'Claude Sonnet 4.6', workspace: 'share', channels: ['main'], state: 'working', killed: false, last_read_seq: 3, last_post_seq: 2, current_activity: 'Editing api.ts' },
    { name: 'worker-b', group: 'frontend', role: 'worker', added_by: 'coordinator', model: 'claude-sonnet-4-6', model_display_name: 'Claude Sonnet 4.6', workspace: 'share', channels: ['main'], state: 'waiting', killed: false, last_read_seq: 3, last_post_seq: 3 },
  ],
}

const sampleSwarmMessages: readonly SwarmBoardMessage[] = [
  { seq: 1, agent: 'coordinator', channel: 'main', text: '@worker-a Own api.ts, @worker-b Own ui.tsx', mentions: ['worker-a', 'worker-b'], channel_mentions: [], broadcast: false, time: '10:00:00' },
  { seq: 2, agent: 'worker-a', channel: 'main', text: '@coordinator Working on api.ts', mentions: ['coordinator'], channel_mentions: [], broadcast: false, time: '10:01:00' },
  { seq: 3, agent: 'worker-b', channel: 'main', text: '@coordinator [done] Updated ui.tsx', mentions: ['coordinator'], channel_mentions: [], broadcast: false, time: '10:02:00' },
]

describe('Desktop Right-Rail, Workspace Panels, Git, Files, Browser, Swarm & SideQuestion UX fixes', () => {
  test('1 & 2. WorkspacePanel removes alien ws-gemini/Material-3 overrides and eliminates re-entrant SSH saveMachine deadlock', () => {
    const panelsSrc = readR('DesktopPanels.tsx')
    expectNone(panelsSrc, ['ws-gemini', 'ws-btn-primary', 'ws-btn-tonal', 'ws-btn-ghost'])
    const connectNowIdx = panelsSrc.indexOf('const connectNow = async (machine: RpcRecord)')
    const connectIdx = panelsSrc.indexOf('const connect = (machine: RpcRecord) => request.run(() => connectNow(machine))')
    const saveIdx = panelsSrc.indexOf('const saveMachine = async (andConnect: boolean)')
    expect(connectNowIdx).toBeGreaterThan(-1)
    expect(connectIdx).toBeGreaterThan(connectNowIdx)
    expect(saveIdx).toBeGreaterThan(connectIdx)
    const saveBody = panelsSrc.slice(saveIdx, saveIdx + 700)
    expect(saveBody).toContain('await connectNow(machine)')
    expect(saveBody).not.toContain('await connect(machine)')

    const html = render(createElement(WorkspacePanel, { snap: makeSnap() }))
    expectMarkupContainsAll(html, ['class="studio-form workspace-panel"', 'class="seg ws-tabs"', 'class="btn"'])
    expectNone(html, ['ws-gemini', 'ws-btn-primary'])
  })

  test('3. DesktopRail marks item tabs (files:*, docs:*) with data-item-tab and data-has-label for crisp tab identity', () => {
    expectMarkupContainsAll(render(createElement(DesktopRail, {
      panel: 'files', snap: makeSnap(), close: noop, activityDetails: null, activeKey: 'files:src/index.ts',
      tabs: [{ panel: 'activity' }, { panel: 'files', item: 'src/index.ts', title: 'index.ts' }, { panel: 'docs', item: 'art-1', title: 'Design Spec' }],
    })), ['data-item-tab="true"', 'data-has-label="true"', 'class="desktop-rail__tablabel">index.ts</span>', 'class="desktop-rail__tablabel">Design Spec</span>', 'aria-label="Close index.ts"', 'aria-label="Close Design Spec"'])
  })

  test('4. FilesPanel fixes narrow tree trap, keeps selected file during search, dismisses ··· menu safely, and CodeEditor stops Escape propagation', () => {
    const panelsSrc = readR('DesktopPanels.tsx'), codeEditorSrc = readR('CodeEditor.tsx'), filePreviewSrc = readR('FilePreview.tsx')
    const pickIdx = panelsSrc.indexOf('const pick = (path: string): void => {')
    expect(pickIdx).toBeGreaterThan(-1)
    expect(panelsSrc.slice(pickIdx, pickIdx + 180)).toContain('setTreeToggled(false)')
    expectMarkupContainsAll(panelsSrc, ['Back to {selectedName}', "key={snap.cwd + snap.sessionKey + ':search'}", "document.addEventListener('mousedown', onOutside)", "window.addEventListener('keydown', onEscape, true)", 'onError={setActionError}'])
    expectNone(panelsSrc, ["setSelected(''); setNeedle(", 'key={snap.cwd + snap.sessionKey + needle}'])
    expect(filePreviewSrc).toContain('onError?: (message: string) => void')
    expectMarkupContainsAll(codeEditorSrc, ["if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); close(); return }", '// Never let Escape inside the code editor bubble up to GlobalKeys turn-stop.'])
    expect(render(createElement(FilesPanel, { snap: makeSnap(), close: noop }))).toContain('aria-label="Filter workspace files by path"')
    expect(render(createElement(FileActions, { path: 'a.ts', cwd: '/repo', remote: false, onAction: noop }))).toContain('role="menuitem"')
  })

  test('5. GitPanel commits staged-only when staged > 0, opens a dismissible preview on file selection, dismisses BranchList cleanly, and avoids window.confirm', () => {
    const repo = { upstream: 'origin/main', ahead: 0, behind: 0, branch: 'main', hasHead: true, detached: false }
    expect(primaryAction({ ...repo, counts: { staged: 3 } }, 7)).toMatchObject({ kind: 'commit', stagedOnly: true, label: 'Commit staged (3)' })
    expect(primaryAction({ ...repo, counts: { staged: 0 } }, 4)).toMatchObject({ kind: 'commit', stagedOnly: false, label: 'Commit all' })
    const gitSrc = readR('GitPanel.tsx')
    expectNone(gitSrc, ["git.commit', { message, all: true }", 'onPreselect', 'window.confirm('])
    expectMarkupContainsAll(gitSrc, ["git.commit', { message, all: commitAll }", 'hasBothStagedAndUnstaged', 'preview={selected && <FileDiff', 'aria-label="Close file preview"', 'aria-label="Close branches"', "window.addEventListener('keydown', onEscape, true)", "document.addEventListener('mousedown', onOutside)", 'aria-label="Confirm discard changes"'])
  })

  test('6. SideQuestion uses 48px near-bottom pin detection so streaming does not yank scrolled-up users', () => {
    expect(SIDE_QUESTION_SCROLL_PIN_THRESHOLD).toBe(48)
    expect(isSideQuestionNearBottom({ scrollTop: 0, clientHeight: 300, scrollHeight: 280 })).toBe(true)
    expect(isSideQuestionNearBottom({ scrollTop: 552, clientHeight: 400, scrollHeight: 1000 })).toBe(true)
    expect(isSideQuestionNearBottom({ scrollTop: 551, clientHeight: 400, scrollHeight: 1000 })).toBe(false)
    expect(isSideQuestionNearBottom({ scrollTop: 120, clientHeight: 400, scrollHeight: 1000 })).toBe(false)
    expectMarkupContainsAll(readR('SideQuestion.tsx'), ['isSideQuestionNearBottom(el, SIDE_QUESTION_SCROLL_PIN_THRESHOLD)', 'Jump to latest side question output'])
  })

  test('7. RightPanelLauncher guards shortcuts behind overlays/inputs, handles Escape cleanly, and omits maximize button', () => {
    const html = render(createElement(RightPanelLauncher, { snap: makeSnap(), onPick: noop, onClose: noop }))
    expect(html).toContain('aria-label="Close right panel"')
    expectNone(html, ['aria-label="Expand right panel"', 'aria-label="Restore conversation"'])
    expect(isEditableEventTarget({ tagName: 'INPUT', isContentEditable: false } as unknown as EventTarget)).toBe(true)
    expect(isEditableEventTarget({ tagName: 'TEXTAREA', isContentEditable: false } as unknown as EventTarget)).toBe(true)
    expect(isEditableEventTarget({ tagName: 'DIV', isContentEditable: true } as unknown as EventTarget)).toBe(true)
    expect(isEditableEventTarget({ tagName: 'BUTTON', isContentEditable: false } as unknown as EventTarget)).toBe(false)
    expectMarkupContainsAll(readR('RightPanelLauncher.tsx'), ['hasBlockingLauncherOverlay(rootRef.current)', "if (event.key === 'Escape'", 'event.stopPropagation()'])
  })

  test('8. SwarmBoard confirms permanent stops, fixes split-view feedScroll & modelAnchorRef, reports real Live/Paused/Offline/Idle state, deduplicates Overview, and SwarmGraph stays legible with clean tooltip/legend', () => {
    expect(swarmLiveBadgeState(true, sampleSwarmStatus, { working: 0, waiting: 12, stopped: 0 })).toMatchObject({ label: 'Waiting', live: false })
    expect(swarmLiveBadgeState(true, sampleSwarmStatus, { total: 3, working: 1, waiting: 2, stopped: 0, killed: 0 })).toMatchObject({ label: 'Live', live: true })
    expect(swarmLiveBadgeState(false, sampleSwarmStatus, { total: 3, working: 1, waiting: 2, stopped: 0, killed: 0 })).toMatchObject({ label: 'Offline', live: false })
    expect(swarmLiveBadgeState(true, { active: false }, { total: 2, working: 0, waiting: 0, stopped: 2, killed: 0 })).toMatchObject({ label: 'Paused', live: false })
    expect(swarmLiveBadgeState(true, null, { total: 0, working: 0, waiting: 0, stopped: 0, killed: 0 })).toMatchObject({ label: 'Idle', live: false })

    expect(shouldEnableSwarmFeedScroll('members', false, false)).toBe(false)
    expect(shouldEnableSwarmFeedScroll('members', true, false)).toBe(true)
    expect(shouldEnableSwarmFeedScroll('board', true, false)).toBe(true)
    expect(shouldEnableSwarmFeedScroll('board', true, true)).toBe(false)

    expectMarkupContainsAll(render(createElement(SwarmBoard, { status: sampleSwarmStatus, messages: sampleSwarmMessages, initialArmedKillTarget: 'all' })), ['aria-label="Confirm stop all Immortals workers"', 'Confirm stop?', 'aria-label="Cancel stop all Immortals workers"'])
    const armedWorkerHtml = render(createElement(SwarmBoard, { status: sampleSwarmStatus, messages: sampleSwarmMessages, initialTab: 'members', initialArmedKillTarget: 'worker-a' }))
    expectMarkupContainsAll(armedWorkerHtml, ['aria-label="Confirm stop worker-a"', 'aria-label="Cancel stop worker-a"'])
    expect(armedWorkerHtml.match(/aria-label="Switch model for worker-b"/g) ?? []).toHaveLength(1)

    const idleHtml = render(createElement(SwarmBoard, { status: null, messages: [], online: false }))
    expect(idleHtml).toContain('>Offline</span>')
    expect(idleHtml).not.toContain('>Live</span>')
    expectMarkupContainsAll(render(createElement(SwarmBoard, { status: sampleSwarmStatus, messages: sampleSwarmMessages, initialSplitView: true, initialTab: 'members' })), ['data-split="true"', '>Board &amp; Members</span>'])

    const overviewHtml = render(createElement(SwarmBoard, { status: sampleSwarmStatus, messages: sampleSwarmMessages, initialTab: 'overview' }))
    const overviewSlice = overviewHtml.slice(overviewHtml.indexOf('aria-label="Narrator overview"'), overviewHtml.indexOf('class="swarm-board__main"'))
    expect(overviewSlice.match(/class="swarm-ov-task-row(?:"| )/g) ?? []).toHaveLength(2)

    const mapHtml = render(createElement(SwarmGraph, { status: sampleSwarmStatus, messages: sampleSwarmMessages, initialMode: 'battlefield' }))
    expectMarkupContainsAll(mapHtml, ['min-width:560px', 'stroke="var(--x-meta)"'])
    expect(mapHtml).not.toContain('--&gt;')
    expect(readR('SwarmGraph.tsx')).toContain('Click to trace')
  })

  test('9. BrowserPanel tracks editing in a ref and expands BROWSER_OVERLAY_SELECTOR for all floating surfaces', () => {
    expectMarkupContainsAll(BROWSER_OVERLAY_SELECTOR, ['.findbar', '.artifact-toast', '.t3-details-card', '.notice-stack', '.workspace-notice', '.acp-pop', '.combo-pop', '.swarm-model-picker'])
    expectMarkupContainsAll(readR('BrowserPanel.tsx'), ['const editingRef = useRef(false)', 'editingRef.current ? current : displayUrl(next.url)'])
  })

  test('Views blocks the native browser from the transparent first frame of its fade-in', () => {
    const style = { display: 'flex', visibility: 'visible', pointerEvents: 'auto', opacity: '0' }
    const menu = { getAnimations: () => ['opacity', 'scale', 'translate'].map(transitionProperty => ({ transitionProperty, playState: 'running' as const })) }
    expect(browserOverlayVisible(style, menu)).toBe(true)
    expect(browserOverlayVisible({ ...style, opacity: '1' }, { getAnimations: () => [] })).toBe(true)
    for (const hidden of [{ display: 'none' }, { visibility: 'hidden' }, { pointerEvents: 'none' }]) {
      expect(browserOverlayVisible({ ...style, ...hidden }, menu)).toBe(false)
    }
    expect(browserOverlayVisible(style, { getAnimations: () => [] })).toBe(false)
    expect(browserOverlayVisible(style, { getAnimations: () => [{ transitionProperty: 'scale', playState: 'running' }] })).toBe(false)
  })

  test('10. RailSections omits duplicate markdown bar chips, guards dirty edits & empty search; SearchPanel scrolls active row; GoalInspector flattens criteria with .btn controls', () => {
    const mdRow: ArtifactRow = { id: 'art-md-1', title: 'Architecture Notes', kind: 'markdown', size: 2048, createdAt: '2026-11-24T00:00:00.000Z', updatedAt: '2026-11-24T01:00:00.000Z', pinned: false, version: 2 }
    const mdDetailHtml = render(createElement(ArtifactsSection, { sessionKey: 'sess-1', online: true, target: { id: mdRow.id, count: 1 }, initialDocument: { row: mdRow, content: '# Architecture Notes\n\nClean body.' } }))
    expectNone(mdDetailHtml, ['class="rsec__title"', 'class="rsec__kind-pill"', 'class="rsec__ver-pill"'])
    expect(mdDetailHtml).toContain('<h1 class="artdoc__title">Architecture Notes</h1>')

    unsavedArtifactDrafts.set(artifactDraftKey('sess-1', mdRow.id), 'Unsaved draft body')
    try {
      expectMarkupContainsAll(render(createElement(ArtifactsSection, { sessionKey: 'sess-1', online: true, target: { id: mdRow.id, count: 1 }, initialDocument: { row: mdRow, content: '# Architecture Notes\n\nClean body.' } })), ['class="rsec__editor"', 'Unsaved draft body'])
    } finally { unsavedArtifactDrafts.clear() }

    expectMarkupContainsAll(readR('RailSections.tsx'), ['Discard unsaved changes to this artifact?', 'No matching artifacts', 'No matching subagents', 'Clear filter'])
    expect(render(createElement(SubagentsSection, { rows: [] }))).toContain('No subagents in this task yet.')
    expectMarkupContainsAll(readR('SearchPanel.tsx'), ["querySelector<HTMLElement>('.srow.is-sel')", "scrollIntoView?.({ block: 'nearest' })"])

    const goalHtml = render(createElement(GoalInspector, { snap: makeSnap() }))
    expect(goalHtml).toContain('class="btn"')
    expect(goalHtml).not.toContain('<br/>')
    const goalSrc = readR('GoalInspector.tsx')
    expectNone(goalSrc, ['<br/>', '<details className="goal-criterion"'])
    expectMarkupContainsAll(goalSrc, ['<ul className="goal-criteria">', 'className="btn btn--solid"'])
  })
})

test('Immortals gives running and waiting assignees the same padded label and keeps long team names readable', () => {
  const longName = 'arch-runtime-and-desktop-surfaces'
  const members = sampleSwarmStatus.members.map(m => (m.name === 'worker-b' ? { ...m, name: longName, state: 'waiting' as const } : m))
  const html = render(<SwarmBoard status={{ ...sampleSwarmStatus, members }} messages={[]} />)
  const overview = html.slice(html.indexOf('aria-label="Narrator overview"'), html.indexOf('class="swarm-board__main"'))
  expectMarkupContainsAll(overview, ['class="swarm-ov-member-chip" title="worker-a"', `class="swarm-ov-member-chip" title="${longName}"`, `<span>${longName}</span></span><span class="swarm-ov-pill">waiting</span>`, `class="swarm-ov-tile__label">@${longName}</span>`])
  const themes = ['atelier.css', 'vibes.css'].map(readR).join('\n')
  const chips = (themes.match(/\.swarm-ov-member-chip\{[^}]*\}/g) ?? []).join('')
  expect(chips).toContain('padding:4px 9px 4px 8px')
  expect(chips).not.toMatch(/padding:0[;}]|border-radius:999px|[;{]height:20px/)
  expect(themes).toMatch(/\.swarm-ov-tile__label\{[^}]*overflow-wrap:anywhere/)
})

test('Immortals folds finished groups, leaves outstanding work visible and never credits a kill as completion', () => {
  const members = sampleSwarmStatus.members.map(m => ({ ...m, state: 'waiting' as const, group: '' }))
  const messages = sampleSwarmMessages.map(p => (p.agent === 'worker-a' ? { ...p, text: '[done] Reviewed API' } : p))
  const finished = render(<SwarmBoard status={{ ...sampleSwarmStatus, members }} messages={messages} />)
  expectMarkupContainsAll(finished, ['Completed tasks', '>Waiting</span>', '<strong>2 of 2</strong> tasks done'])
  expect(finished).not.toContain('>Done</span>')
  expect(finished).toMatch(/<details class="swarm-ov-card swarm-ov-thread">/)
  const incomplete = render(<SwarmBoard status={{ ...sampleSwarmStatus, members: members.map(m => (m.name === 'worker-a' ? { ...m, killed: true, state: 'killed' } : m)) }} messages={sampleSwarmMessages} />)
  expect(incomplete).toContain('<strong>1 of 2</strong> tasks done')
  expect(incomplete).toMatch(/<details open="" class="swarm-ov-card swarm-ov-thread">/)
})

test('Immortals renders the first heading once and keeps distinct summaries and a single active view', () => {
  const renderOv = (summary: string) => render(createElement(SwarmBoard, { status: { ...sampleSwarmStatus, overview: { summary, markdown: '\n## Current progress\n\nReviewing the launch screen.', author: 'narrator', updated_at: '' } }, messages: [] }))
  const html = renderOv('Current progress')
  expect(html).not.toContain('class="swarm-board__overview-summary"')
  expect(html).toContain('Current progress')
  expect(renderOv('Launch review')).toContain('class="swarm-board__overview-summary">Launch review')
  const views = html.match(/aria-label="Immortals views".*?<\/div>/)?.[0]
  expect(views?.match(/role="tab" aria-selected="true" tabindex="0"/g)).toHaveLength(1)
  expect(views?.match(/role="tab" aria-selected="false" tabindex="-1"/g)).toHaveLength(3)
})

test('subagents share one model label only for uniform running groups and retain individual states', () => {
  const task = (id: string, model: string, status: string) => ({ id, key: id, title: 'Review ' + id, status, age: '', current: false, kind: 'subagent' as const, turns: 1, messages: 1, cwd: '', untitled: false, agentDetails: { model, error: '', summary: '', filesRead: [], filesWritten: [] } })
  const rows = [task('models', 'model-a', 'working'), task('styles', 'model-a', 'queued')]
  const same = render(createElement(SubagentsSection, { rows }))
  expectMarkupContainsAll(same, ['class="rsec__shared-model" title="model-a">model-a', 'title="Review models · model-a"', 'class="sr-only" data-tone="working">working', 'class="rsec__state" data-tone="working">queued'])
  expectNone(same, ['class="rsec__kind"', 'class="rsec__age"'])
  const mixed = render(createElement(SubagentsSection, { rows: [...rows, task('font', 'model-b', 'waiting')] }))
  expect(mixed).not.toContain('rsec__shared-model')
  expectMarkupContainsAll(mixed, ['class="rsec__kind">model-b', 'needs attention'])
})

test('artifacts distinguish first load, disconnection and a genuinely empty result', () => {
  const loading = render(createElement(ArtifactsSection, { sessionKey: 'test', online: true }))
  expect(loading).toContain('role="status">Loading artifacts…')
  expect(loading).not.toContain('No artifacts yet')
  expect(render(createElement(ArtifactsSection, { sessionKey: 'test', online: true, initialRows: [] }))).toContain('No artifacts yet')
  const row: ArtifactRow = { id: 'report', title: 'Review notes', size: 50, createdAt: '', updatedAt: '', pinned: false, kind: 'markdown', version: 1 }
  const offline = render(createElement(ArtifactsSection, { sessionKey: 'test', online: false, initialRows: [row] }))
  expectMarkupContainsAll(offline, ['Reconnect to load artifacts.', 'disabled="" aria-description="Review notes"'])
  expect(offline).not.toContain('No artifacts yet')
})

test('the combined Immortals board and a selected channel each have one tab stop', () => {
  const html = render(createElement(SwarmBoard, { status: { ...sampleSwarmStatus, channels: [{ name: 'layout', topic: '', created_by: 'coordinator', archived: false, subscriber_count: 2 }] }, messages: [], initialTab: 'members', initialChannel: 'layout', initialSplitView: true }))
  const views = html.match(/aria-label="Immortals views".*?<\/div>/)?.[0]
  const board = html.match(/aria-label="Immortals channels".*?<\/div>/)?.[0]
  expect(views?.match(/tabindex="0"/g)).toHaveLength(1)
  expect(views).toMatch(/aria-selected="true" tabindex="0"[^>]*><span>Board &amp; Members/)
  expect(board?.match(/tabindex="0"/g)).toHaveLength(1)
  expect(board).toMatch(/aria-selected="true" tabindex="0"[^>]*><span class="swarm-channel__name">#layout/)
})
