// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { mkdir, symlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { createElement, type ComponentProps, type ReactElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { clearProjectIconCacheForTests, extractDeclaredIconHref, resolveProjectIconDataUrl } from '../src/desktop/main/projectFavicon.js'
import { loadDesktopWorkspaces, rememberDesktopWorkspace, removeDesktopWorkspace, saveDesktopWorkspace } from '../src/desktop/main/workspaceSettings.js'
import { SUPERAGENT_IN_APP } from '../src/desktop/superagentSwitch.js'
import { recentWorkspaces } from '../src/desktop/renderer/workspaceGroups.js'
import { FailedCard, FilesChangedCard, Shell, Sidebar, Stream } from '../src/desktop/renderer/App.js'
import { DesktopPage, DesktopRail, RAIL_PANELS } from '../src/desktop/renderer/DesktopPanels.js'
import { ImportChatModal } from '../src/desktop/renderer/ImportChatModal.js'
import { PALETTES } from '../src/desktop/renderer/palettes.js'
import { ProjectMonogram, setProjectIconCacheForTests } from '../src/desktop/renderer/ProjectMonogram.js'
import { SubagentsSection, subagentRoleIcon } from '../src/desktop/renderer/RailSections.js'
import { RightPanelLauncher, XERXES_SURFACES } from '../src/desktop/renderer/RightPanelLauncher.js'
import { localMachineLabel } from '../src/desktop/renderer/runModeView.js'
import { Store, type Snapshot } from '../src/desktop/renderer/store.js'
import { ConnectHub } from '../src/desktop/renderer/SupervisorPage.js'
import { railT3IconOf } from '../src/desktop/renderer/T3Icons.js'
import { FAVORITE_EFFORTS_KEY, T3ModelPicker, compactModelTriggerName, favoriteEffortKey, preferredFavoriteEffort, reasoningLevelLabel, toggleFavoriteThinkingEffort } from '../src/desktop/renderer/T3ModelPicker.js'
import { T3Sidebar, brandProviderOf, groupSectionsByMachine } from '../src/desktop/renderer/T3Sidebar.js'
import { TerminalDrawer, TERMINAL_DRAWER_DEFAULT_HEIGHT, TERMINAL_DRAWER_MAX_HEIGHT, TERMINAL_DRAWER_MIN_HEIGHT, clampTerminalDrawerHeight } from '../src/desktop/renderer/TerminalDrawer.js'
import { ThreadDetailsCard } from '../src/desktop/renderer/ThreadDetailsCard.js'
import { followChats, forgetChatInState, groupChats, hideWorkspaceInState, monogramForProject, parseThreadInboxState, partitionChats, recordThreadMetaObservations, resetThreadInboxCacheForTests, setArchivedInState, togglePinInState, unhideWorkspaceInState } from '../src/desktop/renderer/threadInbox.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'
import { withTempDir } from './support/tempWorkspace.js'

const HEX_RE = /#[0-9a-fA-F]{6}\b/g
const holder = globalThis as { document?: unknown }
const originalDocument = holder.document
const noop = (): void => {}
const render = (el: ReactElement): string => renderToStaticMarkup(el)
const expectNoHex = (html: string): void => { expect(html.match(HEX_RE) ?? []).toEqual([]) }
const expectNone = (html: string, needles: readonly string[]): void => { for (const n of needles) expect(html).not.toContain(n) }
const stampStyle = (style: string | null): void => { holder.document = { documentElement: { dataset: {}, getAttribute: (name: string) => (name === 'data-style' ? style : null) } } }

afterEach(() => {
  holder.document = originalDocument
  resetThreadInboxCacheForTests()
  setProjectIconCacheForTests()
  clearProjectIconCacheForTests()
})

const makeSnapshot = (overrides: Partial<Snapshot> = {}): Snapshot => ({
  ...new Store().getSnapshot(),
  connection: 'online', runModeKnown: true, noWorkspace: false, cwd: '/workspace/Xerxes-Agents', branch: 'main',
  model: 'claude-opus-4-6', currentId: 'thr-1', currentTitle: 'Match T3 Code UI', sessionKey: 'key-1',
  ...overrides,
})

const renderSidebar = (props: Partial<ComponentProps<typeof T3Sidebar>>): string => render(createElement(T3Sidebar, {
  snap: makeSnapshot(), page: null, sections: [], allRows: [], filter: '', setFilter: noop,
  inbox: parseThreadInboxState(null), undo: null, onUndo: noop, onDismissUndo: noop, onSetGrouping: noop,
  onToggleProjectScope: noop, onClearProjectScope: noop, onTogglePin: noop, onArchive: noop,
  canGoBack: false, canGoForward: false, onGoBack: noop, onGoForward: noop, onOpen: noop,
  sidebarToggle: createElement('button', { type: 'button' }, 'Toggle'), runtimeStatus: createElement('span', null, 'Connected'),
  ...props,
}))

const DAY = 86_400_000
const noon = new Date(2026, 10, 18, 12).getTime()

describe('Chat list logic', () => {
  test('a chat leaves the list only when it is archived, however it ended', () => {
    let state = togglePinInState(parseThreadInboxState(null), 'pin')
    for (const id of ['away', 'away-running']) state = setArchivedInState(state, id, true)
    const rows = [
      { id: 'finished', status: 'idle', activeAt: noon - 3 * DAY }, { id: 'failed', status: 'failed', activeAt: noon - DAY }, { id: 'running', status: 'working', activeAt: noon },
      { id: 'offline', status: 'working', offline: true, activeAt: noon - 2 * DAY }, { id: 'pin', status: 'idle' }, { id: 'away', status: 'idle' }, { id: 'away-running', status: 'working', activeAt: noon - 1 },
      { id: 'new', status: 'idle', current: true }, { id: 'undated', status: 'idle' },
    ]
    const list = partitionChats(rows, state)
    expect(list.pinned.map(r => r.id)).toEqual(['pin'])
    expect(list.recent.map(r => r.id)).toEqual(['new', 'running', 'away-running', 'failed', 'offline', 'finished', 'undated'])
    expect(list.archived.map(r => r.id)).toEqual(['away'])
  })

  test('chats are grouped by calendar day or by what they need', () => {
    const rows = [
      { id: 'now', status: 'idle', activeAt: noon }, { id: 'midnight', status: 'working', activeAt: new Date(2026, 10, 18).getTime() }, { id: 'last-night', status: 'waiting', activeAt: new Date(2026, 10, 17, 23, 59).getTime() },
      { id: 'week', status: 'failed', activeAt: noon - 5 * DAY }, { id: 'old', status: 'idle', activeAt: noon - 30 * DAY }, { id: 'open', status: 'idle', current: true },
    ]
    const shape = (by: 'date' | 'status') => groupChats(rows, by, noon).map(g => [g.label, g.rows.map(r => r.id)])
    expect(shape('date')).toEqual([['Today', ['now', 'midnight', 'open']], ['Yesterday', ['last-night']], ['Previous 7 days', ['week']], ['Older', ['old']]])
    expect(shape('status')).toEqual([['Needs you', ['last-night', 'week']], ['Working', ['midnight']], ['Finished', ['now', 'old', 'open']]])
    expect(groupChats([], 'date', noon)).toEqual([])
  })

  test('a chat that finishes out of sight is unread until it is opened, and an archived one that restarts comes back', () => {
    const start = setArchivedInState(parseThreadInboxState(null), 'away', true), busy = new Set(['a', 'open', 'gone'])
    const done = followChats(start, [{ id: 'a', status: 'idle' }, { id: 'open', status: 'idle', current: true }, { id: 'gone', status: 'idle', offline: true }, { id: 'quiet', status: 'idle' }], busy, true)
    expect(done.unreadIds).toEqual(['a'])
    // The open chat has not been read either while its window is in the background.
    expect(followChats(start, [{ id: 'open', status: 'idle', current: true }], busy, false).unreadIds).toEqual(['open'])
    expect(followChats(done, [{ id: 'a', status: 'idle', current: true }], new Set(), true).unreadIds).toEqual([])
    expect(followChats(done, [{ id: 'a', status: 'working' }], new Set(), true).unreadIds).toEqual([])
    expect(followChats(start, [{ id: 'away', status: 'working' }], new Set(), true).archivedIds).toEqual([])
    expect(followChats(done, [{ id: 'a', status: 'idle' }], new Set(), true)).toBe(done)
  })

  test('archiving drops the pin, pinning brings a chat back, and a deleted chat leaves nothing behind', () => {
    const pinned = togglePinInState(parseThreadInboxState(null), 'a'), archived = setArchivedInState(pinned, 'a', true)
    expect([archived.pinnedIds, archived.archivedIds]).toEqual([[], ['a']])
    expect([togglePinInState(archived, 'a').pinnedIds, togglePinInState(archived, 'a').archivedIds]).toEqual([['a'], []])
    expect(setArchivedInState(archived, 'a', false).archivedIds).toEqual([])
    expect(forgetChatInState(archived, 'a').archivedIds).toEqual([])
    expect(forgetChatInState(archived, 'other')).toBe(archived)
    // The old list saved "done" and "snoozed" chats. Those are ordinary chats now.
    expect(parseThreadInboxState({ settledIds: ['a'], snoozed: { b: 1 } })).toEqual(parseThreadInboxState(null))
  })

  test('ProjectMonogram shows real discovered project logos and renders nothing (pure text) when absent', async () => {
    expect(monogramForProject('Xerxes-Agents').text).toBe('XA')
    expect(monogramForProject('t3code').text).toBe('T3')
    expect(render(createElement(ProjectMonogram, { name: 'demoapp', seed: '/workspace/demoapp' }))).toBe('')
    setProjectIconCacheForTests({ '/workspace/Xerxes-Agents': 'data:image/png;base64,iVBORw0KGgo=' })
    const logoHtml = render(createElement(ProjectMonogram, { name: 'Xerxes-Agents', seed: '/workspace/Xerxes-Agents', size: 16 }))
    expectMarkupContainsAll(logoHtml, ['data-slot="project-favicon"', 'src="data:image/png;base64,iVBORw0KGgo="'])
    expectNoHex(logoHtml)
    expect(extractDeclaredIconHref('<link rel="icon" href="/brand/mark.svg?v=2">')).toBe('/brand/mark.svg')

    await withTempDir(async temp => {
      const emptyDir = join(temp, 'plain-repo')
      await mkdir(emptyDir, { recursive: true })
      expect(await resolveProjectIconDataUrl(emptyDir)).toBeNull()
      const svgDir = join(temp, 'svg-repo')
      await mkdir(join(svgDir, 'assets'), { recursive: true })
      await writeFile(join(svgDir, 'assets', 'logo.svg'), '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"></svg>')
      expect(await resolveProjectIconDataUrl(svgDir)).toStartWith('data:image/svg+xml;base64,')
      const htmlDir = join(temp, 'html-repo')
      await mkdir(join(htmlDir, 'public', 'brand'), { recursive: true })
      await writeFile(join(htmlDir, 'index.html'), '<head><link rel="shortcut icon" href="/brand/app.svg"></head>')
      await writeFile(join(htmlDir, 'public', 'brand', 'app.svg'), '<svg xmlns="http://www.w3.org/2000/svg"></svg>')
      expect(await resolveProjectIconDataUrl(htmlDir)).toStartWith('data:image/svg+xml;base64,')
      const escapeDir = join(temp, 'escape-repo'), outsideSvg = join(temp, 'secret.svg')
      await mkdir(escapeDir, { recursive: true })
      await writeFile(outsideSvg, '<svg xmlns="http://www.w3.org/2000/svg"></svg>')
      await symlink(outsideSvg, join(escapeDir, 'favicon.svg'))
      expect(await resolveProjectIconDataUrl(escapeDir)).toBeNull()
    }, 'xerxes-project-icon-')
  })
})

describe('T3 Code Shell, Sidebar V2, Breadcrumb Header & Panels', () => {
  test('workspace choices keep recent local folders, distinct SSH targets and session-only folders', () => {
    const choices = recentWorkspaces('/repo', 'This Mac', ['/repo/', '/old', '/hidden', '/latest'], [
      { id: 's1', cwd: '/old/' }, { id: 's2', cwd: '/other/project' },
    ], [
      { id: 21, remote: true, alias: 'build', label: 'build · repo', workspace: '/repo', sessions: [] },
      { id: 22, remote: false, label: 'This Mac', workspace: '/hidden/', sessions: [] },
    ], ['/hidden'])
    expect(choices).toEqual([
      { cwd: '/latest', host: 'This Mac' }, { cwd: '/old', host: 'This Mac' }, { cwd: '/other/project', host: 'This Mac' },
      { cwd: '/repo', host: 'build', contextId: 21 },
    ])
    expect(recentWorkspaces('/repo', 'build', [], [], [
      { id: 9, remote: false, label: 'This Mac', workspace: '/repo', sessions: [] },
    ], [])).toEqual([{ cwd: '/repo', host: 'This Mac', contextId: 9 }])
  })

  test('a finished chat stays where it was; an archived one is found by search', () => {
    const row = { id: 'auto', title: 'One old task', key: 'k', cwd: '/repo', age: '1h', current: false, status: 'idle', turns: 1, activeAt: Date.now() }
    const listed = renderSidebar({ allRows: [row] })
    expectMarkupContainsAll(listed, ['data-sidebar-view="date"', 'data-chat-group="today"', 'One old task', 'aria-label="Archive One old task"'])
    expectNone(listed, ['Done chats', 'Snooze', 'Archived chats'])
    expect(renderSidebar({ allRows: [{ ...row, status: 'working' }] })).not.toContain('aria-label="Archive One old task"')
    const inbox = parseThreadInboxState({ archivedIds: ['auto'] })
    expect(renderSidebar({ allRows: [row], inbox })).not.toContain('One old task')
    expectMarkupContainsAll(renderSidebar({ allRows: [row], inbox, filter: 'old' }), ['One old task', 'aria-label="Unarchive One old task"'])
  })

  test('T3Sidebar renders pinned chats, date groups, status marks, the Undo banner and an icon footer', () => {
    const inbox = parseThreadInboxState({ pinnedIds: ['t-pin'], archivedIds: ['t-away'], unreadIds: ['t-new'] }), now = Date.now(), cwd = '/workspace/Xerxes-Agents'
    const row = (id: string, title: string, status: string, activeAt: number, current = false) => ({ id, key: id, title, status, age: '5m', current, turns: 2, cwd, activeAt })
    const allRows = [row('t-pin', 'Pinned architecture spec', 'idle', now), row('thr-1', 'Match T3 Code UI', 'working', now, true), row('t-new', 'Board update draft', 'idle', now), row('t-ask', 'Vendor renewals', 'waiting', now), row('t-old', 'Shipped release', 'idle', now - 40 * DAY), row('t-away', 'Put away', 'idle', now)]
    const html = renderSidebar({ inbox, canGoBack: true, undo: { threadId: 't-away', title: 'Put away', verb: 'Archived', previous: inbox }, allRows })
    expectMarkupContainsAll(html, ['data-app-sidebar="true"', 'data-chat-group="pinned"', 'data-chat-group="today"', 'data-chat-group="older"', 'Archived “Put away”', 'Undo', 'aria-label="Skills"', 'aria-label="Schedules"', 'aria-label="Settings"', 'aria-label="Usage"'])
    for (const [id, status] of [['t-new', 'unread'], ['thr-1', 'working'], ['t-ask', 'waiting'], ['t-old', 'idle']]) expect(html).toMatch(new RegExp(`data-thread-id="${id}"[^>]*data-thread-status="${status}"|data-thread-status="${status}"[^>]*data-thread-id="${id}"`))
    expect(html).not.toContain('data-thread-id="t-away"')
    // Every chat here is in one folder, so its name would only repeat.
    expect(html).not.toContain('t3-thread__sub')
    expect(renderSidebar({ inbox, allRows: [...allRows, { ...row('t-other', 'Budget', 'idle', now), cwd: '/workspace/finance' }] })).toContain('t3-thread__sub')
    expectMarkupContainsAll(renderSidebar({ inbox: { ...inbox, groupBy: 'status' }, allRows }), ['data-chat-group="needs"', 'data-chat-group="working"', 'data-chat-group="idle"'])
    // Superagent is left out of the app, and the page that manages other agents comes with the agent controls in Settings.
    expect(html.includes('aria-label="Superagent"')).toBe(SUPERAGENT_IN_APP); expect(html).not.toContain('aria-label="Agents"')
    expectNoHex(html)
  })

  test('T3Sidebar groups by machine and project folder across local and SSH hosts', () => {
    const inbox = parseThreadInboxState({ groupBy: 'folder' })
    const sections = [
      {
        kind: 'here' as const, key: 'This Mac\u0000/workspace/Xerxes-Agents', host: 'This Mac', folder: 'Xerxes-Agents', label: 'This Mac · Xerxes-Agents', cwd: '/workspace/Xerxes-Agents',
        rows: [
          { id: 'thr-1', key: 'key-1', title: 'Match T3 Code UI', status: 'idle', age: 'now', current: true, kind: 'main' as const, turns: 2, messages: 4, cwd: '/workspace/Xerxes-Agents', untitled: false },
          { id: 'thr-2', key: 'key-2', title: 'Fix mac notifications', status: 'idle', age: '2d', current: false, kind: 'main' as const, turns: 1, messages: 2, cwd: '/workspace/Xerxes-Agents', untitled: false },
        ],
      },
      {
        kind: 'context' as const, key: 'v5p-128-dev\u0000/srv/demoapp', host: 'v5p-128-dev', folder: 'demoapp', label: 'v5p-128-dev · demoapp', cwd: '/srv/demoapp',
        context: { id: 9, label: 'v5p-128-dev · demoapp', workspace: '/srv/demoapp', workspacePath: '/srv/demoapp', remote: true, alias: 'v5p-128-dev', sessions: [] } as never,
        rows: [{ id: 'rem-1', title: 'Swarm Bug Review', status: 'working', cwd: '/srv/demoapp' }],
      },
    ]
    const grouped = groupSectionsByMachine(sections)
    expect(grouped.map(item => item.host)).toEqual(['This Mac', 'v5p-128-dev'])
    expect(grouped[0]!.isLocal).toBe(true)
    expect(grouped[1]!.isLocal).toBe(false)

    const missing = renderSidebar({ inbox, sections: [], filter: 'nowhere' })
    expectMarkupContainsAll(missing, ['No chat matches', 'Search all messages', 'Clear filter'])
    expect(missing).not.toContain('No projects yet')

    const html = renderSidebar({ inbox, sections, allRows: [
      ...sections[0]!.rows.map(row => ({ ...row, key: row.id, age: 'now', current: false, turns: 2 })),
      { id: 'rem-1', key: 'rem-1', title: 'Swarm Bug Review', status: 'working', cwd: '/srv/demoapp', age: '1m', turns: 1, current: false, contextId: 9 },
    ] })
    // Finished chats stay in their folder.
    expect(html).toContain('<span class="t3-folder__count">2</span>')
    expect(html.match(/>Match T3 Code UI</g)).toHaveLength(1)
    expectMarkupContainsAll(html, ['data-sidebar-view="folder"', 'data-machine-grouped="true"', 'data-machine-group="This Mac"', 'data-machine-group="v5p-128-dev"', 'data-project-folder="/workspace/Xerxes-Agents"', 'data-project-folder="/srv/demoapp"', 'Match T3 Code UI', 'Swarm Bug Review', 'data-thread-provider="xerxes"'])
    expectNoHex(html)
  })

  test('Shell under data-style="vibes" renders T3 Breadcrumb Header, PanelLayoutControls, restored Xerxes Welcome, unified Model Trigger and inline ThreadDetailsCard only when wide enough (>=1550px)', () => {
    stampStyle('vibes')
    const snap = makeSnapshot({ blocks: [], turnActive: false, sessions: [{ id: 'prev-1', key: 'prev-1', title: 'Earlier refactor', cwd: '/workspace/Xerxes-Agents', status: 'idle', turns: 2, messages: 4, age: '1h', untitled: false, current: false, kind: 'main' }] })
    const laptopHtml = render(createElement(Shell, { snap }))
    expectMarkupContainsAll(laptopHtml, ['data-app-sidebar="true"', 'data-workspace-header="true"', 'aria-label="Workspace breadcrumb"', 'data-panel-layout-controls="true"', 'aria-label="Toggle terminal drawer"', 'aria-label="Views"', 'welcome__wordmark', 'What should we work on in', 'aria-label="Where this task runs"', 'aria-label="Switch branch, current branch main" aria-haspopup="dialog" aria-expanded="false"', 'data-t3-model-trigger="true"'])
    expect(laptopHtml.match(/aria-label="Switch workspace, Xerxes-Agents"/g)).toHaveLength(3)
    expect(laptopHtml).toMatch(/<button[^>]+class="welcome__project"[^>]+data-workspace-trigger/)
    expect(laptopHtml).toMatch(/<button[^>]+class="t3-breadcrumb__project"[^>]+data-workspace-trigger/)
    expect(laptopHtml).toMatch(/<button[^>]+class="welcome__ctx welcome__ctx--btn"[^>]+data-workspace-trigger/)
    expectMarkupContainsAll(laptopHtml, ['aria-label="Toggle thread details"', 'data-thread-details-toggle="true" aria-pressed="false"'])
    expectNone(laptopHtml, ['data-thread-details-card="true"', 'data-context-strip="true"'])
    expectNoHex(laptopHtml)
    // The context ring sits beside the model trigger, as in the classic toolbar.
    expect(laptopHtml).toContain('composer__ring')
    // The local/cloud split bar loads its figures after mount, so SSR cannot show
    // it; the T3 toolbar must still mount it (it was dropped once with the ring).
    const app = readFileSync(join(import.meta.dir, '../src/desktop/renderer/App.tsx'), 'utf8')
    const t3Toolbar = app.slice(app.indexOf('t3-composer-toolbar'), app.indexOf('{mic}', app.indexOf('t3-composer-toolbar')))
    expect(t3Toolbar).toContain('<ModelSplitChip snap={snap}')
    expect(t3Toolbar).toContain('<ContextRing snap={snap}')

    const globalRef = globalThis as { window?: unknown }
    const savedWindow = globalRef.window
    let wideHtml = ''
    try {
      globalRef.window = { innerWidth: 1600 }
      wideHtml = render(createElement(Shell, { snap }))
    } finally {
      if (savedWindow === undefined) delete globalRef.window
      else globalRef.window = savedWindow
    }
    expectMarkupContainsAll(wideHtml, ['data-thread-details-toggle="true" aria-pressed="true"', 'data-thread-details-card="true"', 'New worktree'])
    expectNoHex(wideHtml)
  })

  test('T3ModelPicker renders crisp Xerxes brand mark, compact trigger, and clickable 3-pane popover with zero inline hexes', async () => {
    expect(compactModelTriggerName('Gemini 4 Neon')).toBe('4 Neon')
    expect(compactModelTriggerName('Claude Sonnet 4.6')).toBe('Sonnet 4.6')
    expect(reasoningLevelLabel('xhigh')).toBe('Extra high')
    expect(reasoningLevelLabel('max')).toBe('Max')

    // Claude Code's `default` alias: the trigger names the model it resolves to, not "default".
    const aliasHtml = renderToStaticMarkup(createElement(T3ModelPicker, { snap: makeSnapshot({
      model: 'claude-code/default',
      models: [{ id: 'claude-code/default', label: 'Default (recommended)', provider: 'Claude Code', hint: 'Opus 5.5 · Best for everyday, complex tasks', resolvedName: 'Opus 5.5' }],
    }) }))
    expect(aliasHtml).toContain('aria-label="Model: Opus 5.5')
    expect(aliasHtml).not.toMatch(/>default</)

    // Under the Xerxes agent the menu leads with its modes; who leads Hybrid comes next, and the
    // model list appears only where a cloud model is picked.
    const runMode = (mode: 'private' | 'hybrid' | 'cloud', lead: 'local' | 'cloud' | null) => ({
      mode, lead,
      worker: lead === 'cloud' || mode === 'cloud' ? { profile: 'claude-code', model: 'claude-code/default', local: false } : { profile: 'bonsai-local', model: 'ternary-bonsai-2.5-27b', local: true },
      advisor: lead === 'local' ? { profile: 'claude-code', model: 'claude-code/default' } : null,
      privacy: { askScope: 'request' as const, cloudResults: 'summary' as const },
      restartPending: false, lockedBy: [],
    })
    const localLed = renderToStaticMarkup(createElement(T3ModelPicker, { defaultOpen: true, snap: makeSnapshot({
      model: 'ternary-bonsai-2.5-27b',
      runMode: runMode('hybrid', 'local'),
      providerModels: { 'claude-code': [{ id: 'claude-code/default', overridden: false, label: 'Default (recommended)', resolvedName: 'Opus 5.5' }] },
    }) }))
    for (const words of ['data-xerxes-modes="true"', 'aria-label="Mode"', '>Local<', '>Hybrid<', '>Cloud<', 'Who leads', 'Local model leads', 'Cloud model leads', 'Asks Opus 5.5 only when it is stuck', 'for new tasks']) {
      expect(localLed).toContain(words)
    }
    expect(localLed).toMatch(/aria-checked="true"[^>]*><span class="t3-mpop__mode-text"><span>Local model leads/)
    // Nothing to pick while the local model leads: no cloud model list.
    expect(localLed).not.toContain('placeholder="Search models…"')
    // The chip says how the next task runs.
    expect(localLed).toContain('aria-label="Model: ternary-bonsai-2.5-27b, Hybrid')
    const cloudMode = renderToStaticMarkup(createElement(T3ModelPicker, { defaultOpen: true, snap: makeSnapshot({
      model: 'claude-code/default',
      models: [{ id: 'claude-code/default', provider: 'Claude Code', label: 'Default (recommended)', resolvedName: 'Opus 5.5' }],
      runMode: runMode('cloud', null),
    }) }))
    expect(cloudMode).toMatch(/aria-checked="true"[^>]*><span class="t3-mpop__mode-text"><span>Cloud</)
    expect(cloudMode).toContain('placeholder="Search models…"')
    expect(cloudMode).not.toContain('Who leads')

    const snap = makeSnapshot({
      model: 'claude-sonnet-4-6', reasoningEffort: 'xhigh', permissionMode: 'accept-all',
      reasoningLevels: [{ effort: 'low', description: 'Quick answers' }, { effort: 'medium', description: 'Balanced' }, { effort: 'high', description: 'Deep reasoning' }, { effort: 'xhigh', description: 'Extra high reasoning' }, { effort: 'max', description: 'Maximum reasoning' }],
      models: [{ id: 'claude-sonnet-4-6', label: 'Claude Sonnet 4.6', provider: 'Anthropic' }, { id: 'claude-opus-4-6', label: 'Claude Opus 4.6', provider: 'Anthropic' }],
    })
    const html = render(createElement(T3ModelPicker, { snap, defaultOpen: true }))
    expectMarkupContainsAll(html, ['data-t3-model-trigger="true"', 'data-t3-model-picker="true"', 'data-brand-provider="xerxes"', 'aria-label="Favorites"', 'placeholder="Search models…"', 'class="t3-mpop__scope"', '⌘1', 'Thinking level', 'Extra high', 'High', 'Max', 'Claude Sonnet 4.6', 'Full access'])
    expectNoHex(html)
    const [pickerSrc, storeSrc, atelier] = await Promise.all(['T3ModelPicker.tsx', 'store.ts', 'atelier.css'].map(f => Bun.file(new URL(`../src/desktop/renderer/${f}`, import.meta.url)).text()))
    expect(pickerSrc).toContain('store.loadReasoningLevels')
    expect(storeSrc).toContain('loadReasoningLevels(')
    expect(atelier).toContain('.picker-layer>.acp-pop,.picker-layer>.acp-optpop,.picker-layer>.t3-mpop{pointer-events:auto;z-index:1}')
  })

  test('T3 model picker distinguishes native discovery failure from an empty catalog', () => {
    const html = render(createElement(T3ModelPicker, { snap: makeSnapshot({ models: [], modelsLoading: false, modelsError: 'The provider could not be reached' }), defaultOpen: true }))
    expectMarkupContainsAll(html, ['Could not load models', 'role="alert">The provider could not be reached', '>Try again<'])
    expect(html).not.toContain('No models discovered')
  })

  test('FilesChangedCard under data-style="vibes" renders T3 collapsible folder-tree card', () => {
    stampStyle('vibes')
    const html = render(createElement(FilesChangedCard, {
      group: [{ kind: 'checkpoint', id: 'cp-1', turn: 1, files: ['xerxes/src/a.ts', 'docs/readme.md'], createdAt: '2026-11-22T00:00:00Z' }],
      changes: [{ path: 'xerxes/src/a.ts', adds: 40, dels: 6, isNew: false, hunks: [], turn: 1 }, { path: 'docs/readme.md', adds: 12, dels: 2, isNew: false, hunks: [], turn: 1 }],
    }))
    expectMarkupContainsAll(html, ['t3-changed-card', '2 changed files', '+52', '-8', 'Open diff', '>xerxes<', '>docs<', 'aria-expanded="false"'])
    expectNone(html, ['>a.ts<', '>readme.md<'])
    expectNoHex(html)

    const acpHtml = render(createElement(FilesChangedCard, {
      cwd: '/srv/easydel-src',
      group: [{ kind: 'checkpoint', id: 'cp-2', turn: 2, files: ['/srv/easydel-src/AGENTS.md', '/srv/easydel-src/libs/easydel/models/qwen.py'], createdAt: '2026-11-22T00:00:00Z' }],
      changes: [{ path: '/srv/easydel-src/AGENTS.md', adds: 7, dels: 1, isNew: false, hunks: [], turn: 2 }, { path: '/srv/easydel-src/libs/easydel/models/qwen.py', adds: 14, dels: 3, isNew: false, hunks: [], turn: 2 }],
    }))
    expectMarkupContainsAll(acpHtml, ['>AGENTS.md<', '>libs<'])
    expectNone(acpHtml, ['srv/easydel-src', 'AGENTS.md/'])
    expectNoHex(acpHtml)
  })

  test('Sidebar keeps classic unstyled fallback only when data-style is null (VS Code high contrast)', () => {
    stampStyle('vibes')
    expectMarkupContainsAll(render(createElement(Sidebar, { snap: makeSnapshot(), page: null })), ['data-app-sidebar="true"', 't3-side__toolbar'])
    stampStyle(null)
    const fallback = render(createElement(Sidebar, { snap: makeSnapshot(), page: null }))
    expect(fallback).not.toContain('t3-side__toolbar')
    expect(fallback).toContain('sidebar-wordmark')
  })

  test('ThreadDetailsCard and TerminalDrawer render complete controls with zero hard-coded hexes', () => {
    const snap = makeSnapshot({ changes: [{ path: 'xerxes/src/desktop/renderer/App.tsx', adds: 42, dels: 7, isNew: false, hunks: [], turn: 1 }], goal: 'Objective: Ship 1:1 T3 Code UI parity\nStatus: active', contextTokens: 50_000, contextMax: 200_000, turnCount: 3, costUsd: 0.14 })
    const detailsHtml = render(createElement(ThreadDetailsCard, { snap, mode: 'inline', onClose: noop, onNavigate: noop, onOpenTerminal: noop }))
    expectMarkupContainsAll(detailsHtml, ['data-thread-details-card="true"', 'data-thread-details-mode="inline"', localMachineLabel(true), 'Open in Files', 'New worktree', 'aria-label="Switch branch, current branch main"', 'Commit &amp; push', 'Changes', '+42', '-7', 'Ship 1:1 T3 Code UI parity'])
    expectNoHex(detailsHtml)
    expect(clampTerminalDrawerHeight(undefined)).toBe(TERMINAL_DRAWER_DEFAULT_HEIGHT)
    expect(clampTerminalDrawerHeight(40)).toBe(TERMINAL_DRAWER_MIN_HEIGHT)
    expect(clampTerminalDrawerHeight(9999)).toBe(TERMINAL_DRAWER_MAX_HEIGHT)
    expect(clampTerminalDrawerHeight(320)).toBe(320)
    const drawerHtml = render(createElement(TerminalDrawer, { snap, height: 300, onResize: noop, onMoveToRightPanel: noop, onClose: noop }))
    expectMarkupContainsAll(drawerHtml, ['data-thread-terminal-drawer="true"', 'aria-orientation="horizontal"', 'aria-valuenow="300"', 'Move terminal to right panel', 'Close terminal drawer'])
    expectNoHex(drawerHtml)
  })

  test('RightPanelLauncher names workspace views and shows single-letter shortcuts', () => {
    const html = render(createElement(RightPanelLauncher, { snap: makeSnapshot({ changes: [{ path: 'xerxes/src/a.ts', adds: 10, dels: 2, isNew: false, hunks: [], turn: 1 }] }), onPick: noop, onClose: noop }))
    expectMarkupContainsAll(html, ['data-right-panel-launcher="true"', 'aria-label="Workspace views"', '<h2 class="t3-surface-launcher__title">Workspace views</h2>', 'Browser', 'Terminal', 'Files', 'Changes', 'Side question', 'Subagents', 'Immortals', 'Artifacts', 'Background', 'Outputs', 'Activity', 'Usage'])
    expect(new Set(XERXES_SURFACES.map(i => i.shortcut)).size).toBe(XERXES_SURFACES.length)
    expectNoHex(html)
  })

  test('built-in two-mode themes ship in PALETTES and vibes.css defines Paseo tonal surface ladder tokens', async () => {
    const names = PALETTES.map(p => p.name)
    for (const id of ['xerxes', 'paseo', 'zinc', 'rose', 'grove', 'ocean', 'copper', 'iris']) expect(names).toContain(id)
    const css = await Bun.file(new URL('../src/desktop/renderer/vibes.css', import.meta.url)).text()
    expectMarkupContainsAll(css, ['--x-screen:#11141b;--x-chrome:#0d1016', '--x-accent:#4a63e8', '--x-screen:#fcfbf8;--x-chrome:#f3f1ec', '--x-accent:#2c46c8', '--x-dot-done:#3dcf9f', 'height:52px;min-height:52px', '@keyframes t3-live-shine', '.t3-term-drawer{', '.t3-details-card{', 'border-radius:999px;background:var(--x-accent)', 'button.desktop-rail__tabclose{position:static;display:inline-grid;place-items:center;flex:none;width:18px;min-width:18px;height:18px;min-height:18px'])
    expect(css).not.toContain('top:-4px;right:-4px')
  })

  test('icon-only Right Panel tabs & rehauled Subagents T3 Lucide icons render with zero inline hexes', () => {
    stampStyle('vibes')
    for (const panel of RAIL_PANELS) expect(railT3IconOf(panel)).toBeTruthy()
    const mkSub = (id: string, title: string, status = 'done', age = '1m', turns = 1, messages = 2) => ({ id, key: id, title, status, age, current: false, kind: 'subagent' as const, turns, messages, cwd: '', untitled: false })
    expect(subagentRoleIcon(mkSub('1', 'Codebase Researcher'))).toBe('compass')
    expect(subagentRoleIcon(mkSub('2', 'Security Reviewer'))).toBe('shieldCheck')
    expect(subagentRoleIcon(mkSub('3', 'Architecture Planner'))).toBe('sparkles')
    expect(subagentRoleIcon(mkSub('4', 'Worker Alpha'))).toBe('bot')

    const railHtml = render(createElement(DesktopRail, { panel: 'subagents', activeKey: 'subagents', tabs: [{ panel: 'terminal' }, { panel: 'background' }, { panel: 'files' }, { panel: 'subagents' }], snap: makeSnapshot(), close: noop, activityDetails: null }))
    expectMarkupContainsAll(railHtml, ['t3-icon', 'aria-label="Close Subagents"'])
    expectNoHex(railHtml)

    const subagentsHtml = render(createElement(SubagentsSection, { rows: [mkSub('sa-1', 'Explore architecture', 'working', '12s', 1, 1), mkSub('sa-2', 'Verify tests', 'completed', '1m', 2, 4), mkSub('sa-3', 'Build failure check', 'failed', '2m', 1, 2)], sessionKey: 'key-1', online: true }))
    expectMarkupContainsAll(subagentsHtml, ['rsec__row--subagent', 'rsec__agent-ico', 'rsec__done-ico', 't3-icon'])
    expectNoHex(subagentsHtml)
  })

  test('workspace removal deletes remembered entries without touching disk and filters hidden workspaces in T3Sidebar', async () => {
    await withTempDir(async temp => {
      const wsA = join(temp, 'xerxes'), wsB = join(temp, 'Xerxes-Agents'), file = join(temp, 'desktop.json')
      await mkdir(wsA, { recursive: true })
      await mkdir(wsB, { recursive: true })
      saveDesktopWorkspace(file, wsA)
      saveDesktopWorkspace(file, wsB)
      expect(loadDesktopWorkspaces(file)).toHaveLength(2)
      const afterRemove = removeDesktopWorkspace(file, wsA)
      expect(afterRemove).toHaveLength(1)
      expect(afterRemove[0]).toEndWith('Xerxes-Agents')
      expect(rememberDesktopWorkspace(file, wsA)).toHaveLength(2)
    }, 'xerxes-ws-remove-')

    const state = hideWorkspaceInState(parseThreadInboxState({ groupBy: 'folder' }), '/workspace/xerxes/')
    expect(state.hiddenWorkspaces).toEqual(['/workspace/xerxes'])
    const html = renderSidebar({
      snap: makeSnapshot({ workspaceDirectories: ['/workspace/xerxes', '/workspace/Xerxes-Agents'] }), inbox: state,
      sections: [
        { kind: 'here', key: 'This Mac\u0000/workspace/xerxes', host: 'This Mac', folder: 'xerxes', label: 'This Mac · xerxes', cwd: '/workspace/xerxes', rows: [] },
        { kind: 'here', key: 'This Mac\u0000/workspace/Xerxes-Agents', host: 'This Mac', folder: 'Xerxes-Agents', label: 'This Mac · Xerxes-Agents', cwd: '/workspace/Xerxes-Agents', rows: [] },
      ],
    })
    expect(html).not.toContain('data-project-folder="/workspace/xerxes"')
    expectMarkupContainsAll(html, ['data-project-folder="/workspace/Xerxes-Agents"', 'aria-haspopup="menu"'])
    expect(unhideWorkspaceInState(state, '/workspace/xerxes').hiddenWorkspaces).toEqual([])
  })

  test('every desktop page (Agents, Skills & tools, Scheduled jobs, Artifacts, XERXES Supervisor) renders cleanly and fixes header & empty-state layout in Vibes and Neo', async () => {
    stampStyle('neo')
    const snap = makeSnapshot()
    for (const page of ['agents', 'extensions', 'schedules', 'artifacts'] as const) {
      const html = render(createElement(DesktopPage, { panel: page, snap }))
      expect(html).toContain('class="desktop-page__note"')
      expectNoHex(html)
    }
    const supervisorConnectHtml = render(createElement(ConnectHub, { onOpenSettings: noop }))
    expect(supervisorConnectHtml).toContain('Connect a Hub')
    expectNoHex(supervisorConnectHtml)
    const [vibesCss, neoCss] = await Promise.all(['vibes.css', 'neo.css'].map(f => Bun.file(new URL(`../src/desktop/renderer/${f}`, import.meta.url)).text()))
    expectMarkupContainsAll(vibesCss!, ['.t3-breadcrumb .chat__title{order:0;', '.studio-sheet-content>:is(.specialists,.studio-form.workspace-schedules,.studio-form.catalog-form)'])
    expect(vibesCss).not.toContain('.agents-empty-layout')
    expect(neoCss).toContain('.composer-wrap.supervisor__dock>.composer-dock>.composer::before{padding-left:14px}')
  })

  test('T3Sidebar always shows runtime logo, live elapsed duration, working/idle/offline status, cached offline pins, and Inbox machine hosts across all machines', () => {
    expect(brandProviderOf('antigravity')).toBe('antigravity')
    expect(brandProviderOf('claude-code')).toBe('claude-code')
    expect(brandProviderOf('codex')).toBe('codex')
    expect(brandProviderOf('gemini-cli')).toBe('acp')
    expect(brandProviderOf('xerxes')).toBe('xerxes')

    const now = Date.now()
    recordThreadMetaObservations([{ id: 'pin-offline-agy', title: 'Update EasyDeL TPU Slice Serving (offline)', cwd: '/srv/easydel-src', host: 'demo-v5p-1024_3', provider: 'antigravity', authoritativeProvider: true, status: 'idle', activeAt: now - 15 * 60_000 }], now)
    const snap = makeSnapshot({
      cwd: '/srv/easydel-src', contextHost: 'demo-v5p-128_dev_1', currentId: 'thr-active-ssh', currentTitle: 'Transforming Qwen Into Loop Transformer',
      turnActive: true, turnStartedAt: now - 1871_000, turnSeconds: 1871,
      acpBinding: { session_id: 'thr-active-ssh', agent_id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp', cwd: '/srv/easydel-src', connected: true },
    })
    const html = renderSidebar({
      snap, inbox: parseThreadInboxState({ pinnedIds: ['thr-active-ssh', 'pin-remote-working', 'pin-offline-agy'] }),
      allRows: [
        { id: 'thr-active-ssh', key: 'thr-active-ssh', title: 'Transforming Qwen Into Loop Transformer', status: 'working', age: '31m 11s', turnStartedAt: now - 1871_000, current: true, turns: 4, cwd: '/srv/easydel-src', host: 'demo-v5p-128_dev_1', branch: 'main', provider: 'antigravity' },
        { id: 'pin-remote-working', key: 'pin-remote-working', title: 'Update EasyDeL TPU Slice Serving', status: 'working', age: '', turnStartedAt: now - 125_000, current: false, turns: 0, cwd: '/srv/easydel-src', host: 'demo-v5p-1024_2', provider: 'antigravity', contextId: -2 },
        { id: 'unpinned-ssh', key: 'unpinned-ssh', title: 'Add Inkling 2 to EasyDeL', status: 'idle', age: '42m', current: false, turns: 2, cwd: '/srv/easydel-src', host: 'demo-v5p-128_dev_1', provider: 'claude-code' },
        { id: 'unpinned-local', key: 'unpinned-local', title: 'Read TPU Setup Script', status: 'idle', age: '1h', current: false, turns: 1, cwd: '/workspace/EasyDeL', host: 'This Mac', provider: 'xerxes', contextId: 1 },
      ],
    })
    expectMarkupContainsAll(html, ['data-thread-id="thr-active-ssh"', 'data-thread-id="pin-remote-working"', 'data-thread-id="pin-offline-agy"', 'data-thread-status="offline"', 'Update EasyDeL TPU Slice Serving (offline)', 'data-brand-provider="antigravity"', 'data-brand-provider="claude-code"', 'data-thread-provider="xerxes"', '· demo-v5p-128_dev_1', '· demo-v5p-1024_2', '· demo-v5p-1024_3', '· This Mac', 'aria-label="Unpin Update EasyDeL TPU Slice Serving"', 'aria-label="Pin Read TPU Setup Script"'])
    expect(html).toMatch(/2m [56]s/)
    expectNoHex(html)

    const localOnlyHtml = renderSidebar({
      snap: makeSnapshot({ contextHost: undefined, storageScope: 'local' }), inbox: parseThreadInboxState(null),
      allRows: [{ id: 'local-1', key: 'local-1', title: 'Local task', status: 'idle', age: '5m', current: true, turns: 1, cwd: '/workspace/Xerxes-Agents', host: 'This Mac', provider: 'xerxes' }],
    })
    expect(localOnlyHtml).not.toContain('· This Mac')
    // Only a chat run by another agent carries its logo.
    expect(localOnlyHtml).toContain('data-thread-provider="xerxes"')
    expect(localOnlyHtml).not.toContain('t3-thread__provider')
    expectNoHex(localOnlyHtml)
  })

  test('T3ModelPicker supports starring favorite thinking efforts and Stream/FailedCard expose message rewind', () => {
    expect(FAVORITE_EFFORTS_KEY).toBe('xerxes.desktop.favoriteThinkingEfforts.v1')
    const afterStar = toggleFavoriteThinkingEffort([], 'antigravity', 'MODEL_4_NEON', 'xhigh')
    expect(afterStar).toEqual([favoriteEffortKey('antigravity', 'MODEL_4_NEON', 'xhigh')])
    expect(preferredFavoriteEffort(afterStar, 'antigravity', 'MODEL_4_NEON', ['low', 'high', 'xhigh'])).toBe('xhigh')
    const afterSecond = toggleFavoriteThinkingEffort(afterStar, 'antigravity', 'MODEL_4_NEON', 'high')
    expect(preferredFavoriteEffort(afterSecond, 'antigravity', 'MODEL_4_NEON', ['low', 'high', 'xhigh'])).toBe('high')
    expect(preferredFavoriteEffort(toggleFavoriteThinkingEffort(afterSecond, 'antigravity', 'MODEL_4_NEON', 'high'), 'antigravity', 'MODEL_4_NEON', ['low', 'high', 'xhigh'])).toBe('xhigh')

    const pickerHtml = render(createElement(T3ModelPicker, {
      snap: makeSnapshot({
        acpBinding: { session_id: 'thr-1', agent_id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp', cwd: '/workspace/Xerxes-Agents', connected: true, current_model: 'MODEL_4_NEON', current_model_name: 'Gemini 4 Neon', models: [{ id: 'MODEL_4_NEON', name: 'Gemini 4 Neon' }], thought_level: 'high', thought_levels: [{ id: 'low', name: 'Low' }, { id: 'high', name: 'High' }, { id: 'xhigh', name: 'Extra high' }] },
      }),
      defaultOpen: true,
    }))
    expectMarkupContainsAll(pickerHtml, ['aria-label="Favorite Low thinking effort"', 'aria-label="Favorite High thinking effort"', 'aria-label="Favorite Extra high thinking effort"', 't3-mpop__effort-star'])
    expectNoHex(pickerHtml)

    const streamHtml = render(createElement(Stream, { snap: makeSnapshot({ blocks: [{ kind: 'user', id: 1, text: 'Run single-pass 1k step', messageIndex: 0 }, { kind: 'agent', id: 2, text: 'Done.', streaming: false }], failed: { error: 'Client claude-code: Prompt is too long', turn: 75, lastUser: 'Continue after the runtime restart' } }) }))
    expectMarkupContainsAll(streamHtml, ['aria-label="Rewind to before this message"', 'aria-label="Copy message"', 'Rewind last turn'])
    expectNoHex(streamHtml)

    const failedHtml = render(createElement(FailedCard, { failed: { error: 'Prompt is too long', turn: 75, lastUser: '' } }))
    expectMarkupContainsAll(failedHtml, ['Rewind last turn', 'Retry', 'Dismiss'])
    expectNoHex(failedHtml)
  })

  test('ImportChatModal and T3ModelPicker expose cross-runtime chat import and Codex ACP rail with zero inline hexes', () => {
    const pickerHtml = render(createElement(T3ModelPicker, {
      snap: makeSnapshot({
        acpAgents: [
          { id: 'xerxes', name: 'Xerxes', provider: 'xerxes', transport: 'native', available: true, description: 'Native' },
          { id: 'claude-code', name: 'Claude Code', provider: 'claude-code', transport: 'claude-stream-json', available: true, description: 'Claude' },
          { id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp', available: true, description: 'AGY' },
          { id: 'codex', name: 'Codex', provider: 'codex', transport: 'codex-exec-json', available: true, description: 'Codex' },
        ],
      }),
      defaultOpen: true,
    }))
    expectMarkupContainsAll(pickerHtml, ['data-brand-provider="codex"', 'Import chat'])
    expectNoHex(pickerHtml)

    const modalHtml = render(createElement(ImportChatModal, {
      open: true, currentCwd: '/srv/easydel-src', onClose: noop,
      initialRuntimes: [
        { id: 'antigravity', name: 'Antigravity', provider: 'antigravity', available: true, count: 1 },
        { id: 'claude-code', name: 'Claude Code', provider: 'claude-code', available: true, count: 1 },
        { id: 'codex', name: 'Codex', provider: 'codex', available: true, count: 1 },
      ],
      initialSessions: [
        { id: '11111111-2222-3333-4444-555555555555', runtimeId: 'antigravity', runtimeName: 'Antigravity', provider: 'antigravity', title: 'Transforming Qwen Into Loop Transformer', cwd: '/srv/easydel-src', updatedAt: new Date().toISOString(), model: 'gemini-4-neon-high', turnCount: 74, messageCount: 4120, preview: 'Verified all shards and launched single-pass 1k step run.' },
        { id: '99999999-8888-7777-6666-555555555555', runtimeId: 'codex', runtimeName: 'Codex', provider: 'codex', title: 'Optimize JAX kernel', cwd: '/srv/easydel-src', updatedAt: new Date().toISOString(), model: 'gpt-5.4', turnCount: 5, alreadyImported: true },
      ],
    }))
    expectMarkupContainsAll(modalHtml, ['Import chat from runtime', 'Transforming Qwen Into Loop Transformer', 'Optimize JAX kernel', '74 turns', '4.1k steps', 'import-chat-modal__search-input', 'Re-import', 'Import by session ID…'])
    expectNoHex(modalHtml)

    const vibesCss = readFileSync(join(import.meta.dir, '..', 'src', 'desktop', 'renderer', 'vibes.css'), 'utf8')
    expectMarkupContainsAll(vibesCss, ['.import-chat-modal__search-input){border:0;border-radius:0;background:transparent;outline:none;box-shadow:none}', '.import-chat-modal__tabs{flex:none;display:flex;flex-wrap:wrap;', '.import-chat-modal__head{flex:none;', '.import-chat-modal__controls{flex:none;', '.import-chat-modal__foot{flex:none;'])
  })
})

test('large sidebars keep stable metadata across unchanged polls and admit newly active threads', () => {
  resetThreadInboxCacheForTests()
  let writes = 0
  const storage = { getItem: () => null, setItem: () => { writes++ } }
  const rows = Array.from({ length: 600 }, (_, i) => ({ id: 's' + i, status: 'idle', activeAt: 1000 - i }))
  try {
    const first = recordThreadMetaObservations(rows, 2000, storage)
    expect(Object.keys(first)).toHaveLength(300)
    expect(recordThreadMetaObservations(rows, 3000, storage)).toBe(first)
    expect(writes).toBe(1)
    rows[599]!.status = 'working'
    const active = recordThreadMetaObservations(rows, 4000, storage)
    expect(active.s599?.status).toBe('working')
    expect(active.s599?.turnStartedAt).toBe(rows[599]!.activeAt)
    expect(writes).toBe(2)
    expect(recordThreadMetaObservations(rows, 5000, storage)).toBe(active)
    expect(writes).toBe(2)
  } finally { resetThreadInboxCacheForTests() }
})
