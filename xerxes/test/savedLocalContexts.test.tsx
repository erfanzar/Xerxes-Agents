// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { SavedLocalContexts } from '../src/desktop/main/savedLocal.js'
import { Store, type Snapshot } from '../src/desktop/renderer/store.js'
import { T3Sidebar } from '../src/desktop/renderer/T3Sidebar.js'
import { parseThreadInboxState } from '../src/desktop/renderer/threadInbox.js'
import { groupByWorkspace, sidebarSections, THIS_MAC } from '../src/desktop/renderer/workspaceGroups.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const P = (name: string) => `/workspace/projects/${name}`
const noop = () => {}

describe('SavedLocalContexts and This Mac sidebar navigation from SSH views', () => {
  test('SavedLocalContexts loads real local sessions per folder, includes subdir sessions, and resolves latest/specific clicks', async () => {
    let fetchCalls = 0
    const local = new SavedLocalContexts({
      workspaces: () => [P('EasyDeL'), P('Xerxes-Agents'), P('evvan')],
      fetchSessions: async () => {
        fetchCalls += 1
        return {
          saved: [
            { id: 'xrx-newest', cwd: `${P('Xerxes-Agents')}/xerxes`, title: 'Fix sidebar contexts', status: 'idle' },
            { id: 'xrx-older', cwd: P('Xerxes-Agents'), title: 'Upgrade AGY ACP', status: 'idle' },
            { id: 'ed-1', cwd: P('EasyDeL'), title: 'Benchmark v5p', status: 'idle' },
            { id: 'other-1', cwd: P('ScratchRepo'), title: 'Ad-hoc experiment', status: 'idle' },
          ],
          live: [{ id: 'xrx-newest', cwd: `${P('Xerxes-Agents')}/xerxes`, title: 'Fix sidebar contexts', status: 'working' }],
        }
      },
    })
    await local.refresh({ awaitInitial: true })
    expect(fetchCalls).toBe(1)

    const contexts = local.contexts()
    expect(contexts.map(c => c.workspace)).toEqual([P('EasyDeL'), P('Xerxes-Agents'), P('evvan'), P('ScratchRepo')])
    const xerxesCtx = contexts.find(c => c.workspace.endsWith('/Xerxes-Agents'))!
    expect(xerxesCtx.id).toBeLessThan(-999_999)
    expect(xerxesCtx.remote).toBe(false)
    expect(xerxesCtx.saved).toBe(true)
    expect(xerxesCtx.sessions.map(s => [s.id, s.status])).toEqual([['xrx-newest', 'working'], ['xrx-older', 'idle']])

    const evvanCtx = contexts.find(c => c.workspace.endsWith('/evvan'))!
    expect(evvanCtx.sessions).toEqual([])
    expect(local.selection(xerxesCtx.id)).toEqual({ directory: P('Xerxes-Agents'), sessionId: 'xrx-newest' })
    expect(local.selection(xerxesCtx.id, 'xrx-newest')).toEqual({ directory: `${P('Xerxes-Agents')}/xerxes`, sessionId: 'xrx-newest' })
    expect(local.selection(evvanCtx.id)).toEqual({ directory: P('evvan') })

    const sections = sidebarSections([], contexts, 'remote-host-1')
    const xerxesSections = sections.filter(s => s.host === THIS_MAC && s.folder === 'Xerxes-Agents')
    expect(xerxesSections).toHaveLength(1)
    expect(xerxesSections[0]!.rows.map(r => r.id)).toEqual(['xrx-newest', 'xrx-older'])
    expect(sections.some(s => s.host === THIS_MAC && s.folder === 'xerxes')).toBe(false)

    const remaining = local.contexts({ coveredFolders: new Set([P('Xerxes-Agents')]), includeSessions: false })
    expect(remaining.some(c => c.workspace.endsWith('/Xerxes-Agents'))).toBe(false)
    expect(remaining.every(c => c.sessions.length === 0)).toBe(true)
    local.dispose()
  })

  test('SavedLocalContexts degrades cleanly on fetch failure or timeout without throwing', async () => {
    const failing = new SavedLocalContexts({ workspaces: () => [P('Xerxes-Agents')], fetchSessions: async () => { throw new Error('local daemon offline') }, firstLoadTimeoutMs: 25 })
    await failing.refresh({ awaitInitial: true })
    const contexts = failing.contexts()
    expect(contexts).toHaveLength(1)
    expect(contexts[0]!.sessions).toEqual([])
    failing.dispose()
  })

  test('T3Sidebar renders This Mac session counts & rows on an SSH view and wires empty folder click to activateContext', () => {
    const contexts: Snapshot['contexts'] = [
      { id: -1_000_000, label: 'This Mac · Xerxes-Agents', workspace: P('Xerxes-Agents'), remote: false, saved: true, sessions: [{ id: 'local-xrx-1', cwd: P('Xerxes-Agents'), title: 'AGY ACP compatibility', status: 'working' }] },
      { id: -1_000_001, label: 'This Mac · evvan', workspace: P('evvan'), remote: false, saved: true, sessions: [] },
    ]
    const snap: Snapshot = {
      ...new Store().getSnapshot(), connection: 'online', sessionKey: 'remote-1', workspace: '/srv/easydel-src', remoteHost: 'remote-host-1',
      live: [{ id: 'remote-1', title: 'EasyDeL Workspace Greeting', cwd: '/srv/easydel-src', status: 'idle', turns: 2, current: true, age: 'now' }],
      workspaceDirectories: [], contexts,
    }
    const sections = sidebarSections(groupByWorkspace(snap.live, snap.workspaceDirectories), snap.contexts, snap.remoteHost)
    const html = renderToStaticMarkup(createElement(T3Sidebar, {
      snap, page: null, sections, allRows: contexts.flatMap(ctx => ctx.sessions.map(row => ({ ...row, key: row.id, age: '', turns: 1, current: false, contextId: ctx.id }))), filter: '', setFilter: noop, inbox: parseThreadInboxState({}),
      undo: null, onUndo: noop, onDismissUndo: noop, onSetViewMode: noop, onToggleProjectScope: noop, onClearProjectScope: noop,
      onTogglePin: noop, onSnooze: noop, onToggleShelf: noop, canGoBack: false, canGoForward: false,
      onGoBack: noop, onGoForward: noop, onOpen: noop, sidebarToggle: null, runtimeStatus: null,
    }))
    expectMarkupContainsAll(html, [`data-project-folder="${P('Xerxes-Agents')}"`, 'AGY ACP compatibility', '<span class="t3-folder__count">1</span>', `Open This Mac · evvan (${P('evvan')})`])
    expectMarkupContainsAll(readFileSync(join(import.meta.dir, '..', 'src', 'desktop', 'renderer', 'T3Sidebar.tsx'), 'utf8'), [
      "if (section.kind === 'context' && folderRows.length === 0)",
      'void store.activateContext(section.context.id)',
    ])
  })
})
