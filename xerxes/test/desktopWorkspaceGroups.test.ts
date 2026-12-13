// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'

import type { WorkspaceContext } from '../src/desktop/main/contextNavigation.js'
import { COLLAPSED_SECTIONS_KEY, groupByWorkspace, hostOfScope, limitRows, loadCollapsedSections, saveCollapsedSections, sidebarOrder, sidebarSections, workspaceName } from '../src/desktop/renderer/workspaceGroups.js'

describe('workspace grouping', () => {
  test('workspace display name is the folder basename', () => {
    for (const [inp, out] of [['/workspace/projects/Xerxes-Agents', 'Xerxes-Agents'], ['/srv/dev/EasyDeL/', 'EasyDeL'], ['/', ''], ['', ''], [undefined, '']] as const) {
      expect(workspaceName(inp)).toBe(out)
    }
  })

  test('sessions group under their folder, first-seen order preserved', () => {
    const groups = groupByWorkspace([{ id: 'a', cwd: '/repo/Xerxes-Agents' }, { id: 'b', cwd: '/code/EasyDeL' }, { id: 'c', cwd: '/repo/Xerxes-Agents' }, { id: 'd', cwd: '' }])
    expect(groups.map(g => g.name)).toEqual(['Xerxes-Agents', 'EasyDeL', 'Other'])
    expect(groups[0]!.rows.map(r => r.id)).toEqual(['a', 'c'])
    expect(groups[1]!.rows.map(r => r.id)).toEqual(['b'])
    expect(groups[2]!.rows.map(r => r.id)).toEqual(['d'])
  })

  test('recency order of the incoming list survives grouping', () => {
    const groups = groupByWorkspace([{ id: 'newest', cwd: '/w/B' }, { id: 'older', cwd: '/w/A' }, { id: 'older2', cwd: '/w/A' }])
    expect(groups.map(g => g.name)).toEqual(['B', 'A'])
    expect(groups[1]!.rows.map(r => r.id)).toEqual(['older', 'older2'])
  })

  test('the workspace the user is in leads the list', () => {
    expect(groupByWorkspace([{ id: 'a', cwd: '/code/EasyDeL' }, { id: 'b', cwd: '/repo/Xerxes-Agents' }, { id: 'c', cwd: '/w/B' }], '/repo/Xerxes-Agents').map(g => g.name)).toEqual(['Xerxes-Agents', 'EasyDeL', 'B'])
    expect(groupByWorkspace([{ id: 'x', cwd: '/w/A' }], '/nowhere').map(g => g.name)).toEqual(['A'])
  })
})

test('empty saved folders remain reachable and identical basenames stay separate', () => {
  const groups = groupByWorkspace([{ id: 'a', cwd: '/first/repo' }, { id: 'b', cwd: '/second/repo' }], '/second/repo', ['/empty', '/first/repo'])
  expect(groups.map(g => g.cwd)).toEqual(['/second/repo', '/first/repo', '/empty'])
  expect(groups[0]!.rows.map(r => r.id)).toEqual(['b'])
  expect(groups[2]!.rows).toEqual([])
})

describe('sidebar order', () => {
  const rows = [{ id: 'e1', cwd: '/p/EasyDeL', activeAt: 3000 }, { id: 'y1', cwd: '/p/eyvan', activeAt: 2000 }, { id: 'e2', cwd: '/p/EasyDeL', activeAt: 1000 }]
  const layout = (list: ReadonlyArray<{ id: string; cwd: string; activeAt?: number }>, activity: Record<string, number> = {}) =>
    groupByWorkspace(sidebarOrder(list, activity), '').map(g => `${g.name}:${g.rows.map(r => r.id).join(',')}`)

  test('opening a chat moves nothing: the open row is placed by its message time', () => {
    const before = layout(rows)
    expect(layout([rows[0]!, rows[2]!, { id: 'y1', cwd: '/p/eyvan' }], { y1: 2000 })).toEqual(before)
    expect(before).toEqual(['EasyDeL:e1,e2', 'eyvan:y1'])
  })
  test('a new message moves its chat (and folder) to the top', () => { expect(layout(rows, { y1: 4000 })).toEqual(['eyvan:y1', 'EasyDeL:e1,e2']) })
  test('a chat that has not spoken yet leads the list', () => { expect(sidebarOrder([...rows, { id: 'fresh', cwd: '/p/eyvan' }]).map(r => r.id)[0]).toBe('fresh') })
})

describe('sidebar sections', () => {
  const local: WorkspaceContext = { id: 1, label: 'This Mac', workspace: '/p/Xerxes-Agents', remote: false, sessions: [{ id: 'x1', cwd: '/p/Xerxes-Agents', title: 'X one', status: 'idle' }, { id: 'y1', cwd: '/p/eyvan', title: 'Y one', status: 'working' }, { id: 'x2', cwd: '/p/Xerxes-Agents', title: 'X two', status: 'idle' }] }
  const tpu: WorkspaceContext = { id: -1, label: 'v5p · prismcore', alias: 'v5p', workspace: '/srv/e/prismcore', workspacePath: '/srv/e/prismcore', remote: true, saved: true, sessions: [{ id: 'r1', cwd: '/srv/e/prismcore', title: 'Remote', status: 'idle' }] }

  test('the host of a view comes from its storage scope', () => {
    expect(hostOfScope('')).toBe('This Mac')
    expect(hostOfScope(undefined)).toBe('This Mac')
    expect(hostOfScope('ssh:v5p:')).toBe('v5p')
  })

  test('a local context seen from an SSH view is split per folder, never one "This Mac" heap', () => {
    const sections = sidebarSections(groupByWorkspace([{ id: 'r1', cwd: '/srv/e/prismcore' }], ''), [local], 'v5p')
    expect(sections.map(s => s.label)).toEqual(['This Mac · eyvan', 'This Mac · Xerxes-Agents', 'v5p · prismcore'])
    expect(sections.map(s => s.rows.map(r => r.id).join(','))).toEqual(['y1', 'x1,x2', 'r1'])
  })

  test('the order is the same whichever view is open', () => {
    const fromLocal = sidebarSections(groupByWorkspace([{ id: 'x1', cwd: '/p/Xerxes-Agents' }, { id: 'y1', cwd: '/p/eyvan' }, { id: 'x2', cwd: '/p/Xerxes-Agents' }], ''), [tpu], 'This Mac')
    const fromRemote = sidebarSections(groupByWorkspace([{ id: 'r1', cwd: '/srv/e/prismcore' }], ''), [local], 'v5p')
    expect(fromLocal.map(s => s.label)).toEqual(fromRemote.map(s => s.label))
    expect(fromLocal.map(s => s.kind)).toEqual(['here', 'here', 'context'])
  })

  test('a section lists its last five tasks; expanding lists all; the open task is never hidden', () => {
    const rows = Array.from({ length: 8 }, (_, i) => ({ id: `t${i}`, cwd: '/p' }))
    expect(limitRows(rows, 5, false)).toEqual({ shown: rows.slice(0, 5), hidden: 3 })
    expect(limitRows(rows, 5, true)).toEqual({ shown: rows, hidden: 0 })
    const withOpen = limitRows(rows, 5, false, 't7')
    expect(withOpen.shown.map(r => r.id)).toEqual(['t0', 't1', 't2', 't3', 't4', 't7'])
    expect(withOpen.hidden).toBe(2)
    expect(limitRows(rows.slice(0, 3), 5, false)).toEqual({ shown: rows.slice(0, 3), hidden: 0 })
  })

  test('folded sections are remembered, and bad stored data is ignored', () => {
    const values = new Map<string, string>(), storage = { getItem: (k: string) => values.get(k) ?? null, setItem: (k: string, v: string) => { values.set(k, v) } }
    saveCollapsedSections(new Set(['This Mac\u0000/p/eyvan']), storage)
    expect([...loadCollapsedSections(storage)]).toEqual(['This Mac\u0000/p/eyvan'])
    for (const bad of ['{"not":"a list"}', 'not json']) { values.set(COLLAPSED_SECTIONS_KEY, bad); expect(loadCollapsedSections(storage).size).toBe(0) }
  })

  test('a task listed by this view is not repeated under a context', () => {
    expect(sidebarSections(groupByWorkspace([{ id: 'x1', cwd: '/p/Xerxes-Agents' }], ''), [local], 'This Mac').flatMap(s => s.rows.map(r => r.id)).sort()).toEqual(['x1', 'x2', 'y1'])
  })

  test('saved local folders keep This Mac visible on an SSH view even with no open local view', () => {
    const here = groupByWorkspace([{ id: 'r1', cwd: '/srv/e/prismcore' }], '')
    const savedLocal: WorkspaceContext[] = [
      { id: -1_000_000, label: 'This Mac · EasyDeL', workspace: '/p/EasyDeL', remote: false, saved: true, sessions: [] },
      { id: -1_000_001, label: 'This Mac · Xerxes-Agents', workspace: '/p/Xerxes-Agents', remote: false, saved: true, sessions: [] },
    ]
    expect(sidebarSections(here, [...savedLocal, tpu], 'v5p').map(s => s.label)).toEqual(['This Mac · EasyDeL', 'This Mac · Xerxes-Agents', 'v5p · prismcore'])
    expect(sidebarSections(here, [local, ...savedLocal], 'v5p').map(s => s.label)).toEqual(['This Mac · EasyDeL', 'This Mac · eyvan', 'This Mac · Xerxes-Agents', 'v5p · prismcore'])
  })
})
