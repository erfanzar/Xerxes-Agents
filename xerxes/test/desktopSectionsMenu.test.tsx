// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'
import { MENU_SECTIONS, SectionsMenuPanel, filterChanges } from '../src/desktop/renderer/SectionsMenu.js'
import type { DiffFile } from '../src/desktop/renderer/types.js'

const change = (path: string, isNew = false): DiffFile => ({ path, adds: 3, dels: 1, isNew, hunks: [], turn: 1 })
const changes = [change('xerxes/src/a.ts'), change('docs/new.md', true), change('xerxes/src/b.tsx')]
const base = { hoverTop: 0, needle: '', setNeedle: () => {}, agents: [], artifacts: null, changes, onHover: () => {}, onPick: () => {} }

test('the Sections menu lists the six sections in order, with a preview chevron on all but Side question and Terminal', () => {
  const labels = ['Subagents', 'Side question', 'Artifacts', 'Changes', 'Files', 'Terminal']
  expect(MENU_SECTIONS.map(s => s.label)).toEqual(labels)
  const html = renderToStaticMarkup(<SectionsMenuPanel {...base} hover={null} />)
  for (const label of labels) expect(html).toContain(label)
  expect(html.match(/aria-haspopup="menu"/g)?.length).toBe(4); expect(html).not.toContain('sections-menu__preview')
})

test('hovering Files previews the changed files with M/A badges and a filter', () => {
  const html = renderToStaticMarkup(<SectionsMenuPanel {...base} hover="files" />)
  for (const s of ['Search in files', 'Changed files', 'a.ts', 'data-change="added"', 'data-change="modified"']) expect(html).toContain(s)
})

test('the Files filter matches paths case-insensitively and an empty filter keeps everything', () => {
  expect(filterChanges(changes, 'SRC').map(i => i.path)).toEqual(['xerxes/src/a.ts', 'xerxes/src/b.tsx'])
  expect(filterChanges(changes, '  ')).toHaveLength(3); expect(filterChanges(changes, 'nothing')).toHaveLength(0)
})

test('an older runtime without artifacts says so instead of showing a count', () => {
  const html = renderToStaticMarkup(<SectionsMenuPanel {...base} hover="docs" />)
  expect(html).toContain('Artifacts load when the workspace runtime supports them.'); expect(html).not.toContain('sections-menu__count')
})
