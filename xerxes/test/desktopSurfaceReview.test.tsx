// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { createElement, type ReactElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { menuDestination } from '../src/client/menuNavigation.js'
import { AcpRuntimePicker } from '../src/desktop/renderer/AcpRuntimePicker.js'
import { ActionDialog } from '../src/desktop/renderer/ActionDialog.js'
import { ComposerTaskSummary } from '../src/desktop/renderer/App.js'
import { DesktopPage, DesktopRail, DesktopSheet, RAIL_PANELS, RailAddMenu, scheduleOptions } from '../src/desktop/renderer/DesktopPanels.js'
import { ImportChatModal } from '../src/desktop/renderer/ImportChatModal.js'
import { CommandPalette, ContextMenu, DelegationMenu, ModelMenu, ModelPicker, ReasoningPicker, SettingsModal, matchingSettingsTabs } from '../src/desktop/renderer/Overlays.js'
import { XERXES_SURFACES } from '../src/desktop/renderer/RightPanelLauncher.js'
import { SessionSearch } from '../src/desktop/renderer/SearchPanel.js'
import { matchingShortcuts } from '../src/desktop/renderer/Shortcuts.js'
import { SupervisorControls } from '../src/desktop/renderer/SupervisorControls.js'
import { SupervisorPage } from '../src/desktop/renderer/SupervisorPage.js'
import { T3ModelPicker } from '../src/desktop/renderer/T3ModelPicker.js'
import { store, type Snapshot } from '../src/desktop/renderer/store.js'
import { agentStarters, CapabilityGrid, CapabilityReader, scheduleStarters } from '../src/desktop/renderer/WorkspaceLibrary.js'

const snap: Snapshot = { ...store.getSnapshot(), cwd: '/fixture', sessionKey: 'fixture' }
const close = (): void => {}

/** Check the rendered elements, including conditionally mounted children. */
function render(view: ReactElement): string {
  const html = renderToStaticMarkup(view)
  const ids = new Set<string>()
  const duplicates: string[] = []
  const labels: string[] = []
  const unnamed: string[] = []
  new HTMLRewriter().on('*', {
    element(element) {
      const id = element.getAttribute('id')
      if (id && ids.has(id)) duplicates.push(id)
      if (id) ids.add(id)
      const role = element.getAttribute('role')
      if (!role || !['menu', 'listbox', 'dialog', 'alertdialog', 'tablist', 'radiogroup'].includes(role)) return
      const labelledBy = element.getAttribute('aria-labelledby')
      if (labelledBy) labels.push(...labelledBy.split(/\s+/))
      else if (!element.getAttribute('aria-label')?.trim()) unnamed.push(role)
    },
  }).transform(html)
  expect(duplicates).toEqual([])
  expect(unnamed).toEqual([])
  expect(labels.filter(label => !ids.has(label))).toEqual([])
  return html
}

describe('workspace views', () => {
  for (const panel of ['agents', 'artifacts', 'extensions', 'schedules'] as const) {
    test(panel, () => {
      const html = render(createElement(DesktopPage, { panel, snap }))
      expect(html).toContain('id="workspace-page-description"')
      expect(html).toContain('class="studio-sheet-content"')
    })
  }
  test('supervisor has an offline entry point', () => {
    expect(render(createElement(SupervisorPage))).toContain('id="supervisor-connect-title"')
  })
  test('the launcher includes every rail and marks the active view once', () => {
    expect(XERXES_SURFACES.map(item => item.panel).sort()).toEqual([...RAIL_PANELS].sort())
    const menu = render(createElement(RailAddMenu, { current: 'files', defaultOpen: true, onPick: close }))
    expect(menu.match(/aria-current="page"/g)).toHaveLength(1)
    expect(menu).toContain('data-surface="files" aria-current="page"')
  })
  for (const panel of RAIL_PANELS) {
    test(panel, () => {
      const html = render(createElement(DesktopRail, { panel, snap, close, activityDetails: null }))
      expect(html).toContain('role="tab" aria-selected="true"')
      expect(html).toContain('aria-label="Close task context"')
      const sheet = render(createElement(DesktopSheet, { panel, snap, close }))
      expect(sheet).not.toContain('class="studio-sheet-content"></div>')
      expect(sheet).toContain('aria-label="Close dialog"')
    })
  }
  for (const panel of ['workspace', 'snapshots'] as const) {
    test(panel, () => {
      expect(render(createElement(DesktopSheet, { panel, snap, close }))).toContain('role="dialog"')
    })
  }
})

describe('settings and dialogs', () => {
  for (const { id } of matchingSettingsTabs('')) {
    test(id, () => {
      const html = render(createElement(SettingsModal, { snap: { ...snap, settingsOpen: true, settingsTab: id } }))
      expect(html).toContain('data-active-tab="' + id + '"')
      expect(html).toContain('role="region"')
    })
  }
  test('find settings by topic and shortcuts by action or platform keys', () => {
    for (const [query, id] of [[' Font   SIZE ', 'general'], ['api key', 'models'], ['qr', 'hub'], ['lsp', 'lsp']] as const) {
      expect(matchingSettingsTabs(query).map(tab => tab.id)).toEqual([id])
    }
    expect(matchingSettingsTabs('nonexistent option')).toEqual([])
    expect(matchingShortcuts('ctrl+k', false)[0]?.items.some(item => item.label === 'Command palette')).toBe(true)
    expect(matchingShortcuts('Cmd+K', true)[0]?.items[0]?.keys).toBe('⌘K')
    expect(matchingShortcuts('command palette', true)[0]?.items[0]?.keys).toBe('⌘K')
    expect(matchingShortcuts('nonexistent action', true)).toEqual([])
  })
  const dialogs = {
    import: createElement(ImportChatModal, { open: true, onClose: close }),
    confirm: createElement(ActionDialog, { title: 'Discard changes?', confirmLabel: 'Discard', children: 'Review first', destructive: true, onConfirm: close, onCancel: close }),
    controls: createElement(SupervisorControls, { tabs: [{ id: 'model', label: 'Model' }], tab: 'model', onTab: close, onClose: close, children: 'Options' }),
    command: createElement(CommandPalette, { snap: { ...snap, paletteOpen: true } }),
    runtime: createElement(AcpRuntimePicker, { snap, defaultOpen: true }),
    models: createElement(T3ModelPicker, { snap, defaultOpen: true }),
    picker: createElement(ModelPicker, { snap, onClose: close }),
    model: createElement(ModelMenu, { snap, onClose: close }),
    delegation: createElement(DelegationMenu, { snap, onClose: close }),
    context: createElement(ContextMenu, { snap, onClose: close }),
    reasoning: createElement(ReasoningPicker, { snap, onClose: close }),
  }
  for (const [name, dialog] of Object.entries(dialogs)) {
    test(name, () => { expect(render(dialog)).toContain('role="dialog"') })
  }
  test('message search explains the minimum, progress, errors and empty results', () => {
    const search = (patch: Partial<Snapshot>) => render(createElement(SessionSearch, {
      snap: { ...snap, searchOpen: true, searchQuery: 'project', ...patch },
    }))
    expect(search({ searchQuery: 'p' })).toContain('at least two characters')
    expect(search({ searchSearching: true })).toContain('Searching messages')
    expect(search({ searchError: 'Offline' })).toContain('Retry')
    expect(search({})).toContain('No messages match')
  })
})

test('long plans keep progress visible without pushing the conversation out of view', () => {
  const todos = Array.from({ length: 6 }, (_, index) => ({
    id: String(index), content: 'Task ' + index, status: index === 1 ? 'in_progress' as const : 'pending' as const,
  }))
  const summary = (count: number) => render(createElement(ComposerTaskSummary, { snap: { ...snap, todos: todos.slice(0, count) } }))
  expect(summary(3)).toContain('aria-expanded="true"')
  const long = summary(6)
  expect(long).toContain('aria-expanded="false"')
  expect(long).toContain('Task 1')
  expect(long).toContain('0/6')
  expect(long).not.toContain('Task 5')
})

test('keyboard menus enter at either edge, wrap, and leave activation to the control', () => {
  expect(menuDestination('ArrowUp', -1, 3)).toBe(2)
  expect(menuDestination('ArrowDown', -1, 3)).toBe(0)
  expect(menuDestination('ArrowUp', 0, 3)).toBe(2)
  expect(menuDestination('ArrowDown', 2, 3)).toBe(0)
  expect(menuDestination('Home', 2, 3)).toBe(0)
  expect(menuDestination('End', 0, 3)).toBe(2)
  expect(menuDestination('ArrowUp', 0, 0)).toBeUndefined()
  expect(menuDestination('Enter', 1, 2)).toBeUndefined()
})

describe('workspace library', () => {
  test('agents start with an editable description and local templates', () => {
    const html = render(createElement(DesktopPage, { panel: 'agents', snap }))
    expect(html).toContain('id="agent-description"')
    expect(html).not.toContain('0 specialists')
    for (const starter of agentStarters) expect(html).toContain(starter.title)
    expect(html).not.toContain('Save agent')
  })

  test('each template time is represented exactly once and custom cron survives editing', () => {
    for (const value of [...scheduleStarters.map(item => item.schedule), '5 19 2 * *']) {
      const options = scheduleOptions(value)
      expect(options.filter(option => option.value === value)).toHaveLength(1)
      expect(options.find(option => option.value === value)?.label).toBeTruthy()
    }
    expect(scheduleOptions('0 16 * * 5').find(item => item.value === '0 16 * * 5')?.label).toBe('Every Friday at 16:00')
  })

  test('capabilities open on demand and the tool reader never offers a skill action', () => {
    const row = { name: 'file_search', description: 'Find files', source: 'workspace' }
    const grid = render(createElement(CapabilityGrid, { rows: [row], tools: true, onPick: close }))
    expect(grid).toContain('aria-haspopup="dialog"')
    expect(grid).toContain('Find files')
    expect(grid).not.toContain('role="dialog"')
    const reader = render(createElement(CapabilityReader, { row, sessionKey: 'fixture', onClose: close }))
    expect(reader).toContain('Tool definition')
    expect(reader).toContain('Close details')
    expect(reader).not.toContain('Use in conversation')
    const skill = render(createElement(CapabilityReader, { row, sessionKey: 'fixture', onClose: close, onUse: close }))
    expect(skill).toContain('Loading instructions')
    expect(skill).toContain('Use in conversation')
  })
})
