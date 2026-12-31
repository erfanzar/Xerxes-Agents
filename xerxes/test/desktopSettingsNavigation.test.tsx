// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { CommandPalette, SettingsModal, matchingSettingsTabs } from '../src/desktop/renderer/Overlays.js'
import { cardDestination } from '../src/desktop/renderer/XChoice.js'
import { store } from '../src/desktop/renderer/store.js'
import type { SettingsTab } from '../src/desktop/renderer/types.js'

const renderSettings = (settingsTab: SettingsTab) => renderToStaticMarkup(createElement(SettingsModal, { snap: { ...store.getSnapshot(), settingsOpen: true, settingsTab } }))

test('Desktop command palette separates the scrollable choices from its fixed search and shortcuts', () => {
  const html = renderToStaticMarkup(createElement(CommandPalette, { snap: { ...store.getSnapshot(), paletteOpen: true } }))
  expect(html).toMatch(/class="palette command-palette"[^>]*><input[^>]*aria-controls="palette-options"[^>]*\/><div class="palette__list" id="palette-options"/)
  expect(html).toContain('<span class="command-palette__label">Settings…</span>')
  expect(html).toContain('</button></div><div class="palette__foot">')
})

test('Desktop Settings describes its section and group filter', () => {
  const html = renderSettings('general')
  for (const s of ['aria-label="Filter settings sections"', 'placeholder="Filter"', 'Customize how Xerxes looks and works, and review the current workspace and session.']) expect(html).toContain(s)
  const hintId = html.match(/<p class="settings-search__hint" id="([^"]+)">Search by topic, section or group<\/p>/)?.[1]
  expect(hintId).toBeDefined()
  expect(html).toContain(`aria-describedby="${hintId}"`)
  expect(html).not.toContain('Show all sections')
})

test('Desktop Settings orients the current section in both the rail and breadcrumb', () => {
  const html = renderSettings('models')
  expect(html).toContain('data-active-tab="models"')
  expect(html).toMatch(/aria-current="page" class="mtab is-on".*?<span class="mtab__label">Models &amp; providers<\/span>/)
  expect(html).toMatch(/<nav class="settings-topbar__crumb"[^>]*>.*?<span class="settings-topbar__group">Models &amp; agents<\/span>.*?<span class="settings-topbar__current" aria-current="page">Models &amp; providers<\/span><\/nav>/)
})

test('General has a switch for hiding the idle threads panel, on by default', () => {
  expect(renderSettings('general')).toMatch(/role="switch" aria-checked="true" aria-label="Hide the threads panel when idle"/)
  expect(matchingSettingsTabs('auto-hide').map(tab => tab.id)).toContain('general')
})

test('General offers a single keyboard stop for each named appearance group', () => {
  const general = renderSettings('general')
  const groups = [...general.matchAll(/<div class="seg" role="radiogroup" aria-labelledby="([^"]+)">(.+?)<\/div>/g)]
  expect(groups.map(g => g[1])).toEqual(['style-label', 'theme-label', 'ui-font-size', 'sidebar-layout', 'ui-scale', 'session-density'])
  for (const [, id, options] of groups) {
    expect(general).toContain('id="' + id + '"')
    expect(options?.match(/tabindex="0"/g)).toHaveLength(1)
    expect(options?.match(/aria-checked="true"/g)).toHaveLength(1)
    expect(options).toContain('role="radio" aria-checked="true" tabindex="0" class="is-on"')
  }
  expect(general).toContain('main ❯ 0O 1lI'); expect(general).not.toContain('\ue0b0')
  expect(groups[0]?.[2]).toContain('Rounded controls and fine dividers')
  expect(groups[0]?.[2]).toContain('Monospace text and square corners')
  expect(renderSettings('permissions')).toContain('Allow once')
})

test('the theme and background grids enter on the selected swatch and follow the visible columns', () => {
  const cards = [...renderSettings('general').matchAll(/role="radiogroup" aria-labelledby="(palette-label|backdrop-label)">(.*?)<\/div>/g)]
  expect(cards).toHaveLength(2)
  for (const [, , group] of cards) {
    expect(group?.match(/tabindex="0"/g)).toHaveLength(1)
    expect(group).toContain('aria-checked="true" tabindex="0"')
    expect(group).toContain('aria-checked="false" tabindex="-1"')
  }
  const cases: Array<[string, number, number, number, number | undefined]> = [
    ['ArrowDown', 2, 7, 3, 5], ['ArrowUp', 2, 7, 3, 5], ['ArrowUp', 0, 7, 3, 6], ['ArrowDown', 5, 7, 3, 2],
    ['ArrowDown', 2, 7, 1, 3], ['ArrowRight', 6, 7, 2, 0], ['ArrowLeft', 0, 7, 2, 6], ['Tab', 3, 7, 2, undefined],
  ]
  for (const [key, i, n, cols, expected] of cases) expect(cardDestination(key, i, n, cols)).toBe(expected)
})
