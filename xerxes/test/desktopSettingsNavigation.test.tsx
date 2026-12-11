// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { CommandPalette, SettingsModal } from '../src/desktop/renderer/Overlays.js'
import { store } from '../src/desktop/renderer/store.js'
import type { SettingsTab } from '../src/desktop/renderer/types.js'

function renderSettings(settingsTab: SettingsTab): string {
  return renderToStaticMarkup(createElement(SettingsModal, {
    snap: { ...store.getSnapshot(), settingsOpen: true, settingsTab },
  }))
}

test('Desktop command palette separates the scrollable choices from its fixed search and shortcuts', () => {
  const html = renderToStaticMarkup(createElement(CommandPalette, {
    snap: { ...store.getSnapshot(), paletteOpen: true },
  }))
  expect(html).toMatch(/class="palette command-palette"[^>]*><input[^>]*aria-controls="palette-options"[^>]*\/><div class="palette__list" id="palette-options"/)
  expect(html).toContain('<span class="command-palette__label">Settings…</span>')
  expect(html).toContain('</button></div><div class="palette__foot">')
})

test('Desktop Settings describes its section and group filter', () => {
  const html = renderSettings('general')
  expect(html).toContain('aria-label="Filter settings sections"')
  expect(html).toContain('placeholder="Filter sections"')
  const hintId = html.match(/<p class="settings-search__hint" id="([^"]+)">Filter by section or group name<\/p>/)?.[1]
  expect(hintId).toBeDefined()
  expect(html).toContain(`aria-describedby="${hintId}"`)
  expect(html).not.toContain('Show all sections')
  expect(html).toContain('Customize how Xerxes looks and works, and review the current workspace and session.')
})

test('Desktop Settings orients the current section in both the rail and breadcrumb', () => {
  const html = renderSettings('models')
  expect(html).toContain('data-active-tab="models"')
  expect(html).toMatch(/aria-current="page" class="mtab is-on".*?<span class="mtab__label">Models &amp; providers<\/span>/)
  expect(html).toMatch(/<nav class="settings-topbar__crumb"[^>]*>.*?<span class="settings-topbar__group">Models &amp; agents<\/span>.*?<span class="settings-topbar__current" aria-current="page">Models &amp; providers<\/span><\/nav>/)
})
