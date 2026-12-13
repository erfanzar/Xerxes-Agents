// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { ScrollableCombobox, computeComboboxPlacement, filterComboboxOptions } from '../src/desktop/renderer/ScrollableCombobox.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const rendererDir = join(import.meta.dir, '../src/desktop/renderer')

describe('ScrollableCombobox', () => {
  test('filterComboboxOptions deduplicates, keeps full list when browsing, and ranks prefix matches first', () => {
    const hosts = ['dev-large', 'worker-v4-8', 'dev-large', 'cluster-node-1', 'RTX-3090', 'RTX-3090-Local', 'softnu-local']
    expect(filterComboboxOptions(hosts, 'dev-large', false)).toEqual(['dev-large', 'worker-v4-8', 'cluster-node-1', 'RTX-3090', 'RTX-3090-Local', 'softnu-local'])
    expect(filterComboboxOptions(hosts, 'local', true)).toEqual(['RTX-3090-Local', 'softnu-local'])
    expect(filterComboboxOptions(hosts, 'rtx', true)).toEqual(['RTX-3090', 'RTX-3090-Local'])
    expect(filterComboboxOptions(['my-node', 'node-1', 'other'], 'node', true)).toEqual(['node-1', 'my-node'])
    expect(filterComboboxOptions(hosts, 'no-such-host', true)).toEqual([])
  })

  test('computeComboboxPlacement opens below when space fits and flips above with clamped height near window bottom', () => {
    const below = computeComboboxPlacement({ left: 140, top: 200, bottom: 242, width: 460 }, { width: 1200, height: 800 }, 264)
    expect(below.placement).toBe('below')
    if (below.placement === 'below') { expect(below.top).toBe(248); expect(below.maxHeight).toBe(264); expect(below.width).toBe(460); expect(below.left).toBe(140) }
    const above = computeComboboxPlacement({ left: 80, top: 640, bottom: 682, width: 460 }, { width: 620, height: 740 }, 264)
    expect(above.placement).toBe('above')
    if (above.placement === 'above') { expect(above.bottom).toBe(106); expect(above.maxHeight).toBe(264); expect(740 - above.bottom - above.maxHeight).toBeGreaterThanOrEqual(12) }
    const tight = computeComboboxPlacement({ left: 40, top: 180, bottom: 222, width: 460 }, { width: 520, height: 260 }, 264)
    expect(tight.placement).toBe('above'); expect(tight.maxHeight).toBe(162); expect(tight.width).toBe(460); expect(tight.left).toBe(40)
  })

  test('renders accessible combobox markup with toggle chevron when options are provided', () => {
    const withOptions = renderToStaticMarkup(createElement(ScrollableCombobox, { id: 'ws-ssh-host-input', variant: 'workspace', value: '', options: ['dev-large', 'GPU-H100'], onChange: () => {}, placeholder: 'SSH alias, user@host or user@host:port', listLabel: 'SSH config hosts', toggleLabel: 'Show SSH config hosts' }))
    expectMarkupContainsAll(withOptions, ['role="combobox"', 'aria-autocomplete="list"', 'aria-label="Show SSH config hosts"', 'combo-field__toggle'])
    expect(withOptions).not.toContain('<datalist')
    const empty = renderToStaticMarkup(createElement(ScrollableCombobox, { value: '', options: [], onChange: () => {}, listLabel: 'SSH config hosts' }))
    expect(empty).toContain('role="combobox"'); expect(empty).not.toContain('combo-field__toggle')
  })

  test('replaces native non-scrolling <datalist> popups in WorkspacePanel and AgentIntelligenceCard with scrollable listbox CSS', () => {
    const [panelsSrc, intelSrc, atelierCss] = ['DesktopPanels.tsx', 'AgentIntelligenceCard.tsx', 'atelier.css'].map(f => readFileSync(join(rendererDir, f), 'utf8'))
    expect(panelsSrc).not.toContain('<datalist')
    expectMarkupContainsAll(panelsSrc!, ['<ScrollableCombobox', 'listLabel="SSH config hosts"'])
    expect(intelSrc).not.toContain('<datalist'); expect(intelSrc).toContain('<ScrollableCombobox')
    expectMarkupContainsAll(atelierCss!, ['.picker-layer>.combo-pop{pointer-events:auto;z-index:2}', '.combo-pop__list{flex:1 1 auto;min-height:0;overflow-y:auto;overscroll-behavior:contain'])
  })
})
