// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'

import { browserViewBounds, planBrowserViewPlacement } from '../src/desktop/main/browserTabPlacement.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const desktopDir = join(import.meta.dir, '../src/desktop')
const readDesk = (rel: string) => readFileSync(join(desktopDir, rel), 'utf8')
const rect = { x: 340, y: 92, width: 1080, height: 810 }

describe('BrowserTab visibility, stacking, and macOS repaint recovery', () => {
  test('fits the native view to the page box at 90% workspace zoom and after zoom reset', () => {
    const box = { x: 1256, y: 82, width: 956, height: 1268 }
    expect(browserViewBounds(box, 0.9)).toEqual({ x: 1130, y: 74, width: 861, height: 1141 })
    expect(browserViewBounds(box, 1)).toEqual(box)
  })

  test('rounds the scaled edges, not the CSS origin and size, at enlarged zoom', () => {
    expect(browserViewBounds({ x: 100.4, y: 32.4, width: 400.4, height: 240.4 }, 1.25))
      .toEqual({ x: 126, y: 41, width: 500, height: 300 })
  })

  test('keeps hidden, empty and invalid browser bounds off screen', () => {
    for (const box of [null, { ...rect, width: 0 }, { ...rect, height: -1 }, { ...rect, x: NaN }, { ...rect, y: '92' }]) {
      expect(browserViewBounds(box, 0.9)).toBeNull()
    }
  })

  test('nudges height by 1px and invalidates when re-showing a hidden view at the exact same size', () => {
    expect(planBrowserViewPlacement({ shown: true, hostHidden: false, hasError: false, bounds: rect, wasVisible: false, lastPaintedSize: { width: 1080, height: 810 } })).toEqual({
      action: 'show', bounds: rect, nudgeBounds: { x: 340, y: 92, width: 1080, height: 809 }, invalidate: true,
    })
  })

  test('does not nudge when already visible (continuous resize) or when dimensions changed', () => {
    expect(planBrowserViewPlacement({ shown: true, hostHidden: false, hasError: false, bounds: rect, wasVisible: true, lastPaintedSize: { width: 1080, height: 810 } })).toEqual({ action: 'show', bounds: rect, invalidate: false })
    expect(planBrowserViewPlacement({ shown: true, hostHidden: false, hasError: false, bounds: { x: 20, y: 92, width: 1400, height: 810 }, wasVisible: false, lastPaintedSize: { width: 1080, height: 810 } })).toEqual({ action: 'show', bounds: { x: 20, y: 92, width: 1400, height: 810 }, invalidate: true })
  })

  test('hides when host is occluded/hidden, panel is hidden, error is active, or bounds are empty', () => {
    const base = { shown: true, hostHidden: false, hasError: false, bounds: rect as typeof rect | null, wasVisible: true, lastPaintedSize: { width: 1080, height: 810 } }
    for (const patch of [{ hostHidden: true }, { shown: false, bounds: null }, { hasError: true }]) {
      expect(planBrowserViewPlacement({ ...base, ...patch })).toEqual({ action: 'hide' })
    }
  })

  test('main.ts stacks workspace view before syncWindowVisibility and uses setHostHidden to preserve bounds', () => {
    const mainSrc = readDesk('main.ts'), activateStart = mainSrc.indexOf('function activateSurface(id: number): void')
    expect(activateStart).toBeGreaterThan(-1)
    const body = mainSrc.slice(activateStart, activateStart + 700), addChildPos = body.indexOf('surface.host.contentView.addChildView(surface.view)'), syncVisPos = body.indexOf('syncWindowVisibility(surface.host, true)')
    expect(addChildPos).toBeGreaterThan(-1)
    expect(syncVisPos).toBeGreaterThan(addChildPos)
    expect(mainSrc).toContain('browserTab?.setHostHidden(hidden)')
    expect(mainSrc).not.toContain('if (hidden) browserTab?.setBounds(null)')
  })

  test('BrowserTab disables backgroundThrottling on show and BrowserPanel ignores ancestor/hidden overlays', () => {
    expectMarkupContainsAll(readDesk('main/browserTab.ts'), ['view.webContents.setBackgroundThrottling(false)', 'setHostHidden(hidden: boolean): void', 'planBrowserViewPlacement('])
    expectMarkupContainsAll(readDesk('renderer/BrowserPanel.tsx'), ['el.contains(box)', "window.addEventListener('focus', onWake)", "document.addEventListener('visibilitychange', onWake)", 'sync(!next)'])
    expect(readDesk('renderer/DesktopPanels.tsx')).toContain("panel === 'browser' ? `${currentKey}:${snap.cwd}`")
  })

  test('model picker action buttons allow multi-line wrapping with vertical padding instead of fixed 28px clipping', () => {
    const vibesCss = readDesk('renderer/vibes.css')
    for (const sel of ['t3-mpop__primary', 't3-mpop__secondary']) {
      expectMarkupContainsAll(new RegExp(`\\.${sel}\\{([^}]*)\\}`).exec(vibesCss)?.[1] ?? '', ['min-height:30px', 'height:auto', 'padding:6px 12px'])
    }
  })

  test('ConnectionBanner renders above .chat__body so the floating ThreadDetailsCard sits below it without covering Retry now', () => {
    const appSrc = readDesk('renderer/App.tsx'), bannerIdx = appSrc.indexOf('<ConnectionBanner snap={snap} />')
    const chatBodyIdx = appSrc.search(/<div\s+className=(?:"chat__body"|\{`chat__body\$\{)/), detailsIdx = appSrc.indexOf('<ThreadDetailsCard', chatBodyIdx)
    expect(bannerIdx).toBeGreaterThan(-1); expect(chatBodyIdx).toBeGreaterThan(bannerIdx); expect(detailsIdx).toBeGreaterThan(chatBodyIdx)
    expectMarkupContainsAll(readDesk('renderer/atelier.css'), ['.chat__body{position:relative;display:flex;flex:1 1 auto;flex-direction:column;min-height:0;overflow:hidden}', '.connection-status{flex:none;'])
    expect(readDesk('renderer/vibes.css')).toContain('.t3-details-card{position:absolute;top:10px;right:16px;')
  })
})
