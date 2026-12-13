// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it } from 'vitest'
import { OVERLAY_PANEL_SPECS, overlayPanelSize, overlayPanelWidth, responsivePanelWidth } from '../opentui/overlayLayout.js'

it('gives a tall terminal most of its rows, with no low cap on the agent view', () => {
  expect(overlayPanelSize({ height: 42, width: 140 }, OVERLAY_PANEL_SPECS.agents).height).toBe(38)
  expect(overlayPanelSize({ height: 60, width: 140 }, OVERLAY_PANEL_SPECS.agents).height).toBe(56)
})
it('keeps a gutter rather than filling the terminal edge to edge', () => expect(overlayPanelSize({ height: 30, width: 140 }, OVERLAY_PANEL_SPECS.diff).height).toBe(26))
it('treats the minimum height as aspirational on a short terminal', () => {
  const { height } = overlayPanelSize({ height: 6, width: 140 }, OVERLAY_PANEL_SPECS.diff)
  expect(height).toBeLessThanOrEqual(6); expect(height).toBeGreaterThan(0)
})
it('shrinks to its content instead of rendering a large empty box', () => {
  const empty = overlayPanelSize({ height: 42, width: 140 }, { ...OVERLAY_PANEL_SPECS.agents, desiredHeight: 8 })
  const busy = overlayPanelSize({ height: 42, width: 140 }, { ...OVERLAY_PANEL_SPECS.agents, desiredHeight: 48 })
  expect(empty.height).toBeLessThan(busy.height); expect(busy.height).toBe(38)
})
it('never shrinks below the aspirational minimum', () => expect(overlayPanelSize({ height: 42, width: 140 }, { ...OVERLAY_PANEL_SPECS.agents, desiredHeight: 1 }).height).toBe(12))
it('matches the width primitive for the same spec', () => {
  const spec = OVERLAY_PANEL_SPECS.terminals, width = overlayPanelSize({ height: 40, width: 200 }, spec).width
  expect(width).toBe(responsivePanelWidth(200, { max: spec.maxWidth, min: spec.minWidth }))
  expect(overlayPanelWidth(200, spec)).toBe(width)
})
it('honors preferred and maximum widths when space is available', () => {
  for (const [cols, want] of [[60, 56], [120, 84]] as const) expect(responsivePanelWidth(cols, { max: 84, min: 34 })).toBe(want)
})
it('treats the minimum as aspirational on very narrow terminals', () => {
  for (const [cols, want] of [[30, 28], [10, 8], [1, 1]] as const) expect(responsivePanelWidth(cols, { max: 84, min: 34 })).toBe(want)
})
