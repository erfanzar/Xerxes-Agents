// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Fit a modal panel dimension inside the terminal while keeping its gutter and aspirational min. */
export function responsivePanelWidth(
  terminalWidth: number,
  { gutter = 4, max, min }: { gutter?: number; max: number; min: number }
): number {
  const size = Math.max(1, Math.floor(terminalWidth))
  const available = Math.max(1, size - 2)
  const fluid = Math.max(1, size - Math.max(2, gutter))
  return Math.min(available, max, Math.max(Math.min(min, available), fluid))
}

export interface OverlayPanelSize { height: number; width: number }

export interface OverlayPanelSpec {
  desiredHeight?: number
  gutterX?: number
  gutterY?: number
  maxHeight?: number
  maxWidth: number
  minHeight?: number
  minWidth: number
}

/** Fit a full-screen overlay's panel box to the terminal (width + optional shrink-to-fit height). */
export function overlayPanelSize(
  terminal: { height: number; width: number },
  { desiredHeight, gutterX = 4, gutterY = 4, maxHeight, maxWidth, minHeight = 12, minWidth }: OverlayPanelSpec
): OverlayPanelSize {
  const available = Math.max(1, Math.max(1, Math.floor(terminal.height)) - 2)
  const allowance = responsivePanelWidth(terminal.height, { gutter: gutterY, max: maxHeight ?? Number.POSITIVE_INFINITY, min: minHeight })
  const height = desiredHeight === undefined
    ? allowance
    : Math.min(allowance, Math.max(Math.min(minHeight, available), Math.ceil(desiredHeight)))
  return { height, width: responsivePanelWidth(terminal.width, { gutter: gutterX, max: maxWidth, min: minWidth }) }
}

/** Width-only helper for content-sized overlays backed by {@link OVERLAY_PANEL_SPECS}. */
export function overlayPanelWidth(terminalWidth: number, spec: OverlayPanelSpec): number {
  return responsivePanelWidth(terminalWidth, { gutter: spec.gutterX ?? 4, max: spec.maxWidth, min: spec.minWidth })
}

export const OVERLAY_PANEL_SPECS = {
  agents: { maxWidth: 120, minWidth: 48 },
  diff: { maxWidth: 240, minWidth: 60 },
  info: { maxWidth: 90, minWidth: 42 },
  pager: { maxWidth: 110, minWidth: 48 },
  sideQuestion: { maxWidth: 108, minWidth: 42 },
  swarm: { maxWidth: 148, minWidth: 42 },
  terminals: { maxWidth: 140, minWidth: 60 }
} as const satisfies Record<string, OverlayPanelSpec>

/** Slice a picker list to the visible window around `selected`. */
export function windowItems<T>(items: readonly T[], selected: number, visible: number): { items: readonly T[]; offset: number } {
  if (visible <= 0) return { items: [] as readonly T[], offset: 0 }
  const offset = Math.max(0, Math.min(selected - Math.floor(visible / 2), items.length - visible))
  return { items: items.slice(offset, offset + visible), offset }
}
