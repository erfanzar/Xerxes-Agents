// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { atom } from 'nanostores'

export const $agentRailVisible = atom(true)
export const toggleAgentRail = () => $agentRailVisible.set(!$agentRailVisible.get())
export const PANEL_WIDTH_STEP = 4
export const PANEL_WIDTH_DELTA_MIN = -24
export const PANEL_WIDTH_DELTA_MAX = 60

const $panelWidthDelta = atom(0)
export const getPanelWidthDelta = () => $panelWidthDelta.get()

export const adjustPanelWidth = (step: number): number => {
  const next = Math.min(PANEL_WIDTH_DELTA_MAX, Math.max(PANEL_WIDTH_DELTA_MIN, $panelWidthDelta.get() + step))
  $panelWidthDelta.set(next)
  return next
}

export const resetPanelWidth = () => $panelWidthDelta.set(0)

export const withPanelWidthDelta = (base: number, terminalWidth: number): number => {
  const available = Math.max(1, terminalWidth - 2)
  return Math.max(Math.min(24, available), Math.min(available, base + $panelWidthDelta.get()))
}

export { $panelWidthDelta }
