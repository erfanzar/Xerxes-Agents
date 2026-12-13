// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { PanelData, PanelSection } from '../types.js'
import { stringWidth, wrapAnsi } from './terminalRuntime.opentui.js'

export const PANEL_INDENT = 2
export const PANEL_METER_CELLS = 16
export const PANEL_MAX_WIDTH = 76

export const panelWidth = (cols: number): number => Math.max(36, Math.min(PANEL_MAX_WIDTH, cols - 8))
export const panelSectionGap = (section: PanelSection, index: number): number => (index > 0 && section.title ? 1 : 0)

export function panelMeterCells(inner: number, label: number, note: number, right: number): number {
  const cells = Math.min(PANEL_METER_CELLS, inner - (label + 2 + 5 + (note ? note + 2 : 0) + (right ? right + 2 : 0) + 1))
  return cells >= 4 ? cells : 0
}

export function panelMeterLayout(section: PanelSection, inner: number) {
  const meters = section.meters ?? []
  const pad = Math.max(0, ...meters.map(m => stringWidth(m.label)), ...(section.rows ?? []).map(([l]) => stringWidth(l)))
  const notePad = Math.max(0, ...meters.map(m => stringWidth(m.note ?? '')))
  const cells = panelMeterCells(inner, pad, notePad, Math.max(0, ...meters.map(m => stringWidth(m.right ?? ''))))
  return {
    pad, notePad, cells,
    meters: meters.map(meter => {
      const percent = Math.max(0, Math.min(100, meter.percent))
      const summary = `${meter.label}  ${Math.round(percent)}%${meter.note ? `  ${meter.note}` : ''}`
      const lines = cells ? null : [summary, ...(meter.right ? [meter.right] : [])].flatMap(t => wrapAnsi(t, Math.max(1, inner), { hard: true }).split('\n'))
      return { meter, percent, lines }
    }),
  }
}

export function panelSectionLines(section: PanelSection, cols: number): number {
  const width = panelWidth(cols) - PANEL_INDENT, usable = Math.max(10, width)
  const textLines = section.text ? section.text.split('\n').reduce((n, l) => n + Math.max(1, Math.ceil(stringWidth(l) / usable)), 0) : 0
  return (section.title ? 1 : 0) + (section.heading ? 1 : 0) + (section.rows?.length ?? 0)
    + panelMeterLayout(section, width).meters.reduce((s, m) => s + (m.lines?.length ?? 1), 0)
    + (section.items?.length ?? 0) + textLines
}

export const panelLineCount = (panel: PanelData, cols: number): number =>
  2 + panel.sections.reduce((n, s, i) => n + panelSectionGap(s, i) + panelSectionLines(s, cols), 0)
