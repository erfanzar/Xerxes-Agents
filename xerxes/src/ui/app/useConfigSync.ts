// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useEffect, useRef } from 'react'

import { resolveDetailsMode, resolveSections } from '../domain/details.js'
import type { GatewayClient } from '../gatewayClient.js'
import type { ConfigFullResponse, ConfigMtimeResponse } from '../gatewayTypes.js'
import { DEFAULT_VOICE_RECORD_KEY, type ParsedVoiceRecordKey, parseVoiceRecordKey } from '../lib/platform.js'
import { asRpcResult } from '../lib/rpc.js'
import { envDisablesTerminalNotifications } from '../lib/terminalNotify.js'
import { applyMouseTracking } from '../lib/terminalRuntime.opentui.js'
import type { MouseTrackingMode } from '../lib/terminalTypes.js'
import { type BusyInputMode, DEFAULT_INDICATOR_STYLE, INDICATOR_STYLES, type IndicatorStyle, type StatusBarMode } from './interfaces.js'
import { turnController } from './turnController.js'
import { patchUiState } from './uiStore.js'

const MTIME_POLL_MS = 5000
const STATUSBAR_ALIAS: Record<string, StatusBarMode> = { bottom: 'bottom', off: 'off', on: 'top', top: 'top' }
const BUSY_MODES: ReadonlySet<BusyInputMode> = new Set(['interrupt', 'queue', 'steer'])
const INDICATOR_STYLE_SET: ReadonlySet<IndicatorStyle> = new Set(INDICATOR_STYLES)
const MOUSE_ALIAS: Record<string, MouseTrackingMode> = {
  '0': 'off', false: 'off', no: 'off', off: 'off',
  wheel: 'wheel', scroll: 'wheel',
  buttons: 'buttons', button: 'buttons', click: 'buttons'
}

const oneOfLower = <T extends string>(raw: unknown, allowed: ReadonlySet<T>, fallback: T): T => {
  if (typeof raw !== 'string') return fallback
  const v = raw.trim().toLowerCase() as T
  return allowed.has(v) ? v : fallback
}

const nonNegInt = (raw: unknown, fallback: number): number => {
  if (typeof raw === 'number' && Number.isFinite(raw) && raw >= 0) return Math.round(raw)
  if (typeof raw === 'string') {
    const n = parseInt(raw, 10)
    if (Number.isFinite(n) && n >= 0) return n
  }
  return fallback
}

export const normalizeStatusBar = (raw: unknown): StatusBarMode =>
  raw === false ? 'off' : typeof raw === 'string' ? (STATUSBAR_ALIAS[raw.trim().toLowerCase()] ?? 'top') : 'top'

export const normalizeBusyInputMode = (raw: unknown): BusyInputMode => oneOfLower(raw, BUSY_MODES, 'steer')

export const normalizeIndicatorStyle = (raw: unknown): IndicatorStyle =>
  oneOfLower(raw, INDICATOR_STYLE_SET, DEFAULT_INDICATOR_STYLE)

export const normalizeMouseTracking = (display: { mouse_tracking?: unknown; tui_mouse?: unknown }): MouseTrackingMode => {
  const raw = Object.hasOwn(display, 'mouse_tracking') ? display.mouse_tracking : display.tui_mouse
  if (raw === false || raw === 0) return 'off'
  return typeof raw === 'string' ? (MOUSE_ALIAS[raw.trim().toLowerCase()] ?? 'all') : 'all'
}

const quietRpc = async <T extends Record<string, any> = Record<string, any>>(
  gw: GatewayClient,
  method: string,
  params: Record<string, unknown> = {}
): Promise<null | T> => {
  try { return asRpcResult<T>(await gw.request<T>(method, params)) } catch { return null }
}

export async function hydrateFullConfig(
  gw: GatewayClient,
  setBell: (v: boolean) => void,
  setVoiceRecordKey?: (v: ParsedVoiceRecordKey) => void
): Promise<ConfigFullResponse | null> {
  const cfg = await quietRpc<ConfigFullResponse>(gw, 'config.get', { key: 'full' })
  applyDisplay(cfg, setBell, setVoiceRecordKey)
  return cfg
}

export const applyDisplay = (
  cfg: ConfigFullResponse | null,
  setBell: (v: boolean) => void,
  setVoiceRecordKey?: (v: ParsedVoiceRecordKey) => void
) => {
  const d = cfg?.config?.display ?? {}
  const mouseTracking = normalizeMouseTracking(d)
  setBell(d.bell_on_complete !== false && !envDisablesTerminalNotifications())
  if (setVoiceRecordKey && cfg) {
    const rawKey = cfg.config?.voice?.record_key
    setVoiceRecordKey(rawKey ? parseVoiceRecordKey(rawKey) : DEFAULT_VOICE_RECORD_KEY)
  }
  patchUiState({
    busyInputMode: normalizeBusyInputMode(d.busy_input_mode),
    compact: !!d.tui_compact,
    detailsMode: resolveDetailsMode(d),
    detailsModeCommandOverride: false,
    indicatorStyle: normalizeIndicatorStyle(d.tui_status_indicator),
    inlineDiffs: d.inline_diffs !== false,
    mouseTracking,
    pasteCollapseLines: nonNegInt(cfg?.config?.paste_collapse_threshold, 5),
    pasteCollapseChars: nonNegInt(cfg?.config?.paste_collapse_char_threshold, 2000),
    sections: resolveSections(d.sections),
    showCost: !!d.show_cost,
    showReasoning: !!d.show_reasoning,
    statusBar: normalizeStatusBar(d.tui_statusbar),
    streaming: d.streaming !== false
  })
  applyMouseTracking(mouseTracking)
}

export function useConfigSync({ gw, setBellOnComplete, setVoiceEnabled, setVoiceRecordKey, sid }: UseConfigSyncOptions) {
  const mtimeRef = useRef(0)

  useEffect(() => {
    if (!sid) return
    let stopped = false, inFlight = false
    setVoiceEnabled(false)
    void quietRpc<ConfigMtimeResponse>(gw, 'config.get', { key: 'mtime' }).then(r => {
      if (!stopped) mtimeRef.current = Number(r?.mtime ?? 0)
    })
    void quietRpc<ConfigFullResponse>(gw, 'config.get', { key: 'full' }).then(cfg => {
      if (!stopped) applyDisplay(cfg, setBellOnComplete, setVoiceRecordKey)
    })
    const poll = () => {
      if (inFlight) return
      inFlight = true
      void quietRpc<ConfigMtimeResponse>(gw, 'config.get', { key: 'mtime' }).then(r => {
        if (stopped) return
        const next = Number(r?.mtime ?? 0)
        if (!mtimeRef.current) { if (next) mtimeRef.current = next; return }
        if (!next || next === mtimeRef.current) return
        mtimeRef.current = next
        turnController.pushActivity('configuration changed · run /reload or /reload-mcp to apply daemon changes')
        void quietRpc<ConfigFullResponse>(gw, 'config.get', { key: 'full' }).then(cfg => {
          if (!stopped) applyDisplay(cfg, setBellOnComplete, setVoiceRecordKey)
        })
      }).finally(() => { inFlight = false })
    }
    const id = setInterval(poll, MTIME_POLL_MS)
    return () => { stopped = true; clearInterval(id) }
  }, [gw, setBellOnComplete, setVoiceEnabled, setVoiceRecordKey, sid])
}

export interface UseConfigSyncOptions {
  gw: GatewayClient
  setBellOnComplete: (v: boolean) => void
  setVoiceEnabled: (v: boolean) => void
  setVoiceRecordKey?: (v: ParsedVoiceRecordKey) => void
  sid: null | string
}
