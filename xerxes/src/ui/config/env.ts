// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { isTermuxTuiMode } from '../lib/termux.js'
import type { MouseTrackingMode } from '../lib/terminalTypes.js'

const truthy = (v?: string) => /^(?:1|true|yes|on)$/i.test((v ?? '').trim())
const falsy = (v?: string) => /^(?:0|false|no|off)$/i.test((v ?? '').trim())
const parseToggle = (v?: string): boolean | null => {
  const raw = (v ?? '').trim()
  return !raw ? null : truthy(raw) ? true : falsy(raw) ? false : null
}

export const TERMUX_TUI_MODE = isTermuxTuiMode()
export const STARTUP_RESUME_ID = (process.env.XERXES_TUI_RESUME ?? '').trim()
export const STARTUP_QUERY = (process.env.XERXES_TUI_QUERY ?? '').trim()
export const STARTUP_IMAGE = (process.env.XERXES_TUI_IMAGE ?? '').trim()
export const STARTUP_SUPERAGENT = truthy(process.env.XERXES_TUI_SUPERAGENT)
export const STARTUP_SUPERAGENT_QUERY = (process.env.XERXES_TUI_SUPERAGENT_QUERY ?? '').trim()
export const INLINE_MODE = parseToggle(process.env.XERXES_TUI_INLINE) ?? true

const resolvedBootMouseEnabled =
  parseToggle(process.env.XERXES_TUI_MOUSE_TRACKING) ?? (INLINE_MODE ? false : !truthy(process.env.XERXES_TUI_DISABLE_MOUSE))
export const MOUSE_TRACKING: MouseTrackingMode = resolvedBootMouseEnabled ? 'all' : 'off'
export const NO_CONFIRM_DESTRUCTIVE = truthy(process.env.XERXES_TUI_NO_CONFIRM)
export const DEV_CREDITS_MODE = truthy(process.env.XERXES_DEV_CREDITS)
