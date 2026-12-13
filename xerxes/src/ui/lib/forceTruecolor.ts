// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
const TRUE_RE = /^(?:1|true|yes|on)$/i
const FALSE_RE = /^(?:0|false|no|off)$/i

export function shouldForceTruecolor(env: NodeJS.ProcessEnv = process.env): boolean {
  const override = (env.XERXES_TUI_TRUECOLOR ?? '').trim()
  return !FALSE_RE.test(override) && !('NO_COLOR' in env) && TRUE_RE.test(override)
}

export function shouldDowngradeAppleTerminalTruecolor(env: NodeJS.ProcessEnv = process.env): boolean {
  if ((env.TERM_PROGRAM ?? '').trim() !== 'Apple_Terminal' || shouldForceTruecolor(env)) return false
  const ct = (env.COLORTERM ?? '').trim().toLowerCase()
  return ct === 'truecolor' || ct === '24bit' || (env.FORCE_COLOR ?? '').trim() === '3'
}

if (shouldForceTruecolor()) {
  if (!process.env.COLORTERM) process.env.COLORTERM = 'truecolor'
  process.env.FORCE_COLOR = '3'
} else if (shouldDowngradeAppleTerminalTruecolor()) {
  delete process.env.COLORTERM
  if ((process.env.FORCE_COLOR ?? '').trim() === '3') delete process.env.FORCE_COLOR
}

export {}
