// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
export const isTermuxEnv = (env: NodeJS.ProcessEnv = process.env): boolean =>
  Boolean(env.TERMUX_VERSION) || String(env.PREFIX ?? '').includes('/data/data/com.termux/files/usr')

export const isTermuxTuiMode = (env: NodeJS.ProcessEnv = process.env): boolean => {
  if (!isTermuxEnv(env)) return false
  const override = String(env.XERXES_TUI_TERMUX_MODE ?? '').trim().toLowerCase()
  return override ? /^(?:1|true|yes|on)$/i.test(override) : true
}
