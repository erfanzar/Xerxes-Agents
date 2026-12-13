// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { homedir } from 'node:os'

import { clip } from '../../client/wireSchema.js'

export const shortCwd = (cwd: string, max = 28, home: string = homedir()): string => {
  const p = home && cwd.startsWith(home) ? `~${cwd.slice(home.length)}` : cwd
  return p.length <= max ? p : `…${p.slice(-(max - 1))}`
}

export const fmtCwdBranch = (cwd: string, branch: null | string, max = 40): string => {
  if (!branch) return shortCwd(cwd, max)
  const tag = ` (${branch.length > 16 ? `…${branch.slice(-15)}` : branch})`
  return `${shortCwd(cwd, Math.max(8, max - tag.length))}${tag}`
}

export function terminalActivityMarker(state: { busy: boolean; disconnected?: boolean; waiting: boolean }): string {
  if (state.disconnected) return '⚠ disconnected'
  if (state.waiting) return '⚠ waiting'
  return state.busy ? '⏳ working' : '○ idle'
}

export const composeTabTitle = (marker: string, sessionName: string, model: string, cwd: string, maxName = 28): string => {
  const segments = [clip(sessionName.trim(), maxName), model, cwd].filter(Boolean)
  return segments.length ? `${marker} ${segments.join(' · ')}` : marker
}
