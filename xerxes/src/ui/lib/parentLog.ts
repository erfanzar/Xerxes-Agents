// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { appendFileSync, mkdirSync } from 'node:fs'
import { homedir } from 'node:os'
import { join } from 'node:path'

const logDir = join(process.env.XERXES_HOME?.trim() || join(homedir(), '.xerxes'), 'logs')
const CRASH_LOG = join(logDir, 'tui_gateway_crash.log')
const enabled = !process.env.VITEST
const MAX_BREADCRUMB = 4096
let dirReady = false

export function recordParentLifecycle(line: string): void {
  if (!enabled) return
  try {
    const one = line.replace(/[\r\n]+/g, ' ↵ ')
    const capped = one.length > MAX_BREADCRUMB ? `${one.slice(0, MAX_BREADCRUMB)}… [truncated ${one.length} chars]` : one
    if (!dirReady) { mkdirSync(logDir, { recursive: true }); dirReady = true }
    appendFileSync(CRASH_LOG, `[tui-parent] ${new Date().toISOString()} ${capped}\n`)
  } catch { /* never write behind OpenTUI framebuffer */ }
}
