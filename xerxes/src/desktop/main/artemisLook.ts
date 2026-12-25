// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../../core/parse.js'

const LOOK_TOKENS = [
  '--x-popover', '--x-title', '--x-secondary', '--x-meta', '--x-separator', '--x-divider',
  '--x-accent', '--x-on-accent', '--x-focus', '--x-working', '--x-needs-text', '--x-failed-text', '--x-done',
  '--x-dot-working', '--x-dot-needs', '--x-dot-failed', '--x-dot-done',
] as const

/** Runs in a workspace page. Reads resolved colours only, never the stored preferences or backdrop image. */
export const READ_LOOK = `(() => {
  const root = document.documentElement, style = getComputedStyle(root)
  return { theme: root.getAttribute('data-theme'), tokens: Object.fromEntries(${JSON.stringify(LOOK_TOKENS)}.map(name => [name, style.getPropertyValue(name).trim()])) }
})()`

const isColor = (v: unknown): v is string => typeof v === 'string' && /^[#a-z0-9\s(),.%/-]{1,200}$/iu.test(v) && !/url/iu.test(v)

/** Empty when the surface or its text colour is missing, so two themes are never mixed. */
export function lookStylesheet(raw: unknown): string {
  if (!isRecord(raw) || !isRecord(raw.tokens)) return ''
  const { tokens } = raw
  if (!isColor(tokens['--x-popover']) || !isColor(tokens['--x-title'])) return ''
  const colors = LOOK_TOKENS.flatMap(name => { const value = tokens[name]; return isColor(value) ? [`${name}:${value}!important`] : [] })
  return `:root{color-scheme:${raw.theme === 'light' ? 'light' : 'dark'}!important;${colors.join(';')}}`
}

/** A workspace that is closed, loading or stuck must not delay the panel: reuse the last look. */
export function createLookReader(read: () => Promise<unknown> | undefined, timeoutMs = 400): () => Promise<string> {
  let last = ''
  return async () => {
    let timer: ReturnType<typeof setTimeout> | undefined
    try {
      const raw = await Promise.race([read(), new Promise<undefined>(resolve => { timer = setTimeout(() => resolve(undefined), timeoutMs) })])
      last = lookStylesheet(raw) || last
    } catch (error) { console.error('Could not read the workspace appearance:', error) }
    finally { clearTimeout(timer) }
    return last
  }
}
