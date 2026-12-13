// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../../core/parse.js'

export const HUB_REFRESH_COOKIE = '__Host-xerxes_refresh'
export const HUB_SESSION_COOKIE = '__Host-xerxes_session'

const NAMES: ReadonlySet<string> = new Set([HUB_REFRESH_COOKIE, HUB_SESSION_COOKIE])
const VALUE = /^[\x21\x23-\x2b\x2d-\x3a\x3c-\x5b\x5d-\x7e]{1,4096}$/
const DEFAULT_SECONDS = 3600, MAX_SECONDS = 60 * 60 * 24 * 400

export class CookieJar {
  private readonly entries = new Map<string, { readonly value: string; readonly expiresAt: number }>()

  store(setCookie: string, now: number): void {
    const [pair = '', ...attrs] = setCookie.split(';')
    const eq = pair.indexOf('=')
    if (eq <= 0) return
    const name = pair.slice(0, eq).trim(), value = pair.slice(eq + 1).trim()
    if (!NAMES.has(name)) return
    let maxAge: number | undefined
    for (const attr of attrs) {
      const at = attr.indexOf('=')
      if (at < 0 || attr.slice(0, at).trim().toLowerCase() !== 'max-age') continue
      const s = Number(attr.slice(at + 1).trim())
      if (Number.isInteger(s)) maxAge = s
    }
    if (value === '' || (maxAge !== undefined && maxAge <= 0)) { this.entries.delete(name); return }
    if (!VALUE.test(value)) return
    this.entries.set(name, { value, expiresAt: now + Math.min(maxAge ?? DEFAULT_SECONDS, MAX_SECONDS) * 1000 })
  }

  has(name: string, now: number, marginMs = 0): boolean {
    const e = this.entries.get(name)
    return e !== undefined && e.expiresAt - marginMs > now
  }

  header(names: readonly string[], now: number): string {
    const pairs: string[] = []
    for (const name of names) { const e = this.entries.get(name); if (e !== undefined && e.expiresAt > now) pairs.push(`${name}=${e.value}`) }
    return pairs.join('; ')
  }

  clear(): void { this.entries.clear() }

  serialize(now: number): string {
    const cookies = [...this.entries].filter(([, e]) => e.expiresAt > now).map(([name, e]) => ({ name, value: e.value, expires_at: e.expiresAt }))
    return JSON.stringify({ version: 1, cookies })
  }

  restore(text: string, now: number): void {
    let parsed: unknown
    try { parsed = JSON.parse(text) } catch { return }
    if (!isRecord(parsed) || parsed.version !== 1 || !Array.isArray(parsed.cookies)) return
    for (const raw of parsed.cookies.slice(0, 8) as unknown[]) {
      if (!isRecord(raw)) continue
      const { name, value, expires_at: expiresAt } = raw
      if (typeof name !== 'string' || !NAMES.has(name) || typeof value !== 'string' || !VALUE.test(value)) continue
      if (typeof expiresAt !== 'number' || !Number.isFinite(expiresAt) || expiresAt <= now) continue
      this.entries.set(name, { value, expiresAt })
    }
  }
}
