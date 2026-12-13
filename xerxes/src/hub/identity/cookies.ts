// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** `__Host-` cookie helpers (`Secure`, `Path=/`, no `Domain`, `HttpOnly`, `SameSite=Strict`). */

export const REFRESH_COOKIE = '__Host-xerxes_refresh'
export const SESSION_COOKIE = '__Host-xerxes_session'

export function serializeHostCookie(name: string, value: string, maxAgeSeconds: number): string {
  if (!name.startsWith('__Host-')) throw new Error('Hub cookies must use the __Host- prefix')
  if (!/^[A-Za-z0-9._~-]*$/.test(value)) throw new Error('cookie value contains characters that need encoding')
  return `${name}=${value}; Max-Age=${Math.max(0, Math.floor(maxAgeSeconds))}; Path=/; Secure; HttpOnly; SameSite=Strict`
}

export const clearHostCookie = (name: string): string => serializeHostCookie(name, '', 0)

export function parseCookieHeader(header: string | undefined): Map<string, string> {
  const cookies = new Map<string, string>()
  for (const part of (header ?? '').split(';')) {
    const i = part.indexOf('=')
    if (i <= 0) continue
    const name = part.slice(0, i).trim()
    if (!cookies.has(name)) cookies.set(name, part.slice(i + 1).trim())
  }
  return cookies
}
