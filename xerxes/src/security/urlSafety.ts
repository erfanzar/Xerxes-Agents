// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { lookup } from 'node:dns/promises'
import { isIP } from 'node:net'

export interface UrlSafetyDecision {
  readonly allowed: boolean
  readonly reason: string
  readonly url: string
}

export type DnsLookup = (hostname: string) => Promise<readonly string[]>

export interface UrlSafetyOptions {
  readonly allowlist?: ReadonlySet<string>
  readonly dnsLookup?: DnsLookup
}

export const DENIED_URL_SCHEMES: ReadonlySet<string> = new Set(['file', 'ftp', 'gopher', 'data'])

const decision = (url: string, allowed: boolean, reason: string): UrlSafetyDecision => ({ url, allowed, reason })

function preflight(url: string, options: UrlSafetyOptions): UrlSafetyDecision | { readonly host: string } {
  if (!url) return decision(url, false, 'empty URL')
  const scheme = /^([a-z][a-z\d+.-]*):/i.exec(url)?.[1]?.toLowerCase()
  if (scheme !== undefined && DENIED_URL_SCHEMES.has(scheme)) return decision(url, false, `denied scheme: ${scheme}`)
  if (scheme === undefined || !/^[a-z][a-z\d+.-]*:\/\//i.test(url)) return decision(url, false, 'missing scheme or host')
  let hostname = ''
  try { hostname = new URL(url).hostname } catch { return decision(url, false, 'missing scheme or host') }
  if (!hostname) return decision(url, false, 'missing scheme or host')
  const host = normalizeHost(hostname)
  if (options.allowlist) {
    for (const allowed of options.allowlist) if (normalizeHost(allowed) === host) return decision(url, true, 'allowlisted host')
  }
  return { host }
}

export function checkUrl(url: string, options: UrlSafetyOptions = {}): UrlSafetyDecision {
  const pre = preflight(url, options)
  if ('allowed' in pre) return pre
  return isInternalHost(pre.host) ? decision(url, false, `private/internal host: ${pre.host}`) : decision(url, true, 'public host')
}

export const isUrlSafe = (url: string, options: UrlSafetyOptions = {}): boolean => checkUrl(url, options).allowed

export async function checkUrlDns(url: string, options: UrlSafetyOptions = {}): Promise<UrlSafetyDecision> {
  const pre = preflight(url, options)
  if ('allowed' in pre) return pre
  const { host } = pre
  if (isIP(host) || isLocalhostName(host)) {
    return isInternalHost(host) ? decision(url, false, `private/internal host: ${host}`) : decision(url, true, 'public host')
  }
  let addresses: readonly string[]
  try {
    addresses = await (options.dnsLookup ?? systemDnsLookup)(host)
  } catch { return decision(url, false, `DNS resolution failed for host: ${host}`) }
  if (addresses.length === 0) return decision(url, false, `DNS returned no addresses for host: ${host}`)
  for (const address of addresses) {
    if (!isIP(address) || isInternalHost(address)) {
      return decision(url, false, `host ${host} resolves to private/internal address: ${address}`)
    }
  }
  return decision(url, true, 'public DNS answers')
}

const normalizeHost = (host: string): string => host.replace(/^\[|\]$/g, '').replace(/\.$/, '').toLowerCase()

const isLocalhostName = (host: string): boolean =>
  host === 'localhost' || host.endsWith('.localhost') || host === 'localhost.localdomain' || host.endsWith('.localhost.localdomain')

function isInternalHost(host: string): boolean {
  if (!host || isLocalhostName(host)) return true
  const family = isIP(host)
  return family === 4 ? isInternalIpv4(host) : family === 6 ? isInternalIpv6(host) : false
}

const systemDnsLookup: DnsLookup = async hostname => (await lookup(hostname, { all: true, verbatim: true })).map(r => r.address)

function isInternalIpv4(host: string): boolean {
  const o = host.split('.').map(Number)
  if (o.length !== 4 || o.some(v => !Number.isInteger(v) || v < 0 || v > 255)) return true
  const [a = 0, b = 0, c = 0] = o
  return a === 0 || a === 10 || a === 127 || a >= 224
    || (a === 100 && b >= 64 && b <= 127)
    || (a === 169 && b === 254)
    || (a === 172 && b >= 16 && b <= 31)
    || (a === 192 && b === 168)
    || (a === 192 && b === 0 && (c === 0 || c === 2))
    || (a === 192 && b === 88 && c === 99)
    || (a === 198 && (b === 18 || b === 19))
    || (a === 198 && b === 51 && c === 100)
    || (a === 203 && b === 0 && c === 113)
}

function isInternalIpv6(host: string): boolean {
  const g = ipv6Groups(host)
  if (!g || g.length !== 8) return true
  const [g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0, g6 = 0, g7 = 0] = g
  const zero64 = g0 === 0 && g1 === 0 && g2 === 0 && g3 === 0
  if (zero64 && g4 === 0 && g5 === 0 && g6 === 0 && (g7 === 0 || g7 === 1)) return true
  if (zero64 && ((g4 === 0 && g5 === 0xffff) || (g4 === 0xffff && g5 === 0) || (g4 === 0 && g5 === 0))) {
    return isInternalIpv4(ipv4FromWords(g6, g7))
  }
  if (g0 === 0x0064 && g1 === 0xff9b) {
    if (g2 === 1) return true
    if (g2 === 0 && g3 === 0 && g4 === 0 && g5 === 0) return isInternalIpv4(ipv4FromWords(g6, g7))
  }
  if (g0 === 0x2002) return isInternalIpv4(ipv4FromWords(g1, g2))
  if (g0 === 0x2001 && g1 === 0) return isInternalIpv4(ipv4FromWords(g6 ^ 0xffff, g7 ^ 0xffff))
  return (g0 & 0xff00) === 0xff00 || (g0 & 0xffc0) === 0xfe80 || (g0 & 0xfe00) === 0xfc00 || (g0 === 0x2001 && g1 === 0x0db8)
}

const ipv4FromWords = (hi: number, lo: number): string => `${(hi >> 8) & 0xff}.${hi & 0xff}.${(lo >> 8) & 0xff}.${lo & 0xff}`

function ipv6Groups(host: string): number[] | undefined {
  let norm = host.toLowerCase()
  const lastColon = norm.lastIndexOf(':')
  if (lastColon >= 0 && norm.slice(lastColon + 1).includes('.')) {
    const parts = norm.slice(lastColon + 1).split('.')
    if (parts.length !== 4 || parts.some(p => !/^\d{1,3}$/.test(p))) return undefined
    const nums = parts.map(Number)
    if (nums.some(v => v < 0 || v > 255)) return undefined
    norm = `${norm.slice(0, lastColon + 1)}${(((nums[0] ?? 0) << 8) | (nums[1] ?? 0)).toString(16)}:${(((nums[2] ?? 0) << 8) | (nums[3] ?? 0)).toString(16)}`
  }
  const split = norm.split('::')
  if (split.length > 2) return undefined
  const parseSide = (s: string | undefined): number[] | undefined => {
    if (!s) return []
    const out: number[] = []
    for (const part of s.split(':')) {
      if (!/^[\da-f]{1,4}$/i.test(part)) return undefined
      out.push(Number.parseInt(part, 16))
    }
    return out
  }
  const left = parseSide(split[0])
  const right = parseSide(split[1])
  if (!left || !right) return undefined
  const count = left.length + right.length
  if (split.length === 1) return count === 8 ? left : undefined
  return count >= 8 ? undefined : [...left, ...Array<number>(8 - count).fill(0), ...right]
}
