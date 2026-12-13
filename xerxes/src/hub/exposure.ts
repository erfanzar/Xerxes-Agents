// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isIP } from 'node:net'

export const DEFAULT_HUB_HOST = '127.0.0.1'
export const DEFAULT_HUB_PORT = 8737
const MAX_PUBLIC_ORIGINS = 8
const WILDCARDS = new Set(['', '*', '0.0.0.0', '::', '[::]'])
const TAILNET_NAME = /^(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+ts\.net$/i

export class HubExposureError extends Error {
  constructor(message: string) { super(message); this.name = 'HubExposureError' }
}
export interface HubTlsMaterial { readonly cert: string; readonly key: string }
export interface HubExposureConfig { readonly host?: string; readonly port?: number; readonly tls?: HubTlsMaterial; readonly publicOrigins?: readonly string[]; readonly tailnetHostname?: string }
export interface HubExposure {
  readonly kind: 'loopback' | 'tailnet'; readonly hostname: string; readonly port: number; readonly tls?: HubTlsMaterial
  readonly publicOrigins: readonly string[]; allowedOrigins(boundPort: number): readonly string[]
}
export interface HubTunnelHandle { readonly publicOrigin?: string; close(): Promise<void> | void }
export interface TailscaleServePort { serve(request: { readonly target: string; readonly httpsPort: number }): Promise<HubTunnelHandle> }
export interface CloudflareTunnelPort { expose(request: { readonly target: string; readonly hostname: string }): Promise<HubTunnelHandle> }
export type HubTunnelRequest =
  | { readonly kind: 'tailscale'; readonly port: TailscaleServePort; readonly httpsPort?: number }
  | { readonly kind: 'cloudflare'; readonly port: CloudflareTunnelPort; readonly hostname: string }

const ipv4Octets = (address: string): number[] | undefined => (isIP(address) === 4 ? address.split('.').map(Number) : undefined)

function ipv6Words(input: string): number[] | undefined {
  let address = input.replace(/^\[|\]$/g, '').split('%')[0]!.toLowerCase()
  if (isIP(address) !== 6) return undefined
  let tail: number[] | undefined
  const embedded = address.match(/(\d+\.\d+\.\d+\.\d+)$/)
  if (embedded) {
    const p = embedded[1]!.split('.').map(Number)
    tail = [(p[0]! << 8) | p[1]!, (p[2]! << 8) | p[3]!]
    address = `${address.slice(0, -embedded[1]!.length)}0:0`
  }
  const parse = (t: string): number[] => (t === '' ? [] : t.split(':').map(x => Number.parseInt(x, 16)))
  const halves = address.split('::')
  const words = halves.length === 2
    ? (() => { const h = parse(halves[0]!), r = parse(halves[1]!); return [...h, ...new Array<number>(Math.max(0, 8 - h.length - r.length)).fill(0), ...r] })()
    : parse(address)
  if (words.length !== 8) return undefined
  if (tail) { words[6] = tail[0]!; words[7] = tail[1]! }
  return words
}

export const isWildcardAddress = (host: string): boolean => WILDCARDS.has(host.trim())

export function isLoopbackAddress(host: string): boolean {
  if (host === 'localhost') return true
  const v4 = ipv4Octets(host)
  if (v4) return v4[0] === 127
  const w = ipv6Words(host)
  if (!w) return false
  return (w.slice(0, 7).every(x => x === 0) && w[7] === 1) || (w.slice(0, 5).every(x => x === 0) && w[5] === 0xffff && (w[6]! >> 8) === 127)
}

export function isTailnetAddress(host: string): boolean {
  const v4 = ipv4Octets(host)
  if (v4) return v4[0] === 100 && v4[1]! >= 64 && v4[1]! <= 127
  const w = ipv6Words(host)
  return !!w && w[0] === 0xfd7a && w[1] === 0x115c && w[2] === 0xa1e0
}

function normalizeOrigin(value: string): string {
  let url: URL
  try { url = new URL(value) } catch { throw new HubExposureError(`public origin ${JSON.stringify(value)} is not a valid URL`) }
  if (url.protocol !== 'https:') throw new HubExposureError(`public origin ${value} must use https`)
  if (url.username || url.password || url.search || url.hash || (url.pathname !== '/' && url.pathname !== '')) {
    throw new HubExposureError(`public origin ${value} must be a bare origin without credentials, path or query`)
  }
  if (url.hostname.includes('*')) throw new HubExposureError('wildcard public origins are not allowed')
  return url.origin
}

export function resolveHubExposure(config: HubExposureConfig = {}): HubExposure {
  const requested = (config.host ?? DEFAULT_HUB_HOST).trim()
  if (isWildcardAddress(requested)) throw new HubExposureError('refusing to listen on a wildcard address; bind loopback and use a tunnel for remote access')
  const port = config.port ?? DEFAULT_HUB_PORT
  if (!Number.isInteger(port) || port < 0 || port > 65535) throw new HubExposureError('Hub port must be an integer from 0 to 65535')
  let kind: 'loopback' | 'tailnet', hostname: string
  if (isLoopbackAddress(requested)) { kind = 'loopback'; hostname = requested === 'localhost' ? '127.0.0.1' : requested.replace(/^\[|\]$/g, '') }
  else if (isTailnetAddress(requested)) {
    if (!config.tls) throw new HubExposureError('binding a tailnet address requires TLS material; plaintext is only allowed on loopback')
    kind = 'tailnet'; hostname = requested.replace(/^\[|\]$/g, '')
  } else throw new HubExposureError(`refusing to listen on ${requested}: only loopback and tailnet addresses (100.64.0.0/10, fd7a:115c:a1e0::/48) are allowed`)
  const origins = new Set<string>()
  for (const origin of config.publicOrigins ?? []) origins.add(normalizeOrigin(origin))
  if (config.tailnetHostname !== undefined) {
    if (!TAILNET_NAME.test(config.tailnetHostname)) throw new HubExposureError('tailnet hostname must end in .ts.net')
    origins.add(normalizeOrigin(`https://${config.tailnetHostname.toLowerCase()}`))
  }
  if (origins.size > MAX_PUBLIC_ORIGINS) throw new HubExposureError(`at most ${MAX_PUBLIC_ORIGINS} public origins are allowed`)
  const publicOrigins = Object.freeze([...origins].sort()), scheme = config.tls ? 'https' : 'http'
  const bracket = (h: string): string => (h.includes(':') ? `[${h}]` : h)
  return Object.freeze({
    kind, hostname, port, ...(config.tls === undefined ? {} : { tls: config.tls }), publicOrigins,
    allowedOrigins(boundPort: number): readonly string[] {
      const list = new Set<string>(publicOrigins)
      if (kind === 'loopback') for (const h of ['127.0.0.1', 'localhost', '[::1]']) list.add(`${scheme}://${h}:${boundPort}`)
      list.add(`${scheme}://${bracket(hostname)}:${boundPort}`)
      return Object.freeze([...list].sort())
    },
  })
}

export const originAllowed = (origin: string | null | undefined, allowed: readonly string[]): boolean =>
  typeof origin === 'string' && origin.length > 0 && allowed.includes(origin)

export function exposureConfigFromEnvironment(environment: Record<string, string | undefined>, tls?: HubTlsMaterial): HubExposureConfig {
  const host = environment.XERXES_HUB_HOST?.trim(), portText = environment.XERXES_HUB_PORT?.trim()
  const origins = environment.XERXES_HUB_PUBLIC_ORIGINS?.split(',').map(p => p.trim()).filter(Boolean)
  const tailnetHostname = environment.XERXES_HUB_TAILNET_HOSTNAME?.trim()
  let port: number | undefined
  if (portText) {
    if (!/^\d{1,5}$/.test(portText)) throw new HubExposureError('XERXES_HUB_PORT must be an integer')
    port = Number(portText)
  }
  return {
    ...(host ? { host } : {}), ...(port === undefined ? {} : { port }), ...(tls ? { tls } : {}),
    ...(origins && origins.length > 0 ? { publicOrigins: origins } : {}), ...(tailnetHostname ? { tailnetHostname } : {}),
  }
}
