// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash, randomBytes } from 'node:crypto'
import { timedSlackJson, type SlackFetch } from './http.js'
import { parseScopedUserGrant, type SlackUserGrant } from './oauth.js'
import { SlackTransportError } from './types.js'

export const SLACK_BROKER_ORIGIN_ENV = 'XERXES_HUB_SLACK_BROKER_ORIGIN'
export const SLACK_BROKER_ENROLLMENT_ENV = 'XERXES_HUB_SLACK_BROKER_ENROLLMENT_TOKEN'
export type SlackBrokerAttempt = { readonly id: string; readonly verifier: string }
type SlackBrokerResult = { readonly status: 'pending' | 'denied' | 'expired' } | { readonly status: 'ready'; readonly grant: SlackUserGrant }

export function readSlackBrokerOrigin(input: string): string {
  try {
    if (input.length > 2048 || !/^https:\/\/[^/?#\\\s]+\/?$/u.test(input) || input.includes('@')) throw new Error()
    const url = new URL(input); if (url.username || url.password) throw new Error(); return url.origin
  } catch { throw new Error(`${SLACK_BROKER_ORIGIN_ENV} must be a trusted HTTPS origin without a path, credentials, query, or fragment.`) }
}

export class SlackBroker {
  readonly origin: string; readonly #enrollmentToken: string
  constructor(origin: string, enrollmentToken: string, private readonly fetchPort: SlackFetch = (u, i) => fetch(u, i)) {
    this.origin = readSlackBrokerOrigin(origin)
    if (!/^[A-Za-z0-9_-]{42}[AEIMQUYcgkosw048]$/u.test(enrollmentToken)) throw new Error(`${SLACK_BROKER_ENROLLMENT_ENV} must be 32 random bytes encoded as unpadded base64url.`)
    this.#enrollmentToken = enrollmentToken
  }
  async start(signal: AbortSignal): Promise<{ attempt: SlackBrokerAttempt; authorizeUrl: string; pairingCode?: string }> {
    const verifier = randomBytes(32).toString('base64url')
    const res = await this.#post('start', { challenge: createHash('sha256').update(verifier).digest('base64url') }, signal)
    if (typeof res.id !== 'string' || !/^[A-Za-z0-9_-]{1,256}$/u.test(res.id) || typeof res.browser_url !== 'string' || res.browser_url.length > 4096 || /[\s\\]/u.test(res.browser_url)) throw new SlackTransportError('invalid_response')
    let url: URL, decoded: string
    try { url = new URL(res.browser_url); decoded = decodeURIComponent(url.href) } catch { throw new SlackTransportError('invalid_response') }
    const pairingCode = res.pairing_code
    if (url.origin !== this.origin || url.pathname !== '/v1/slack/authorize' || url.username || url.password || url.hash
      || decoded.includes(verifier) || res.id.includes(verifier) || decoded.includes(this.#enrollmentToken) || res.id.includes(this.#enrollmentToken)
      || (pairingCode !== undefined && (typeof pairingCode !== 'string' || !/^[A-Za-z0-9_-]{22}$/u.test(pairingCode) || decoded.includes(pairingCode) || res.id.includes(pairingCode)))) throw new SlackTransportError('invalid_response')
    return { attempt: { id: res.id, verifier }, authorizeUrl: url.href, ...(pairingCode === undefined ? {} : { pairingCode }) }
  }
  async redeem(attempt: SlackBrokerAttempt, signal: AbortSignal): Promise<SlackBrokerResult> {
    const res = await this.#post('redeem', attempt, signal)
    if (res.status === 'pending' || res.status === 'denied' || res.status === 'expired') return { status: res.status }
    if (res.status === 'ready') return { status: 'ready', grant: parseScopedUserGrant(res.team_id, res.user_id, res.access_token, res.scope) }
    throw new SlackTransportError('invalid_response')
  }
  #post(path: 'start' | 'redeem', body: Record<string, string>, signal: AbortSignal): Promise<Record<string, unknown>> {
    return timedSlackJson(this.fetchPort, `${this.origin}/v1/slack/${path}`, {
      method: 'POST', body: JSON.stringify(body),
      headers: { 'content-type': 'application/json', accept: 'application/json', authorization: `Bearer ${this.#enrollmentToken}` },
    }, 10_000, signal, { maxBytes: 16 * 1024, rejectCode: 'network_error' })
  }
}
