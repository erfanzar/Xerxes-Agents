// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { SlackTransportError } from './types.js'
import { record } from './wire.js'

export type SlackFetch = (url: string, init: RequestInit) => Promise<Response>
export const SLACK_CLIENT_CHECK_CODE = 'xerxes-credential-check'
const TOKEN_ERRORS = new Set(['invalid_auth', 'not_authed', 'token_expired', 'token_revoked', 'not_allowed_token_type', 'missing_scope', 'account_inactive'])
const MAX_RESPONSE_BYTES = 2 * 1024 * 1024
const METHODS = { 'oauth.v2.access': 'POST', 'auth.test': 'POST', 'users.info': 'GET', 'users.lookupByEmail': 'GET', 'conversations.open': 'POST', 'conversations.info': 'GET', 'conversations.history': 'GET', 'chat.postMessage': 'POST' } as const
type SlackMethod = keyof typeof METHODS

const abortError = (signal: AbortSignal): SlackTransportError => {
  const r: unknown = signal.reason
  return r instanceof SlackTransportError ? r : new SlackTransportError(typeof r === 'object' && r !== null && 'name' in r && r.name === 'TimeoutError' ? 'timeout' : 'aborted')
}
export const checkAbort = (signal?: AbortSignal): void => { if (signal?.aborted) throw new SlackTransportError('aborted') }

export async function readBoundedText(body: ReadableStream<Uint8Array> | null, signal: AbortSignal | null | undefined, maxBytes = MAX_RESPONSE_BYTES): Promise<string> {
  if (signal?.aborted) { void body?.cancel().catch(() => {}); throw abortError(signal) }
  if (!body) throw new SlackTransportError('invalid_response')
  const reader = body.getReader(), cancel = (): void => { void reader.cancel().catch(() => {}) }
  let onAbort: (() => void) | undefined
  const aborted = signal ? new Promise<never>((_, reject) => { onAbort = () => { cancel(); reject(abortError(signal)) }; signal.addEventListener('abort', onAbort, { once: true }) }) : undefined
  aborted?.catch(() => {})
  const decoder = new TextDecoder('utf-8', { fatal: true }); let bytes = 0, text = ''
  try {
    while (true) {
      const next = aborted ? await Promise.race([reader.read(), aborted]) : await reader.read()
      if (signal?.aborted) throw abortError(signal)
      if (next.done) return text + decoder.decode()
      if ((bytes += next.value.byteLength) > maxBytes) throw new SlackTransportError('invalid_response')
      text += decoder.decode(next.value, { stream: true })
    }
  } catch (err) {
    cancel(); if (signal?.aborted) throw abortError(signal)
    throw err instanceof SlackTransportError ? err : new SlackTransportError('invalid_response')
  } finally { if (onAbort) signal?.removeEventListener('abort', onAbort); try { reader.releaseLock() } catch { /* cancelling */ } }
}

export async function parseSlackJson(response: Response, signal: AbortSignal | null | undefined, maxBytes = MAX_RESPONSE_BYTES): Promise<Record<string, unknown>> {
  const text = await readBoundedText(response.body, signal, maxBytes)
  try { const parsed = record(JSON.parse(text)); if (!parsed) throw new SlackTransportError('invalid_response'); return parsed }
  catch (err) { throw err instanceof SlackTransportError ? err : new SlackTransportError('invalid_response') }
}

export async function timedSlackJson(
  fetchPort: SlackFetch, url: string, init: RequestInit, timeoutMs: number, signal?: AbortSignal,
  opts: { maxBytes?: number; rejectCode?: 'slack_rejected' | 'network_error' } = {},
): Promise<Record<string, unknown>> {
  checkAbort(signal)
  const aborter = new AbortController(), onCancel = (): void => aborter.abort(new SlackTransportError('aborted'))
  signal?.addEventListener('abort', onCancel, { once: true })
  const timer = setTimeout(() => aborter.abort(new SlackTransportError('timeout')), timeoutMs); timer.unref?.()
  const deadline = new Promise<never>((_, reject) => { aborter.signal.addEventListener('abort', () => reject(abortError(aborter.signal)), { once: true }) })
  deadline.catch(() => {})
  const exchange = async (): Promise<Record<string, unknown>> => {
    let response: Response
    try { response = await fetchPort(url, { ...init, redirect: 'error', signal: aborter.signal }) }
    catch { throw aborter.signal.aborted ? abortError(aborter.signal) : new SlackTransportError('network_error') }
    if (aborter.signal.aborted || response.redirected || !response.ok) {
      void response.body?.cancel().catch(() => {})
      if (aborter.signal.aborted) throw abortError(aborter.signal)
      if (!response.redirected && response.status === 429) { const h = response.headers.get('retry-after') ?? ''; throw new SlackTransportError('rate_limited', /^\d{1,8}$/u.test(h) ? Number(h) : undefined) }
      throw new SlackTransportError(opts.rejectCode ?? 'slack_rejected')
    }
    return parseSlackJson(response, aborter.signal, opts.maxBytes)
  }
  try { const data = await Promise.race([deadline, exchange()]); checkAbort(signal); return data }
  finally { clearTimeout(timer); signal?.removeEventListener('abort', onCancel) }
}

export class SlackHttp {
  constructor(private readonly fetchPort: SlackFetch, private readonly timeoutMs: number) {
    if (!Number.isSafeInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > 60_000) throw new SlackTransportError('invalid_request')
  }
  async checkClient(clientId: string, clientSecret: string, redirectUri: string, signal?: AbortSignal): Promise<'ok' | 'bad_client'> {
    const data = await timedSlackJson(this.fetchPort, 'https://slack.com/api/oauth.v2.access', {
      method: 'POST', headers: new Headers({ authorization: `Basic ${Buffer.from(`${clientId}:${clientSecret}`).toString('base64')}`, accept: 'application/json', 'content-type': 'application/x-www-form-urlencoded' }),
      body: new URLSearchParams({ code: SLACK_CLIENT_CHECK_CODE, redirect_uri: redirectUri }).toString(),
    }, this.timeoutMs, signal)
    if (data.ok === true) return 'ok'
    if (data.error === 'invalid_client_id' || data.error === 'bad_client_secret' || data.error === 'invalid_client') return 'bad_client'
    if (data.error === 'ratelimited') throw new SlackTransportError('rate_limited')
    return 'ok'
  }
  async createAppFromManifest(configToken: string, manifest: string, signal?: AbortSignal): Promise<{ readonly kind: 'created'; readonly clientId: unknown; readonly clientSecret: unknown } | { readonly kind: 'bad_token' | 'refused' }> {
    const data = await timedSlackJson(this.fetchPort, 'https://slack.com/api/apps.manifest.create', {
      method: 'POST', headers: new Headers({ accept: 'application/json', 'content-type': 'application/x-www-form-urlencoded' }),
      body: new URLSearchParams({ token: configToken, manifest }).toString(),
    }, this.timeoutMs, signal)
    if (data.ok === true) { const c = record(data.credentials); return { kind: 'created', clientId: c?.client_id, clientSecret: c?.client_secret } }
    if (data.error === 'ratelimited') throw new SlackTransportError('rate_limited')
    return typeof data.error === 'string' && TOKEN_ERRORS.has(data.error) ? { kind: 'bad_token' } : { kind: 'refused' }
  }
  async request(method: SlackMethod, authorization: string, input: URLSearchParams | Record<string, unknown>, signal?: AbortSignal): Promise<Record<string, unknown>> {
    const url = new URL(`https://slack.com/api/${method}`), headers = new Headers({ authorization, accept: 'application/json' }), verb = METHODS[method], init: RequestInit = { method: verb, headers }
    if (verb === 'GET') url.search = input.toString()
    else if (input instanceof URLSearchParams) { headers.set('content-type', 'application/x-www-form-urlencoded'); init.body = input.toString() }
    else { headers.set('content-type', 'application/json'); init.body = JSON.stringify(input) }
    const data = await timedSlackJson(this.fetchPort, url.toString(), init, this.timeoutMs, signal)
    if (typeof data.ok !== 'boolean') throw new SlackTransportError('invalid_response')
    if (data.ok === true) return data
    if (data.error === 'ratelimited') throw new SlackTransportError('rate_limited')
    if ((method === 'users.info' && data.error === 'user_not_found') || (method === 'users.lookupByEmail' && data.error === 'users_not_found')) throw new SlackTransportError('not_found')
    throw new SlackTransportError('slack_rejected')
  }
}
