// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { postForm, postJson, putJson, type ChannelFetch } from './http.js'
import { throwOnProviderErrorCode, type RelayChannelTransport } from './relay.js'
import { createChannelMessage, MessageDirection, type ChannelMessage, type ChannelMessageInput } from './types.js'
import { parseJsonBody, WebhookChannel, type WebhookHeaders, type WebhookResponse } from './webhooks.js'

const FALSE_VALUES = new Set(['0', 'false', 'no', 'off', ''])
const PATH_REDACTION = /(?:\/Users\/[^\s'"]+|\/home\/[^\s'"]+|\/private\/[^\s'"]+|\/var\/[^\s'"]+|\/tmp\/[^\s'"]+|~[\/\\]\.xerxes[^\s'"]*|[A-Za-z]:\\Users\\[^\s'"]+|[A-Za-z]:\\[^\s'"]*\\\.xerxes[^\s'"]*)/g
const TRACEBACK_REDACTION = /Traceback \(most recent call last\):.*?(?=\n\n|$)/gs

export type ChannelStringList = string | readonly string[] | ReadonlySet<string> | undefined

/** Declarative HTTP outbound request produced by a relay adapter. */
export interface RelayOutboundRequest {
  readonly body: unknown
  readonly errorField?: string
  readonly form?: boolean
  readonly headers?: Readonly<Record<string, string>>
  readonly method?: 'POST' | 'PUT'
  readonly provider?: string
  readonly url: string
}

/** Configuration driving a declarative {@link WebhookRelayAdapter}. */
export interface WebhookRelaySpec {
  readonly beforeWebhook?: (h: WebhookHeaders, body: Uint8Array) => WebhookResponse | undefined | Promise<WebhookResponse | undefined>
  readonly fetchImplementation?: ChannelFetch
  readonly name: string
  readonly parse?: (h: WebhookHeaders, body: Uint8Array) => readonly ChannelMessage[] | Promise<readonly ChannelMessage[]>
  readonly parseJson?: (payload: Readonly<Record<string, unknown>>) => readonly ChannelMessage[] | ChannelMessage | undefined
  readonly send: (message: ChannelMessage) => Promise<RelayOutboundRequest | void> | RelayOutboundRequest | void
  readonly transport?: RelayChannelTransport
}

/** Declarative webhook-relay adapter unifying HTTP-in / HTTP-out channel classes. */
export class WebhookRelayAdapter extends WebhookChannel {
  readonly name: string
  readonly transport?: RelayChannelTransport
  private readonly spec: WebhookRelaySpec

  constructor(spec: WebhookRelaySpec) {
    super()
    this.name = spec.name
    if (spec.transport !== undefined) this.transport = spec.transport
    this.spec = spec
  }

  override async handleWebhook(headers: WebhookHeaders, body: Uint8Array): Promise<WebhookResponse> {
    const intercepted = await this.spec.beforeWebhook?.(headers, body)
    return intercepted ?? super.handleWebhook(headers, body)
  }

  protected parseInbound(headers: WebhookHeaders, body: Uint8Array): Promise<readonly ChannelMessage[]> | readonly ChannelMessage[] {
    if (this.spec.parse) return this.spec.parse(headers, body)
    const result = this.spec.parseJson?.(parseJsonBody(body))
    return !result ? [] : Array.isArray(result) ? (result as readonly ChannelMessage[]) : [result as ChannelMessage]
  }

  protected async sendOutbound(message: ChannelMessage): Promise<void> {
    const req = await this.spec.send(message)
    if (!req) return
    const opts = { ...(req.headers ? { headers: req.headers } : {}), ...fetchOpt(this.spec.fetchImplementation) }
    const res = req.form
      ? await postForm(req.url, { body: req.body as Readonly<Record<string, string | number | boolean | undefined>>, ...opts })
      : req.method === 'PUT'
        ? await putJson(req.url, { body: req.body, ...opts })
        : await postJson(req.url, { body: req.body, ...opts })
    if (req.errorField && req.provider) throwOnProviderErrorCode(res, req.provider, req.errorField)
  }
}

export const relayInboundMessage = (
  channel: string,
  text: string,
  fields: Omit<ChannelMessageInput, 'channel' | 'direction' | 'text'> = {},
): ChannelMessage => createChannelMessage({ channel, direction: MessageDirection.INBOUND, text, ...fields })

export const bearerHeader = (token: string): Readonly<Record<string, string>> => ({ Authorization: `Bearer ${token}` })
export const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
export const stringOrEmpty = (v: unknown): string => (v === undefined || v === null ? '' : String(v))
export const nonBlank = (v: string | undefined): string | undefined => { const n = v?.trim(); return n || undefined }
export const errMsg = (error: unknown): string => (error instanceof Error ? error.message : String(error))
export const fetchOpt = (f: ChannelFetch | undefined): { readonly fetchImplementation?: ChannelFetch } => (f ? { fetchImplementation: f } : {})
export const asBoolean = (v: boolean | string | undefined, fallback: boolean): boolean =>
  v === undefined ? fallback : typeof v === 'boolean' ? v : !FALSE_VALUES.has(v.trim().toLowerCase())
export const idSet = (v: ChannelStringList): ReadonlySet<string> =>
  new Set((!v ? [] : typeof v === 'string' ? v.split(',') : [...v]).map(i => String(i).trim()).filter(Boolean))
export const redactOutboundText = (text: string): string =>
  text ? text.replace(TRACEBACK_REDACTION, '[traceback redacted]').replace(PATH_REDACTION, '[path redacted]') : text

export function positiveInteger(value: number, name: string): number {
  if (!Number.isSafeInteger(value) || value < 1) throw new RangeError(`${name} must be a positive safe integer`)
  return value
}

export function nonNegativeInteger(value: number, name: string): number {
  if (!Number.isSafeInteger(value) || value < 0) throw new RangeError(`${name} must be a non-negative safe integer`)
  return value
}

export async function sleepUntilAbort(milliseconds: number, signal: AbortSignal): Promise<void> {
  if (signal.aborted || milliseconds <= 0) return
  const { promise, resolve } = Promise.withResolvers<void>()
  const onAbort = (): void => resolve()
  signal.addEventListener('abort', onAbort, { once: true })
  try { if (!signal.aborted) await Promise.race([Bun.sleep(milliseconds), promise]) } finally {
    signal.removeEventListener('abort', onAbort)
  }
}
