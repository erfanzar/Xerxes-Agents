// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ChannelMessage } from './types.js'

/** A callback that supplies a fresh access token for an HTTP API call. */
export type ChannelAccessTokenProvider = () => string | Promise<string>

/** Transport support exposed by webhook-relay channel adapters. */
export interface RelayChannelTransport {
  readonly inbound: 'webhook-relay'
  readonly outbound: 'http-api' | 'incoming-webhook'
  readonly unsupported: readonly string[]
}

/** Features deliberately not emulated by the Bun runtime today. */
export const UNSUPPORTED_CHANNEL_TRANSPORTS = {
  email_imap: {
    inbound: 'host-transport-required',
    outbound: 'bun-native-smtp-or-host-transport',
    reason: 'Bun includes direct SMTP delivery; inject an IMAP transport or use a mail-to-webhook relay for inbound mail.',
  },
} as const

export function recordValue(value: unknown): Readonly<Record<string, unknown>> {
  return typeof value === 'object' && value !== null && !Array.isArray(value) ? (value as Record<string, unknown>) : {}
}

export function stringValue(value: unknown): string {
  return typeof value === 'string' ? value : typeof value === 'number' || typeof value === 'bigint' ? String(value) : ''
}

export function arrayValue(value: unknown): readonly unknown[] {
  return Array.isArray(value) ? value : []
}

export async function resolveAccessToken(
  staticToken: string,
  provider: ChannelAccessTokenProvider | undefined,
  providerName: string,
): Promise<string> {
  const token = (provider ? await provider() : '') || staticToken
  if (!token) throw new Error(`${providerName} access token unavailable`)
  return token
}

export function throwOnProviderErrorCode(response: unknown, providerName: string, codeField: string): void {
  const code = recordValue(response)[codeField]
  if (code !== undefined && code !== null && code !== 0 && code !== '0') {
    throw new Error(`${providerName} API request failed`)
  }
}

export function outboundDestination(message: ChannelMessage, providerName: string): string {
  const destination = message.roomId ?? message.channelUserId
  if (!destination) throw new TypeError(`${providerName} outbound messages require roomId or channelUserId`)
  return destination
}

export function urlWithQuery(url: string, name: string, value: string): string {
  const parsed = new URL(url)
  parsed.searchParams.set(name, value)
  return parsed.toString()
}

export function requiredOption(value: string, name: string): string {
  if (!value.trim()) throw new TypeError(`${name} must not be empty`)
  return value
}
