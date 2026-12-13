// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Buffer } from 'node:buffer'

import type { InboundHandler } from './base.js'
import { BunSmtpTransport } from './smtpTransport.js'
import { createChannelMessage, MessageDirection, type ChannelAttachment, type ChannelMessage } from './types.js'
import { isRecord } from './webhookRelay.js'
import { parseJsonBody, WebhookChannel, type WebhookHeaders } from './webhooks.js'

const HEADER_BREAK = /[\r\n]/
const MIME_WORD = /=\?[^?]+\?([bBqQ])\?([^?]*)\?=/g
const HTML_ENTITIES: Readonly<Record<string, string>> = { amp: '&', apos: "'", gt: '>', lt: '<', nbsp: ' ', quot: '"' }

export interface EmailInboundMessage {
  readonly attachments?: readonly ChannelAttachment[]; readonly date?: Date | string; readonly from?: string
  readonly html?: string; readonly htmlEncoding?: string; readonly inReplyTo?: string; readonly messageId?: string
  readonly subject?: string; readonly text?: string; readonly textEncoding?: string; readonly to?: string | readonly string[]
}
export interface EmailImapTransport {
  start(onInbound: (message: EmailInboundMessage) => Promise<void>): Promise<void> | void
  stop(): Promise<void> | void
}
export interface EmailSmtpSendRequest {
  readonly authentication?: Readonly<{ readonly password: string; readonly username: string }>
  readonly from: string; readonly host: string; readonly mime: string; readonly port: number
  readonly startTls: boolean; readonly subject: string; readonly text: string; readonly to: string
}
export interface EmailSmtpTransport { send(request: EmailSmtpSendRequest): Promise<void> | void }
export interface EmailChannelOptions {
  readonly directSmtp?: boolean; readonly fromAddress?: string; readonly imapTransport?: EmailImapTransport
  readonly requireImapTransport?: boolean; readonly smtpHost?: string; readonly smtpPassword?: string
  readonly smtpPort?: number; readonly smtpTransport?: EmailSmtpTransport; readonly smtpUser?: string
}
export type EmailImapChannelOptions = EmailChannelOptions

export class EmailChannelConfigurationError extends Error {
  constructor(message: string) { super(`Email channel configuration: ${message}`); this.name = new.target.name }
}
export class EmailOutboundMessageError extends Error {
  constructor(message: string) { super(`Email outbound message: ${message}`); this.name = new.target.name }
}
export class EmailTransportUnavailableError extends Error {
  readonly transport: 'IMAP' | 'SMTP'
  constructor(transport: 'IMAP' | 'SMTP') {
    super(`Email ${transport} transport is unavailable; inject a real ${transport} transport`)
    this.name = new.target.name; this.transport = transport
  }
}
export class EmailTransportError extends Error {
  readonly cause: unknown
  readonly transport: 'IMAP' | 'SMTP'
  constructor(transport: 'IMAP' | 'SMTP', operation: string, cause: unknown) {
    super(`Email ${transport} transport ${operation} failed`)
    this.name = new.target.name; this.cause = cause; this.transport = transport
  }
}

/** Email adapter with webhook/IMAP inbound delivery and native or injected SMTP outbound delivery. */
export class EmailChannel extends WebhookChannel {
  readonly name = 'email'
  readonly transport = {
    inbound: 'injected-imap-or-webhook',
    outbound: 'bun-native-smtp-or-injected',
    unsupported: ['direct Bun IMAP sockets', 'complete RFC 2045 multipart parsing'],
  } as const

  private readonly fromAddress: string
  private readonly imapTransport: EmailImapTransport | undefined
  private imapStarted = false
  private readonly requireImapTransport: boolean
  private readonly smtpHost: string
  private readonly smtpPassword: string
  private readonly smtpPort: number
  private readonly smtpTransport: EmailSmtpTransport | undefined
  private readonly smtpUser: string

  constructor(options: EmailChannelOptions = {}) {
    super()
    const host = (options.smtpHost ?? 'localhost').trim(), port = options.smtpPort ?? 25
    if (!host || HEADER_BREAK.test(host)) throw new EmailChannelConfigurationError('smtpHost must be a non-empty host name')
    if (!Number.isSafeInteger(port) || port < 1 || port > 65_535) throw new EmailChannelConfigurationError('smtpPort must be an integer between 1 and 65535')
    this.smtpHost = host; this.smtpPort = port
    this.smtpUser = checkedConfigHeader(options.smtpUser ?? '', 'smtpUser', false)
    this.smtpPassword = options.smtpPassword ?? ''
    if (Boolean(this.smtpUser) !== Boolean(this.smtpPassword)) throw new EmailChannelConfigurationError('smtpUser and smtpPassword must be configured together')
    this.fromAddress = options.fromAddress === undefined ? this.smtpUser : checkedConfigHeader(options.fromAddress, 'fromAddress', true)
    this.smtpTransport = options.smtpTransport ?? (options.directSmtp === false ? undefined : new BunSmtpTransport())
    if (options.smtpTransport && !this.fromAddress) throw new EmailChannelConfigurationError('fromAddress or smtpUser is required with an SMTP transport')
    this.imapTransport = options.imapTransport
    this.requireImapTransport = options.requireImapTransport ?? false
  }

  override async start(onInbound: InboundHandler): Promise<void> {
    await super.start(onInbound)
    if (!this.imapTransport) {
      if (!this.requireImapTransport) return
      await super.stop(); throw new EmailTransportUnavailableError('IMAP')
    }
    if (this.imapStarted) return
    try { await this.imapTransport.start(m => this.ingestImap(m)); this.imapStarted = true } catch (error) {
      await super.stop(); throw new EmailTransportError('IMAP', 'start', error)
    }
  }

  override async stop(): Promise<void> {
    try { if (this.imapTransport && this.imapStarted) await this.imapTransport.stop() } catch (error) {
      throw new EmailTransportError('IMAP', 'stop', error)
    } finally { this.imapStarted = false; await super.stop() }
  }

  protected parseInbound(_headers: WebhookHeaders, body: Uint8Array): readonly ChannelMessage[] {
    const p = parseJsonBody(body)
    return Object.keys(p).length ? [inboundChannelMessage(this.name, p)] : []
  }

  protected async sendOutbound(message: ChannelMessage): Promise<void> {
    if (!this.smtpTransport) throw new EmailTransportUnavailableError('SMTP')
    if (!this.fromAddress) throw new EmailChannelConfigurationError('fromAddress or smtpUser is required for outbound email')
    const rawTo = message.roomId ?? message.channelUserId
    if (rawTo === undefined) throw new EmailOutboundMessageError('recipient requires roomId or channelUserId')
    const to = outboundHeader(rawTo, 'recipient')
    const subject = outboundHeader(typeof message.metadata.subject === 'string' && message.metadata.subject.trim() ? message.metadata.subject : 'Re:', 'subject')
    const replyTo = message.replyTo === undefined ? undefined : outboundHeader(message.replyTo, 'replyTo')
    const text = message.text.replace(/\r\n?/g, '\n')
    const req: EmailSmtpSendRequest = {
      from: this.fromAddress, host: this.smtpHost, mime: buildPlainTextMime(this.fromAddress, to, subject, text, replyTo),
      port: this.smtpPort, startTls: Boolean(this.smtpUser), subject, text, to,
      ...(this.smtpUser ? { authentication: { username: this.smtpUser, password: this.smtpPassword } } : {}),
    }
    try { await this.smtpTransport.send(req) } catch (error) { throw new EmailTransportError('SMTP', 'send', error) }
  }

  private async ingestImap(message: EmailInboundMessage): Promise<void> {
    let body: Uint8Array
    try { body = new TextEncoder().encode(JSON.stringify(message)) } catch (error) { throw new EmailTransportError('IMAP', 'serialize inbound message', error) }
    const res = await this.handleWebhook({}, body)
    if (res.status >= 400) throw new EmailTransportError('IMAP', `deliver inbound message (${res.status})`, res.body)
  }
}

export { EmailChannel as EmailImapChannel }
export { BunSmtpTransport } from './smtpTransport.js'

export function decodeMimeHeader(value: string): string {
  return value.replace(MIME_WORD, (word, enc: string, data: string) => {
    try { return enc.toUpperCase() === 'B' ? Buffer.from(data, 'base64').toString('utf8') : decodeQP(data.replaceAll('_', ' ')) } catch { return word }
  })
}

export const normalizeEmailText = (value: string, cte = ''): string =>
  decodeContent(value, cte).replace(/\r\n?/g, '\n').replace(/\n{3,}/g, '\n\n').trim()

export function htmlToEmailText(value: string): string {
  const stripped = value
    .replace(/<(script|style)\b[^>]*>[\s\S]*?<\/\1>/gi, '')
    .replace(/<\s*br\s*\/?\s*>/gi, '\n')
    .replace(/<\s*\/\s*(p|div|li|tr|h[1-6])\s*>/gi, '\n')
    .replace(/<[^>]*>/g, '')
  return normalizeEmailText(stripped.replace(/&(#x[\da-f]+|#\d+|[a-z]+);/gi, (ent, body: string) => {
    const low = body.toLowerCase()
    if (low.startsWith('#')) {
      const cp = low.startsWith('#x') ? Number.parseInt(low.slice(2), 16) : Number.parseInt(low.slice(1), 10)
      return Number.isInteger(cp) && cp >= 0 && cp <= 0x10ffff ? String.fromCodePoint(cp) : ent
    }
    return HTML_ENTITIES[low] ?? ent
  }))
}

function inboundChannelMessage(channel: string, p: Readonly<Record<string, unknown>>): ChannelMessage {
  const fromHeader = decodeMimeHeader(firstStr(p, 'from', 'sender'))
  const toHeader = decodeMimeHeader(firstAddr(p.to) || firstAddr(p.recipient))
  const subject = decodeMimeHeader(firstStr(p, 'subject'))
  const plain = normalizeEmailText(firstStr(p, 'text', 'text_plain'), firstStr(p, 'textEncoding', 'text_encoding', 'contentTransferEncoding'))
  const text = plain || htmlToEmailText(decodeContent(firstStr(p, 'html', 'text_html'), firstStr(p, 'htmlEncoding', 'html_encoding')))
  const platformMessageId = firstStr(p, 'messageId', 'message_id', 'id'), replyTo = firstStr(p, 'inReplyTo', 'in_reply_to')
  const rawDate = p.date ?? p.timestamp
  const date = typeof rawDate === 'string' || rawDate instanceof Date ? new Date(rawDate) : undefined
  const timestamp = date && !Number.isNaN(date.valueOf()) ? date : undefined
  const sender = (/<([^<>\r\n]+)>/.exec(fromHeader)?.[1] ?? fromHeader).trim()
  return createChannelMessage({
    channel, direction: MessageDirection.INBOUND, text,
    attachments: Array.isArray(p.attachments) ? p.attachments.filter(isRecord).map(i => ({ ...i })) : [],
    ...(sender ? { channelUserId: sender } : {}), ...(platformMessageId ? { platformMessageId } : {}),
    ...(replyTo ? { replyTo } : {}), ...(timestamp ? { timestamp } : {}),
    metadata: { subject, ...(fromHeader ? { from: fromHeader } : {}), ...(toHeader ? { to: toHeader } : {}) },
  })
}

function checkedConfigHeader(value: string, name: string, required: boolean): string {
  if (HEADER_BREAK.test(value)) throw new EmailChannelConfigurationError(`${name} must not contain line breaks`)
  const t = value.trim()
  if (required && !t) throw new EmailChannelConfigurationError(`${name} must not be empty`)
  return t
}

function outboundHeader(value: string, name: string): string {
  const n = value.trim()
  if (!n || HEADER_BREAK.test(n)) throw new EmailOutboundMessageError(`${name} must be a non-empty single-line value`)
  return n
}

function buildPlainTextMime(from: string, to: string, subject: string, text: string, replyTo: string | undefined): string {
  const enc = (v: string): string => (/^[\x20-\x7e]*$/.test(v) ? v : `=?UTF-8?B?${Buffer.from(v, 'utf8').toString('base64')}?=`)
  const headers = [
    `From: ${enc(from)}`, `To: ${enc(to)}`, `Subject: ${enc(subject)}`,
    ...(replyTo === undefined ? [] : [`In-Reply-To: ${replyTo}`]),
    'MIME-Version: 1.0', 'Content-Type: text/plain; charset=utf-8', 'Content-Transfer-Encoding: base64',
  ]
  return `${headers.join('\r\n')}\r\n\r\n${Buffer.from(text, 'utf8').toString('base64').match(/.{1,76}/g)?.join('\r\n') ?? ''}\r\n`
}

function decodeContent(value: string, encoding: string): string {
  const norm = encoding.trim().toLowerCase()
  if (norm === 'base64') {
    if (!/^[A-Za-z0-9+/\s]*={0,2}$/.test(value)) return value
    try { return Buffer.from(value, 'base64').toString('utf8') } catch { return value }
  }
  return norm === 'quoted-printable' || norm === 'q' ? decodeQP(value) : value
}

function decodeQP(value: string): string {
  const bytes = value.replace(/=\r?\n/g, '').replace(/=([\da-f]{2})/gi, (_, hex: string) => String.fromCharCode(Number.parseInt(hex, 16)))
  try { return Buffer.from(bytes, 'latin1').toString('utf8') } catch { return bytes }
}

const firstStr = (p: Readonly<Record<string, unknown>>, ...names: readonly string[]): string => {
  for (const n of names) if (typeof p[n] === 'string') return p[n]
  return ''
}
const firstAddr = (v: unknown): string => (typeof v === 'string' ? v : Array.isArray(v) ? (v.find((i): i is string => typeof i === 'string') ?? '') : '')
