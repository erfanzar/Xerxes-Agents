// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { scanContextContent } from '../security/promptScanner.js'
import type { InboundHandler } from './base.js'
import { postJson, providerUrl, type ChannelFetch } from './http.js'
import { recordValue } from './relay.js'
import { chunkText } from './textChunking.js'
import { createChannelMessage, MessageDirection, type ChannelMessage } from './types.js'
import { asBoolean, fetchOpt, idSet, isRecord, positiveInteger, redactOutboundText, stringOrEmpty, type ChannelStringList } from './webhookRelay.js'
import { constantTimeEqualStrings, webhookHeaderValue } from './webhookSignatures.js'
import { parseJsonBody, WebhookChannel, type WebhookAcceptance, type WebhookHeaders, type WebhookResponse } from './webhooks.js'

export const TELEGRAM_MESSAGE_LIMIT = 4_096

export interface TelegramChannelOptions {
  readonly acceptEditedMessages?: boolean; readonly allowedUserIds?: ChannelStringList
  readonly allowedUsernames?: ChannelStringList; readonly apiBaseUrl?: string
  readonly botUsername?: string; readonly fetchImplementation?: ChannelFetch
  readonly maxPayloadBytes?: number; readonly requireAllowedSender?: boolean | string
  readonly token: string; readonly webhookSecretToken?: string; readonly webhookUrl?: string
}

export interface TelegramUpdatesOptions { readonly offset?: number; readonly signal?: AbortSignal; readonly timeout?: number }

/** Telegram Bot API webhook adapter with optional long-poll helpers. */
export class TelegramChannel extends WebhookChannel {
  readonly name = 'telegram'
  readonly maxWebhookBodyBytes: number

  private readonly acceptEditedMessages: boolean
  private readonly allowedUserIds: ReadonlySet<string>
  private readonly allowedUsernames: ReadonlySet<string>
  private readonly apiBaseUrl: string
  private readonly botUsername: string
  private readonly fetchImplementation: ChannelFetch | undefined
  private readonly requireAllowedSender: boolean
  private readonly token: string
  private readonly webhookSecretToken: string
  private readonly webhookUrl: string

  constructor(options: TelegramChannelOptions) {
    super()
    if (!options.token) throw new TypeError('Telegram bot token must not be empty')
    this.token = options.token
    this.apiBaseUrl = options.apiBaseUrl ?? 'https://api.telegram.org/'
    this.fetchImplementation = options.fetchImplementation
    this.acceptEditedMessages = options.acceptEditedMessages ?? false
    this.allowedUserIds = idSet(options.allowedUserIds)
    this.allowedUsernames = new Set([...idSet(options.allowedUsernames)].map(normUser).filter(Boolean))
    this.botUsername = normUser(options.botUsername ?? '')
    this.maxWebhookBodyBytes = positiveInteger(options.maxPayloadBytes ?? 256 * 1024, 'Telegram maxPayloadBytes')
    this.requireAllowedSender = asBoolean(options.requireAllowedSender, false)
    this.webhookSecretToken = options.webhookSecretToken?.trim() ?? ''
    this.webhookUrl = options.webhookUrl?.trim() ?? ''
    if (this.webhookUrl && !this.webhookSecretToken) {
      throw new TypeError('Telegram webhookUrl requires webhookSecretToken so forged updates cannot reach agent sessions')
    }
  }

  override async start(onInbound: InboundHandler): Promise<void> {
    await super.start(onInbound)
    if (!this.webhookUrl) return
    try { await this.setWebhook(this.webhookUrl) } catch (error) { await super.stop(); throw error }
  }

  override async handleWebhook(headers: WebhookHeaders, body: Uint8Array): Promise<WebhookResponse> {
    if (body.byteLength > this.maxWebhookBodyBytes) return { status: 413, body: 'payload too large' }
    if (this.webhookSecretToken && !constantTimeEqualStrings(webhookHeaderValue(headers, 'x-telegram-bot-api-secret-token') ?? '', this.webhookSecretToken)) {
      return { status: 401, body: 'unauthorized' }
    }
    return super.handleWebhook(headers, body)
  }

  async ingestPolledUpdate(body: Uint8Array): Promise<WebhookAcceptance> {
    return body.byteLength > this.maxWebhookBodyBytes ? { status: 413, body: 'payload too large' } : this.acceptWebhook({}, body)
  }

  async getUpdates(options: TelegramUpdatesOptions = {}): Promise<Readonly<Record<string, unknown>>> {
    const timeout = options.timeout ?? 30
    if (!Number.isInteger(timeout) || timeout < 0) throw new RangeError('Telegram getUpdates timeout must be a non-negative integer')
    return recordValue(await this.request('getUpdates', {
      timeout, allowed_updates: this.acceptEditedMessages ? ['message', 'edited_message'] : ['message'],
      ...(options.offset === undefined ? {} : { offset: options.offset }),
    }, options.signal))
  }

  async sendText(chatId: string, text: string, replyTo?: string): Promise<Readonly<Record<string, unknown>>> {
    if (!chatId) throw new TypeError('Telegram chat id must not be empty')
    let first: Readonly<Record<string, unknown>> = {}
    for (const [i, chunk] of chunkText(sanitizeTelegramOutbound(text), TELEGRAM_MESSAGE_LIMIT).entries()) {
      const res = recordValue(await this.request('sendMessage', { chat_id: chatId, text: chunk, ...(replyTo && i === 0 ? { reply_to_message_id: replyTo } : {}) }))
      if (i === 0) first = res
    }
    return first
  }

  async editText(chatId: string, messageId: string, text: string): Promise<Readonly<Record<string, unknown>>> {
    if (!chatId || !messageId) throw new TypeError('Telegram editText requires chatId and messageId')
    return recordValue(await this.request('editMessageText', { chat_id: chatId, message_id: messageId, text: sanitizeTelegramOutbound(text) }))
  }

  async sendTyping(chatId: string | undefined): Promise<void> {
    const target = chatId?.trim()
    if (target) await this.request('sendChatAction', { chat_id: target, action: 'typing' })
  }

  async setWebhook(webhookUrl: string): Promise<Readonly<Record<string, unknown>>> {
    const url = webhookUrl.trim()
    if (!url) throw new TypeError('Telegram webhook URL must not be empty')
    return recordValue(await this.request('setWebhook', { url, ...(this.webhookSecretToken ? { secret_token: this.webhookSecretToken } : {}) }))
  }

  async deleteWebhook(): Promise<Readonly<Record<string, unknown>>> { return recordValue(await this.request('deleteWebhook', {})) }

  protected parseInbound(_headers: WebhookHeaders, body: Uint8Array): readonly ChannelMessage[] {
    const update = parseJsonBody(body), message = recordValue(update.message)
    const env = Object.keys(message).length ? message : (this.acceptEditedMessages ? recordValue(update.edited_message) : {})
    if (!Object.keys(env).length) return []
    const sender = recordValue(env.from), chat = recordValue(env.chat)
    const rawText = stringOrEmpty(env.text) || stringOrEmpty(env.caption)
    const userId = stringOrEmpty(sender.id), username = stringOrEmpty(sender.username), chatType = stringOrEmpty(chat.type)
    if (!this.senderAllowed(userId, username) || this.groupNotAddressed(rawText, chatType)) return []
    return [createChannelMessage({
      channel: this.name, text: scanContextContent(this.rewriteBotCommand(rawText), 'telegram:inbound'),
      direction: MessageDirection.INBOUND, channelUserId: userId, roomId: stringOrEmpty(chat.id), platformMessageId: stringOrEmpty(env.message_id),
      metadata: {
        username, first_name: stringOrEmpty(sender.first_name), last_name: stringOrEmpty(sender.last_name),
        chat_type: chatType, chat_title: stringOrEmpty(chat.title), thread_id: stringOrEmpty(env.message_thread_id),
        ...(env === message ? {} : { edit_date: stringOrEmpty(env.edit_date) }),
      },
    })]
  }

  protected override deliveryKey(message: ChannelMessage): string | undefined {
    const key = super.deliveryKey(message), editDate = typeof message.metadata.edit_date === 'string' ? message.metadata.edit_date : ''
    return key !== undefined && editDate ? `${key} edit:${editDate}` : key
  }

  protected async sendOutbound(message: ChannelMessage): Promise<void> {
    const chatId = message.roomId ?? message.channelUserId
    if (!chatId) throw new TypeError('Telegram outbound messages require roomId or channelUserId')
    await this.sendText(chatId, sanitizeTelegramOutbound(message.text), message.replyTo)
  }

  private senderAllowed(userId: string, username: string): boolean {
    if (!this.requireAllowedSender) return true
    return (this.allowedUserIds.size > 0 || this.allowedUsernames.size > 0)
      && (this.allowedUserIds.has(userId) || this.allowedUsernames.has(normUser(username)))
  }

  private groupNotAddressed(text: string, chatType: string): boolean {
    const t = chatType.toLowerCase()
    if ((t !== 'group' && t !== 'supergroup') || !this.botUsername) return false
    const norm = text.trim().toLowerCase(), bot = this.botUsername
    if (!norm) return true
    if (norm.includes(`@${bot}`) || norm.startsWith(`/${bot}`) || norm.startsWith(`/xerxes@${bot}`)) return false
    return !(norm === '/xerxes' || norm.startsWith('/xerxes '))
  }

  private rewriteBotCommand(text: string): string {
    if (!this.botUsername) return text
    const m = /^\s*\/(\S+)(?:\s+([\s\S]*))?$/.exec(text)
    return m?.[1]?.toLowerCase().replace(/@.*$/, '') === this.botUsername ? (`/ask ${m[2] ?? ''}`).trimEnd() : text
  }

  private async request(method: string, body: unknown, signal?: AbortSignal): Promise<unknown> {
    const res = await postJson(providerUrl(this.apiBaseUrl, `bot${this.token}/${method}`), {
      body, ...fetchOpt(this.fetchImplementation), ...(signal ? { signal } : {}),
    })
    if (isRecord(res) && res.ok === false) {
      throw new Error(`Telegram API ${method} failed${typeof res.description === 'string' ? `: ${res.description}` : ''}`)
    }
    return res
  }
}

export const sanitizeTelegramOutbound = (text: string): string => redactOutboundText(text)
const normUser = (v: string): string => v.trim().replace(/^@/, '').toLowerCase()
