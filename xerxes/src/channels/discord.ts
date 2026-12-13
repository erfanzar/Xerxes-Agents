// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createPublicKey, verify as ed25519Verify, type KeyObject } from 'node:crypto'

import { scanContextContent } from '../security/promptScanner.js'
import type { InboundHandler } from './base.js'
import type { DiscordApplicationCommand, DiscordApplicationRestPort } from './discordApplications.js'
import { DiscordGatewayTransport, type DiscordGatewayDispatch, type DiscordGatewayPorts } from './discordGateway.js'
import { postJson, providerUrl, type ChannelFetch } from './http.js'
import { recordValue } from './relay.js'
import { chunkText as chunkChannelText } from './textChunking.js'
import { createChannelMessage, MessageDirection, type ChannelAttachment, type ChannelMessage } from './types.js'
import { asBoolean, fetchOpt, idSet, stringOrEmpty, type ChannelStringList } from './webhookRelay.js'
import { webhookHeaderValue } from './webhookSignatures.js'
import { parseJsonBody, WebhookChannel, type WebhookHeaders, type WebhookResponse } from './webhooks.js'

export const DISCORD_MESSAGE_LIMIT = 2_000
const ED25519_SPKI_PREFIX = Buffer.from('302a300506032b6570032100', 'hex')
const CACHE_EVENTS = new Set(['CHANNEL_CREATE', 'CHANNEL_UPDATE', 'THREAD_CREATE', 'THREAD_UPDATE', 'MESSAGE_CREATE', 'INTERACTION_CREATE'])

export class DiscordSignatureError extends Error {
  constructor(message: string) { super(message); this.name = new.target.name }
}

interface CachedChannel { readonly guildId: string; readonly name: string; readonly parentChannelId: string }

export interface DiscordChannelOptions {
  readonly addressNames?: ChannelStringList; readonly allowedChannelIds?: ChannelStringList
  readonly allowedChannelNames?: ChannelStringList; readonly allowedGuildIds?: ChannelStringList
  readonly alwaysReplyInChannels?: boolean | string; readonly apiBaseUrl?: string
  readonly applicationId?: string; readonly applicationRest?: DiscordApplicationRestPort
  readonly botToken?: string; readonly botUserId?: string; readonly deviceName?: string
  readonly fetchImplementation?: ChannelFetch; readonly gatewayPorts?: DiscordGatewayPorts
  readonly ignoreBots?: boolean | string; readonly instanceName?: string
  readonly maxMessageChars?: number | string; readonly messageContentIntent?: boolean | string
  readonly publicKey?: string; readonly registerCommands?: boolean | string
  readonly requireMention?: boolean | string; readonly suppressMentions?: boolean | string
  readonly token?: string; readonly transport?: 'webhook' | 'gateway'
}

/** Discord REST/webhook adapter with an optional, explicitly injected Gateway lifecycle. */
export class DiscordChannel extends WebhookChannel {
  readonly name = 'discord'
  private readonly addressNames: ReadonlySet<string>
  private appCommandsSynced = false
  private applicationId: string
  private readonly applicationRest: DiscordApplicationRestPort | undefined
  private readonly allowedChannelIds: ReadonlySet<string>
  private readonly allowedChannelNames: ReadonlySet<string>
  private readonly allowedGuildIds: ReadonlySet<string>
  private readonly alwaysReplyInChannels: boolean
  private readonly apiBaseUrl: string
  private readonly botToken: string
  private botUserId: string
  private readonly fetchImplementation: ChannelFetch | undefined
  private readonly ignoreBots: boolean
  private readonly instanceName: string
  private readonly maxMessageChars: number
  private readonly publicKey: KeyObject | undefined
  private readonly registerCommands: boolean
  private readonly requireMention: boolean
  private readonly suppressMentions: boolean
  private readonly gatewayChannels = new Map<string, CachedChannel>()
  private readonly gatewayGuildNames = new Map<string, string>()
  private gateway: DiscordGatewayTransport | undefined

  constructor(options: DiscordChannelOptions = {}) {
    super()
    this.botToken = String(options.botToken || options.token || '')
    if (!this.botToken) throw new TypeError('Discord bot token is required')
    const transport = options.transport ?? 'webhook'
    if (transport !== 'webhook' && transport !== 'gateway') throw new TypeError("Discord transport must be 'webhook' or 'gateway'")
    this.addressNames = normalizedNames(options.addressNames)
    this.applicationId = stringOrEmpty(options.applicationId).trim()
    this.applicationRest = options.applicationRest
    this.allowedChannelIds = idSet(options.allowedChannelIds)
    this.allowedChannelNames = normalizedNames(options.allowedChannelNames)
    this.allowedGuildIds = idSet(options.allowedGuildIds)
    this.alwaysReplyInChannels = asBoolean(options.alwaysReplyInChannels, false)
    this.apiBaseUrl = options.apiBaseUrl ?? 'https://discord.com/api/v10/'
    this.botUserId = String(options.botUserId ?? '')
    this.fetchImplementation = options.fetchImplementation
    this.ignoreBots = asBoolean(options.ignoreBots, true)
    this.instanceName = String(options.instanceName || options.deviceName || '').trim()
    this.maxMessageChars = messageLimit(options.maxMessageChars)
    this.publicKey = discordPublicKey(options.publicKey)
    this.registerCommands = asBoolean(options.registerCommands, true)
    this.requireMention = asBoolean(options.requireMention, false)
    this.suppressMentions = asBoolean(options.suppressMentions, true)
    if (transport === 'gateway') {
      if (!options.gatewayPorts) throw new TypeError('Discord gateway transport requires explicit gatewayPorts')
      if (this.registerCommands && !this.applicationRest) throw new TypeError('Discord command registration requires explicit applicationRest')
      this.gateway = new DiscordGatewayTransport({
        botToken: this.botToken, messageContentIntent: asBoolean(options.messageContentIntent, true),
        onDispatch: d => this.routeDispatch(d), ports: options.gatewayPorts,
      })
    }
  }

  get gatewayError(): string { return this.gateway?.state.lastError ?? '' }

  override async start(onInbound: InboundHandler): Promise<void> {
    await super.start(onInbound)
    if (!this.gateway) return
    try { await this.gateway.start() } catch (error) { await super.stop(); throw error }
  }

  override async stop(): Promise<void> {
    try { await this.gateway?.stop() } finally { await super.stop() }
  }

  override async handleWebhook(headers: WebhookHeaders, body: Uint8Array): Promise<WebhookResponse> {
    if (!this.publicKey) {
      throw new DiscordSignatureError('Discord webhook delivery requires the application publicKey for Ed25519 signature verification')
    }
    return verifyEd25519(this.publicKey, headers, body) ? super.handleWebhook(headers, body) : { status: 401, body: 'unauthorized' }
  }

  protected parseInbound(_headers: WebhookHeaders, body: Uint8Array): readonly ChannelMessage[] {
    const p = parseJsonBody(body)
    if (!Object.keys(p).length) return []
    const raw = p.t === 'MESSAGE_CREATE' ? recordValue(p.d) : Object.keys(recordValue(p.message)).length ? recordValue(p.message) : p
    const msg = this.messageFromPayload(raw)
    return msg ? [msg] : []
  }

  async sendTyping(roomId: string | undefined): Promise<void> {
    if (!roomId) return
    await postJson(providerUrl(this.apiBaseUrl, `channels/${roomId}/typing`), {
      body: {}, headers: { Authorization: `Bot ${this.botToken}` }, ...fetchOpt(this.fetchImplementation),
    })
  }

  protected async sendOutbound(message: ChannelMessage): Promise<void> {
    if (!message.roomId) throw new TypeError('Discord outbound messages require roomId')
    const base = message.text || '(no response)'
    const text = this.instanceName ? `[${this.instanceName}]\n${base}` : base
    for (const [i, content] of chunkText(text, this.maxMessageChars).entries()) {
      await postJson(providerUrl(this.apiBaseUrl, `channels/${message.roomId}/messages`), {
        body: {
          content,
          ...(this.suppressMentions ? { allowed_mentions: { parse: [], replied_user: false } } : {}),
          ...(i === 0 && message.replyTo ? { message_reference: { message_id: message.replyTo, fail_if_not_exists: false } } : {}),
        },
        headers: { Authorization: `Bot ${this.botToken}` },
        ...fetchOpt(this.fetchImplementation),
      })
    }
  }

  private async routeDispatch(dispatch: DiscordGatewayDispatch): Promise<void> {
    this.cacheDispatch(dispatch)
    if (dispatch.type === 'READY') {
      const uid = stringOrEmpty(recordValue(dispatch.data.user).id)
      if (uid) this.botUserId = uid
      const appId = stringOrEmpty(recordValue(dispatch.data.application).id) || stringOrEmpty(dispatch.data.application_id)
      if (!this.applicationId && appId) this.applicationId = appId
      const guilds = new Set(Array.isArray(dispatch.data.guilds) ? dispatch.data.guilds.map(g => stringOrEmpty(recordValue(g).id)).filter(Boolean) : [])
      await this.syncCommands(guilds)
    } else if (dispatch.type === 'INTERACTION_CREATE') {
      await this.handleInteraction(dispatch.data)
    } else if (dispatch.type === 'MESSAGE_CREATE') {
      const msg = this.messageFromPayload(dispatch.data)
      if (msg) await this.dispatchInbound(msg)
    }
  }

  private async syncCommands(guildIds: ReadonlySet<string>): Promise<void> {
    if (!this.registerCommands || this.appCommandsSynced) return
    if (!this.applicationRest) throw new TypeError('Discord command registration requires explicit applicationRest')
    if (!this.applicationId) throw new TypeError('Discord command registration requires applicationId or READY.application.id')
    const commands = discordApplicationCommands()
    const targets = this.allowedGuildIds.size ? this.allowedGuildIds : guildIds
    if (targets.size) {
      for (const guildId of targets) await this.applicationRest.replaceGuildCommands({ applicationId: this.applicationId, botToken: this.botToken, commands, guildId })
    } else {
      await this.applicationRest.replaceGlobalCommands({ applicationId: this.applicationId, botToken: this.botToken, commands })
    }
    this.appCommandsSynced = true
  }

  private async handleInteraction(p: Readonly<Record<string, unknown>>): Promise<void> {
    const command = interactionCommand(p)
    if (command === undefined) return
    if (!this.applicationRest) throw new TypeError('Discord interaction acknowledgement requires explicit applicationRest')
    const interactionId = stringOrEmpty(p.id), interactionToken = stringOrEmpty(p.token)
    if (!interactionId || !interactionToken) throw new TypeError('Discord interaction omitted id or token')
    const ch = recordValue(p.channel), channelId = stringOrEmpty(p.channel_id) || stringOrEmpty(ch.id)
    const cached = this.gatewayChannels.get(channelId), guildId = stringOrEmpty(p.guild_id) || cached?.guildId || ''
    const names = this.channelNames({ channel: ch, channel_name: p.channel_name, parent_channel: recordValue(p.parent_channel), thread: recordValue(p.thread), thread_name: p.thread_name }, cached)
    const allowed = this.routingAllows(channelId, names, guildId, true)
    await this.applicationRest.acknowledgeInteraction({
      content: allowed ? 'Queued.' : 'This Xerxes instance is not configured for this channel.',
      ephemeral: true, interactionId, interactionToken,
    })
    if (!allowed) return
    const memberUser = recordValue(recordValue(p.member).user), user = Object.keys(memberUser).length ? memberUser : recordValue(p.user)
    const parentId = stringOrEmpty(ch.parent_id) || stringOrEmpty(p.parent_channel_id) || cached?.parentChannelId || ''
    await this.dispatchInbound(createChannelMessage({
      channel: this.name, channelUserId: stringOrEmpty(user.id), direction: MessageDirection.INBOUND,
      platformMessageId: '', roomId: channelId, text: scanContextContent(command, 'discord:inbound'),
      metadata: {
        guild_id: guildId, guild_name: stringOrEmpty(recordValue(p.guild).name) || stringOrEmpty(p.guild_name) || this.gatewayGuildNames.get(guildId) || '',
        thread_id: parentId ? channelId : '', parent_channel_id: parentId,
        channel_name: stringOrEmpty(ch.name) || stringOrEmpty(p.channel_name) || cached?.name || '',
        chat_type: guildId ? 'group' : 'private', discord_interaction: true, instance_name: this.instanceName,
      },
    }))
  }

  private messageFromPayload(p: Readonly<Record<string, unknown>>): ChannelMessage | undefined {
    const author = recordValue(p.author)
    if (this.ignoreBots && author.bot === true) return undefined
    const channelId = stringOrEmpty(p.channel_id), cached = this.gatewayChannels.get(channelId)
    const guildId = stringOrEmpty(p.guild_id) || cached?.guildId || ''
    const names = this.channelNames(p, cached), content = stringOrEmpty(p.content)
    const mentioned = Boolean(this.botUserId) && ((Array.isArray(p.mentions) && p.mentions.some(i => stringOrEmpty(recordValue(i).id) === this.botUserId))
      || content.includes(`<@${this.botUserId}>`) || content.includes(`<@!${this.botUserId}>`))
    if (!this.routingAllows(channelId, names, guildId, mentioned)) return undefined
    const attachments: readonly ChannelAttachment[] = Array.isArray(p.attachments)
      ? p.attachments.flatMap(i => { const a = recordValue(i); return Object.keys(a).length ? [{ id: stringOrEmpty(a.id), filename: stringOrEmpty(a.filename), url: stringOrEmpty(a.url), content_type: stringOrEmpty(a.content_type), size: a.size ?? 0, width: a.width ?? null, height: a.height ?? null }] : [] })
      : []
    const stripped = this.botUserId ? content.replace(new RegExp(`^<@!?${this.botUserId.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}>\\s*`), '').trim() : content
    const addressed = stripAddress(stripped, this.addressNames)
    if (addressed === undefined) return undefined
    const urls = attachments.map(a => a.url).filter((u): u is string => typeof u === 'string' && Boolean(u))
    const text = addressed.trim() || (urls.length ? `Attachments:\n${urls.join('\n')}` : attachments.length ? 'Attachments received.' : '')
    if (!text) return undefined
    return createChannelMessage({
      channel: this.name, text: scanContextContent(text, 'discord:inbound'), direction: MessageDirection.INBOUND,
      channelUserId: stringOrEmpty(author.id), roomId: channelId, platformMessageId: stringOrEmpty(p.id), attachments,
      metadata: {
        guild_id: guildId, guild_name: stringOrEmpty(p.guild_name) || this.gatewayGuildNames.get(guildId) || '',
        thread_id: stringOrEmpty(p.thread_id) || (cached?.parentChannelId ? channelId : ''),
        parent_channel_id: stringOrEmpty(p.parent_channel_id) || cached?.parentChannelId || '',
        channel_name: [...names][0] ?? '', instance_name: this.instanceName, chat_type: guildId ? 'group' : 'private',
        author_username: stringOrEmpty(author.username),
        author_display_name: stringOrEmpty(recordValue(p.member).nick) || stringOrEmpty(author.global_name) || stringOrEmpty(author.username),
      },
    })
  }

  private cacheDispatch({ type, data: p }: DiscordGatewayDispatch): void {
    const cacheList = (val: unknown, gid: string): void => { if (Array.isArray(val)) for (const i of val) this.cacheChannel(recordValue(i), gid) }
    if (type === 'GUILD_CREATE' || type === 'GUILD_UPDATE') {
      const gid = stringOrEmpty(p.id), gname = stringOrEmpty(p.name)
      if (gid && gname) this.gatewayGuildNames.set(gid, gname)
      cacheList(p.channels, gid); cacheList(p.threads, gid)
    } else if (type === 'GUILD_DELETE') {
      const gid = stringOrEmpty(p.id)
      if (!gid) return
      this.gatewayGuildNames.delete(gid)
      for (const [cid, ch] of this.gatewayChannels) if (ch.guildId === gid) this.gatewayChannels.delete(cid)
    } else if (type === 'THREAD_LIST_SYNC') {
      const gid = stringOrEmpty(p.guild_id); cacheList(p.channels, gid); cacheList(p.threads, gid)
    } else if (type === 'CHANNEL_DELETE' || type === 'THREAD_DELETE') {
      const cid = stringOrEmpty(p.id); if (cid) this.gatewayChannels.delete(cid)
    } else if (CACHE_EVENTS.has(type)) {
      this.cacheChannel(p)
      const ch = recordValue(p.channel); if (Object.keys(ch).length) this.cacheChannel(ch, stringOrEmpty(p.guild_id))
      const guild = recordValue(p.guild), gid = stringOrEmpty(p.guild_id) || stringOrEmpty(guild.id), gname = stringOrEmpty(p.guild_name) || stringOrEmpty(guild.name)
      if (gid && gname) this.gatewayGuildNames.set(gid, gname)
    }
  }

  private cacheChannel(p: Readonly<Record<string, unknown>>, fallbackGuildId = ''): void {
    const cid = stringOrEmpty(p.channel_id) || stringOrEmpty(p.id)
    if (!cid) return
    const cur = this.gatewayChannels.get(cid)
    this.gatewayChannels.set(cid, {
      guildId: stringOrEmpty(p.guild_id) || fallbackGuildId || cur?.guildId || '',
      name: stringOrEmpty(p.channel_name) || stringOrEmpty(p.name) || cur?.name || '',
      parentChannelId: stringOrEmpty(p.parent_channel_id) || stringOrEmpty(p.parent_id) || cur?.parentChannelId || '',
    })
  }

  private channelNames(p: Readonly<Record<string, unknown>>, cached: CachedChannel | undefined): ReadonlySet<string> {
    const names = new Set([p.channel_name, p.thread_name, recordValue(p.channel).name, recordValue(p.thread).name, recordValue(p.parent_channel).name].map(normName).filter(Boolean))
    if (cached?.name) names.add(normName(cached.name))
    const parent = this.gatewayChannels.get(stringOrEmpty(p.parent_channel_id) || stringOrEmpty(recordValue(p.channel).parent_id) || cached?.parentChannelId || '')
    if (parent?.name) names.add(normName(parent.name))
    return names
  }

  private routingAllows(channelId: string, names: ReadonlySet<string>, guildId: string, mentioned: boolean): boolean {
    if (this.allowedGuildIds.size && guildId && !this.allowedGuildIds.has(guildId)) return false
    if (this.allowedChannelIds.size && !this.allowedChannelIds.has(channelId)) return false
    const nameMatch = [...names].some(n => this.allowedChannelNames.has(n))
    if (this.allowedChannelNames.size && !nameMatch) return false
    if (!guildId || this.alwaysReplyInChannels || this.allowedChannelIds.has(channelId) || nameMatch) return true
    return !this.requireMention || mentioned
  }
}

export function chunkText(text: string, limit = DISCORD_MESSAGE_LIMIT): string[] {
  if (!Number.isInteger(limit) || limit < 1 || limit > DISCORD_MESSAGE_LIMIT) {
    throw new RangeError(`Discord message limit must be between 1 and ${DISCORD_MESSAGE_LIMIT}`)
  }
  return chunkChannelText(text, limit)
}

export const discordApplicationCommands = (): readonly DiscordApplicationCommand[] => [
  { name: 'ask', description: 'Ask Xerxes to do something in this channel.', type: 1, options: [{ name: 'prompt', description: 'Prompt to send to Xerxes.', required: true, type: 3 }] },
  { name: 'skills', description: 'List available Xerxes skills.', type: 1 },
  { name: 'skill', description: 'Run a Xerxes skill.', type: 1, options: [{ name: 'name', description: 'Skill name, optionally with :subcommand.', required: true, type: 3 }, { name: 'prompt', description: 'Optional task for the skill.', type: 3 }] },
  { name: 'status', description: 'Show Xerxes runtime status.', type: 1 },
]

export function verifyDiscordSignature(publicKey: string, headers: WebhookHeaders, body: Uint8Array): boolean {
  const hex = publicKey.trim()
  if (!/^[0-9a-fA-F]{64}$/.test(hex)) return false
  const key = discordPublicKey(hex)
  return key !== undefined && verifyEd25519(key, headers, body)
}

function discordPublicKey(publicKey: string | undefined): KeyObject | undefined {
  const hex = publicKey?.trim() ?? ''
  if (!hex) return undefined
  if (!/^[0-9a-fA-F]{64}$/.test(hex)) throw new TypeError('Discord publicKey must be the 32-byte application public key in hexadecimal')
  return createPublicKey({ key: Buffer.concat([ED25519_SPKI_PREFIX, Buffer.from(hex, 'hex')]), format: 'der', type: 'spki' })
}

function verifyEd25519(publicKey: KeyObject, headers: WebhookHeaders, body: Uint8Array): boolean {
  const sig = webhookHeaderValue(headers, 'x-signature-ed25519') ?? '', ts = webhookHeaderValue(headers, 'x-signature-timestamp') ?? ''
  if (!/^[0-9a-fA-F]{128}$/.test(sig) || !ts) return false
  return ed25519Verify(null, Buffer.concat([Buffer.from(ts, 'utf8'), Buffer.from(body)]), publicKey, Buffer.from(sig, 'hex'))
}

function interactionCommand(p: Readonly<Record<string, unknown>>): string | undefined {
  if (p.type !== 2) return undefined
  const data = recordValue(p.data), name = stringOrEmpty(data.name).trim()
  const opt = (k: string): string | undefined =>
    Array.isArray(data.options) ? data.options.map(recordValue).find(o => stringOrEmpty(o.name) === k && typeof o.value === 'string')?.value as string | undefined : undefined
  if (name === 'ask') return opt('prompt')
  if (name === 'skills' || name === 'status') return `/${name}`
  if (name !== 'skill') return undefined
  const skill = opt('name')?.trim(), prompt = opt('prompt')?.trim()
  return skill ? (prompt ? `/skill ${skill} ${prompt}` : `/skill ${skill}`) : undefined
}

const normName = (v: unknown): string => String(v ?? '').trim().replace(/^#/, '').toLowerCase()
const normalizedNames = (v: ChannelStringList): ReadonlySet<string> => new Set([...idSet(v)].map(normName).filter(Boolean))

function messageLimit(value: number | string | undefined): number {
  if (value === undefined || value === '') return DISCORD_MESSAGE_LIMIT
  const parsed = Number(value)
  if (!Number.isInteger(parsed)) throw new TypeError('Discord maxMessageChars must be an integer')
  return Math.max(1, Math.min(parsed, DISCORD_MESSAGE_LIMIT))
}

function stripAddress(text: string, addresses: ReadonlySet<string>): string | undefined {
  if (!addresses.size) return text
  const trimmed = text.trim(), lower = trimmed.toLowerCase()
  for (const addr of addresses) {
    for (const pfx of [addr, `@${addr}`, `/${addr}`]) {
      if (lower === pfx) return ''
      if (lower.startsWith(pfx) && ' :,-'.includes(lower.slice(pfx.length, pfx.length + 1))) {
        return trimmed.slice(pfx.length).replace(/^[ :,\-]+/, '')
      }
    }
  }
  return undefined
}
