// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Channel, InboundHandler } from './base.js'
import { BlueBubblesChannel } from './blueBubbles.js'
import { DingTalkChannel } from './dingtalk.js'
import { DiscordChannel } from './discord.js'
import type { DiscordApplicationRestPort } from './discordApplications.js'
import type { DiscordGatewayPorts } from './discordGateway.js'
import { EmailChannel } from './emailImap.js'
import { FeishuChannel } from './feishu.js'
import { GenericWebhookChannel } from './genericWebhook.js'
import { HomeAssistantChannel } from './homeAssistant.js'
import { ChannelManager, ChannelNotConfiguredError, type ManagedChannelStatus } from './manager.js'
import { MatrixChannel } from './matrix.js'
import { MattermostChannel } from './mattermost.js'
import { SignalChannel } from './signal.js'
import { SlackChannel } from './slack.js'
import { TelegramChannel } from './telegram.js'
import { TelegramPollingLoop, type TelegramPollingChannel } from './telegramPolling.js'
import { TwilioSmsChannel } from './twilioSms.js'
import type { ChannelMessage } from './types.js'
import { errMsg, isRecord } from './webhookRelay.js'
import { WeComChannel } from './wecom.js'
import { WhatsAppChannel } from './whatsApp.js'

export type ChannelSettings = Readonly<Record<string, unknown>>
export interface ConfiguredChannelSpec { readonly enabled?: boolean; readonly settings?: ChannelSettings; readonly type?: string }
export type ConfiguredChannelSpecs = Readonly<Record<string, ConfiguredChannelSpec | ChannelSettings>>
export type ConfiguredChannelFactory = (type: string, name: string, settings: ChannelSettings) => Channel
export interface ConfiguredChannelTransportPorts {
  readonly discordApplicationRest?: DiscordApplicationRestPort
  readonly discordGatewayPorts?: DiscordGatewayPorts
}
export interface ConfiguredChannelManagerOptions extends ConfiguredChannelTransportPorts {
  readonly channels: ConfiguredChannelSpecs
  readonly factory?: ConfiguredChannelFactory
  readonly onInbound?: InboundHandler
}

interface LoadedChannel {
  channel: Channel | undefined; enabled: boolean; error: string | undefined
  readonly name: string; readonly settings: ChannelSettings; readonly type: string
}

export class ChannelConfigurationError extends Error {
  readonly channel: string
  constructor(channel: string, message: string) {
    super(`channel ${JSON.stringify(channel)} is misconfigured: ${message}`); this.name = new.target.name; this.channel = channel
  }
}

/** Channel manager constructed from resolved daemon configuration. */
export class ConfiguredChannelManager extends ChannelManager {
  private readonly factory: ConfiguredChannelFactory
  private readonly loaded = new Map<string, LoadedChannel>()
  private readonly polling = new Map<string, TelegramPollingLoop>()

  constructor(options: ConfiguredChannelManagerOptions) {
    super({ ...(options.onInbound === undefined ? {} : { onInbound: options.onInbound }) })
    const ports: ConfiguredChannelTransportPorts = {
      ...(options.discordApplicationRest === undefined ? {} : { discordApplicationRest: options.discordApplicationRest }),
      ...(options.discordGatewayPorts === undefined ? {} : { discordGatewayPorts: options.discordGatewayPorts }),
    }
    this.factory = options.factory ?? ((type, name, settings) => createConfiguredChannel(type, name, settings, ports))
    for (const [configuredName, raw] of Object.entries(options.channels)) {
      const name = configuredName.trim()
      if (!name) continue
      const rec = raw as Record<string, unknown>
      const loaded: LoadedChannel = {
        name, type: (typeof rec.type === 'string' ? rec.type : name).trim().toLowerCase(),
        enabled: rec.enabled === true, settings: isRecord(rec.settings) ? rec.settings : {},
        channel: undefined, error: undefined,
      }
      this.loaded.set(name, loaded)
      this.materialize(loaded)
    }
  }

  override get hasConfiguredChannels(): boolean { return this.loaded.size > 0 }
  override list(): readonly ManagedChannelStatus[] {
    return [...this.loaded.values()].sort((a, b) => a.name.localeCompare(b.name)).map(l => this.loadedStatus(l))
  }
  override status(name: string): ManagedChannelStatus | undefined {
    const l = this.loaded.get(name.trim()); return l ? this.loadedStatus(l) : undefined
  }

  override async enable(name: string): Promise<ManagedChannelStatus> {
    const loaded = this.requireLoaded(name)
    loaded.enabled = true; this.materialize(loaded)
    if (!loaded.channel) throw new ChannelConfigurationError(loaded.name, loaded.error ?? 'no channel adapter was constructed')
    await super.enable(loaded.name)
    await this.startPolling(loaded)
    return this.loadedStatus(loaded)
  }

  override async disable(name: string): Promise<ManagedChannelStatus> {
    const loaded = this.requireLoaded(name)
    loaded.enabled = false
    await this.stopPolling(loaded.name)
    if (loaded.channel) await super.disable(loaded.name)
    return this.loadedStatus(loaded)
  }

  async startConfigured(): Promise<readonly ManagedChannelStatus[]> {
    for (const loaded of this.loaded.values()) {
      if (!loaded.enabled) continue
      this.materialize(loaded)
      if (!loaded.channel) continue
      try { await super.enable(loaded.name); await this.startPolling(loaded) } catch { /* retained by registry */ }
    }
    return this.list()
  }

  hasWebhookChannels(): boolean {
    return [...this.loaded.values()].some(l => l.channel !== undefined && 'handleWebhook' in l.channel && typeof l.channel.handleWebhook === 'function')
  }

  override async stopAll(): Promise<void> {
    await Promise.all([...this.polling.keys()].map(name => this.stopPolling(name)))
    await super.stopAll()
  }

  private loadedStatus(l: LoadedChannel): ManagedChannelStatus {
    const cur = l.channel ? super.status(l.name) : undefined
    const lastError = l.error ?? cur?.lastError
    return {
      name: l.name, adapterName: l.type, enabled: cur?.enabled ?? false,
      ...(cur?.lastOperation === undefined ? {} : { lastOperation: cur.lastOperation }),
      ...(lastError === undefined ? {} : { lastError }),
    }
  }

  private materialize(loaded: LoadedChannel): void {
    if (loaded.channel) return
    try {
      const ch = wrapChannelName(loaded.name, this.factory(loaded.type, loaded.name, loaded.settings))
      this.register(loaded.name, ch)
      loaded.channel = ch; loaded.error = undefined
    } catch (error) { loaded.error = errMsg(error) }
  }

  private requireLoaded(name: string): LoadedChannel {
    const norm = name.trim(), loaded = this.loaded.get(norm)
    if (!loaded) throw new ChannelNotConfiguredError(norm || name)
    return loaded
  }

  private async startPolling(loaded: LoadedChannel): Promise<void> {
    if (loaded.type !== 'telegram' || this.polling.has(loaded.name)) return
    const transport = optStr(loaded.settings, 'transport')?.toLowerCase() ?? 'auto'
    if (transport !== 'polling' && !(transport === 'auto' && !optStr(loaded.settings, 'webhook_url', 'webhookUrl'))) return
    const ch = loaded.channel
    if (!ch || !('getUpdates' in ch) || typeof ch.getUpdates !== 'function' || !('handleWebhook' in ch) || typeof ch.handleWebhook !== 'function') {
      loaded.error = 'Telegram adapter does not support Bot API polling'; return
    }
    try {
      if ('deleteWebhook' in ch && typeof ch.deleteWebhook === 'function') await (ch as { deleteWebhook(): Promise<unknown> }).deleteWebhook()
      this.polling.set(loaded.name, new TelegramPollingLoop({
        channel: ch as Channel & TelegramPollingChannel,
        timeout: parseIntSetting(loaded.settings.polling_timeout, 30, true),
        retryDelay: parseIntSetting(loaded.settings.polling_retry_delay, 2_000, true),
        onError: err => { loaded.error = `Telegram polling: ${errMsg(err)}` },
      }))
    } catch (error) { loaded.error = `Telegram polling: ${errMsg(error)}` }
  }

  private async stopPolling(name: string): Promise<void> {
    const loop = this.polling.get(name)
    if (!loop) return
    this.polling.delete(name)
    await loop.stop()
  }
}

type BuildCtx = { readonly name: string; readonly ports: ConfiguredChannelTransportPorts }
type FieldKind = 'bool' | 'list' | 'opt' | 'port' | 'raw' | 'req' | 'reqNumOrStr' | 'strRec'
interface ChannelSpec {
  readonly build: (opts: Record<string, unknown>, ctx: BuildCtx) => Channel
  readonly fields: readonly (readonly [FieldKind, ...(readonly string[])])[]
}

const ctor = <T>(C: new (opts: T) => Channel) => (opts: Record<string, unknown>): Channel => new C(opts as T)

const CHANNEL_SPECS: Readonly<Record<string, ChannelSpec>> = {
  telegram: {
    build: ctor(TelegramChannel),
    fields: [
      ['req', 'token'], ['list', 'allowed_user_ids', 'allowed_usernames'],
      ['raw', 'bot_username', 'max_payload_bytes', 'webhook_secret_token', 'webhook_url'],
      ['bool', 'accept_edited_messages', 'require_allowed_sender'],
    ],
  },
  discord: {
    build: (opts, { ports }) => new DiscordChannel({
      ...opts,
      ...(ports.discordApplicationRest === undefined ? {} : { applicationRest: ports.discordApplicationRest }),
      ...(ports.discordGatewayPorts === undefined ? {} : { gatewayPorts: ports.discordGatewayPorts }),
    } as ConstructorParameters<typeof DiscordChannel>[0]),
    fields: [
      ['req', 'bot_token|botToken|token'],
      ['raw', 'application_id', 'bot_user_id', 'device_name', 'instance_name', 'max_message_chars', 'public_key', 'transport'],
      ['list', 'address_names', 'allowed_channel_ids', 'allowed_channel_names', 'allowed_guild_ids'],
      ['bool', 'always_reply_in_channels', 'ignore_bots', 'message_content_intent', 'register_commands', 'require_mention', 'suppress_mentions'],
    ],
  },
  slack: { build: ctor(SlackChannel), fields: [['opt', 'bot_token', 'signing_secret', 'install_id'], ['bool', 'require_signature']] },
  whatsapp: { build: ctor(WhatsAppChannel), fields: [['req', 'access_token', 'phone_number_id'], ['opt', 'app_secret', 'api_base_url', 'api_version']] },
  matrix: { build: ctor(MatrixChannel), fields: [['req', 'access_token', 'homeserver_url']] },
  signal: { build: ctor(SignalChannel), fields: [['req', 'rest_base_url', 'sender_number']] },
  dingtalk: { build: ctor(DingTalkChannel), fields: [['req', 'webhook_url']] },
  feishu: { build: ctor(FeishuChannel), fields: [['opt', 'tenant_access_token', 'api_base_url']] },
  wecom: { build: ctor(WeComChannel), fields: [['reqNumOrStr', 'agent_id'], ['opt', 'access_token', 'api_base_url']] },
  mattermost: { build: ctor(MattermostChannel), fields: [['req', 'base_url', 'bot_token']] },
  sms: { build: ctor(TwilioSmsChannel), fields: [['req', 'account_sid', 'auth_token', 'from_number'], ['opt', 'api_base_url', 'webhook_url']] },
  bluebubbles: { build: ctor(BlueBubblesChannel), fields: [['req', 'password', 'server_url']] },
  home_assistant: { build: ctor(HomeAssistantChannel), fields: [['req', 'access_token', 'base_url'], ['opt', 'notification_title']] },
  email: { build: ctor(EmailChannel), fields: [['opt', 'from_address', 'smtp_host', 'smtp_password', 'smtp_user'], ['port', 'smtp_port'], ['bool', 'require_imap_transport']] },
  generic_webhook: {
    build: (opts, { name }) => new GenericWebhookChannel({ name, ...opts } as ConstructorParameters<typeof GenericWebhookChannel>[0]),
    fields: [['opt', 'outbound_url'], ['strRec', 'outbound_headers']],
  },
}

const ALIASES: Readonly<Record<string, string>> = { twilio_sms: 'sms', email_imap: 'email', webhook: 'generic_webhook' }

/** Build a concrete adapter from a resolved channel settings object. */
export function createConfiguredChannel(type: string, name: string, settings: ChannelSettings, ports: ConfiguredChannelTransportPorts = {}): Channel {
  const spec = CHANNEL_SPECS[ALIASES[type] ?? type]
  if (!spec) throw new Error(`unsupported Bun channel type ${JSON.stringify(type)}`)
  const opts: Record<string, unknown> = {}
  for (const [kind, ...entries] of spec.fields) {
    for (const entry of entries) {
      const aliases = entry.includes('|') ? entry.split('|') : keyPair(entry)
      const primary = aliases[0]!, out = toCamel(primary), val = firstVal(settings, aliases)
      if (kind === 'req') {
        const s = typeof val === 'string' && val.trim() ? val.trim() : undefined
        if (!s) throw new Error(`missing required setting ${primary} for ${type}`)
        opts[out] = s
      } else if (kind === 'reqNumOrStr') {
        if (typeof val === 'number' && Number.isFinite(val)) opts[out] = val
        else if (typeof val === 'string' && val.trim()) opts[out] = val.trim()
        else throw new Error(`missing required setting ${primary} for ${type}`)
      } else if (kind === 'opt') { if (typeof val === 'string' && val.trim()) opts[out] = val.trim() }
      else if (kind === 'raw') { if (val !== undefined) opts[out] = val }
      else if (kind === 'bool') {
        const b = typeof val === 'boolean' ? val : typeof val === 'string' ? (val.toLowerCase() === 'true' ? true : val.toLowerCase() === 'false' ? false : undefined) : undefined
        if (b !== undefined) opts[out] = b
      } else if (kind === 'list') {
        if (typeof val === 'string' || (Array.isArray(val) && val.every(v => typeof v === 'string'))) opts[out] = val
      } else if (kind === 'port') {
        const p = parseIntSetting(val, Number.NaN, false)
        if (Number.isSafeInteger(p)) opts[out] = p
      } else if (kind === 'strRec' && isRecord(val)) {
        opts[out] = Object.fromEntries(Object.entries(val).filter((e): e is [string, string] => typeof e[1] === 'string'))
      }
    }
  }
  return spec.build(opts, { name, ports })
}

const toCamel = (s: string): string => s.replace(/_([a-z])/g, (_, ch: string) => ch.toUpperCase())
const keyPair = (s: string): readonly string[] => { const c = toCamel(s); return c === s ? [s] : [s, c] }
const firstVal = (s: ChannelSettings, keys: readonly string[]): unknown => { for (const k of keys) if (k in s) return s[k]; return undefined }
const optStr = (s: ChannelSettings, ...keys: readonly string[]): string | undefined => { const v = firstVal(s, keys); return typeof v === 'string' && v.trim() ? v.trim() : undefined }
function parseIntSetting(v: unknown, fallback: number, nonNeg: boolean): number {
  const n = typeof v === 'number' ? v : typeof v === 'string' && /^\d+$/.test(v) ? Number.parseInt(v, 10) : Number.NaN
  return Number.isSafeInteger(n) && (!nonNeg || n >= 0) ? n : fallback
}
function wrapChannelName(name: string, target: Channel): Channel {
  return new Proxy(target, {
    get(ch, prop, receiver) {
      if (prop === 'name') return name
      if (prop === 'start') return async (onInbound: InboundHandler) => ch.start(m => onInbound({ ...m, channel: name }))
      if (prop === 'send') return async (m: ChannelMessage) => ch.send({ ...m, channel: ch.name })
      const val = Reflect.get(ch, prop, receiver)
      return typeof val === 'function' ? val.bind(ch) : val
    },
  })
}
