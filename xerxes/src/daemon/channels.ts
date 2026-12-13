// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join } from 'node:path'
import {
  ChannelTurnRouter, ConfiguredChannelManager, JsonChannelSessionIndex, MarkdownAgentWorkspace,
  type ChannelInteractionPort, type ChannelSessionIndex, type ConfiguredChannelFactory,
  type DiscordApplicationRestPort, type DiscordGatewayPorts,
} from '../channels/index.js'
import type { ChannelWebhookServerOptions } from '../channels/webhookServer.js'
import { daemonChannels, type DaemonConfig, type DaemonEnvironment } from './config.js'
import type { DaemonRuntime } from './runtime.js'

const CHANNEL_SESSION_INDEX_FILE = 'channel-sessions.json'
const FALSE_VALUES = new Set(['0', 'false', 'no', 'off', ''])

export interface DaemonChannelManagerOptions {
  readonly discordApplicationRest?: DiscordApplicationRestPort; readonly discordGatewayPorts?: DiscordGatewayPorts
  readonly environment: DaemonEnvironment; readonly factory?: ConfiguredChannelFactory
  readonly interactions?: ChannelInteractionPort; readonly projectDirectory?: string
  readonly sessionIndex?: ChannelSessionIndex; readonly workspace?: MarkdownAgentWorkspace
}

export function createDaemonChannelManager(config: DaemonConfig, runtime: DaemonRuntime, options: DaemonChannelManagerOptions): ConfiguredChannelManager {
  const manager = new ConfiguredChannelManager({
    channels: daemonChannels(config, options.environment),
    ...(options.discordApplicationRest === undefined ? {} : { discordApplicationRest: options.discordApplicationRest }),
    ...(options.discordGatewayPorts === undefined ? {} : { discordGatewayPorts: options.discordGatewayPorts }),
    ...(options.factory === undefined ? {} : { factory: options.factory }),
  })
  const workspace = options.workspace ?? new MarkdownAgentWorkspace(str(config.workspace.root) || undefined)
  const router = new ChannelTurnRouter({
    channels: manager, cwd: options.projectDirectory ?? config.projectDirectory, runtime, workspace,
    ...(options.interactions === undefined ? {} : { interactions: options.interactions }),
    previewInterval: m => channelPreviewInterval(config, m.channel),
    sessionIndex: options.sessionIndex ?? new JsonChannelSessionIndex(join(workspace.path, CHANNEL_SESSION_INDEX_FILE)),
    streamPreviews: m => channelPreviewsEnabled(config, m.channel),
  })
  manager.setInboundHandler(message => router.handle(message))
  return manager
}

export function daemonChannelWebhookOptions(config: DaemonConfig): Omit<ChannelWebhookServerOptions, 'manager'> {
  const host = str(config.control.webhook_host) || '127.0.0.1', authToken = str(config.control.auth_token)
  if (!isLoopbackHost(host) && !authToken) throw new TypeError('non-loopback webhook listeners require control.auth_token')
  return { ...(authToken ? { authToken } : {}), host, port: portSetting(config.control.webhook_port, 11997) }
}

const isLoopbackHost = (host: string): boolean => { const n = host.trim().toLowerCase(); return n === 'localhost' || n === '::1' || n === '[::1]' || /^127(?:\.\d{1,3}){3}$/.test(n) }
const str = (v: unknown): string => (typeof v === 'string' ? v.trim() : '')
const settingsOf = (config: DaemonConfig, name: string): Record<string, unknown> | undefined => {
  const s = config.channels[name]?.settings
  return typeof s === 'object' && s !== null && !Array.isArray(s) ? s as Record<string, unknown> : undefined
}
function portSetting(value: unknown, fallback: number): number {
  if (typeof value === 'number' && Number.isInteger(value) && value >= 0 && value <= 65_535) return value
  if (typeof value === 'string' && /^\d+$/.test(value)) { const p = Number.parseInt(value, 10); return p <= 65_535 ? p : fallback }
  return fallback
}
function channelPreviewsEnabled(config: DaemonConfig, name: string): boolean {
  const v = settingsOf(config, name)?.stream_previews ?? settingsOf(config, name)?.streamPreviews
  return typeof v === 'boolean' ? v : typeof v !== 'string' || !FALSE_VALUES.has(v.trim().toLowerCase())
}
function channelPreviewInterval(config: DaemonConfig, name: string): number {
  const s = settingsOf(config, name)
  if (!s) return 1_000
  const ms = positiveDecimal(s.preview_interval_ms ?? s.previewIntervalMs)
  if (ms !== undefined) return Math.max(1, Math.round(ms))
  const sec = positiveDecimal(s.preview_interval ?? s.previewInterval)
  return sec === undefined ? 1_000 : Math.max(1, Math.round(sec * 1_000))
}
function positiveDecimal(v: unknown): number | undefined {
  const n = typeof v === 'number' ? v : typeof v === 'string' && /^\d+(?:\.\d+)?$/.test(v) ? Number.parseFloat(v) : Number.NaN
  return Number.isFinite(n) && n > 0 ? n : undefined
}
