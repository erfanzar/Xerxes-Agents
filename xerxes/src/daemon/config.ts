// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { ValidationError } from '../core/errors.js'
import { daemonPaths, xerxesHome } from './paths.js'

export type DaemonEnvironment = Readonly<Record<string, string | undefined>>
export type DaemonSettings = Record<string, unknown>
export type DaemonConfigFileReader = (path: string) => string | undefined

export interface DaemonConfig {
  readonly channels: Record<string, DaemonSettings>; readonly control: DaemonSettings
  readonly maxConcurrentTurns: number; readonly projectDirectory: string
  readonly runtime: DaemonSettings; readonly workspace: DaemonSettings
}
export interface DaemonConfigLoadOptions {
  readonly environment: DaemonEnvironment; readonly home: string
  readonly projectDirectory: string; readonly readFile: DaemonConfigFileReader
}
export interface SystemDaemonConfigLoadOptions {
  readonly environment?: DaemonEnvironment; readonly home?: string
  readonly projectDirectory?: string; readonly readFile?: DaemonConfigFileReader
}
type MutableDaemonConfig = { -readonly [K in keyof DaemonConfig]: DaemonConfig[K] }

export const daemonConfigPath = (home: string): string => join(requiredPath(home, 'home'), 'daemon', 'config.json')

export function loadDaemonConfig(options: DaemonConfigLoadOptions): DaemonConfig {
  if (!isRecord(options)) throw new ValidationError('daemonConfigOptions', 'must provide explicit config loader inputs', options)
  if (typeof options.readFile !== 'function') throw new ValidationError('readFile', 'must be a synchronous daemon config file reader', options.readFile)
  assertEnvironment(options.environment)
  const home = requiredPath(options.home, 'home')
  const projectDirectory = requiredPath(options.projectDirectory, 'projectDirectory')
  const paths = daemonPaths(projectDirectory, { ...options.environment, XERXES_HOME: home })
  const config: MutableDaemonConfig = {
    runtime: {},
    control: { websocket_host: '127.0.0.1', websocket_port: 11996, unix_socket: paths.socketPath, pid_file: paths.pidPath, log_dir: join(home, 'daemon', 'logs') },
    workspace: { root: join(home, 'agents'), default_agent_id: 'default' },
    channels: {}, projectDirectory, maxConcurrentTurns: 8,
  }
  mergeDaemonConfig(config, readJsonObject(options.readFile, daemonConfigPath(home)))
  applyEnvironment(config, options.environment)
  return config
}

export function loadSystemDaemonConfig(options: SystemDaemonConfigLoadOptions = {}): DaemonConfig {
  const environment = options.environment ?? process.env
  return loadDaemonConfig({
    environment, home: options.home ?? xerxesHome(environment),
    projectDirectory: options.projectDirectory ?? process.cwd(), readFile: options.readFile ?? readSystemFile,
  })
}

export const daemonRuntime = (config: DaemonConfig, env: DaemonEnvironment): DaemonSettings => resolveEnvironmentReferences(config.runtime, env)

export function daemonChannels(config: DaemonConfig, env: DaemonEnvironment): Record<string, DaemonSettings> {
  assertEnvironment(env)
  const resolved: Record<string, DaemonSettings> = {}
  for (const [name, channel] of Object.entries(config.channels)) {
    const item = copyRecord(channel)
    const settings = ownValue(channel, 'settings')
    defineValue(item, 'settings', isRecord(settings) ? resolveEnvironmentReferences(settings, env) : {})
    defineValue(resolved, name, item)
  }
  return resolved
}

export function resolveEnvironmentReferences(settings: DaemonSettings, env: DaemonEnvironment): DaemonSettings {
  if (!isRecord(settings)) throw new ValidationError('daemonSettings', 'must be a settings object', settings)
  assertEnvironment(env)
  const resolved: DaemonSettings = {}
  for (const [key, value] of Object.entries(settings)) {
    if (key.endsWith('_env') && typeof value === 'string') defineValue(resolved, key.slice(0, -4), envValue(env, value) ?? '')
    else if (typeof value === 'string' && value.startsWith('env:')) defineValue(resolved, key, envValue(env, value.slice(4)) ?? '')
    else defineValue(resolved, key, value)
  }
  return resolved
}

const LEGACY_CONTROL_STR = [['ws_host', 'websocket_host'], ['socket_path', 'unix_socket'], ['pid_file', 'pid_file'], ['log_dir', 'log_dir'], ['auth_token', 'auth_token']] as const
const LEGACY_RUNTIME_STR = ['model', 'base_url', 'api_key'] as const

function mergeDaemonConfig(config: MutableDaemonConfig, raw: DaemonSettings): void {
  mergeRecord(config.runtime, ownValue(raw, 'runtime'))
  mergeRecord(config.control, ownValue(raw, 'control'))
  mergeRecord(config.workspace, ownValue(raw, 'workspace'))
  const channels = ownValue(raw, 'channels')
  if (isRecord(channels)) for (const [name, v] of Object.entries(channels)) if (isRecord(v)) defineValue(config.channels, name, copyRecord(v))
  for (const [from, to] of LEGACY_CONTROL_STR) if (Object.hasOwn(raw, from)) defineValue(config.control, to, String(raw[from]))
  if (Object.hasOwn(raw, 'ws_port')) defineValue(config.control, 'websocket_port', integer(raw.ws_port, 11996))
  for (const key of LEGACY_RUNTIME_STR) if (Object.hasOwn(raw, key)) defineValue(config.runtime, key, String(raw[key]))
  for (const key of ['max_concurrent_tasks', 'max_concurrent_turns'] as const) if (Object.hasOwn(raw, key)) config.maxConcurrentTurns = integer(raw[key], config.maxConcurrentTurns)
  if (Object.hasOwn(raw, 'project_dir')) config.projectDirectory = String(raw.project_dir)
}

const ENV_CONTROL_STR = [['XERXES_DAEMON_HOST', 'websocket_host'], ['XERXES_DAEMON_SOCKET', 'unix_socket'], ['XERXES_DAEMON_TOKEN', 'auth_token']] as const
const ENV_RUNTIME_STR = [['XERXES_MODEL', 'model'], ['XERXES_BASE_URL', 'base_url'], ['XERXES_API_KEY', 'api_key'], ['XERXES_PERMISSION_MODE', 'permission_mode']] as const
const DISCORD_ENV_DEFAULTS = [
  ['application_id', 'XERXES_DISCORD_APPLICATION_ID'], ['register_commands', 'XERXES_DISCORD_REGISTER_COMMANDS'],
  ['allowed_channel_names', 'XERXES_DISCORD_CHANNEL_NAME'], ['allowed_channel_ids', 'XERXES_DISCORD_CHANNEL_ID'],
  ['allowed_guild_ids', 'XERXES_DISCORD_GUILD_ID'], ['instance_name', 'XERXES_DISCORD_INSTANCE_NAME', 'XERXES_DISCORD_DEVICE_NAME'],
  ['address_names', 'XERXES_DISCORD_ADDRESS_NAME', 'XERXES_DISCORD_WAKE_NAME'],
] as const

function applyEnvironment(config: MutableDaemonConfig, env: DaemonEnvironment): void {
  const apply = (name: string, fn: (v: string) => void) => { const v = configuredEnv(env, name); if (v !== undefined) fn(v) }
  for (const [name, key] of ENV_CONTROL_STR) apply(name, v => defineValue(config.control, key, v))
  apply('XERXES_DAEMON_PORT', v => defineValue(config.control, 'websocket_port', integer(v, 11996)))
  for (const name of ['XERXES_MAX_TASKS', 'XERXES_MAX_TURNS']) apply(name, v => { config.maxConcurrentTurns = integer(v, config.maxConcurrentTurns) })
  for (const [name, key] of ENV_RUNTIME_STR) apply(name, v => defineValue(config.runtime, key, v))
  if (configuredEnv(env, 'XERXES_DAEMON_ENABLE_TELEGRAM') !== undefined) setDefault(enableChannel(config, 'telegram', 'telegram'), 'token_env', 'TELEGRAM_BOT_TOKEN')
  if (configuredEnv(env, 'XERXES_DAEMON_ENABLE_DISCORD') !== undefined) {
    const s = enableChannel(config, 'discord', 'discord')
    setDefault(s, 'token_env', configuredEnv(env, 'DISCORD_BOT_TOKEN') === undefined ? 'DISCORD_TOKEN' : 'DISCORD_BOT_TOKEN')
    setDefault(s, 'transport', 'gateway')
    setDefault(s, 'require_mention', true)
    for (const [key, ...names] of DISCORD_ENV_DEFAULTS) setDefault(s, key, names.map(n => configuredEnv(env, n)).find(v => v !== undefined))
  }
}

function enableChannel(config: MutableDaemonConfig, name: string, type: string): DaemonSettings {
  const existing = ownValue(config.channels, name)
  const channel = isRecord(existing) ? copyRecord(existing) : {}
  defineValue(channel, 'enabled', true)
  setDefault(channel, 'type', type)
  const existingSettings = ownValue(channel, 'settings')
  const settings = isRecord(existingSettings) ? copyRecord(existingSettings) : {}
  defineValue(channel, 'settings', settings)
  defineValue(config.channels, name, channel)
  return settings
}

function readJsonObject(readFile: DaemonConfigFileReader, path: string): DaemonSettings {
  try {
    const text = readFile(path)
    if (typeof text !== 'string') return {}
    const parsed: unknown = JSON.parse(text)
    return isRecord(parsed) ? parsed : {}
  } catch { return {} }
}

const readSystemFile = (path: string): string | undefined => { try { return readFileSync(path, 'utf8') } catch { return undefined } }

function requiredPath(value: unknown, field: string): string {
  if (typeof value !== 'string' || value.trim() === '' || value.includes('\0')) throw new ValidationError(field, 'must be a non-empty path without NUL bytes', value)
  return value
}

function assertEnvironment(env: DaemonEnvironment): void {
  if (env === null || typeof env !== 'object' || Array.isArray(env)) throw new ValidationError('daemonEnvironment', 'must be an explicit environment map', env)
}

const envValue = (env: DaemonEnvironment, name: string): string | undefined => (Object.hasOwn(env, name) && typeof env[name] === 'string' ? env[name] : undefined)
const configuredEnv = (env: DaemonEnvironment, name: string): string | undefined => { const v = envValue(env, name); return v === '' ? undefined : v }

function integer(value: unknown, fallback: number): number {
  if (typeof value === 'number' && Number.isFinite(value)) return Math.trunc(value)
  if (typeof value === 'string' && /^[+-]?\d+$/.test(value)) { const p = Number(value); return Number.isSafeInteger(p) ? p : fallback }
  return fallback
}

const mergeRecord = (target: DaemonSettings, source: unknown): void => { if (isRecord(source)) for (const [k, v] of Object.entries(source)) defineValue(target, k, v) }
const copyRecord = (source: DaemonSettings): DaemonSettings => { const out: DaemonSettings = {}; mergeRecord(out, source); return out }
const setDefault = (target: DaemonSettings, key: string, value: unknown): void => { if (value !== undefined && !Object.hasOwn(target, key)) defineValue(target, key, value) }
const ownValue = (record: DaemonSettings, key: string): unknown => (Object.hasOwn(record, key) ? record[key] : undefined)
const defineValue = (target: Record<string, unknown>, key: string, value: unknown): void => { Object.defineProperty(target, key, { configurable: true, enumerable: true, value, writable: true }) }
const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
