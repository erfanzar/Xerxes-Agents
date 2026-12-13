// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

import { errorMessage, isRecord } from '../../core/parse.js'
import type { SkillFetch } from '../http.js'
import { GoogleWorkspaceBridge, type GoogleWorkspaceBridgeCommand } from './bridge.js'
import { GoogleWorkspaceClient, type GoogleSheetValues, type GoogleWorkspaceEndpoints } from './client.js'
import {
  GoogleWorkspaceOAuthClient,
  type GoogleAuthorizationBrowser,
  type GoogleWorkspaceAuthorizationStorage,
  type GoogleWorkspaceOAuthConfig,
} from './oauth.js'
import { googleWorkspaceSetupGuidance } from './setup.js'

export const GOOGLE_WORKSPACE_CLI_USAGE = `Usage: xerxes skill google-workspace [--adapter <module>] <service> <action> [arguments]

Services and actions:
  setup [guidance|status|begin|complete|revoke]
  gmail search <query> [--max <count>]
  gmail get <message-id>
  gmail send --to <email> --subject <text> --body <text> [--cc <email>] [--from <header>] [--html] [--thread-id <id>]
  gmail reply <message-id> --body <text> [--from <header>]
  gmail labels
  gmail modify <message-id> [--add-labels <id,id>] [--remove-labels <id,id>]
  calendar list [--start <iso> --end <iso> --max <count> --calendar <id>]
  calendar create --summary <text> --start <iso> --end <iso> [--location <text> --description <text> --attendees <email,email> --calendar <id>]
  calendar delete <event-id> [--calendar <id>]
  drive search <query> [--max <count>] [--raw-query]
  contacts list [--max <count>]
  sheets get <spreadsheet-id> <range>
  sheets update <spreadsheet-id> <range> --values <json-array-of-arrays>
  sheets append <spreadsheet-id> <range> --values <json-array-of-arrays>
  docs get <document-id>

Setup requires an explicit adapter that supplies OAuth configuration, credential
storage, and fetch (plus a browser adapter only when --open is requested):
  xerxes skill google-workspace --adapter ./google-workspace.adapter.ts setup status

The adapter is explicitly selected by the caller. Xerxes does not discover
credentials, token files, environment variables, a gws binary, or Python.`

export interface GoogleWorkspaceCliAdapter {
  readonly browser?: GoogleAuthorizationBrowser
  readonly client?: GoogleWorkspaceClient
  readonly endpoints?: Partial<GoogleWorkspaceEndpoints>
  readonly fetchImplementation?: SkillFetch
  readonly oauth?: GoogleWorkspaceOAuthClient
  readonly oauthConfig?: GoogleWorkspaceOAuthConfig
  readonly storage?: GoogleWorkspaceAuthorizationStorage
}

export interface GoogleWorkspaceCliDependencies extends GoogleWorkspaceCliAdapter {
  readonly loadAdapter?: (path: string) => GoogleWorkspaceCliAdapter | Promise<GoogleWorkspaceCliAdapter>
  readonly writeLine?: (line: string) => void | Promise<void>
}

class UsageError extends Error { constructor(message: string) { super(message); this.name = 'GoogleWorkspaceCliUsageError' } }
class ConfigError extends Error { constructor(message: string) { super(message); this.name = 'GoogleWorkspaceCliConfigurationError' } }

interface ParsedFlags {
  readonly flags: ReadonlyMap<string, readonly string[]>
  readonly positionals: readonly string[]
  has(name: string): boolean
  opt(name: string): string | undefined
  req(name: string): string
  one(message: string): string
  exact(count: number, message: string): readonly string[]
  posText(message: string): string
  noPos(command: string): void
}

interface CommandSpec {
  readonly bools?: readonly string[]
  readonly values?: readonly string[]
  readonly usage: string
  readonly build: (parsed: ParsedFlags) => GoogleWorkspaceBridgeCommand
}

const SERVICE_LABELS: Readonly<Record<string, string>> = {
  gmail: 'Gmail', calendar: 'Calendar', drive: 'Drive', contacts: 'Contacts', sheets: 'Sheets', docs: 'Docs',
}

const sheetWriteSpec = (action: 'update' | 'append'): CommandSpec => ({
  values: ['--values'],
  usage: `Usage: google-workspace sheets ${action} <spreadsheet-id> <range> --values <json-array-of-arrays>`,
  build: p => {
    const [spreadsheetId = '', range = ''] = p.exact(2, `sheets ${action} requires a spreadsheet ID and range`)
    return { service: 'sheets', action, spreadsheetId, range, values: parseSheetValues(p.req('--values')) }
  },
})

const SERVICE_COMMANDS: Readonly<Record<string, Readonly<Record<string, CommandSpec>>>> = {
  gmail: {
    search: {
      values: ['--max'], usage: 'Usage: google-workspace gmail search <query> [--max <count>]',
      build: p => ({ service: 'gmail', action: 'search', query: p.posText('gmail search requires a query'), ...optInt(p, '--max', 'maxResults') }),
    },
    get: {
      usage: 'Usage: google-workspace gmail get <message-id>',
      build: p => ({ service: 'gmail', action: 'get', messageId: p.one('gmail get requires a message ID') }),
    },
    send: {
      bools: ['--html'], values: ['--to', '--subject', '--body', '--cc', '--from', '--thread-id'],
      usage: 'Usage: google-workspace gmail send --to <email> --subject <text> --body <text> [--cc <email>] [--from <header>] [--html] [--thread-id <id>]',
      build: p => {
        p.noPos('gmail send')
        return {
          service: 'gmail', action: 'send',
          options: {
            body: p.req('--body'), subject: p.req('--subject'), to: p.req('--to'),
            ...optStr(p, '--cc', 'cc'), ...optStr(p, '--from', 'from'),
            ...(p.has('--html') ? { html: true } : {}), ...optStr(p, '--thread-id', 'threadId'),
          },
        }
      },
    },
    reply: {
      values: ['--body', '--from'], usage: 'Usage: google-workspace gmail reply <message-id> --body <text> [--from <header>]',
      build: p => ({
        service: 'gmail', action: 'reply', messageId: p.one('gmail reply requires a message ID'),
        options: { body: p.req('--body'), ...optStr(p, '--from', 'from') },
      }),
    },
    labels: {
      usage: 'Usage: google-workspace gmail labels',
      build: p => { p.noPos('gmail labels'); return { service: 'gmail', action: 'labels' } },
    },
    modify: {
      values: ['--add-labels', '--remove-labels'],
      usage: 'Usage: google-workspace gmail modify <message-id> [--add-labels <id,id>] [--remove-labels <id,id>]',
      build: p => ({
        service: 'gmail', action: 'modify', messageId: p.one('gmail modify requires a message ID'),
        options: { ...optCsv(p, '--add-labels', 'addLabelIds'), ...optCsv(p, '--remove-labels', 'removeLabelIds') },
      }),
    },
  },
  calendar: {
    list: {
      values: ['--start', '--end', '--max', '--calendar'],
      usage: 'Usage: google-workspace calendar list [--start <iso> --end <iso> --max <count> --calendar <id>]',
      build: p => {
        p.noPos('calendar list')
        return {
          service: 'calendar', action: 'list',
          options: { ...optStr(p, '--calendar', 'calendarId'), ...optStr(p, '--end', 'end'), ...optInt(p, '--max', 'maxResults'), ...optStr(p, '--start', 'start') },
        }
      },
    },
    create: {
      values: ['--summary', '--start', '--end', '--location', '--description', '--attendees', '--calendar'],
      usage: 'Usage: google-workspace calendar create --summary <text> --start <iso> --end <iso> [--location <text> --description <text> --attendees <email,email> --calendar <id>]',
      build: p => {
        p.noPos('calendar create')
        return {
          service: 'calendar', action: 'create',
          options: {
            ...optCsv(p, '--attendees', 'attendees'), ...optStr(p, '--calendar', 'calendarId'),
            ...optStr(p, '--description', 'description'), end: p.req('--end'), ...optStr(p, '--location', 'location'),
            start: p.req('--start'), summary: p.req('--summary'),
          },
        }
      },
    },
    delete: {
      values: ['--calendar'], usage: 'Usage: google-workspace calendar delete <event-id> [--calendar <id>]',
      build: p => ({
        service: 'calendar', action: 'delete', eventId: p.one('calendar delete requires an event ID'),
        options: optStr(p, '--calendar', 'calendarId'),
      }),
    },
  },
  drive: {
    search: {
      bools: ['--raw-query'], values: ['--max'], usage: 'Usage: google-workspace drive search <query> [--max <count>] [--raw-query]',
      build: p => ({
        service: 'drive', action: 'search', query: p.posText('drive search requires a query'),
        ...optInt(p, '--max', 'maxResults'), ...(p.has('--raw-query') ? { rawQuery: true } : {}),
      }),
    },
  },
  contacts: {
    list: {
      values: ['--max'], usage: 'Usage: google-workspace contacts list [--max <count>]',
      build: p => { p.noPos('contacts list'); return { service: 'contacts', action: 'list', ...optInt(p, '--max', 'pageSize') } },
    },
  },
  sheets: {
    get: {
      usage: 'Usage: google-workspace sheets get <spreadsheet-id> <range>',
      build: p => {
        const [spreadsheetId = '', range = ''] = p.exact(2, 'sheets get requires a spreadsheet ID and range')
        return { service: 'sheets', action: 'get', spreadsheetId, range }
      },
    },
    update: sheetWriteSpec('update'),
    append: sheetWriteSpec('append'),
  },
  docs: {
    get: {
      usage: 'Usage: google-workspace docs get <document-id>',
      build: p => ({ service: 'docs', action: 'get', documentId: p.one('docs get requires a document ID') }),
    },
  },
}

const ADAPTER_CHECKS: readonly (readonly [string, (value: unknown) => boolean, string])[] = [
  ['fetchImplementation', v => typeof v === 'function', 'adapter.fetchImplementation must be a function'],
  ['storage', isRecord, 'adapter.storage must implement GoogleWorkspaceAuthorizationStorage'],
  ['oauthConfig', isRecord, 'adapter.oauthConfig must be a Google OAuth configuration object'],
  ['client', isRecord, 'adapter.client must be a GoogleWorkspaceClient instance'],
  ['oauth', isRecord, 'adapter.oauth must be a GoogleWorkspaceOAuthClient instance'],
]

export async function runGoogleWorkspaceCli(args: readonly string[], dependencies: GoogleWorkspaceCliDependencies = {}): Promise<number> {
  const writeLine = dependencies.writeLine ?? (line => console.log(line))
  try {
    const extracted = extractAdapterArguments(args)
    const active = await resolveDependencies(extracted.adapterPath, dependencies)
    const [service, ...rest] = extracted.command
    if (service === undefined || isHelp(service)) { await writeLine(GOOGLE_WORKSPACE_CLI_USAGE); return 0 }
    const result = service === 'setup' ? await dispatchSetup(rest, active) : await createBridge(active).dispatch(parseServiceCommand(service, rest))
    await writeLine(JSON.stringify(result, null, 2))
    return 0
  } catch (error) {
    const message = errorMessage(error)
    if (error instanceof UsageError) { await writeLine(`${message}\n\n${GOOGLE_WORKSPACE_CLI_USAGE}`); return 2 }
    if (error instanceof ConfigError) {
      await writeLine(`${message}\n\nRun \`xerxes skill google-workspace setup guidance\` for the explicit adapter contract.`)
      return 2
    }
    await writeLine(`Google Workspace command failed: ${message}`)
    return 1
  }
}

export const main = (args: readonly string[] = process.argv.slice(2)): Promise<number> => runGoogleWorkspaceCli(args)

export async function loadGoogleWorkspaceCliAdapter(path: string): Promise<GoogleWorkspaceCliAdapter> {
  const text = requiredText(path, '--adapter')
  const url = text.startsWith('file:') ? new URL(text) : pathToFileURL(resolve(text))
  if (url.protocol !== 'file:') throw new ConfigError('--adapter must be a local file path or file: URL')
  let loaded: Record<string, unknown>
  try { loaded = (await import(url.href)) as Record<string, unknown> }
  catch (error) { throw new ConfigError(`could not load explicit Google Workspace adapter: ${errorMessage(error)}`) }
  const candidate = loaded.default ?? loaded.googleWorkspaceCliAdapter
  if (!isRecord(candidate)) throw new ConfigError('the explicit adapter must export an object as default or googleWorkspaceCliAdapter')
  for (const [key, check, message] of ADAPTER_CHECKS) {
    if (candidate[key] !== undefined && !check(candidate[key])) throw new ConfigError(message)
  }
  return candidate as GoogleWorkspaceCliAdapter
}

async function dispatchSetup(args: readonly string[], dependencies: GoogleWorkspaceCliDependencies): Promise<unknown> {
  const [action = 'guidance', ...rest] = args
  if (isHelp(action)) return { usage: GOOGLE_WORKSPACE_CLI_USAGE }
  switch (action) {
    case 'guidance': requireNoArgs(rest, 'setup guidance'); return googleWorkspaceSetupGuidance()
    case 'status': requireNoArgs(rest, 'setup status'); return oauthFor(dependencies).authorizationStatus()
    case 'begin': {
      const parsed = parseFlags(rest, ['--help', '--open'], [])
      if (parsed.has('--help')) return { usage: 'Usage: xerxes skill google-workspace setup begin [--open]' }
      parsed.noPos('setup begin')
      const openBrowser = parsed.has('--open')
      if (openBrowser && dependencies.browser === undefined && dependencies.oauth === undefined) {
        throw new ConfigError('setup begin --open requires a caller-provided browser adapter')
      }
      return { authorization_url: (await oauthFor(dependencies).beginAuthorization({ openBrowser })).url }
    }
    case 'complete': {
      const code = parseFlags(rest, ['--help'], []).one('setup complete requires an OAuth callback URL or authorization code')
      const oauth = oauthFor(dependencies)
      await oauth.completeAuthorization(code)
      return { status: await oauth.authorizationStatus() }
    }
    case 'revoke': requireNoArgs(rest, 'setup revoke'); return { revoked: await oauthFor(dependencies).revoke() }
    default: throw new UsageError(`Unknown Google Workspace setup action: ${action}`)
  }
}

function parseServiceCommand(service: string, args: readonly string[]): GoogleWorkspaceBridgeCommand {
  const actions = SERVICE_COMMANDS[service]
  if (!actions) throw new UsageError(`Unknown Google Workspace service: ${service}`)
  const [action, ...rest] = args
  if (action === undefined || isHelp(action)) throw new UsageError(`A Google Workspace ${service} action is required`)
  const spec = actions[action]
  if (!spec) throw new UsageError(`Unknown ${SERVICE_LABELS[service] ?? service} action: ${action}`)
  const parsed = parseFlags(rest, ['--help', ...(spec.bools ?? [])], spec.values ?? [])
  if (parsed.has('--help')) throw new UsageError(spec.usage)
  return spec.build(parsed)
}

function createBridge(deps: GoogleWorkspaceCliDependencies): GoogleWorkspaceBridge {
  const client = deps.client ?? new GoogleWorkspaceClient({
    ...(deps.endpoints === undefined ? {} : { endpoints: deps.endpoints }),
    fetchImplementation: fetchFor(deps), tokenProvider: oauthFor(deps),
  })
  return new GoogleWorkspaceBridge({ client, ...(deps.oauth === undefined ? {} : { oauth: deps.oauth }) })
}

function oauthFor(deps: GoogleWorkspaceCliDependencies): GoogleWorkspaceOAuthClient {
  if (deps.oauth !== undefined) return deps.oauth
  if (deps.oauthConfig === undefined) throw new ConfigError('Google Workspace requires caller-provided OAuth configuration or an OAuth client')
  if (deps.storage === undefined) throw new ConfigError('Google Workspace requires caller-provided OAuth authorization storage or an OAuth client')
  return new GoogleWorkspaceOAuthClient(deps.oauthConfig, {
    ...(deps.browser === undefined ? {} : { browser: deps.browser }),
    fetchImplementation: fetchFor(deps), storage: deps.storage,
  })
}

function fetchFor(deps: GoogleWorkspaceCliDependencies): SkillFetch {
  if (deps.fetchImplementation === undefined) {
    throw new ConfigError('Google Workspace requires a caller-provided fetch implementation or a fully configured native client')
  }
  return deps.fetchImplementation
}

async function resolveDependencies(adapterPath: string | undefined, deps: GoogleWorkspaceCliDependencies): Promise<GoogleWorkspaceCliDependencies> {
  if (adapterPath === undefined) return deps
  const adapter = await (deps.loadAdapter ?? loadGoogleWorkspaceCliAdapter)(adapterPath)
  return {
    ...deps, ...adapter,
    ...(deps.loadAdapter === undefined ? {} : { loadAdapter: deps.loadAdapter }),
    ...(deps.writeLine === undefined ? {} : { writeLine: deps.writeLine }),
  }
}

function extractAdapterArguments(args: readonly string[]): { readonly adapterPath?: string; readonly command: readonly string[] } {
  const command: string[] = []
  let adapterPath: string | undefined
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]
    if (arg === undefined) continue
    if (arg === '--adapter') {
      if (adapterPath !== undefined) throw new UsageError('--adapter may only be provided once')
      adapterPath = requiredText(args[++i], '--adapter')
    } else command.push(arg)
  }
  return { ...(adapterPath === undefined ? {} : { adapterPath }), command }
}

function parseFlags(args: readonly string[], boolList: readonly string[], valueList: readonly string[]): ParsedFlags {
  const bools = new Set(boolList), vals = new Set(valueList)
  const flags = new Map<string, string[]>(), positionals: string[] = []
  let positionalOnly = false
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]
    if (arg === undefined) continue
    if (arg === '--') { positionalOnly = true; continue }
    if (!positionalOnly && bools.has(arg)) { pushFlag(flags, arg, 'true'); continue }
    if (!positionalOnly && vals.has(arg)) { pushFlag(flags, arg, requiredText(args[++i], arg)); continue }
    if (!positionalOnly && arg.startsWith('-')) throw new UsageError(`Unknown option: ${arg}`)
    positionals.push(arg)
  }
  const opt = (name: string): string | undefined => {
    const found = flags.get(name) ?? []
    if (found.length > 1) throw new UsageError(`${name} may only be provided once`)
    return found[0]
  }
  return {
    flags, positionals,
    has: name => flags.has(name),
    opt,
    req: name => { const v = opt(name); if (v === undefined) throw new UsageError(`${name} is required`); return v },
    one: msg => { if (positionals.length !== 1) throw new UsageError(msg); return positionals[0] ?? '' },
    exact: (n, msg) => { if (positionals.length !== n) throw new UsageError(msg); return positionals },
    posText: msg => { if (!positionals.length) throw new UsageError(msg); return positionals.join(' ') },
    noPos: cmd => { if (positionals.length) throw new UsageError(`${cmd} does not accept positional arguments`) },
  }
}

const pushFlag = (flags: Map<string, string[]>, name: string, value: string): void => {
  const list = flags.get(name)
  if (list) list.push(value)
  else flags.set(name, [value])
}

const optField = <K extends string, V>(key: K, value: V | undefined): Partial<Record<K, V>> => {
  if (value === undefined) return {}
  const out: Partial<Record<K, V>> = {}
  out[key] = value
  return out
}

const optStr = <K extends string>(p: ParsedFlags, flag: string, key: K): Partial<Record<K, string>> => optField(key, p.opt(flag))

const optInt = <K extends string>(p: ParsedFlags, flag: string, key: K): Partial<Record<K, number>> => {
  const v = p.opt(flag)
  if (v === undefined) return {}
  const n = /^\d+$/.test(v) ? Number(v) : Number.NaN
  if (!Number.isSafeInteger(n) || n < 1) throw new UsageError(`${flag} must be a positive integer`)
  return optField(key, n)
}

const optCsv = <K extends string>(p: ParsedFlags, flag: string, key: K): Partial<Record<K, readonly string[]>> => {
  const v = p.opt(flag)
  if (v === undefined) return {}
  const items: readonly string[] = v.split(',').map(s => s.trim()).filter(Boolean)
  if (!items.length) throw new UsageError(`${flag} requires at least one non-empty value`)
  return optField(key, items)
}

function parseSheetValues(value: string): GoogleSheetValues {
  let parsed: unknown
  try { parsed = JSON.parse(value) as unknown }
  catch (error) { throw new UsageError(`--values must be valid JSON: ${errorMessage(error)}`) }
  if (!Array.isArray(parsed) || !parsed.every(Array.isArray)) throw new UsageError('--values must be a JSON array of arrays')
  return parsed as unknown as GoogleSheetValues
}

function requiredText(value: string | undefined, name: string): string {
  if (typeof value !== 'string' || !value.trim()) throw new UsageError(`${name} requires a non-empty value`)
  return value.trim()
}

const requireNoArgs = (args: readonly string[], cmd: string): void => { if (args.length) throw new UsageError(`${cmd} does not accept arguments`) }
const isHelp = (value: string): boolean => value === '--help' || value === '-h' || value === 'help'

if (import.meta.main) process.exitCode = await main()
