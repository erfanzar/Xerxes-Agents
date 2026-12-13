// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord, type HubSlackMethod } from '../hub/protocol.js'
import { isSlackConfigToken, slackAppManifest, USER_SCOPES } from '../hub/slack/manifest.js'
import { HubRequestError } from './hubConnection.js'
import { compactObj } from './wireSchema.js'

/** Owner-only Desktop <-> Hub Slack contract (`supervisor.slack.*`). No Slack secrets reach desktop. */

export interface SlackIdentity { readonly team_id: string; readonly user_id: string; readonly display_name?: string }
export type SlackMode = 'auto' | 'draft'
export interface SlackContact extends SlackIdentity { readonly mode: SlackMode }
type SlackIds = Pick<SlackIdentity, 'team_id' | 'user_id'>

export interface SlackStatus {
  readonly configured: boolean
  readonly browser_sign_in?: boolean
  readonly app?: 'saved' | 'operator' | 'none'
  readonly redirect_url?: string | null
  readonly connection: { readonly team_id: string; readonly team_name?: string; readonly user_id: string } | null
  readonly pending_identity?: SlackIds
  readonly oauth_status?: 'pending' | 'denied' | 'expired'
  readonly contacts: readonly SlackContact[]
}
export interface SlackAuthorization { readonly url: string; readonly expiresAt?: number; readonly pairingCode?: string }
export class SlackBrokerUnavailable extends Error { constructor() { super('Managed Slack sign-in is unavailable on this Desktop.') } }
export interface SlackMessage { readonly id: string; readonly direction: 'inbound' | 'outbound'; readonly text: string; readonly created_at: string }
export interface SlackDraft { readonly id: string; readonly text: string }
export interface SlackDm extends SlackIdentity { readonly messages: readonly SlackMessage[]; readonly drafts: readonly SlackDraft[] }

export interface SupervisorSlackClient {
  status(): Promise<SlackStatus>
  connect(): Promise<SlackAuthorization>
  saveApp(app: { readonly clientId: string; readonly clientSecret: string }): Promise<SlackStatus>
  createApp(configToken: string): Promise<SlackStatus>
  removeApp(): Promise<SlackStatus>
  confirmConnection(account: SlackIds): Promise<SlackStatus>
  disconnect(account: SlackIds): Promise<SlackStatus>
  lookup(ids: SlackIds): Promise<SlackIdentity>
  confirm(contact: SlackIdentity): Promise<SlackStatus>
  remove(contact: SlackContact): Promise<SlackStatus>
  mode(contact: SlackContact, mode: SlackMode): Promise<SlackStatus>
  dm(contact: SlackContact): Promise<SlackDm>
  send(contact: SlackContact, draft: SlackDraft): Promise<SlackDm>
}

export const SLACK_USER_SCOPES = USER_SCOPES
export { isSlackConfigToken, slackAppManifest }
export const SLACK_CONFIG_TOKEN_PAGE = 'https://api.slack.com/apps'
export const slackCreateAppUrl = (redirectUrl: string): string => `https://api.slack.com/apps?new_app=1&manifest_json=${encodeURIComponent(slackAppManifest(redirectUrl))}`
export const isSlackClientValue = (value: string): boolean => /^[A-Za-z0-9._-]{1,256}$/u.test(value)
export const isSlackUserId = (value: string): boolean => /^[UW][A-Z0-9]{2,31}$/u.exec(value)?.[0] === value
export const sameSlackContact = (a: SlackIds, b: SlackIds): boolean => a.team_id === b.team_id && a.user_id === b.user_id

const UNAVAILABLE_CODES: ReadonlySet<string> = new Set(['unknown_method', 'unsupported', 'unconfigured', 'unavailable'])
export const slackUnavailable = (error: unknown): boolean =>
  error instanceof SlackBrokerUnavailable || (error instanceof HubRequestError && (UNAVAILABLE_CODES.has(error.code) || (error.code === 'invalid_request' && error.message.startsWith('unknown hub method'))))

const invalid = (): never => { throw new Error('Invalid Slack response from the Hub.') }
const record = (v: unknown): Record<string, unknown> => (isRecord(v) ? v : invalid())
const text = (v: unknown): string => (typeof v === 'string' ? v : invalid())
const nonBlank = (v: unknown): string => { const s = text(v); return s.trim() ? s : invalid() }
const list = <T>(v: unknown, parse: (item: unknown) => T): T[] => (Array.isArray(v) ? v.map(parse) : invalid())
const unique = <T>(items: T[], key: (item: T) => string): T[] => (new Set(items.map(key)).size === items.length ? items : invalid())

function ids(value: unknown): SlackIds {
  const raw = record(value), team_id = text(raw.team_id), user_id = text(raw.user_id)
  if (!/^T[A-Z0-9]{2,31}$/.test(team_id) || !isSlackUserId(user_id)) invalid()
  return { team_id, user_id }
}
const identity = (value: unknown): SlackIdentity => {
  const raw = record(value)
  return { ...ids(raw), ...compactObj({ display_name: typeof raw.display_name === 'string' ? raw.display_name : undefined }) }
}

function redirectUrl(value: string): string {
  let url: URL
  try { url = new URL(value) } catch { return invalid() }
  if (url.protocol !== 'https:' || url.pathname !== '/api/hub/v1/slack/oauth/callback' || url.search || url.hash || url.username || url.password || url.href !== value) invalid()
  return value
}

function parseStatus(value: unknown): SlackStatus {
  const raw = record(value)
  if (typeof raw.configured !== 'boolean') return invalid()
  const account = raw.connection === null ? null : record(raw.connection)
  const connection = account === null ? null : { ...ids(account), ...compactObj({ team_name: typeof account.team_name === 'string' ? account.team_name : undefined }) }
  const contacts = unique(list(raw.contacts, item => {
    const row = record(item)
    if (connection === null || row.team_id !== connection.team_id || (row.mode !== 'auto' && row.mode !== 'draft')) return invalid()
    return { ...identity(row), mode: row.mode } satisfies SlackContact
  }), r => r.user_id)
  const pending_identity = raw.pending_identity == null ? undefined : ids(raw.pending_identity)
  if (pending_identity !== undefined && connection !== null) return invalid()
  const app: SlackStatus['app'] = raw.app === 'saved' || raw.app === 'operator' || raw.app === 'none' ? raw.app : undefined
  const oauth_status: SlackStatus['oauth_status'] = raw.oauth_status === 'pending' || raw.oauth_status === 'denied' || raw.oauth_status === 'expired' ? raw.oauth_status : undefined
  const redirect_url = raw.redirect_url === null ? null : typeof raw.redirect_url === 'string' ? redirectUrl(raw.redirect_url) : undefined
  return {
    configured: raw.configured, connection, contacts,
    ...compactObj({ browser_sign_in: typeof raw.browser_sign_in === 'boolean' ? raw.browser_sign_in : undefined, app, redirect_url, pending_identity, oauth_status }),
  }
}

function parseDm(value: unknown, expected: SlackIds): SlackDm {
  const raw = record(value), actual = identity(raw)
  if (!sameSlackContact(actual, expected)) invalid()
  return {
    ...actual,
    messages: unique(list(raw.messages, item => {
      const row = record(item)
      if (row.direction !== 'inbound' && row.direction !== 'outbound') return invalid()
      return { id: nonBlank(row.id), text: text(row.text), created_at: text(row.created_at), direction: row.direction } satisfies SlackMessage
    }), r => r.id),
    drafts: unique(list(raw.drafts, item => { const row = record(item); return { id: nonBlank(row.id), text: nonBlank(row.text) } }), r => r.id),
  }
}

function authorization(value: unknown, trustedBrokerOrigin: string | undefined): SlackAuthorization {
  const raw = record(value), href = text(raw.authorize_url)
  if (href.length > 4096 || !href.startsWith('https://') || /[\s\\#]/u.test(href)) invalid()
  let url: URL
  try { url = new URL(href) } catch { return invalid() }
  if (url.username || url.password) invalid()
  let pairingCode: string | undefined
  if (url.origin === 'https://slack.com') {
    if (url.pathname !== '/oauth/v2/authorize' || !url.searchParams.get('state') || url.searchParams.getAll('state').length !== 1) invalid()
  } else {
    if (url.origin !== trustedBrokerOrigin) throw new SlackBrokerUnavailable()
    const flow = url.searchParams.get('id')
    if (url.pathname !== '/v1/slack/authorize' || flow === null || url.search !== `?id=${flow}` || !/^[A-Za-z0-9_-]{1,256}$/u.test(flow)) invalid()
    pairingCode = text(raw.pairing_code)
    if (pairingCode.length !== 22 || !/^[A-Za-z0-9_-]+$/u.test(pairingCode) || url.href.includes(pairingCode)) invalid()
  }
  const expiry = raw.expires_at
  const expiresAt = expiry == null ? undefined : typeof expiry === 'number' ? expiry : Date.parse(text(expiry))
  if (expiresAt !== undefined && (!Number.isFinite(expiresAt) || expiresAt <= 0)) invalid()
  return { url: url.href, ...compactObj({ expiresAt, pairingCode }) }
}

export function createSupervisorSlackClient(options: {
  readonly allowed: () => boolean
  readonly trustedBrokerOrigin?: string
  readonly request: (method: HubSlackMethod, params: Readonly<Record<string, unknown>>) => Promise<unknown>
}): SupervisorSlackClient {
  const call = async (method: HubSlackMethod, params: Readonly<Record<string, unknown>> = {}): Promise<unknown> => {
    if (!options.allowed()) throw new Error('Slack requires a live connection as the Hub owner.')
    const value = await options.request(method, params)
    if (!options.allowed()) throw new Error('Owner access or connection changed.')
    return value
  }
  const statusCall = async (method: HubSlackMethod, params?: Readonly<Record<string, unknown>>) => parseStatus(await call(method, params))
  return {
    status: () => statusCall('supervisor.slack.status'),
    connect: async () => authorization(await call('supervisor.slack.connect'), options.trustedBrokerOrigin),
    saveApp: async app => {
      const client_id = app.clientId.trim(), client_secret = app.clientSecret.trim()
      if (!isSlackClientValue(client_id) || !isSlackClientValue(client_secret)) throw new Error('Paste the Client ID and Client Secret from your Slack app’s Basic Information page.')
      const result = await statusCall('supervisor.slack.app.save', { client_id, client_secret })
      return result.browser_sign_in === true ? result : invalid()
    },
    createApp: async configToken => {
      const config_token = configToken.trim()
      if (!isSlackConfigToken(config_token)) throw new Error('Paste the Access Token from Your App Configuration Tokens. It starts with xoxe.xoxp-.')
      const result = await statusCall('supervisor.slack.app.create', { config_token })
      return result.browser_sign_in === true ? result : invalid()
    },
    removeApp: () => statusCall('supervisor.slack.app.remove'),
    confirmConnection: async account => {
      const result = await statusCall('supervisor.slack.confirm_connection', ids(account))
      return result.connection !== null && sameSlackContact(result.connection, account) ? result : invalid()
    },
    disconnect: account => statusCall('supervisor.slack.disconnect', ids(account)),
    lookup: async contact => {
      const result = identity(record(await call('supervisor.slack.contact.lookup', ids(contact))).identity)
      return sameSlackContact(result, contact) ? result : invalid()
    },
    confirm: contact => statusCall('supervisor.slack.contact.confirm', ids(contact)),
    remove: contact => statusCall('supervisor.slack.contact.remove', ids(contact)),
    mode: (contact, mode) => statusCall('supervisor.slack.contact.mode', { ...ids(contact), mode }),
    dm: async contact => parseDm(await call('supervisor.slack.dm.open', ids(contact)), contact),
    send: async (contact, draft) => {
      const dm = parseDm(await call('supervisor.slack.draft.send', { ...ids(contact), draft_id: draft.id, text: draft.text }), contact)
      return dm.drafts.some(item => item.id === draft.id) ? invalid() : dm
    },
  }
}
