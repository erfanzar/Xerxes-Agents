// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { AsyncLocalStorage } from 'node:async_hooks'
import { createHash } from 'node:crypto'
import type { ConnectorStage, McpConnector } from '../client/mcpConnectorCatalog.js'
import { awaitWithAbort, requestDeadline } from '../auth/oauthFlows.js'
import type { ConnectorSignInResult } from '../auth/signInPage.js'
import { xerxesHome } from '../daemon/paths.js'
import { activeScratch } from '../runtime/sessionScratch.js'
import { checkUrlDns } from '../security/urlSafety.js'
import type { JsonObject } from '../types/toolCalls.js'
import { MCPClient } from './client.js'
import { authorizeConnector, ConnectorSignInError, parseConnectorGrant, refreshConnector, type ConnectorOAuthGrant } from './connectorOAuth.js'
import type { ConnectorPorts } from './connectors.js'
import { delegatedCaller } from './googleIsolation.js'
import { MCPManager } from './manager.js'
import { OAuthToken } from './oauth.js'
import { renderMcpResult } from './resultImages.js'
import type { MCPFetch, MCPTool } from './types.js'

export class ConnectorFailure extends Error {
  constructor(message: string, readonly outcome: Exclude<ConnectorSignInResult, 'connected'> = 'unconfirmed') { super(message) }
  get expired(): boolean { return this.outcome === 'expired' }
}
const offline = 'This service is unavailable. Check your connection and retry.'
const noTools = 'No tools were found. Check your access and retry.'
const expired = 'Access expired or was revoked. Reconnect in Plugins.'
const needsApp = 'Enter the Client ID of your app to reconnect.'
const refused = 'Hosted tools require a private, local Xerxes Desktop chat with network access.'
const locked = 'Unlock the system credential store and retry.'
export const validKey = (key: unknown): key is string => typeof key === 'string' && /^[\x21-\x7e]{1,8192}$/.test(key)
export const vaultName = (spec: McpConnector) => `${spec.id}:${createHash('sha256').update(`${spec.auth}:${spec.url}`).digest('hex')}`

// A private manager deliberately has no configuration, status, resource or prompt path into
// a workspace manager (including ACP export). Only the gated tool adapter below can use it.
export class ConnectorSession {
  private readonly manager: MCPManager
  private readonly callers = new AsyncLocalStorage<{ sessionId: string; tool: MCPTool }>()
  private readonly lifetime = new AbortController()
  private readonly secrets = new Set<string>()
  private credential: string | ConnectorOAuthGrant | undefined
  private renewing: Promise<void> | undefined
  private persisted = false
  private discovering = true
  readonly signIn = Promise.withResolvers<ConnectorSignInResult>()
  stage: ConnectorStage = 'preparing'
  failure: ConnectorFailure | undefined

  constructor(readonly spec: McpConnector, private readonly ports: ConnectorPorts, private readonly current: () => boolean) {
    this.manager = new MCPManager({ clientFactory: config => new MCPClient(config, { fetch: this.send }) })
    this.manager.onCapabilitiesChanged(({ kind }) => {
      if (kind === 'tools' && this.persisted && !this.lifetime.signal.aborted) this.ports.changed()
    })
  }

  // MCPClient splices its list in place on list_changed. Never hand out that array or
  // assume a previously validated name still describes the same operation.
  get tools(): readonly MCPTool[] {
    if (this.failure || this.lifetime.signal.aborted) return []
    const grant = this.credential
    if (grant && typeof grant !== 'string' && !grant.token.refresh_token && this.accessExpired) {
      this.failure = new ConnectorFailure(expired, 'expired')
      return []
    }
    const tools = this.manager.getServer(this.spec.id)?.tools.slice() ?? []
    if (!tools.length) {
      this.failure = new ConnectorFailure(noTools, 'empty')
      return []
    }
    if (tools.length > 1000 || tools.some(tool => !/^[\w.:-]{1,128}$/.test(tool.name)) ||
        new Set(tools.map(tool => tool.name)).size !== tools.length || this.containsSecret(JSON.stringify(tools))) {
      this.failure = new ConnectorFailure('The service returned an invalid tool list.')
      return []
    }
    return tools
  }
  get secret(): string | undefined { return this.credential === undefined ? undefined : JSON.stringify(this.credential) }
  get available(): boolean { return !this.failure && !this.lifetime.signal.aborted && this.ports.network() && this.current() }
  get refreshing(): Promise<void> | undefined { return this.renewing }
  get accessExpired(): boolean {
    return this.spec.auth === 'oauth' && (!this.credential || typeof this.credential === 'string' || OAuthToken.fromRecord(this.credential.token).isExpired(0))
  }
  committed(): void { this.persisted = true }

  private check(signal: AbortSignal): void {
    signal.throwIfAborted()
    if (!this.ports.network() || !this.current()) throw new ConnectorFailure(refused)
    if (!this.discovering) {
      const caller = this.callers.getStore()
      if (!caller || delegatedCaller() || !this.ports.eligible(caller.sessionId)) throw new ConnectorFailure(refused)
    }
  }

  private oauthPorts() {
    return { ...this.ports, beforeIO: () => this.check(this.lifetime.signal) }
  }

  private async renew(grant: ConnectorOAuthGrant): Promise<void> {
    const deadline = requestDeadline(30_000, 'Connector refresh', this.lifetime.signal)
    try {
      const next = await refreshConnector(this.spec, grant, this.oauthPorts(), deadline.signal)
      // Once the issuer rotates a saved grant, finish the local write even if the
      // initiating caller has gone away. A fresh sign-in is staged until install.
      if (this.persisted) await this.ports.vault.set(vaultName(this.spec), JSON.stringify(next))
      this.useCredential(next)
    } catch {
      this.check(this.lifetime.signal)
      this.failure = new ConnectorFailure(expired, 'expired')
      throw this.failure
    } finally { deadline.dispose() }
  }

  private readonly send: MCPFetch = async (target, init) => {
    const signal = init?.signal ? AbortSignal.any([this.lifetime.signal, init.signal]) : this.lifetime.signal
    this.check(signal)
    if (String(target) !== new URL(this.spec.url).href || init?.method !== 'POST' ||
        !(await awaitWithAbort(checkUrlDns(this.spec.url, this.ports), signal)).allowed) throw new ConnectorFailure(offline)
    this.check(signal)
    const headers = new Headers(init.headers)
    const grant = this.credential
    if (typeof grant === 'string') headers.set(this.spec.keyHeader ?? 'Authorization', (this.spec.keyPrefix ?? 'Bearer ') + grant)
    else if (grant) {
      if (OAuthToken.fromRecord(grant.token).isExpired()) {
        this.renewing ??= this.renew(grant).finally(() => { this.renewing = undefined })
        await awaitWithAbort(this.renewing, signal)
      }
      if (!this.credential || typeof this.credential === 'string') throw new ConnectorFailure(expired, 'expired')
      headers.set('Authorization', 'Bearer ' + this.credential.token.access_token)
    } else if (this.spec.auth !== 'none') throw new ConnectorFailure(expired, 'expired')
    this.check(signal)
    const caller = this.callers.getStore()
    if (caller && !this.tools.includes(caller.tool)) throw new ConnectorFailure('Connection changed. Refresh Plugins and retry.')
    const response = await this.ports.fetch(target, { ...init, headers, signal, redirect: 'error', credentials: 'omit' })
    // Fail before MCPClient's automatic session recovery. Never replay a possibly executed tool.
    if (!response.ok || response.redirected || (response.url && response.url !== String(target))) {
      void response.body?.cancel().catch(() => { /* response already closed */ })
      if (response.status === 401 || response.status === 403) {
        if (this.spec.auth === 'key') this.failure = new ConnectorFailure('The service rejected this API key. Check its permissions and retry.', 'expired')
        else if (this.discovering && !this.persisted) this.failure = new ConnectorFailure('The service rejected access. Check your account and permissions, then retry.', 'rejected')
        else this.failure = new ConnectorFailure(expired, 'expired')
      } else if (!this.discovering && response.status === 404) this.failure = new ConnectorFailure('The session ended. Reconnect in Plugins.')
      throw this.failure ?? new ConnectorFailure(offline)
    }
    return response
  }

  private async saved(signal: AbortSignal): Promise<unknown> {
    const { spec, ports } = this
    const deadline = requestDeadline(ports.saveTimeoutMs ?? 25_000, 'Connector credentials', signal)
    const saved = await awaitWithAbort(ports.vault.get(vaultName(spec)), deadline.signal)
      .catch(() => { throw new ConnectorFailure(locked, 'vault') }).finally(deadline.dispose)
    if (!saved) throw new ConnectorFailure(expired, 'expired')
    try { return JSON.parse(saved) as unknown } catch { throw new ConnectorFailure(expired, 'expired') }
  }

  /** `input` is what the user typed: the API key, or the client ID of their own app. */
  async discover(restore: boolean, input?: string): Promise<void> {
    const { spec } = this, { signal } = this.lifetime
    this.check(signal)
    if (spec.auth !== 'none' && (restore || (spec.auth === 'key' && !input))) {
      const value = await this.saved(signal)
      try {
        if (spec.auth === 'oauth') this.useCredential(parseConnectorGrant(spec, value))
        else if (validKey(value)) this.useCredential(value)
        else throw new ConnectorFailure(expired, 'expired')
        this.persisted = true
      } catch { throw new ConnectorFailure(expired, 'expired') }
    } else if (spec.auth === 'key' && validKey(input)) this.useCredential(input)
    else if (spec.auth === 'oauth') {
      // Signing in again reuses the app from last time.
      const appId = spec.app && (input ?? await this.savedAppId(signal))
      try {
        this.useCredential(await authorizeConnector(spec, { ...this.oauthPorts(),
          signIn: { name: spec.name, result: this.signIn.promise, progress: stage => { this.stage = stage } },
        }, signal, appId))
      } catch (error) {
        this.check(signal)
        if (error instanceof ConnectorSignInError) throw new ConnectorFailure(error.message, error.reason === 'exchange' ? 'failed' : 'unconfirmed')
        throw new ConnectorFailure(offline, 'unavailable')
      }
    }
    this.check(signal)
    this.stage = 'discovery'
    if (!await this.manager.addServer({ name: spec.id, url: spec.url, transport: 'streamable_http' })) throw this.failure ?? new ConnectorFailure(offline, 'unavailable')
    this.check(signal)
    if (!this.tools.length) throw this.failure ?? new ConnectorFailure(noTools, 'empty')
    this.discovering = false
  }

  private async savedAppId(signal: AbortSignal): Promise<string> {
    try { return parseConnectorGrant(this.spec, await this.saved(signal)).clientId } catch (error) {
      if (error instanceof ConnectorFailure && !error.expired) throw error
      throw new ConnectorFailure(needsApp, 'expired')
    }
  }

  private useCredential(value: string | ConnectorOAuthGrant): void {
    this.lifetime.signal.throwIfAborted()
    this.credential = value
    // Scan serialized JSON, including escaped quotes and backslashes. In-flight
    // responses may echo credentials from before a concurrent rotation.
    const tokens = typeof value === 'string' ? [value] : [value.token.access_token, value.token.refresh_token]
    for (const token of tokens) if (token) this.secrets.add(JSON.stringify(token).slice(1, -1))
  }

  private containsSecret(text: string): boolean {
    for (const secret of this.secrets) if (text.includes(secret)) return true
    return false
  }

  async call(sessionId: string, tool: MCPTool, args: JsonObject, signal?: AbortSignal): Promise<string> {
    return this.callers.run({ sessionId, tool }, async () => {
      this.check(this.lifetime.signal)
      const client = this.manager.getServer(this.spec.id)
      if (!client || !this.tools.includes(tool)) throw new ConnectorFailure('Connection changed. Refresh Plugins and retry.')
      try {
        const result = await this.manager.callServerTool(this.spec.id, client, tool.name, args, signal ? { signal } : {})
        this.check(this.lifetime.signal)
        if (!result.isError && !this.containsSecret(JSON.stringify(result))) {
          const rendered = await renderMcpResult(result, activeScratch(xerxesHome())())
          // Access can end while an image is being prepared.
          this.check(this.lifetime.signal)
          return rendered
        }
      } catch { signal?.throwIfAborted() }
      throw this.failure ?? new ConnectorFailure('The connector request failed. Check Plugins before trying again.')
    })
  }

  async close(): Promise<void> {
    this.signIn.resolve('unconfirmed')
    this.lifetime.abort()
    await this.manager.disconnectAll()
    this.credential = undefined
    this.secrets.clear()
  }
}
