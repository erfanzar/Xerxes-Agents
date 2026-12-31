// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { join } from 'node:path'
import { awaitWithAbort, requestDeadline } from '../auth/oauthFlows.js'
import { CLIENT_ID, mcpConnector, type ConnectorStage, type McpConnector } from '../client/mcpConnectorCatalog.js'
import type { ToolRegistry } from '../executors/toolRegistry.js'
import type { DnsLookup } from '../security/urlSafety.js'
import { mcpRuntimeToolName } from '../tools/mcpTools.js'
import { canUseHostedMcpName } from './configured.js'
import { ConnectorFailure, ConnectorSession, validKey, vaultName } from './connectorSession.js'
import { CONNECTOR_DATA_METADATA_KEY, delegatedCaller, delegatedMetadata } from './googleIsolation.js'
import type { MCPManager } from './manager.js'
import { McpSettingsStore } from './settingsStore.js'
import type { MCPFetch, MCPServerConfig } from './types.js'

export interface ConnectorPorts {
  readonly store: McpSettingsStore
  readonly manual: McpSettingsStore
  readonly managers: () => Iterable<MCPManager>
  readonly vault: { get(name: string): Promise<string | null>; set(name: string, value: string): Promise<void>; delete(name: string): Promise<void> }
  readonly network: () => boolean
  readonly eligible: (sessionId: string) => boolean
  readonly changed: () => void
  readonly fetch: MCPFetch
  readonly saveTimeoutMs?: number
  readonly dnsLookup?: DnsLookup
  readonly open: (url: string) => Promise<void>
}

interface Connection {
  id: string; installed: boolean; tools: string[]; readonly?: boolean; error?: string
  stage?: ConnectorStage
  state: 'pending' | 'connected' | 'failed' | 'expired' | 'disconnected' | 'disabled'
}
type Result = { ok: true; connections: Connection[] } | { ok: false; error: string }
interface Pending {
  session: ConnectorSession
  owner?: object
  trusted?: () => boolean
  committing: false | 'saving' | 'writing'
  done: Promise<void>
}
const invalid = { ok: false, error: 'Invalid plugin action. Refresh Plugins and retry.' } as const
const conflict = 'This name is already in use. Review your custom MCP servers.'
const settingsError = 'Could not save this connection. Refresh Plugins and check file access.'
const vaultError = 'Could not update the system credential store. Unlock it and retry.'
const vaultTimeout = 'The system credential store timed out. Check for an unlock prompt, then retry.'

// Only a catalog ID and its exact endpoint are persisted. Never turn this file into
// transport options: even a local edit cannot supply a command, header or new URL.
function endpoint(spec: McpConnector, readonly: boolean): McpConnector {
  return readonly && spec.readonlyUrl ? { ...spec, url: spec.readonlyUrl, ...(spec.id === 'linear' ? { scopes: ['read'] } : {}) } : spec
}
function savedSpec(config: MCPServerConfig): McpConnector | undefined {
  const spec = mcpConnector(config.name)
  if (!spec || config.transport !== 'streamable_http' || !config.url || (config.url !== spec.url && config.url !== spec.readonlyUrl) ||
      Object.keys(config).some(k => !['name', 'transport', 'url'].includes(k))) return undefined
  return endpoint(spec, config.url === spec.readonlyUrl)
}

/** A daemon-owned account list, not a second source of workspace or external ACP configuration. */
export class HostedConnectors {
  private readonly active = new Map<string, ConnectorSession>()
  private readonly failures = new Map<string, { failure: ConnectorFailure; url: string }>()
  private readonly pending = new Map<string, Pending>()
  private readonly draining = new Set<string>()
  private readonly removing = new Set<string>()
  private restored = false
  private closed = false
  constructor(private readonly ports: ConnectorPorts) {}

  private available(id: string): boolean {
    const { manual, managers } = this.ports
    return !manual.read().servers.some(s => s.name.toLowerCase() === id) && [...managers()].every(m => canUseHostedMcpName(m, manual.path, id))
  }

  private status(): Result {
    const { servers } = this.ports.store.read()
    const installed = new Map(servers.map(s => [s.name, s]))
    const connections: Connection[] = []
    for (const id of new Set([...installed.keys(), ...this.pending.keys(), ...this.failures.keys()])) {
      const spec = mcpConnector(id), config = installed.get(id), live = this.active.get(id), job = this.pending.get(id)
      if (!spec) continue
      const disabled = config && (!savedSpec(config) || !this.available(id))
      const tools = !job && !disabled && !this.draining.has(id) && live && live.spec.url === config?.url ? live.tools : []
      const attempt = this.failures.get(id)
      const failure = job ? undefined : attempt?.failure ?? live?.failure
      const state = job ? 'pending' : disabled ? 'disabled' : tools.length ? 'connected'
        : failure?.expired ? 'expired' : failure ? 'failed' : 'disconnected'
      connections.push({ id, state, installed: !!config, tools: state === 'connected' ? tools.map(t => t.name) : [],
        ...(job ? { stage: job.committing ? 'saving' : job.session.stage } : {}),
        // A failed first sign-in has no saved config. Retry must not silently request write access.
        ...(spec.readonlyUrl ? { readonly: (job?.session.spec.url ?? config?.url ?? attempt?.url) === spec.readonlyUrl } : {}),
        ...(disabled ? { error: 'This plugin conflicts with local settings. Disconnect it or review your MCP servers.' } : failure ? { error: failure.message } : {}) })
    }
    return { ok: true, connections }
  }

  // Restoration is opt-in at the host boundary: only a local Desktop initialization
  // can trigger it. Passive inventory reads never contact a provider or start a process.
  async restore(owner?: object, trusted?: () => boolean): Promise<void> {
    if (this.closed || this.restored || !this.ports.network() || trusted?.() === false) return
    const snapshot = this.ports.store.read()
    this.restored = true
    const jobs: Promise<void>[] = []
    for (const config of snapshot.servers) {
      const spec = savedSpec(config)
      if (spec && !this.active.has(spec.id) && !this.pending.has(spec.id) && !this.removing.has(spec.id) && this.available(spec.id)) {
        jobs.push(this.start(spec, snapshot.revision, spec, true, undefined, owner, trusted).done)
      }
    }
    await Promise.all(jobs)
  }

  async settings(params: Record<string, unknown>, owner?: object, trusted?: () => boolean): Promise<Result> {
    if (this.closed || !this.ports.network()) return { ok: false, error: 'Plugins require network access. Switch out of private mode.' }
    const { action, id, key, client_id, readonly } = params
    const connecting = action === 'connect' || action === 'reconnect'
    const fields = connecting ? ['action', 'id', 'key', 'client_id', 'readonly'] : action === 'status' ? ['action'] : ['action', 'id']
    if (Object.keys(params).some(k => !fields.includes(k))) return invalid
    try {
      if (trusted?.() === false) return invalid
      if (action === 'status') return this.status()
      if (typeof id !== 'string') return invalid
      if (this.draining.has(id)) return { ok: false, error: 'Still waiting for the system credential store. Finish unlocking it before retrying.' }
      const spec = mcpConnector(id), pending = this.pending.get(id)
      if (!spec || this.removing.has(id)) return invalid
      if (action === 'cancel' && pending && !pending.committing && pending.owner === owner) {
        this.cancel(id, pending)
        return this.status()
      }
      if (pending) return { ok: false, error: 'Another connection is in progress.' }
      const snapshot = this.ports.store.read(), config = snapshot.servers.find(s => s.name === id), saved = config && savedSpec(config)
      if (action === 'disconnect' && config) {
        this.removing.add(id)
        try {
          const live = this.active.get(id)
          await live?.refreshing?.catch(() => undefined)
          if (this.closed || !this.ports.network() || trusted?.() === false) return invalid
          const removed = this.ports.store.remove(id, snapshot.revision)
          if (saved && saved.auth !== 'none') {
            try { await this.ports.vault.delete(vaultName(saved)) }
            catch {
              // Keep a locked vault entry reachable for retry, without overwriting a concurrent edit.
              this.ports.store.replace(config, removed.revision, true)
              throw new ConnectorFailure(vaultError)
            }
          }
          this.active.delete(id); this.failures.delete(id)
          await live?.close()
          this.ports.changed()
          return this.status()
        } finally { this.removing.delete(id) }
      }
      if (!connecting || (action === 'connect') === !!config || (config && !saved) ||
        (readonly !== undefined && (typeof readonly !== 'boolean' || !spec.readonlyUrl)) ||
        (key !== undefined && (spec.auth !== 'key' || !validKey(key))) || (spec.auth === 'key' && !config && !key) ||
        (client_id !== undefined && (!spec.app || typeof client_id !== 'string' || !CLIENT_ID.test(client_id))) || (spec.app && !config && !client_id)) return invalid
      if (!this.available(id)) return { ok: false, error: conflict }
      this.start(endpoint(spec, readonly === true || (readonly === undefined && !!config && config.url === spec.readonlyUrl)),
        snapshot.revision, saved, false, key ?? client_id, owner, trusted)
      return this.status()
    } catch (error) { return { ok: false, error: error instanceof ConnectorFailure ? error.message : settingsError } }
  }

  private start(spec: McpConnector, revision: string, saved: McpConnector | undefined, restoring: boolean, input?: string, owner?: object, trusted?: () => boolean): Pending {
    const { id } = spec
    const current = (): boolean => {
      if (this.closed || this.removing.has(id) || this.draining.has(id)) return false
      try {
        const job = this.pending.get(id)
        if (this.active.get(id) === session) {
          return (!job?.committing || job.session === session) && this.available(id) &&
            this.ports.store.read().servers.some(s => s.name === id && savedSpec(s)?.url === spec.url)
        }
        return job?.session === session && job.trusted?.() !== false && this.ports.store.read().revision === revision && this.available(id)
      } catch { return false } // Unreadable settings revoke access; never surface parser details through a tool.
    }
    const session = new ConnectorSession(spec, this.ports, current)
    const job: Pending = { session, committing: false, done: Promise.resolve(), ...(owner ? { owner } : {}), ...(trusted ? { trusted } : {}) }
    this.failures.delete(id); this.pending.set(id, job)
    job.done = this.install(job, revision, saved, restoring, input).then(() => {
      // Never derive a browser result from the catalog row: a failed reconnect can leave an
      // older session connected. Only this very installation can confirm its callback.
      const confirmed = this.pending.get(id) === job && this.active.get(id) === session && job.trusted?.() !== false &&
        session.available && !session.accessExpired && session.tools.length > 0
      session.signIn.resolve(confirmed ? 'connected' : 'unconfirmed')
    }).catch(error => {
      if (this.pending.get(id) !== job) return
      const failure = error instanceof ConnectorFailure ? error : new ConnectorFailure(settingsError, 'settings')
      this.failures.set(id, { failure, url: spec.url })
      session.signIn.resolve(failure.outcome)
    }).finally(async () => {
      if (this.pending.get(id) === job) this.pending.delete(id)
      if (this.active.get(id) !== session) await session.close()
    })
    return job
  }

  private async install(job: Pending, revision: string, saved: McpConnector | undefined, restoring: boolean, input?: string): Promise<void> {
    const { session } = job, { id } = session.spec
    await session.discover(restoring, input)
    await session.refreshing
    const deadline = requestDeadline(this.ports.saveTimeoutMs ?? 25_000, 'Connector save')
    const commit = this.commit(job, revision, saved, restoring, deadline.signal)
    try { await awaitWithAbort(commit, deadline.signal) }
    catch (error) {
      if (!deadline.signal.aborted) throw error
      // OS vault writes are not abortable. Refuse competing writes and use of the old session
      // until the in-flight write settles and the guarded rollback below has finished.
      if (job.committing === 'writing') {
        this.draining.add(id)
        const release = () => this.draining.delete(id)
        void commit.then(release, release)
      }
      throw new ConnectorFailure(vaultTimeout, 'vault')
    } finally { deadline.dispose() }
  }

  private async commit(job: Pending, revision: string, saved: McpConnector | undefined, restoring: boolean, signal: AbortSignal): Promise<void> {
    const { session } = job, { id, url } = session.spec, { vault, store } = this.ports
    const previous = this.active.get(id)
    const check = () => {
      signal.throwIfAborted()
      if (this.closed || !this.ports.network() || this.pending.get(id) !== job || job.trusted?.() === false || store.read().revision !== revision) throw new ConnectorFailure(settingsError, 'settings')
      if (!this.available(id)) throw new ConnectorFailure(conflict)
      if (session.accessExpired) throw new ConnectorFailure('Access expired before the connection could be saved. Reconnect in Plugins.', 'expired')
      if (!session.tools.length) throw session.failure ?? new ConnectorFailure(settingsError, 'settings')
    }
    check()
    job.committing = 'saving'
    await previous?.refreshing?.catch(() => undefined)
    check()
    const name = vaultName(session.spec), secret = session.secret
    let prior: string | null = null, updated = false
    if (!restoring && secret !== undefined) {
      prior = await vault.get(name).catch(() => { throw new ConnectorFailure(vaultError, 'vault') })
      check()
      job.committing = 'writing'
      await vault.set(name, secret).catch(() => { throw new ConnectorFailure(vaultError, 'vault') })
      updated = true
    }
    try {
      check()
      if (!restoring) store.replace({ name: id, url, transport: 'streamable_http' }, revision, !saved)
      session.committed()
      this.active.set(id, session)
    } catch (error) {
      if (updated && (!signal.aborted || await vault.get(name) === secret)) {
        if (prior === null) await vault.delete(name)
        else await vault.set(name, prior)
      }
      throw error
    }
    this.ports.changed()
    await previous?.close()
    const obsolete = new Set<string>()
    for (const old of [saved, previous?.spec]) {
      if (old && old.url !== url && old.auth !== 'none') obsolete.add(vaultName(old))
    }
    for (const old of obsolete) {
      signal.throwIfAborted()
      job.committing = 'writing'
      await vault.delete(old).catch(() => { throw new ConnectorFailure(vaultError) })
    }
  }

  private cancel(id: string, job: Pending): void {
    this.pending.delete(id)
    void job.session.close()
  }
  detach(owner: object): void {
    for (const [id, job] of this.pending) if (job.owner === owner) {
      if (job.committing) job.trusted = () => false
      else this.cancel(id, job)
    }
  }

  register(registry: ToolRegistry): string[] {
    const names: string[] = []
    for (const [id, session] of this.active) {
      if (!session.available) continue
      for (const tool of session.tools) {
        // Separate the runtime identity from a hand-configured server of the same name.
        const name = mcpRuntimeToolName(id, tool.name, 'hosted')
        registry.register({ type: 'function', function: { name, description: `MCP ${session.spec.name} / ${tool.name} (private Desktop). ${tool.description ?? ''}`, parameters: tool.inputSchema } },
          async (args, context, signal) => {
            if (delegatedCaller() || delegatedMetadata(context.metadata)) throw new ConnectorFailure('Hosted tools require a private local Desktop chat.')
            const result = await session.call(context.sessionId ?? '', tool, args, signal)
            context.metadata[CONNECTOR_DATA_METADATA_KEY] = true
            return result
          })
        names.push(name)
      }
    }
    return names
  }

  async close(): Promise<void> {
    this.closed = true
    const jobs = [...this.pending.values()]
    for (const [id, job] of this.pending) if (!job.committing) this.cancel(id, job)
    await Promise.all(jobs.map(j => j.done))
    await Promise.all([...this.active.values()].map(s => s.close()))
    this.active.clear()
  }

  eligible(sessionId: string): boolean {
    return !this.closed && this.ports.network() && !delegatedCaller() && this.ports.eligible(sessionId)
  }
}

export function desktopConnectors(home: string, host: Pick<ConnectorPorts, 'managers' | 'network' | 'eligible' | 'changed'>): HostedConnectors {
  const service = `ai.xerxes.connectors.${createHash('sha256').update(home).digest('hex')}`
  return new HostedConnectors({ ...host, store: new McpSettingsStore(join(home, 'connectors.json')), manual: new McpSettingsStore(join(home, 'mcp.json')),
    fetch, vault: {
      get: name => Bun.secrets.get({ service, name }),
      async set(name, value) { await Bun.secrets.set({ service, name, value }) },
      async delete(name) { await Bun.secrets.delete({ service, name }) },
    },
    async open(url) {
      const argv = process.platform === 'darwin' ? ['/usr/bin/open', url] : process.platform === 'win32'
        ? ['rundll32.exe', 'url.dll,FileProtocolHandler', url] : ['xdg-open', url]
      const child = Bun.spawn(argv, { stdin: 'ignore', stdout: 'ignore', stderr: 'ignore' })
      if (await child.exited !== 0) throw new ConnectorFailure('Open your browser and retry sign-in.')
    },
  })
}
