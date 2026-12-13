// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { realpath } from 'node:fs/promises'
import { basename } from 'node:path'
import type { LspAdapter, LspRequest } from '../tools/claudeTools/search.js'
import { WorkspacePathResolver } from '../tools/pathSafety.js'
import { parseLspConfig, type LspServerConfig } from './config.js'
import { LspHost, raceAbort, type LspCompletionItem, type LspHostOptions } from './host.js'

type Host = LspAdapter & { readonly connected?: boolean; close(): Promise<void>; complete?: LspHost['complete'] }
interface Entry { controller: AbortController; host: Promise<Host>; resolved?: Host; stopping?: Promise<void>; cleanupFailed?: boolean }
export interface LspServerHealth { readonly name: string; readonly languageId: string; readonly extensions: readonly string[]; readonly state: 'disabled' | 'idle' | 'starting' | 'stopping' | 'ready' | 'failed' | 'closed'; readonly detail?: string }
const cancelled = () => new DOMException('LSP request cancelled', 'AbortError'), serverNameOf = (k: string) => (JSON.parse(k) as [string, string])[1]

/** One host per canonical workspace/server. A caller cancellation never owns shared startup. */
export class LspManager {
  private servers: readonly LspServerConfig[]; private readonly entries = new Map<string, Entry>(); private readonly failedStarts = new Set<string>()
  private closing: Promise<void> | undefined; private reconfiguring = false
  constructor(config: unknown, private readonly start: (options: LspHostOptions, signal: AbortSignal) => Promise<Host> = LspHost.start) { this.servers = parseLspConfig(config) }
  get configured(): boolean { return this.servers.some(s => s.enabled) }
  private assertOpen(signal?: AbortSignal): void { if (this.closing) throw new Error('LSP manager is closed'); if (signal?.aborted) throw cancelled() }

  async reconfigure(value: unknown, commit: () => undefined, signal?: AbortSignal): Promise<void> {
    const servers = parseLspConfig(value); this.assertOpen(signal)
    if (this.reconfiguring) throw new Error('LSP settings update already in progress')
    this.reconfiguring = true
    try {
      const prevNames = new Set(this.servers.map(s => s.name))
      const changed = new Set([...this.servers.filter(b => JSON.stringify(b) !== JSON.stringify(servers.find(a => a.name === b.name))).map(s => s.name), ...servers.filter(a => !prevNames.has(a.name)).map(s => s.name)])
      const results = await Promise.allSettled([...this.entries.keys()].filter(k => changed.has(serverNameOf(k))).map(k => this.releaseKey(k)))
      if (results.some(r => r.status === 'rejected')) throw new Error('Language server cleanup failed; settings were not saved')
      if (this.closing) throw new Error('LSP manager closed during settings update')
      if (signal?.aborted) throw cancelled()
      commit(); this.servers = servers
      for (const k of this.failedStarts) if (changed.has(serverNameOf(k))) this.failedStarts.delete(k)
    } finally { this.reconfiguring = false }
  }
  async health(root: string): Promise<readonly LspServerHealth[]> {
    const canonical = await realpath(root)
    return this.servers.map(s => {
      const key = JSON.stringify([canonical, s.name]), e = this.entries.get(key)
      const state = this.closing ? 'closed' : !s.enabled ? 'disabled' : e?.stopping ? 'stopping' : this.failedStarts.has(key) || e?.cleanupFailed || e?.resolved?.connected === false ? 'failed' : e?.resolved ? 'ready' : e ? 'starting' : 'idle'
      return { name: s.name, languageId: s.languageId, extensions: [...s.extensions], state, ...(state === 'failed' ? { detail: e?.cleanupFailed ? 'Language server cleanup failed; retry release before reconnecting.' : e?.resolved ? 'Language server disconnected; release its host before retrying.' : 'Language server initialization failed; check executable configuration and retry.' } : {}) }
    })
  }
  async release(root: string, name: string): Promise<void> {
    this.assertOpen(); if (!this.servers.some(s => s.name === name)) throw new Error('Unknown LSP server')
    const canonical = await realpath(root); this.assertOpen(); return this.releaseKey(JSON.stringify([canonical, name]))
  }
  private releaseKey(key: string): Promise<void> {
    const entry = this.entries.get(key)
    if (!entry) { this.failedStarts.delete(key); return Promise.resolve() }
    if (entry.stopping) return entry.stopping
    entry.controller.abort()
    return entry.stopping = Promise.resolve().then(async () => {
      let host: Host | undefined; try { host = await entry.host } catch {}
      if (host) await host.close()
      if (this.entries.get(key) === entry) this.entries.delete(key)
      this.failedStarts.delete(key)
    }).catch(() => { entry.cleanupFailed = true; throw new Error('Language server cleanup failed; no replacement was started') }).finally(() => { delete entry.stopping })
  }
  forWorkspace(root: string): LspAdapter {
    return { execute: async (req: LspRequest, signal?: AbortSignal) => { const { host, filePath } = await this.hostFor(root, req.filePath, signal); return host.execute({ ...req, filePath }, signal) } }
  }
  async complete(root: string, req: { readonly filePath: string; readonly text: string; readonly line: number; readonly character: number }, signal?: AbortSignal): Promise<{ readonly items: readonly LspCompletionItem[]; readonly incomplete: boolean }> {
    const { host, filePath } = await this.hostFor(root, req.filePath, signal)
    if (!host.complete) throw new Error('Language server does not support completion')
    return host.complete({ ...req, filePath }, signal)
  }
  private async hostFor(root: string, requestedPath: string, signal?: AbortSignal): Promise<{ host: Host; filePath: string }> {
    this.assertOpen(signal); if (this.reconfiguring) throw new Error('LSP settings update in progress; retry shortly')
    const canonical = await realpath(root), filePath = await new WorkspacePathResolver(canonical).resolve(requestedPath)
    if (this.reconfiguring) throw new Error('LSP settings update in progress; retry shortly')
    const name = basename(filePath).toLowerCase(), maxExt = (c: LspServerConfig) => Math.max(-1, ...c.extensions.filter(e => name.endsWith(e.toLowerCase())).map(e => e.length))
    const server = this.servers.filter(c => c.enabled && maxExt(c) >= 0).sort((a, b) => maxExt(b) - maxExt(a))[0]
    if (!server) throw new Error('No enabled LSP server is configured for this file type')
    this.assertOpen(signal)
    const key = JSON.stringify([canonical, server.name]); let entry = this.entries.get(key)
    if (!entry) {
      if (this.entries.size >= 32) throw new Error('LSP workspace/server limit reached; close the runtime to release hosts')
      this.failedStarts.delete(key)
      const controller = new AbortController(), host = Promise.resolve().then(() => this.start({ ...server, cwd: canonical }, controller.signal))
      const owned: Entry = entry = { controller, host }; this.entries.set(key, owned)
      void host.then(r => { owned.resolved = r }, () => { if (this.entries.get(key) === owned && !owned.stopping) { this.entries.delete(key); if (!this.closing) { this.failedStarts.add(key); if (this.failedStarts.size > 32) this.failedStarts.delete(this.failedStarts.values().next().value!) } } })
    }
    if (entry.stopping || entry.cleanupFailed) throw new Error('Language server is stopping or requires cleanup; retry after release completes')
    const host = await raceAbort(entry.host, signal)
    if (entry.stopping || entry.cleanupFailed || this.entries.get(key) !== entry) throw new Error('Language server was released during this request; retry')
    this.assertOpen(signal); return { host, filePath }
  }
  close(): Promise<void> {
    if (this.closing) return this.closing
    const entries = [...this.entries.values()]; for (const e of entries) e.controller.abort()
    return this.closing = Promise.allSettled(entries.map(async e => {
      if (e.stopping) try { await e.stopping; return } catch {}
      let host: Host; try { host = await e.host } catch { return }
      await host.close()
    })).then(results => {
      this.entries.clear(); this.failedStarts.clear()
      const errors = results.filter(r => r.status === 'rejected').map(r => r.reason)
      if (errors.length) throw new AggregateError(errors, 'Failed to close language servers')
    })
  }
}
