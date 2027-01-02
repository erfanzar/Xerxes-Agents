// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs'
import { chmod, lstat, mkdir, open, readFile, rename, rm } from 'node:fs/promises'
import { dirname, isAbsolute, join } from 'node:path'
import { isSshTarget } from '../daemon/sshTarget.js'
import { withFileLock } from '../session/daemonTranscript.js'
import { hubPaths } from './paths.js'

export type HubWorkspaceEndpoint =
  | { readonly kind: 'local'; readonly socketPath?: string }
  | { readonly kind: 'ssh'; readonly sshAlias: string; readonly remoteProjectDir: string; readonly remoteSocketPath?: string }

export type HubRouteVia = 'hub' | 'mac'
export type HubRouteEndpoint =
  | { readonly kind: 'local'; readonly socketPath: string }
  | { readonly kind: 'ssh'; readonly sshAlias: string; readonly remoteSocketPath: string }
export interface HubRoute { readonly via: HubRouteVia; readonly endpoint: HubRouteEndpoint }
export const MAX_MACHINE_ROUTES = 8
const ROUTE_ORDER: Readonly<Record<HubRouteVia, number>> = { hub: 0, mac: 1 }

export interface HubWorkspaceInput {
  readonly label: string
  readonly endpoint: HubWorkspaceEndpoint
  readonly projectDir: string
  readonly connection: { readonly autoConnect: boolean; readonly discover?: boolean }
  readonly consent: { readonly bootstrap: boolean; readonly update: boolean }
  readonly routes?: readonly HubRoute[]
}
export interface HubWorkspace extends HubWorkspaceInput { readonly id: string; readonly createdAt: string; readonly updatedAt: string }
export interface HubWorkspaceRegistrySnapshot { readonly version: 1; readonly revision: number; readonly workspaces: readonly HubWorkspace[] }
export interface WorkspaceRegistryOptions { readonly now?: () => Date; readonly generateId?: () => string }

export class HubRegistryError extends Error {
  constructor(readonly code: 'corrupt_registry' | 'invalid_input' | 'not_found', message: string) { super(message); this.name = 'HubRegistryError' }
}
export class HubRegistryConflictError extends Error {
  readonly code = 'revision_conflict'
  constructor(readonly expectedRevision: number, readonly actualRevision: number) {
    super(`Hub registry revision conflict: expected ${expectedRevision}, found ${actualRevision}; reload before retrying`)
    this.name = 'HubRegistryConflictError'
  }
}

const SSH_ALIAS = /^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$/
const SECRET_VALUE = /-----BEGIN|(?:ssh-(?:rsa|dss|ed25519)|ecdsa-sha2-\S+)\s+[A-Za-z0-9+/]{16,}|(?:password|passphrase|private[_ -]?key)\s*[:=]|\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}/i
const SECRET_KEY = /password|passphrase|secret|token|credential|private.?key|identity.?file/i
const invalid = (): never => { throw new HubRegistryError('invalid_input', 'Invalid workspace settings; use absolute paths and SSH aliases, never passwords or key material') }
const missing = (error: unknown): boolean => !!error && typeof error === 'object' && 'code' in error && error.code === 'ENOENT'
const bool = (value: unknown): boolean => (typeof value === 'boolean' ? value : invalid())

function object(value: unknown, keys: readonly string[]): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return invalid()
  const row = value as Record<string, unknown>
  if (Object.keys(row).some(key => !keys.includes(key))) return invalid()
  return row
}
function text(value: unknown, max = 4096): string {
  if (typeof value !== 'string' || !value.trim() || value.length > max || /[\x00-\x1f\x7f]/.test(value)) return invalid()
  return value
}
const absolute = (value: unknown): string => { const p = text(value); return isAbsolute(p) ? p : invalid() }
const unixSocket = (value: unknown): string => { const p = absolute(value); return p.includes(':') ? invalid() : p }
const timestamp = (value: unknown): string => { const r = text(value, 40); return Number.isFinite(Date.parse(r)) ? r : invalid() }
const revision = (value: unknown): number => (typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 && value < Number.MAX_SAFE_INTEGER ? value : invalid())

function rejectSecrets(value: unknown, depth = 0): void {
  if (depth > 12) return invalid()
  if (typeof value === 'string') { if (SECRET_VALUE.test(value)) return invalid() }
  else if (value && typeof value === 'object') {
    for (const [k, child] of Object.entries(value)) { if (SECRET_KEY.test(k)) return invalid(); rejectSecrets(child, depth + 1) }
  }
}

export function parseRoute(value: unknown): HubRoute {
  const row = object(value, ['via', 'endpoint'])
  if (row.via !== 'hub' && row.via !== 'mac') return invalid()
  const raw = object(row.endpoint, ['kind', 'socketPath', 'sshAlias', 'remoteSocketPath'])
  if (raw.kind === 'local') {
    object(raw, ['kind', 'socketPath'])
    return { via: row.via, endpoint: { kind: 'local', socketPath: unixSocket(raw.socketPath) } }
  }
  if (raw.kind === 'ssh') {
    object(raw, ['kind', 'sshAlias', 'remoteSocketPath'])
    if (typeof raw.sshAlias !== 'string' || !SSH_ALIAS.test(raw.sshAlias)) return invalid()
    return { via: row.via, endpoint: { kind: 'ssh', sshAlias: raw.sshAlias, remoteSocketPath: unixSocket(raw.remoteSocketPath) } }
  }
  return invalid()
}

function routes(value: unknown): HubRoute[] {
  if (value === undefined) return []
  if (!Array.isArray(value) || value.length > MAX_MACHINE_ROUTES) return invalid()
  const seen = new Set<string>(), parsed: HubRoute[] = []
  for (const item of value) {
    const route = parseRoute(item), key = JSON.stringify(route.endpoint)
    if (!seen.has(key)) { seen.add(key); parsed.push(route) }
  }
  return parsed.map((route, i) => ({ route, i }))
    .sort((a, b) => ROUTE_ORDER[a.route.via] - ROUTE_ORDER[b.route.via] || a.i - b.i).map(r => r.route)
}

function input(value: unknown): HubWorkspaceInput {
  rejectSecrets(value)
  const row = object(value, ['label', 'endpoint', 'projectDir', 'connection', 'consent', 'routes'])
  const connection = object(row.connection, ['autoConnect', 'discover'])
  const discover = connection.discover === undefined ? false : bool(connection.discover)
  const rawEp = object(row.endpoint, ['kind', 'socketPath', 'sshAlias', 'remoteProjectDir', 'remoteSocketPath'])
  let endpoint: HubWorkspaceEndpoint
  if (rawEp.kind === 'local') {
    object(rawEp, ['kind', 'socketPath'])
    endpoint = { kind: 'local', ...(rawEp.socketPath === undefined ? {} : { socketPath: absolute(rawEp.socketPath) }) }
  } else if (rawEp.kind === 'ssh') {
    object(rawEp, ['kind', 'sshAlias', 'remoteProjectDir', 'remoteSocketPath'])
    if (!isSshTarget(rawEp.sshAlias)) return invalid()
    const remoteSocketPath = rawEp.remoteSocketPath === undefined ? undefined : unixSocket(rawEp.remoteSocketPath)
    endpoint = {
      kind: 'ssh', sshAlias: rawEp.sshAlias, remoteProjectDir: discover ? '/' : absolute(rawEp.remoteProjectDir),
      ...(remoteSocketPath === undefined ? {} : { remoteSocketPath }),
    }
  } else return invalid()
  const consent = object(row.consent, ['bootstrap', 'update'])
  if (discover && row.projectDir !== undefined) absolute(row.projectDir)
  const projectDir = discover ? '/' : absolute(row.projectDir)
  if (endpoint.kind === 'ssh' && endpoint.remoteProjectDir !== projectDir) return invalid()
  const fallback = routes(row.routes)
  if (fallback.length > 0 && !discover) return invalid()
  return {
    label: text(row.label, 200), endpoint, projectDir,
    connection: { autoConnect: bool(connection.autoConnect), ...(discover ? { discover: true } : {}) },
    consent: { bootstrap: bool(consent.bootstrap), update: bool(consent.update) },
    ...(fallback.length > 0 ? { routes: fallback } : {}),
  }
}

function entry(value: unknown): HubWorkspace {
  rejectSecrets(value)
  const row = object(value, ['id', 'label', 'endpoint', 'projectDir', 'connection', 'consent', 'routes', 'createdAt', 'updatedAt'])
  const id = text(row.id, 100)
  if (!/^[a-zA-Z0-9_-]+$/.test(id)) return invalid()
  return {
    ...input({ label: row.label, endpoint: row.endpoint, projectDir: row.projectDir, connection: row.connection, consent: row.consent, ...(row.routes === undefined ? {} : { routes: row.routes }) }),
    id, createdAt: timestamp(row.createdAt), updatedAt: timestamp(row.updatedAt),
  }
}

/** Desktop makes a new random folder for every SSH connection, so a socket missing from one never comes back. */
const DESKTOP_SOCKET = /\/xd-[A-Za-z0-9]{6}\/rpc\.sock$/
const closedDesktopSocket = (path: string | undefined): boolean => path !== undefined && DESKTOP_SOCKET.test(path) && !existsSync(path)
const openRoutes = (rows: readonly HubRoute[] = []): readonly HubRoute[] => rows.filter(r => r.endpoint.kind !== 'local' || !closedDesktopSocket(r.endpoint.socketPath))

export class WorkspaceRegistry {
  constructor(readonly path = hubPaths().workspacesPath, private readonly options: WorkspaceRegistryOptions = {}) {}

  async load(): Promise<HubWorkspaceRegistrySnapshot> {
    let raw: string
    try {
      const info = await lstat(this.path)
      if (!info.isFile() || info.size > 1024 * 1024) throw new HubRegistryError('corrupt_registry', 'Hub registry must be a regular file no larger than 1 MiB; preserve it and repair manually')
      raw = await readFile(this.path, 'utf8')
    } catch (error) {
      if (missing(error)) return { version: 1, revision: 0, workspaces: [] }
      throw error
    }
    try {
      const row = object(JSON.parse(raw) as unknown, ['version', 'revision', 'workspaces'])
      if (row.version !== 1 || !Array.isArray(row.workspaces) || row.workspaces.length > 1000) return invalid()
      const workspaces = row.workspaces.map(entry)
      if (new Set(workspaces.map(w => w.id)).size !== workspaces.length) return invalid()
      return { version: 1, revision: revision(row.revision), workspaces }
    } catch {
      throw new HubRegistryError('corrupt_registry', 'Corrupt Hub workspace registry; original file preserved. Repair it manually before writing')
    }
  }

  async add(value: unknown, expectedRevision: number): Promise<HubWorkspaceRegistrySnapshot> {
    const settings = input(value)
    return this.mutate(expectedRevision, snap => {
      if (snap.workspaces.length >= 1000) return invalid()
      const now = this.now()
      return [...snap.workspaces, entry({ ...settings, id: this.nextId(), createdAt: now, updatedAt: now })]
    })
  }

  async update(id: string, patch: unknown, expectedRevision: number): Promise<HubWorkspaceRegistrySnapshot> {
    rejectSecrets(patch)
    const changes = object(patch, ['label', 'endpoint', 'projectDir', 'connection', 'consent'])
    return this.mutate(expectedRevision, snap => {
      if (!snap.workspaces.some(w => w.id === id)) throw new HubRegistryError('not_found', 'Unknown Hub workspace id')
      return snap.workspaces.map(w => (w.id === id ? entry({ ...w, ...changes, updatedAt: this.now() }) : w))
    })
  }

  async upsertMachine(machine: { readonly label: string; readonly socketPath: string }): Promise<{ readonly snapshot: HubWorkspaceRegistrySnapshot; readonly id: string; readonly created: boolean; readonly removed: readonly string[] }> {
    const settings = input({ label: machine.label, endpoint: { kind: 'local', socketPath: machine.socketPath }, projectDir: '/', connection: { autoConnect: true, discover: true }, consent: { bootstrap: false, update: false } })
    const socketPath = settings.endpoint.kind === 'local' ? settings.endpoint.socketPath : undefined
    let id = '', created = false, removed: string[] = []
    const snapshot = await this.retryMutate(snap => {
      removed = []
      const existing = snap.workspaces.find(r => r.connection.discover === true && r.endpoint.kind === 'local' && r.endpoint.socketPath === socketPath)
      const kept = snap.workspaces.filter(r => {
        if (r.connection.discover === true || r.endpoint.kind !== 'local' || r.endpoint.socketPath !== socketPath) return true
        removed.push(r.id); return false
      })
      if (existing) {
        id = existing.id; created = false
        return kept.map(r => (r.id === id && r.label !== settings.label ? entry({ ...r, label: settings.label, updatedAt: this.now() }) : r))
      }
      id = this.nextId(); created = true
      const now = this.now()
      return [...kept, entry({ ...settings, id, createdAt: now, updatedAt: now })]
    })
    return { snapshot, id, created, removed }
  }

  async upsertSshMachine(machine: { readonly label: string; readonly sshAlias: string; readonly remoteSocketPath: string }): Promise<{ readonly snapshot: HubWorkspaceRegistrySnapshot; readonly id: string; readonly created: boolean }> {
    const settings = input({ label: machine.label, endpoint: { kind: 'ssh', sshAlias: machine.sshAlias, remoteProjectDir: '/', remoteSocketPath: machine.remoteSocketPath }, projectDir: '/', connection: { autoConnect: true, discover: true }, consent: { bootstrap: false, update: false } })
    const sshAlias = settings.endpoint.kind === 'ssh' ? settings.endpoint.sshAlias : machine.sshAlias
    const remoteSocketPath = settings.endpoint.kind === 'ssh' ? settings.endpoint.remoteSocketPath : machine.remoteSocketPath
    let id = '', created = false
    const snapshot = await this.retryMutate(snap => {
      const existing = snap.workspaces.find(r => r.connection.discover === true && r.endpoint.kind === 'ssh' && r.endpoint.sshAlias === sshAlias)
      if (existing && existing.endpoint.kind === 'ssh') {
        id = existing.id; created = false
        if (existing.label === settings.label && existing.endpoint.remoteSocketPath === remoteSocketPath && existing.connection.autoConnect === true) return snap.workspaces
        return snap.workspaces.map(r => (r.id === id ? entry({
          ...r, label: settings.label,
          endpoint: { kind: 'ssh', sshAlias, remoteProjectDir: '/', ...(remoteSocketPath === undefined ? {} : { remoteSocketPath }) },
          connection: { autoConnect: true, discover: true }, updatedAt: this.now(),
        }) : r))
      }
      id = this.nextId(); created = true
      const now = this.now()
      return [...snap.workspaces, entry({ ...settings, id, createdAt: now, updatedAt: now })]
    })
    return { snapshot, id, created }
  }

  async replaceLocalMachineSocket(machineId: string, socketPath: string, label?: string): Promise<HubWorkspaceRegistrySnapshot> {
    const validatedSocket = unixSocket(socketPath)
    return this.retryMutate(snap => {
      const machine = this.findMachine(snap, machineId)
      if (machine.connection.discover !== true || machine.endpoint.kind !== 'local') return invalid()
      const nextLabel = label === undefined ? machine.label : text(label, 200)
      if (machine.endpoint.socketPath === validatedSocket && machine.label === nextLabel) return snap.workspaces
      return snap.workspaces.map(r => (r.id === machineId ? entry({ ...r, label: nextLabel, endpoint: { kind: 'local', socketPath: validatedSocket }, updatedAt: this.now() }) : r))
    })
  }

  async addRoute(machineId: string, value: unknown): Promise<{ readonly snapshot: HubWorkspaceRegistrySnapshot; readonly added: boolean }> {
    rejectSecrets(value)
    const route = parseRoute(value), key = JSON.stringify(route.endpoint)
    let added = false
    const snapshot = await this.retryMutate(snap => {
      added = false
      const machine = this.findMachine(snap, machineId)
      if (machine.connection.discover !== true) return invalid()
      const own = machine.endpoint.kind === 'local'
        ? JSON.stringify({ kind: 'local', socketPath: machine.endpoint.socketPath })
        : JSON.stringify({ kind: 'ssh', sshAlias: machine.endpoint.sshAlias, remoteSocketPath: machine.endpoint.remoteSocketPath })
      const existing = openRoutes(machine.routes)
      if (key === own || existing.some(r => JSON.stringify(r.endpoint) === key)) return snap.workspaces
      if (existing.length >= MAX_MACHINE_ROUTES) return invalid()
      added = true
      return snap.workspaces.map(r => (r.id === machineId ? entry({ ...r, routes: [...existing, route], updatedAt: this.now() }) : r))
    })
    return { snapshot, added }
  }

  async removeRoute(machineId: string, value: unknown): Promise<HubWorkspaceRegistrySnapshot> {
    const key = JSON.stringify(parseRoute(value).endpoint)
    const current = await this.load()
    return this.mutate(current.revision, snap => {
      const machine = this.findMachine(snap, machineId)
      const kept = (machine.routes ?? []).filter(r => JSON.stringify(r.endpoint) !== key)
      if (kept.length === (machine.routes ?? []).length) return snap.workspaces
      return snap.workspaces.map(r => {
        if (r.id !== machineId) return r
        const { routes: _r, ...rest } = r
        return entry({ ...rest, ...(kept.length > 0 ? { routes: kept } : {}), updatedAt: this.now() })
      })
    })
  }

  /** Forget Desktop connections that closed, and a machine known only through them once the same one is linked over SSH. */
  async dropClosedDesktopLinks(): Promise<HubWorkspaceRegistrySnapshot> {
    return this.retryMutate(snap => {
      const overSsh = new Set(snap.workspaces.filter(w => w.connection.discover === true && w.endpoint.kind === 'ssh').map(w => w.label))
      return snap.workspaces.flatMap(w => {
        if (w.connection.discover !== true) return [w]
        const { routes: saved = [], ...rest } = w, kept = openRoutes(saved)
        if (w.endpoint.kind === 'local' && closedDesktopSocket(w.endpoint.socketPath) && kept.length === 0 && overSsh.has(w.label)) return []
        return kept.length === saved.length ? [w] : [entry({ ...rest, ...(kept.length > 0 ? { routes: kept } : {}), updatedAt: this.now() })]
      })
    })
  }

  async remove(id: string, expectedRevision: number): Promise<HubWorkspaceRegistrySnapshot> {
    return this.mutate(expectedRevision, snap => {
      if (!snap.workspaces.some(w => w.id === id)) throw new HubRegistryError('not_found', 'Unknown Hub workspace id')
      return snap.workspaces.filter(w => w.id !== id)
    })
  }

  async importMachines(expectedRevision: number, machinesPath = join(dirname(dirname(this.path)), 'machines.json')): Promise<HubWorkspaceRegistrySnapshot> {
    let raw: string
    try { raw = await readFile(machinesPath, 'utf8') } catch (error) { if (missing(error)) raw = '{"machines":[]}'; else throw error }
    let imported: HubWorkspaceInput[]
    try {
      if (Buffer.byteLength(raw) > 1024 * 1024) return invalid()
      const row = object(JSON.parse(raw) as unknown, ['machines'])
      if (!Array.isArray(row.machines) || row.machines.length > 100) return invalid()
      const aliases = new Set<string>()
      imported = row.machines.map(value => {
        rejectSecrets(value)
        const m = object(value, ['alias', 'target', 'workspacePath'])
        const label = text(m.alias, 64)
        if (!/^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$/.test(label) || aliases.has(label)) return invalid()
        aliases.add(label)
        return input({ label, endpoint: { kind: 'ssh', sshAlias: m.target, remoteProjectDir: m.workspacePath }, projectDir: m.workspacePath, connection: { autoConnect: false }, consent: { bootstrap: false, update: false } })
      })
    } catch { throw new HubRegistryError('invalid_input', 'Invalid machines configuration; nothing imported and source preserved') }
    return this.mutate(expectedRevision, snap => {
      const workspaces = [...snap.workspaces]
      for (const s of imported) {
        if (workspaces.some(w => w.projectDir === s.projectDir && w.endpoint.kind === 'ssh' && s.endpoint.kind === 'ssh' && w.endpoint.sshAlias === s.endpoint.sshAlias)) continue
        const now = this.now()
        workspaces.push(entry({ ...s, id: this.nextId(), createdAt: now, updatedAt: now }))
      }
      return workspaces
    })
  }

  private now(): string { return (this.options.now?.() ?? new Date()).toISOString() }
  private nextId(): string { return this.options.generateId?.() ?? crypto.randomUUID() }
  private findMachine(snap: HubWorkspaceRegistrySnapshot, id: string): HubWorkspace {
    const machine = snap.workspaces.find(r => r.id === id)
    if (!machine) throw new HubRegistryError('not_found', 'Unknown Hub machine id')
    return machine
  }

  private async retryMutate(change: (snap: HubWorkspaceRegistrySnapshot) => readonly HubWorkspace[]): Promise<HubWorkspaceRegistrySnapshot> {
    for (let attempt = 0; ; attempt += 1) {
      const current = await this.load()
      try { return await this.mutate(current.revision, change) } catch (error) {
        if (error instanceof HubRegistryConflictError && attempt < 4) continue
        throw error
      }
    }
  }

  private async mutate(expected: number, change: (snapshot: HubWorkspaceRegistrySnapshot) => readonly HubWorkspace[]): Promise<HubWorkspaceRegistrySnapshot> {
    revision(expected)
    await mkdir(dirname(this.path), { recursive: true, mode: 0o700 })
    await chmod(dirname(this.path), 0o700)
    const lock = `${this.path}.lock`
    return withFileLock(lock, async () => {
      await chmod(lock, 0o600)
      const current = await this.load()
      if (current.revision !== expected) throw new HubRegistryConflictError(expected, current.revision)
      const workspaces = change(current)
      if (workspaces.length > 1000 || new Set(workspaces.map(w => w.id)).size !== workspaces.length) return invalid()
      if (JSON.stringify(workspaces) === JSON.stringify(current.workspaces)) return current
      const next: HubWorkspaceRegistrySnapshot = { version: 1, revision: current.revision + 1, workspaces }
      const content = `${JSON.stringify(next, null, 2)}\n`
      if (Buffer.byteLength(content) > 1024 * 1024) return invalid()
      const temporary = `${this.path}.${crypto.randomUUID()}.tmp`
      try {
        const file = await open(temporary, 'wx', 0o600)
        try { await file.writeFile(content, 'utf8'); await file.sync() } finally { await file.close() }
        await rename(temporary, this.path)
      } finally { await rm(temporary, { force: true }) }
      return next
    }, { label: 'Hub workspace registry', staleMs: 30000, waitMs: 5000 })
  }
}
