// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto'

import type { JsonValue } from '../types/toolCalls.js'

export type WorkspaceMetadata = Readonly<Record<string, JsonValue>>

export interface WorkspaceIdentityRecord {
  readonly workspace_id: string
  readonly name: string
  readonly root_path: string | null
  readonly created_at: string
  readonly metadata: WorkspaceMetadata
}

export interface WorkspaceIdentityOptions {
  readonly createdAt?: string
  readonly metadata?: Readonly<Record<string, JsonValue>>
  readonly name: string
  readonly rootPath?: string | null
  readonly workspaceId: string
}

export class WorkspaceIdentity {
  readonly createdAt: string
  readonly metadata: WorkspaceMetadata
  readonly name: string
  readonly rootPath: string | null
  readonly workspaceId: string

  constructor(options: WorkspaceIdentityOptions) {
    this.workspaceId = options.workspaceId
    this.name = options.name
    this.rootPath = options.rootPath ?? null
    this.createdAt = options.createdAt ?? ''
    this.metadata = copyMetadata(options.metadata ?? {})
    Object.freeze(this)
  }

  toRecord(): WorkspaceIdentityRecord {
    return Object.freeze({
      workspace_id: this.workspaceId, name: this.name, root_path: this.rootPath,
      created_at: this.createdAt, metadata: copyMetadata(this.metadata),
    })
  }
  toJSON(): WorkspaceIdentityRecord { return this.toRecord() }

  static fromRecord(value: unknown): WorkspaceIdentity {
    if (!isPlainRecord(value)) throw new TypeError('workspace identity must be an object')
    if (typeof value.workspace_id !== 'string' || typeof value.name !== 'string') {
      throw new TypeError('workspace identity must contain workspace_id and name strings')
    }
    const rootPath = Object.hasOwn(value, 'root_path')
      ? (value.root_path === null || typeof value.root_path === 'string' ? value.root_path : (() => { throw new TypeError('workspace identity root_path must be a string or null') })())
      : null
    const createdAt = Object.hasOwn(value, 'created_at')
      ? (typeof value.created_at === 'string' ? value.created_at : (() => { throw new TypeError('workspace identity created_at must be a string') })())
      : ''
    const metadata = Object.hasOwn(value, 'metadata')
      ? (isPlainRecord(value.metadata) ? copyMetadata(value.metadata) : (() => { throw new TypeError('workspace identity metadata must be a JSON object') })())
      : {}
    return new WorkspaceIdentity({ workspaceId: value.workspace_id, name: value.name, rootPath, createdAt, metadata })
  }
}

export interface WorkspaceManagerOptions { readonly idFactory?: () => string; readonly clock?: () => Date }
export interface CreateWorkspaceOptions {
  readonly metadata?: Readonly<Record<string, JsonValue>>
  readonly name: string
  readonly rootPath?: string | null
  readonly workspaceId?: string
}

export class WorkspaceManager {
  private readonly clock: () => Date
  private readonly idFactory: () => string
  private readonly workspaces = new Map<string, WorkspaceIdentity>()

  constructor(options: WorkspaceManagerOptions = {}) {
    this.idFactory = options.idFactory ?? (() => randomUUID().replaceAll('-', ''))
    this.clock = options.clock ?? (() => new Date())
  }

  createWorkspace(options: CreateWorkspaceOptions): WorkspaceIdentity {
    const id = options.workspaceId || this.idFactory()
    if (!id.trim()) throw new TypeError('workspace id factory returned an empty identifier')
    const now = this.clock()
    if (!(now instanceof Date) || !Number.isFinite(now.getTime())) throw new TypeError('workspace manager clock must return a valid Date')
    const ws = new WorkspaceIdentity({
      workspaceId: id, name: options.name, createdAt: now.toISOString(),
      ...(options.rootPath === undefined ? {} : { rootPath: options.rootPath }),
      ...(options.metadata === undefined ? {} : { metadata: options.metadata }),
    })
    this.workspaces.set(ws.workspaceId, ws)
    return WorkspaceIdentity.fromRecord(ws.toRecord())
  }

  getWorkspace(workspaceId: string): WorkspaceIdentity | undefined {
    const ws = this.workspaces.get(workspaceId)
    return ws ? WorkspaceIdentity.fromRecord(ws.toRecord()) : undefined
  }

  listWorkspaces(): readonly WorkspaceIdentity[] {
    return Object.freeze([...this.workspaces.values()].map(ws => WorkspaceIdentity.fromRecord(ws.toRecord())))
  }
}

function copyMetadata(metadata: Readonly<Record<string, unknown>>): WorkspaceMetadata {
  const copied: Record<string, JsonValue> = {}
  for (const [k, v] of Object.entries(metadata)) copied[k] = copyJsonValue(v)
  return Object.freeze(copied)
}

function copyJsonValue(value: unknown): JsonValue {
  if (value === null || typeof value === 'boolean' || typeof value === 'string') return value
  if (typeof value === 'number') {
    if (Number.isFinite(value)) return value
    throw new TypeError('workspace metadata must contain JSON-serializable values')
  }
  if (Array.isArray(value)) return Object.freeze(value.map(copyJsonValue)) as unknown as JsonValue
  if (isPlainRecord(value)) return copyMetadata(value) as JsonValue
  throw new TypeError('workspace metadata must contain JSON-serializable values')
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}
