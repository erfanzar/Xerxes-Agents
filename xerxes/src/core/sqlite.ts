// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database, type SQLQueryBindings, type Statement } from 'bun:sqlite'
import { mkdirSync } from 'node:fs'
import { dirname } from 'node:path'

export interface TunedSqliteOptions {
  readonly busyTimeoutMs?: number; readonly cacheSizeKb?: number; readonly create?: boolean
  readonly foreignKeys?: boolean; readonly readonly?: boolean; readonly synchronous?: 'FULL' | 'NORMAL' | 'OFF'; readonly wal?: boolean
}

export function openTunedSqlite(path: string, options: TunedSqliteOptions = {}): Database {
  const isMemory = path === ':memory:', isReadonly = options.readonly === true
  if (!isMemory && !isReadonly && options.create !== false) mkdirSync(dirname(path), { recursive: true })
  const db = new Database(path, { ...(isReadonly ? { readonly: true } : {}), ...(options.create === undefined ? {} : { create: options.create }) })
  db.exec(`PRAGMA busy_timeout = ${Math.max(0, Math.trunc(options.busyTimeoutMs ?? 5_000))}`)
  db.exec('PRAGMA temp_store = MEMORY')
  db.exec(`PRAGMA cache_size = -${Math.max(512, Math.trunc(options.cacheSizeKb ?? 16_384))}`)
  if (options.foreignKeys) db.exec('PRAGMA foreign_keys = ON')
  if (!isMemory && !isReadonly) {
    if (options.wal !== false) db.exec('PRAGMA journal_mode = WAL')
    db.exec(`PRAGMA synchronous = ${options.synchronous ?? 'NORMAL'}`)
  }
  return db
}

export interface StatementCache {
  clear(): void
  prepare<ReturnType = unknown, ParamsType extends SQLQueryBindings[] = SQLQueryBindings[]>(sql: string): Statement<ReturnType, ParamsType>
}

export function createStatementCache(db: Database): StatementCache {
  const statements = new Map<string, Statement<unknown, SQLQueryBindings[]>>()
  return {
    prepare<ReturnType = unknown, ParamsType extends SQLQueryBindings[] = SQLQueryBindings[]>(sql: string): Statement<ReturnType, ParamsType> {
      let cached = statements.get(sql)
      if (!cached) { cached = db.prepare(sql) as Statement<unknown, SQLQueryBindings[]>; statements.set(sql, cached) }
      return cached as unknown as Statement<ReturnType, ParamsType>
    },
    clear(): void {
      for (const stmt of statements.values()) try { stmt.finalize() } catch { /* ignore closed DB */ }
      statements.clear()
    },
  }
}

export const inTransaction = <T>(db: Database, operation: () => T): T => db.transaction(operation)()
