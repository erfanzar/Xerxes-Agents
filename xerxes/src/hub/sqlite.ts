// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'

export interface HubSqliteOptions {
  readonly create?: boolean
  readonly foreignKeys?: boolean
  readonly busyTimeoutMs?: number
  readonly cacheSizeKiB?: number
}

/** Configure a Bun SQLite handle with fast WAL durability and in-memory temp tables. */
export function tuneHubSqlite(db: Database, options: HubSqliteOptions = {}): Database {
  const busyTimeout = options.busyTimeoutMs ?? 5000
  const cacheKiB = options.cacheSizeKiB ?? 16_000
  db.exec(
    // First, so that switching to WAL waits for another process instead of failing at once.
    `PRAGMA busy_timeout = ${busyTimeout};` +
    `PRAGMA journal_mode = WAL;` +
    `PRAGMA synchronous = NORMAL;` +
    `PRAGMA temp_store = MEMORY;` +
    `PRAGMA cache_size = -${cacheKiB};` +
    (options.foreignKeys ? 'PRAGMA foreign_keys = ON;' : ''),
  )
  return db
}

export function openHubDatabase(path: string, options: HubSqliteOptions = {}): Database {
  const db = new Database(path, { create: options.create ?? true, strict: true })
  return tuneHubSqlite(db, options)
}
