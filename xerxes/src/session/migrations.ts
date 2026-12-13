// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { CURRENT_SESSION_SCHEMA_VERSION, type SessionRecordData } from './models.js'

export type SessionMigration = (record: SessionRecordData) => SessionRecordData

export const SESSION_MIGRATIONS = new Map<number, SessionMigration>()
export const MIGRATIONS = SESSION_MIGRATIONS

export function registerMigration(targetVersion: number, migration: SessionMigration): SessionMigration {
  if (!Number.isInteger(targetVersion) || targetVersion < 2) {
    throw new RangeError(`Migration target version must be an integer >= 2; got ${targetVersion}`)
  }
  if (SESSION_MIGRATIONS.has(targetVersion)) {
    throw new Error(`Duplicate migration registered for version ${targetVersion}`)
  }
  SESSION_MIGRATIONS.set(targetVersion, migration)
  return migration
}

export const registerSessionMigration = registerMigration
export const unregisterMigration = (targetVersion: number): boolean => SESSION_MIGRATIONS.delete(targetVersion)

export function migrateSessionRecord(record: SessionRecordData, targetVersion = CURRENT_SESSION_SCHEMA_VERSION): SessionRecordData {
  const raw = record.schema_version
  let current = typeof raw === 'number' && Number.isInteger(raw) && raw >= 1 ? raw : 1
  if (current >= targetVersion) return record
  let migrated = record
  while (current < targetVersion) {
    const next = current + 1
    const migration = SESSION_MIGRATIONS.get(next)
    if (!migration) throw new Error(`No migration registered to produce schema_version=${next}; current=${current}, target=${targetVersion}`)
    migrated = migration(migrated)
    migrated.schema_version = next
    current = next
  }
  return migrated
}

export const migrateRecord = migrateSessionRecord
