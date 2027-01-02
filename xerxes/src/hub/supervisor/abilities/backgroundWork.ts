// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'

import { TASK_REPORT_TTL_MS } from './taskReports.js'

/** Saved work that only runs while Superagent is loaded, by table. Each query takes the current time as ?1. */
const SAVED_WORK: Readonly<Record<string, string>> = {
  hub_superagent_schedules: 'enabled=1 AND ?1>0',
  // A claimed wake was being delivered when Xerxes closed.
  hub_superagent_wakes: "state IN ('pending','claimed') AND ?1>0",
  hub_superagent_subscriptions: '?1>0',
  hub_superagent_world_watches: "enabled=1 AND kind!='webhook' AND ?1>0",
  hub_superagent_dots: "status='active' AND next_wake_at IS NOT NULL AND ?1>0",
  hub_superagent_jobs: "status IN ('running','verifying') AND ?1>0",
  hub_superagent_task_reports: `created_at>?1-${TASK_REPORT_TTL_MS}`,
  hub_supervisor_autopilot: 'enabled=1 AND (expires_at IS NULL OR expires_at>?1)',
  hub_supervisor_watch: 'enabled=1 AND (expires_at IS NULL OR expires_at>?1)',
}

/** Reads the saved data without loading Superagent. A paused Superagent has nothing to run until the owner resumes it. */
export function hasSavedBackgroundWork(databasePath: string, now = Date.now()): boolean {
  const db = new Database(databasePath, { readonly: true })
  try {
    db.exec('PRAGMA busy_timeout=5000')
    const tables = new Set(db.query<{ name: string }, []>("SELECT name FROM sqlite_master WHERE type='table'").all().map(t => t.name))
    if (tables.has('hub_superagent_control') && db.query('SELECT 1 FROM hub_superagent_control WHERE paused!=0 OR killed!=0').get()) return false
    return Object.entries(SAVED_WORK).some(([table, where]) => tables.has(table) && db.query<unknown, [number]>(`SELECT 1 FROM ${table} WHERE ${where} LIMIT 1`).get(now) !== null)
  } finally { db.close() }
}
