// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { Database, type Statement } from 'bun:sqlite'
import { mkdirSync } from 'node:fs'
import { dirname } from 'node:path'
import { parseAgentIntelligenceConfig, type AgentIntelligenceConfig } from './intelligence.js'

export interface RoutingNote { provider_profile: string; model: string; note: string; revision: number }

const checkedRevision = (v: unknown): number => {
  if (typeof v !== 'number' || !Number.isSafeInteger(v) || v < 1) throw new Error('Invalid persisted settings revision')
  return v
}
const checkedRoutingNote = (r: Record<string, unknown>): RoutingNote => {
  const { provider_profile: p, model: m, note: n } = r
  if (typeof p !== 'string' || !p || p.length > 512 || p.trim() !== p || typeof m !== 'string' || m.length > 512 || m.trim() !== m || typeof n !== 'string' || n.length > 2000 || n.trim() !== n) {
    throw new Error('Invalid persisted routing note')
  }
  return { provider_profile: p, model: m, note: n, revision: checkedRevision(r.revision) }
}

interface StoreStmts {
  read: Statement<{ revision: number; settings: string }, []>
  rev: Statement<{ revision: unknown }, []>
  save: Statement<unknown, [number, string]>
  notes: Statement<Record<string, unknown>, []>
  note: Statement<Record<string, unknown>, [string, string]>
  count: Statement<{ count: number }, []>
  saveNote: Statement<unknown, [string, string, string, number]>
}

/** Atomic settings shared by daemon instances; callers own provider validation. */
export class AgentSettingsStore {
  private db: Database | undefined
  private stmts: StoreStmts | undefined

  constructor(readonly path: string) {}

  close(): void {
    try { this.db?.close() } finally { this.db = undefined; this.stmts = undefined }
  }

  private conn(): { db: Database; stmts: StoreStmts } {
    if (this.db && this.stmts) return { db: this.db, stmts: this.stmts }
    mkdirSync(dirname(this.path), { recursive: true, mode: 0o700 })
    const db = new Database(this.path)
    db.exec(
      // The timeout comes first: switching to WAL fails at once if another process has the file locked.
      'PRAGMA busy_timeout = 5000; PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL; PRAGMA temp_store = MEMORY; PRAGMA cache_size = -16000;' +
      'CREATE TABLE IF NOT EXISTS agent_settings (id INTEGER PRIMARY KEY CHECK(id=1), revision INTEGER NOT NULL, settings TEXT NOT NULL);' +
      'CREATE TABLE IF NOT EXISTS routing_notes (provider_profile TEXT NOT NULL, model TEXT NOT NULL, note TEXT NOT NULL, revision INTEGER NOT NULL, PRIMARY KEY(provider_profile,model));',
    )
    const stmts: StoreStmts = {
      read: db.prepare('SELECT revision,settings FROM agent_settings WHERE id=1'),
      rev: db.prepare('SELECT revision FROM agent_settings WHERE id=1'),
      save: db.prepare('INSERT INTO agent_settings VALUES(1,?,?) ON CONFLICT(id) DO UPDATE SET revision=excluded.revision,settings=excluded.settings'),
      notes: db.prepare('SELECT provider_profile,model,note,revision FROM routing_notes ORDER BY provider_profile,model LIMIT 501'),
      note: db.prepare('SELECT provider_profile,model,note,revision FROM routing_notes WHERE provider_profile=? AND model=?'),
      count: db.prepare('SELECT COUNT(*) AS count FROM routing_notes'),
      saveNote: db.prepare('INSERT INTO routing_notes VALUES(?,?,?,?) ON CONFLICT(provider_profile,model) DO UPDATE SET note=excluded.note,revision=excluded.revision'),
    }
    this.db = db
    this.stmts = stmts
    return { db, stmts }
  }

  read(): { revision: number; settings?: AgentIntelligenceConfig } {
    const row = this.conn().stmts.read.get()
    return row ? { revision: checkedRevision(row.revision), settings: parseAgentIntelligenceConfig(JSON.parse(row.settings)) } : { revision: 0 }
  }

  routingNotes(): RoutingNote[] {
    const rows = this.conn().stmts.notes.all()
    if (rows.length > 500) throw new Error('Persisted routing note limit exceeded')
    return rows.map(checkedRoutingNote)
  }

  saveRoutingNote(profile: string, model: string, note: string, revision: number): RoutingNote {
    if (typeof profile !== 'string' || !profile.trim() || profile.length > 512 || typeof model !== 'string' || model.length > 512
      || typeof note !== 'string' || note.length > 2000 || !Number.isSafeInteger(revision) || revision < 0 || revision === Number.MAX_SAFE_INTEGER) {
      throw new Error('Invalid routing note')
    }
    profile = profile.trim(); model = model.trim(); note = note.trim()
    const { db, stmts } = this.conn()
    return db.transaction(() => {
      const stored = stmts.note.get(profile, model)
      const previous = stored ? checkedRoutingNote(stored) : undefined
      if ((previous?.revision ?? 0) !== revision) throw new Error('Routing note changed; reload before saving')
      if (!previous && stmts.count.get()!.count >= 500) throw new Error('Routing note limit reached')
      const result = { provider_profile: profile, model, note, revision: revision + 1 }
      stmts.saveNote.run(profile, model, note, result.revision)
      return result
    }).immediate()
  }

  save(value: unknown, revision: number): { revision: number; settings: AgentIntelligenceConfig } {
    const settings = parseAgentIntelligenceConfig(value)
    if (!Number.isSafeInteger(revision) || revision < 0 || revision === Number.MAX_SAFE_INTEGER) throw new Error('Invalid settings revision')
    const { db, stmts } = this.conn()
    return db.transaction(() => {
      const previous = stmts.rev.get()
      const old = previous ? checkedRevision(previous.revision) : 0
      if (old !== revision) throw new Error('Agent settings changed; reload before saving')
      stmts.save.run(old + 1, JSON.stringify(settings))
      return { revision: old + 1, settings }
    }).immediate()
  }
}
