// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ThreadMessage } from '../threads.js'
import { memoryDigest, normalizedMemory } from './memoryPrivacy.js'
import type { OperatorMemoryEntry } from './operatorMemory.js'
import type { StmtCache } from './storeUtils.js'

type Source = Pick<ThreadMessage, 'id' | 'seq' | 'text' | 'causalMessageId'>
type Cutoff = { history: number; recent: number }
const clauses = (text: string) => text.split(/\n|(?<=[.!?;])\s+/)
const keyToken = (key: string) => 'key:' + memoryDigest(key)

// Cutoffs are transcript sequence numbers, never wall-clock times. Deletion
// covers recent chat too. A correction only retires stale long-term evidence.
export class MemorySources {
  private ready = false
  constructor(private readonly s: StmtCache) {}

  private ensure(): void {
    if (this.ready) return
    this.s.db.exec('CREATE TABLE IF NOT EXISTS hub_memory_sources(owner TEXT, key TEXT, message_id TEXT, digest TEXT, PRIMARY KEY(owner,key,message_id));' +
      'CREATE TABLE IF NOT EXISTS hub_memory_cutoffs(owner TEXT, token TEXT, history INTEGER, recent INTEGER, PRIMARY KEY(owner,token));')
    // An earlier build saved permanent hashes. Freeze those at upgrade time.
    if (this.has('hub_memory_ignored')) {
      this.s.q('INSERT OR IGNORE INTO hub_memory_cutoffs SELECT owner,token,?,? FROM hub_memory_ignored').run(this.last(), this.last())
    }
    this.ready = true
  }

  private has(name: string): boolean {
    return !!this.s.q("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?").get(name)
  }

  private last(): number {
    return this.has('hub_supervisor_messages')
      ? this.s.q<{ n: number }, []>('SELECT max(seq) n FROM hub_supervisor_messages').get()?.n ?? 0 : 0
  }

  link(owner: string, key: string, message: ThreadMessage): void {
    this.ensure()
    this.s.q('INSERT OR IGNORE INTO hub_memory_sources VALUES(?,?,?,?)').run(owner, key, message.id, memoryDigest(message.text))
  }

  linked(owner: string, key: string, messageId?: string): boolean {
    this.ensure()
    return !!this.s.q('SELECT 1 FROM hub_memory_sources WHERE owner=? AND key=? AND (? IS NULL OR message_id=?) LIMIT 1')
      .get(owner, key, messageId ?? null, messageId ?? null)
  }

  unlink(owner: string, key: string): void {
    this.ensure()
    this.s.q('DELETE FROM hub_memory_sources WHERE owner=? AND key=?').run(owner, key)
  }

  forget(note: OperatorMemoryEntry, deletion: boolean, through = this.last()): void {
    this.ensure()
    const { owner, key, text } = note
    const hide = this.s.q('INSERT INTO hub_memory_cutoffs VALUES(?,?,?,?) ON CONFLICT(owner,token) DO UPDATE SET ' +
      'history=max(history,excluded.history),recent=max(recent,excluded.recent)')
    const retire = (token: string) => hide.run(owner, token, through, deletion ? through : -1)
    retire(memoryDigest(text))
    retire(keyToken(key))
    const phrase = normalizedMemory(note.quote ?? text)
    if (phrase && this.has('hub_supervisor_messages')) {
      // Only legacy notes lack links. Match their literal wording in the
      // private archive. Never copy the forgotten sentence into a new table.
      const linked = this.linked(owner, key)
      const rows = linked
        ? this.s.q<{ id: string; text: string }, [string, string]>('SELECT m.id,m.text FROM hub_memory_sources s JOIN hub_supervisor_messages m ON m.id=s.message_id WHERE s.owner=? AND s.key=?').iterate(owner, key)
        : this.s.q<{ id: string; text: string }, [string]>("SELECT id,text FROM hub_supervisor_messages WHERE role='user' AND author_id=? AND thread_id GLOB 'private-*'").iterate(owner)
      for (const row of rows) {
        for (const part of clauses(row.text)) {
          const value = normalizedMemory(part)
          if (!value || !(value.includes(phrase) || (linked && phrase.includes(value)))) continue
          retire('part:' + row.id + ':' + memoryDigest(part))
          retire('reply:' + row.id)
        }
      }
    }
    this.unlink(owner, key)
  }

  suppression(owner: string) {
    this.ensure()
    const any = !!this.s.q('SELECT 1 FROM hub_memory_cutoffs WHERE owner=? LIMIT 1').get(owner)
    const query = this.s.q<Cutoff, [string, string]>('SELECT history,recent FROM hub_memory_cutoffs WHERE owner=? AND token=?')
    const hidden = (token: string, seq: number, history: boolean) =>
      (query.get(owner, token)?.[history ? 'history' : 'recent'] ?? -1) >= seq
    const filter = (m: Source, history: boolean): string => {
      if (!any) return m.text
      const skip = (token: string) => hidden(token, m.seq, history)
      if (skip('id:' + m.id) || (m.causalMessageId && (skip('reply:' + m.causalMessageId) || skip('id:' + m.causalMessageId)))) return ''
      if (skip(memoryDigest(m.text))) return ''
      const parts = clauses(m.text)
      const kept = parts.filter(part => {
        const digest = memoryDigest(part)
        return !skip(digest) && !skip('part:' + m.id + ':' + digest)
      })
      return kept.length === parts.length ? m.text : kept.join(' ').trim()
    }
    return {
      recent: (m: Source) => filter(m, false),
      history: (m: Source) => filter(m, true),
      text: (value: string) => any && [value, ...clauses(value)].some(part => hidden(memoryDigest(part), 0, true)),
      // Only a new statement of the fact can restore it. A model inference,
      // including a paraphrase justified by an unrelated quote, cannot.
      blocked: (key: string, text: string, seq: number, direct: boolean, updating: boolean) => any &&
        (hidden(keyToken(key), direct || updating ? seq : 0, true) ||
          [text, ...clauses(text)].some(part => hidden(memoryDigest(part), direct ? seq : 0, true))),
    }
  }
}
