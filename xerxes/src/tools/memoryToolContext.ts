// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs'
import { join, resolve } from 'node:path'

import type { ToolExecutionContext } from '../executors/toolRegistry.js'
import { ContextualMemory } from '../memory/contextualMemory.js'
import { LongTermMemory } from '../memory/longTermMemory.js'
import { RAGStorage, SQLiteStorage } from '../memory/storage.js'
import type { MemoryToolContext } from './memoryTools.js'

export interface MemoryToolContextResolverOptions {
  /** Directory holding one durable recall database per project (outside every AgentMemory scope root). */
  readonly directory: string
  /** Project used when the turn carries no `metadata.project_root`. */
  readonly defaultProjectRoot: string
}

export interface MemoryToolContextResolver {
  readonly prune: (sessionId: string) => void
  readonly resolve: (context: ToolExecutionContext) => MemoryToolContext
}

interface ProjectStore { readonly dbPath: string; readonly sqlite: SQLiteStorage; readonly storage: RAGStorage; readonly longTerms: Map<string, LongTermMemory> }
interface SessionMemory { readonly memory: ContextualMemory; readonly projectRoot: string }

/** Host wiring for save_memory/search_memory: per-session working tier + per-project durable SQLite tier. */
export function createMemoryToolContextResolver(options: MemoryToolContextResolverOptions): MemoryToolContextResolver {
  const sessions = new Map<string, SessionMemory>()
  const projects = new Map<string, ProjectStore>()

  const discardIfRemoved = (projectRoot: string): boolean => {
    const project = projects.get(projectRoot)
    if (!project || existsSync(project.dbPath)) return false
    project.sqlite.close()
    projects.delete(projectRoot)
    for (const [key, session] of sessions) if (session.projectRoot === projectRoot) sessions.delete(key)
    return true
  }

  const longTermFor = (agentId: string, projectRoot: string): LongTermMemory => {
    discardIfRemoved(projectRoot)
    let project = projects.get(projectRoot)
    if (!project) {
      const dbPath = join(options.directory, `${new Bun.CryptoHasher('sha256').update(projectRoot).digest('hex').slice(0, 24)}.sqlite`)
      const sqlite = new SQLiteStorage({ dbPath, writeEnabled: true })
      projects.set(projectRoot, project = { dbPath, sqlite, storage: new RAGStorage(sqlite), longTerms: new Map() })
    }
    let longTerm = project.longTerms.get(agentId)
    if (!longTerm) project.longTerms.set(agentId, longTerm = new LongTermMemory({ storage: project.storage, ownerId: agentId }))
    return longTerm
  }

  return {
    prune(sessionId) {
      const prefix = `${sessionId}:`
      for (const key of sessions.keys()) if (key.startsWith(prefix)) sessions.delete(key)
    },
    resolve(context) {
      const agentId = context.agentId ?? 'default'
      const key = `${context.sessionId ?? 'sessionless'}:${agentId}`
      const existing = sessions.get(key)
      if (existing && !discardIfRemoved(existing.projectRoot)) return { agentId, memory: existing.memory }
      const rawRoot = context.metadata?.project_root
      const root = resolve(typeof rawRoot === 'string' && rawRoot.trim() ? rawRoot : options.defaultProjectRoot)
      const session: SessionMemory = { memory: new ContextualMemory({ longTerm: longTermFor(agentId, root) }), projectRoot: root }
      sessions.set(key, session)
      return { agentId, memory: session.memory }
    },
  }
}
