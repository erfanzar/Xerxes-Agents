// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { xerxesHome } from '../daemon/paths.js'
import { GovernedMemoryStore } from '../memory/governedMemoryStore.js'
import { errResult, okResult, type CommandResult } from './commandOptions.js'

export type MemoryCommandAction = 'record' | 'review' | 'classify' | 'correct' | 'expire' | 'list'
export type MemoryCommandResult = CommandResult

export interface MemoryCommandOptions {
  readonly action: MemoryCommandAction
  readonly id?: string
  readonly content?: string
  readonly source?: string
  readonly agentId?: string
  readonly sensitivity?: 'public' | 'internal' | 'confidential' | 'restricted'
  readonly originalId?: string
  readonly newId?: string
  readonly reason?: string
  readonly directory?: string
}

export async function runMemoryCommand(options: MemoryCommandOptions): Promise<MemoryCommandResult> {
  const directory = options.directory ?? join(xerxesHome(), 'governed-memory')
  await mkdir(dirname(directory), { recursive: true })
  const store = new GovernedMemoryStore({ directory })
  switch (options.action) {
    case 'record': {
      if (!options.id || !options.content || !options.source || !options.agentId) return errResult('record requires --id, --content, --source, and --agent-id')
      await store.record({ id: options.id, content: options.content, source: options.source, agentId: options.agentId, ...(options.sensitivity === undefined ? {} : { sensitivity: options.sensitivity }) })
      return okResult(`recorded memory ${options.id}`)
    }
    case 'review': {
      if (!options.id) return errResult('review requires --id')
      if (options.content !== 'approved' && options.content !== 'rejected') return errResult('review requires --content to be approved or rejected')
      await store.review(options.id, options.content)
      return okResult(`reviewed ${options.id} as ${options.content}`)
    }
    case 'classify': {
      if (!options.id || !options.sensitivity) return errResult('classify requires --id and --sensitivity')
      await store.classify(options.id, options.sensitivity)
      return okResult(`classified ${options.id} as ${options.sensitivity}`)
    }
    case 'correct': {
      if (!options.originalId || !options.newId || !options.content || !options.reason) return errResult('correct requires --original-id, --new-id, --content, and --reason')
      await store.correct({ originalId: options.originalId, newId: options.newId, content: options.content, reason: options.reason })
      return okResult(`corrected ${options.originalId} as ${options.newId}`)
    }
    case 'expire': {
      if (!options.id) return errResult('expire requires --id')
      await store.expire(options.id)
      return okResult(`expired memory ${options.id}`)
    }
    case 'list': {
      const state = await store.load()
      const lines = [...state.records.values()].map(r => `${r.id}\t${r.reviewStatus}\t${r.sensitivity}\t${r.content.slice(0, 40)}`)
      return okResult(lines.join('\n') || 'no records')
    }
  }
}
