// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, readFile } from 'node:fs/promises'
import { join } from 'node:path'

import { atomicWriteJson, readJson } from '../core/atomicFs.js'
import { isRecord } from '../core/parse.js'
import { xerxesHome } from '../daemon/paths.js'
import { CapabilityRegistry, type CapabilityManifest } from './capabilityRegistry.js'
import { errResult, okResult, type CommandResult } from './commandOptions.js'

export type CapabilityCommandAction = 'register' | 'unregister' | 'list' | 'diff'
export type CapabilityCommandResult = CommandResult

export interface CapabilityCommandOptions {
  readonly action: CapabilityCommandAction
  readonly id?: string | undefined
  readonly file?: string | undefined
  readonly manifestJson?: string | undefined
  readonly fromSnapshot?: string | undefined
  readonly toSnapshot?: string | undefined
  readonly directory?: string | undefined
}

const isManifest = (v: unknown): v is CapabilityManifest => isRecord(v) && typeof v.id === 'string' && Array.isArray(v.capabilities)
const isManifests = (v: unknown): v is CapabilityManifest[] => Array.isArray(v) && v.every(isManifest)

async function saveManifests(path: string, registry: CapabilityRegistry): Promise<void> {
  const manifests: CapabilityManifest[] = [...registry.snapshot().entries].map(([id, capabilities]) => ({ id, capabilities }))
  await atomicWriteJson(path, manifests)
}

export async function runCapabilityCommand(options: CapabilityCommandOptions): Promise<CapabilityCommandResult> {
  const directory = options.directory ?? join(xerxesHome(), 'capabilities')
  await mkdir(directory, { recursive: true })
  const snapshotPath = join(directory, 'manifests.json')
  const registry = new CapabilityRegistry()
  const existing = await readJson(snapshotPath)
  if (isManifests(existing)) for (const m of existing) registry.register(m)

  switch (options.action) {
    case 'register': {
      if (!options.id) return errResult('register requires --id')
      const manifestJson = options.file ? await readFile(options.file, 'utf8') : options.manifestJson
      if (!manifestJson) return errResult('register requires --file or inline JSON via --manifest-json')
      const parsed = JSON.parse(manifestJson) as unknown
      if (!isManifest(parsed)) return errResult('manifest must be { id, capabilities: [...] }')
      if (parsed.id !== options.id) return errResult('manifest id does not match --id')
      registry.register(parsed)
      await saveManifests(snapshotPath, registry)
      return okResult(`registered capabilities for ${parsed.id}`)
    }
    case 'unregister': {
      if (!options.id) return errResult('unregister requires --id')
      registry.unregister(options.id)
      await saveManifests(snapshotPath, registry)
      return okResult(`unregistered capabilities for ${options.id}`)
    }
    case 'list': {
      const lines: string[] = []
      for (const [id, grants] of registry.snapshot().entries) {
        lines.push(id, ...grants.map(g => `  ${g.scope}:${g.action} resources=[${g.resources?.join(',') ?? '*'}] hosts=[${g.hosts?.join(',') ?? '*'}]`))
      }
      return okResult(lines.join('\n') || 'no capability manifests registered')
    }
    case 'diff': {
      if (!options.fromSnapshot || !options.toSnapshot) return errResult('diff requires --from-snapshot and --to-snapshot')
      const [fromRaw, toRaw] = await Promise.all([readFile(options.fromSnapshot, 'utf8'), readFile(options.toSnapshot, 'utf8')])
      const fromJson = JSON.parse(fromRaw) as unknown
      const toJson = JSON.parse(toRaw) as unknown
      if (isManifests(fromJson)) for (const m of fromJson) registry.register(m)
      const diff = registry.diff(isManifests(toJson) ? toJson : [])
      const lines = [
        ...diff.added.map(({ pluginId, capability }) => `+ ${pluginId}: ${capability.scope}:${capability.action}`),
        ...diff.removed.map(({ pluginId, capability }) => `- ${pluginId}: ${capability.scope}:${capability.action}`),
      ]
      return okResult(lines.join('\n') || 'no changes')
    }
  }
}
