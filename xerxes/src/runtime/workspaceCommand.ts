// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errResult } from './commandOptions.js'
import { localWorkspaceHost } from './workspaceLocalHost.js'
import { WorkspaceProviderRegistry, createLocalWorkspaceProvider, defaultWorkspaceDir } from './workspaceProvider.js'

export type WorkspaceCommandAction = 'create' | 'exec' | 'read' | 'write' | 'destroy'

export interface WorkspaceCommandOptions {
  readonly action: WorkspaceCommandAction
  readonly id?: string
  readonly workingDir?: string
  readonly command?: readonly string[]
  readonly path?: string
  readonly content?: string
}

export interface WorkspaceCommandResult {
  readonly ok: boolean
  readonly connection?: { id: string; kind: string; workingDir: string }
  readonly exitCode?: number
  readonly stdout?: string
  readonly stderr?: string
  readonly content?: string
  readonly error?: string
}

export async function runWorkspaceCommand(options: WorkspaceCommandOptions): Promise<WorkspaceCommandResult> {
  const registry = new WorkspaceProviderRegistry()
  registry.register(createLocalWorkspaceProvider(localWorkspaceHost))
  const provider = registry.get('local')
  const conn = (id: string) => ({ id, kind: 'local' as const, workingDir: options.workingDir ?? defaultWorkspaceDir(id), env: {} })
  try {
    switch (options.action) {
      case 'create': {
        if (!options.id) return errResult('workspace create requires --id')
        const c = await provider.prepare({ id: options.id, kind: 'local', ...(options.workingDir === undefined ? {} : { workingDir: options.workingDir }) })
        return { ok: true, connection: { id: c.id, kind: c.kind, workingDir: c.workingDir } }
      }
      case 'exec': {
        if (!options.id || !options.command?.length) return errResult('workspace exec requires --id and a command')
        const res = await provider.exec(conn(options.id), options.command)
        return { ok: res.exitCode === 0, exitCode: res.exitCode, stdout: res.stdout, stderr: res.stderr }
      }
      case 'read': {
        if (!options.id || !options.path) return errResult('workspace read requires --id and --path')
        return { ok: true, content: await provider.readFile(conn(options.id), options.path) }
      }
      case 'write': {
        if (!options.id || !options.path || options.content === undefined) return errResult('workspace write requires --id, --path, and --content')
        await provider.writeFile(conn(options.id), options.path, options.content)
        return { ok: true }
      }
      case 'destroy': {
        if (!options.id) return errResult('workspace destroy requires --id')
        await provider.destroy(conn(options.id))
        return { ok: true }
      }
    }
  } catch (error) {
    return errResult(error)
  }
}
