// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs'
import { join } from 'node:path'

import { loadMcpConfig } from './config.js'
import type { MCPManager } from './manager.js'

export interface ConfiguredMcpOptions {
  readonly home: string
  readonly workspace: string
  readonly allowWorkspace: boolean
  readonly report: (message: string) => void
  readonly onConnected?: (name: string) => void
}

export async function startConfiguredMcpServers(manager: MCPManager, options: ConfiguredMcpOptions): Promise<void> {
  const user = loadMcpConfig(join(options.home, 'mcp.json'))
  user.warnings.forEach(options.report)
  const servers = [...user.servers]
  const projectPath = join(options.workspace, '.mcp.json')
  if (existsSync(projectPath)) {
    if (!options.allowWorkspace) {
      options.report('project .mcp.json found but workspace config is not trusted — ignored (set XERXES_ALLOW_WORKSPACE_CONFIG=1 to enable)')
    } else {
      const project = loadMcpConfig(projectPath)
      project.warnings.forEach(options.report)
      const known = new Set(servers.map(s => s.name.trim()))
      for (const s of project.servers) {
        if (known.has(s.name.trim())) { options.report(`project server '${s.name}' ignored — a higher-priority registration with that name exists`); continue }
        known.add(s.name.trim()); servers.push(s)
      }
    }
  }
  await Promise.all(servers.map(async s => {
    if (await manager.addServer(s)) options.onConnected?.(s.name)
    else if (s.enabled !== false) {
      const err = manager.lastFailure(s.name)?.error
      options.report(`server '${s.name}' not connected${err ? `: ${err}` : ' (duplicate registration)'}`)
    }
  }))
}
