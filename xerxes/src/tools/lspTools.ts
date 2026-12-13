// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { AgentDefinition } from '../agents/definitions.js'
import type { ToolRegistry } from '../executors/toolRegistry.js'
import type { LspManager } from '../lsp/manager.js'
import { ClaudeSearchTools, LSP_TOOL_DEFINITION } from './claudeTools/search.js'
import { sEnum, sInt, sObj, sStr } from './schemaKit.js'

const LSP_DESCRIPTION = 'Query a configured language server for definition, references, hover, symbols, or diagnostics in a workspace file. file_path is required. line and character are zero-based UTF-16 positions. Diagnostics marked fresh:false are unconfirmed, not a clean bill of health. Unsupported file types or server capabilities return an error; use GrepTool or GlobTool instead. No language server is bundled.'

export const LSP_RUNTIME_TOOL_NAME = LSP_TOOL_DEFINITION.function.name
export const LSP_BUILTIN_AGENT_NAMES = ['default', 'creator', 'coder', 'planner', 'researcher', 'reviewer', 'tester'] as const

export function registerConfiguredLspTool(registry: ToolRegistry, manager: LspManager, workspace: () => string): void {
  if (!manager.configured) return
  const parameters = sObj({
    action: sEnum(['definition', 'references', 'hover', 'symbols', 'diagnostics']), file_path: sStr(undefined, { minLength: 1 }),
    line: sInt(undefined, { minimum: 0, default: 0 }), character: sInt(undefined, { minimum: 0, default: 0 }),
  }, ['action', 'file_path'])
  registry.replace({ ...LSP_TOOL_DEFINITION, function: { ...LSP_TOOL_DEFINITION.function, description: LSP_DESCRIPTION, parameters } },
    (inputs, context, signal) => new ClaudeSearchTools({
      lspAdapter: { execute: (req, abort) => manager.forWorkspace(workspace()).execute({ ...req, diagnosticsWaitMs: 1000 }, abort) },
    }).execute(inputs, context, signal),
    'default', { concurrencySafe: true, defer: false, destructive: false, openWorld: false, readOnly: true })
}

export function addLspToolToBuiltinAgents(definitions: Map<string, AgentDefinition>, manager: LspManager): void {
  if (!manager.configured) return
  for (const name of LSP_BUILTIN_AGENT_NAMES) {
    const def = definitions.get(name)
    if (def?.source !== 'built-in' || def.excludeTools.includes(LSP_RUNTIME_TOOL_NAME)) continue
    definitions.set(name, {
      ...def, tools: [...new Set([...def.tools, LSP_RUNTIME_TOOL_NAME])],
      allowedTools: def.allowedTools === null ? null : [...new Set([...def.allowedTools, LSP_RUNTIME_TOOL_NAME])],
    })
  }
}
