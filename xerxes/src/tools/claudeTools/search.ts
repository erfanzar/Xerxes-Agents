// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ClientError, ValidationError } from '../../core/errors.js'
import { ToolRegistry, type ToolExecutionContext } from '../../executors/toolRegistry.js'
import type { JsonObject, ToolDefinition } from '../../types/toolCalls.js'
import { optionalInteger, optionalString, requiredString } from '../inputs.js'
import { WorkspacePathResolver } from '../pathSafety.js'
import { sInt, sStr, toolDef } from '../schemaKit.js'

export const CLAUDE_SEARCH_DELEGATES = Object.freeze({ GlobTool: 'GlobTool', GrepTool: 'GrepTool' })
export interface LspRequest { readonly diagnosticsWaitMs?: number; readonly action: string; readonly character: number; readonly filePath: string; readonly line: number }
export interface LspAdapter { execute(request: LspRequest, signal?: AbortSignal): Promise<unknown> }
export interface ClaudeSearchToolsOptions { readonly lspAdapter?: LspAdapter; readonly paths?: WorkspacePathResolver }

export const LSP_TOOL_DEFINITION: ToolDefinition = toolDef(
  'LSPTool',
  'Forward one language-server request — definition, references, hover, diagnostics, and whatever else the adapter supports — to a host-supplied bridge. No language server is bundled with the runtime, so in most deployments there is no adapter attached and every call fails with "no LspAdapter is attached". That is a configuration fact rather than a transient error: do not retry it, and fall back to GrepTool and GlobTool for finding symbols and call sites. `line` and `character` are zero-based, unlike the one-based line numbers ReadFile, compilers, and stack traces report — subtract one when copying a number from any of those. The valid action names and the entire result shape belong to the adapter, so treat the payload as opaque and do not assume any particular field is present.',
  {
    action: sStr('LSP action, such as definition, references, hover, or diagnostics.'),
    file_path: sStr('Optional workspace-relative source file path.'),
    line: sInt('Zero-based source line.', { minimum: 0, default: 0 }),
    character: sInt('Zero-based source character.', { minimum: 0, default: 0 }),
  },
  ['action'],
)

export function registerClaudeSearchTools(registry: ToolRegistry, options: ClaudeSearchToolsOptions = {}, agentId = 'default'): readonly ToolDefinition[] {
  const adapter = new ClaudeSearchTools(options)
  registry.replace(LSP_TOOL_DEFINITION, (inputs, context, signal) => adapter.execute(inputs, context, signal), agentId)
  return [LSP_TOOL_DEFINITION]
}

export class ClaudeSearchTools {
  constructor(private readonly options: ClaudeSearchToolsOptions) {}

  async execute(inputs: JsonObject, _context: ToolExecutionContext, signal?: AbortSignal): Promise<unknown> {
    const adapter = this.options.lspAdapter
    if (adapter === undefined) throw new ClientError('lsp', 'no LspAdapter is attached; configure an IDE or language-server bridge')
    const action = requiredString(inputs, 'action')
    const requestedPath = optionalString(inputs, 'file_path') ?? ''
    const filePath = requestedPath && this.options.paths !== undefined ? await this.options.paths.resolve(requestedPath) : requestedPath
    const nonneg = (name: string): number => {
      const value = optionalInteger(inputs, name, 0)
      if (value < 0) throw new ValidationError(name, 'must be a non-negative integer', value)
      return value
    }
    return adapter.execute({ action, filePath, line: nonneg('line'), character: nonneg('character') }, signal)
  }
}
