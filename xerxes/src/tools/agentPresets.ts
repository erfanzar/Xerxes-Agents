// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { AgentPresetRoster } from '../agents/presets.js'
import { optionalString } from '../core/parse.js'
import type { ToolExecutionContext, ToolRegistry } from '../executors/toolRegistry.js'
import type { PluginRegistry } from '../extensions/plugins.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { sEnum, sStr, toolDef } from './schemaKit.js'

export const AGENT_PRESET_INSPECT_TOOL_NAME = 'AgentPresetInspectTool'
export const AGENT_PRESET_TOOL_NAME = 'AgentPresetTool'
export const CREATOR_RUNTIME_TOOL_NAME = 'CreatorRuntimeTool'

const INSPECT_DEFINITION: ToolDefinition = toolDef(
  AGENT_PRESET_INSPECT_TOOL_NAME,
  'List, read, or validate Xerxes agent presets without modifying them.',
  { action: sEnum(['list', 'read', 'validate']), id: sStr('Preset identifier for read or validate.') },
  ['action'],
)

const AUTHOR_DEFINITION: ToolDefinition = toolDef(
  AGENT_PRESET_TOOL_NAME,
  'Copy, rewrite, remove, or choose the default Xerxes agent preset. Every mutation is policy-gated.',
  { action: sEnum(['copy', 'write', 'remove', 'set_default']), from: sStr('Source preset id for copy.'), id: sStr('Target preset id.'), name: sStr('Optional display name for a copied preset.'), content: sStr('Complete version-1 agent.yaml content for write.') },
  ['action', 'id'],
)

const RUNTIME_DEFINITION: ToolDefinition = toolDef(
  CREATOR_RUNTIME_TOOL_NAME,
  'Inspect the live Xerxes tool, plugin, or preset catalog before authoring an agent composition.',
  { catalog: sEnum(['tools', 'plugins', 'presets']) },
  ['catalog'],
)

const READ_CAPS = { concurrencySafe: true, defer: false, destructive: false, interruptBehavior: 'cancel', maxResultBytes: 131_072, openWorld: false, readOnly: true } as const
const WRITE_CAPS = { concurrencySafe: false, defer: false, destructive: true, interruptBehavior: 'cancel', maxResultBytes: 131_072, openWorld: false, readOnly: false } as const

export interface AgentPresetToolOptions { readonly agentId?: string; readonly onChanged?: () => void | Promise<void>; readonly pluginRegistry?: PluginRegistry }

/** Register the self-inspection and authoring tools only Creator mode can see. */
export function registerAgentPresetTools(registry: ToolRegistry, roster: AgentPresetRoster, options: AgentPresetToolOptions = {}): void {
  const agentId = options.agentId ?? 'default'
  const bind = (def: ToolDefinition, caps: typeof READ_CAPS | typeof WRITE_CAPS, guidance: string, fn: (inputs: JsonObject, ctx: ToolExecutionContext) => unknown): void => {
    registry.register(def, (inputs, ctx) => {
      const caller = ctx.agentId?.trim() ?? ''
      const root = typeof ctx.metadata?.project_root === 'string' ? ctx.metadata.project_root : roster.projectDirectory
      if (!(caller ? roster.definition(caller, root) : undefined)?.tools.includes(def.function.name)) throw new Error(`Agent preset '${caller || 'unknown'}' does not declare ${def.function.name}`)
      return fn(inputs, ctx)
    }, agentId, caps, guidance)
  }
  bind(INSPECT_DEFINITION, READ_CAPS, 'Read before writing. A broken preset may be read for repair but cannot be selected or copied.', i => inspectPreset(roster, i))
  bind(AUTHOR_DEFINITION, WRITE_CAPS, 'Copy a known-good preset before editing. Writes replace one user preset atomically only after strict schema validation.', async i => {
    const result = authorPreset(roster, i)
    await options.onChanged?.()
    return result
  })
  bind(RUNTIME_DEFINITION, READ_CAPS, 'Inspect installed names rather than inventing tools or plugins in a preset.', (i, ctx) => runtimeCatalog(registry, roster, options.pluginRegistry, i, ctx.agentId ?? 'creator'))
}

function inspectPreset(roster: AgentPresetRoster, inputs: JsonObject): unknown {
  const action = optionalString(inputs.action) ?? '', id = optionalString(inputs.id) ?? ''
  if (action === 'list') return { presets: roster.list().map(publicPreset) }
  if (!id) throw new Error(`AgentPresetInspectTool ${action || 'action'} requires id`)
  if (action === 'read') { const preset = roster.read(id); return { ...publicPreset(preset), content: preset.content } }
  if (action === 'validate') return { valid: true, preset: publicPreset(roster.validate(id)) }
  throw new Error(`Unknown AgentPresetInspectTool action '${action}'`)
}

function authorPreset(roster: AgentPresetRoster, inputs: JsonObject): unknown {
  const action = optionalString(inputs.action) ?? '', id = optionalString(inputs.id) ?? ''
  if (!id) throw new Error(`AgentPresetTool ${action || 'action'} requires id`)
  if (action === 'copy') {
    const from = optionalString(inputs.from) ?? ''
    if (!from) throw new Error('AgentPresetTool copy requires from')
    return { preset: publicPreset(roster.copy(from, id, optionalString(inputs.name))) }
  }
  if (action === 'write') {
    const content = typeof inputs.content === 'string' ? inputs.content : ''
    if (!content) throw new Error('AgentPresetTool write requires content')
    return { preset: publicPreset(roster.write(id, content)) }
  }
  if (action === 'remove') { roster.remove(id); return { removed: id } }
  if (action === 'set_default') return { preset: publicPreset(roster.setDefault(id)) }
  throw new Error(`Unknown AgentPresetTool action '${action}'`)
}

function runtimeCatalog(registry: ToolRegistry, roster: AgentPresetRoster, plugins: PluginRegistry | undefined, inputs: JsonObject, agentId: string): unknown {
  const catalog = optionalString(inputs.catalog) ?? ''
  if (catalog === 'tools') return { tools: registry.definitions(agentId).map(d => ({ name: d.function.name, description: d.function.description ?? '' })).sort((a, b) => a.name.localeCompare(b.name)) }
  if (catalog === 'plugins') {
    return {
      plugins: [...(plugins?.pluginNames ?? [])].sort().map(name => {
        const p = plugins?.getPlugin(name)
        return { name, version: p?.meta.version ?? '', description: p?.meta.description ?? '', tools: [...(p?.tools.keys() ?? [])].sort(), hooks: [...(p?.hooks.keys() ?? [])].sort(), channels: [...(p?.channels.keys() ?? [])].sort() }
      }),
    }
  }
  if (catalog === 'presets') return { presets: roster.list().map(publicPreset) }
  throw new Error(`Unknown CreatorRuntimeTool catalog '${catalog}'`)
}

const publicPreset = (p: ReturnType<AgentPresetRoster['resolve']>): Record<string, unknown> => ({
  id: p.id, name: p.name, description: p.description, trust: p.trust, is_default: p.isDefault, manageable: p.manageable,
  ...(p.path ? { path: p.path } : {}), ...(p.broken ? { broken: p.broken } : {}),
})
