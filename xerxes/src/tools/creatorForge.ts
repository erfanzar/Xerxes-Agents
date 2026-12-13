// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { asRecord, errorMessage, isRecord, optionalString } from '../core/parse.js'
import type { ToolRegistry } from '../executors/toolRegistry.js'
import { DeclarativeToolForge, recordCreatorTrace, type DeclarativeForgeDefinition } from '../extensions/declarativeForge.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { sArr, sBool, sEnum, sObj, sRec, sStr, toolDef } from './schemaKit.js'

export const CREATOR_FORGE_TOOL_NAME = 'CreatorForgeTool'

export const CREATOR_FORGE_DEFINITION: ToolDefinition = toolDef(
  CREATOR_FORGE_TOOL_NAME,
  'Define, inspect, run, or remove an immutable declarative text tool. Forged tools only render bounded templates from declared scalar inputs; they cannot execute code or access files, processes, or the network.',
  {
    action: sEnum(['list', 'inspect', 'define', 'run', 'undefine']),
    name: sStr('Lowercase forged package name.'),
    version: sStr('Immutable semantic version, e.g. 0.1.0.'),
    description: sStr('What the forged package does.'),
    template: sStr('Text template with {{parameter}} placeholders.'),
    parameters: sArr(sObj({ name: sStr(), description: sStr(), required: sBool(), default: { type: ['string', 'number', 'boolean', 'null'] } }, ['name'])),
    input: sRec('Scalar values supplied when action is run.', { additionalProperties: true }),
  },
  ['action'],
)

const FORGE_GUIDANCE = 'Creator mode is declarative and version-immutable.\nUse define only after the user asks to create a reusable tool.\nNever claim a forged package can perform host side effects; it only renders text.\nDefine and undefine are policy-gated tool calls and remain disallowed in plan mode.'

export function registerCreatorForgeTool(registry: ToolRegistry, forge: DeclarativeToolForge, agentId = 'default'): void {
  registry.register(
    CREATOR_FORGE_DEFINITION,
    (inputs, context) => creatorForgeTool(inputs, context.metadata, forge),
    agentId,
    { concurrencySafe: false, defer: true, destructive: true, interruptBehavior: 'cancel', maxResultBytes: 65_536, openWorld: false, readOnly: false },
    FORGE_GUIDANCE,
  )
}

export function creatorForgeTool(inputs: JsonObject, metadata: Record<string, unknown>, forge: DeclarativeToolForge): unknown {
  const action = optionalString(inputs.action) ?? '', name = optionalString(inputs.name) ?? '', version = optionalString(inputs.version) ?? ''
  try {
    if ((action === 'define' || action === 'undefine') && metadata.permission_mode === 'plan') throw new Error(`CreatorForgeTool ${action} is disabled in plan mode`)
    let result: unknown
    switch (action) {
      case 'list': result = { ok: true, packages: forge.list().map(summary) }; break
      case 'inspect': { const pkg = forge.inspect(name, version || undefined); result = pkg ? { ok: true, package: pkg } : { ok: false, error: 'forged package not found' }; break }
      case 'define': {
        const definition: DeclarativeForgeDefinition = {
          name, version, description: optionalString(inputs.description) ?? '',
          template: typeof inputs.template === 'string' ? inputs.template : '',
          parameters: Array.isArray(inputs.parameters) ? inputs.parameters.map(item => asRecord(item) ?? {}) : [],
        }
        result = { ok: true, package: summary(forge.define(definition)) }
        break
      }
      case 'run': result = { ok: true, ...forge.run(name, version || undefined, asRecord(inputs.input) ?? {}) }; break
      case 'undefine': result = forge.undefine(name, version) ? { ok: true, removed: `${name}@${version}` } : { ok: false, error: 'forged package not found' }; break
      default: throw new TypeError('CreatorForgeTool action must be list, inspect, define, run, or undefine')
    }
    const row = isRecord(result) ? result : undefined
    recordCreatorTrace(metadata, {
      action, name, version: version || (row && 'version' in row ? (optionalString(row.version) ?? '') : ''),
      status: row?.ok === false ? 'error' : 'ok', detail: row ? (optionalString(row.error ?? row.output ?? row.removed) ?? '') : '',
    })
    return result
  } catch (error) {
    recordCreatorTrace(metadata, { action: action || 'invalid', name, version, status: 'error', detail: errorMessage(error) })
    throw error
  }
}

const summary = (pkg: ReturnType<DeclarativeToolForge['list']>[number]): Record<string, unknown> => ({
  name: pkg.name, version: pkg.version, description: pkg.description, created_at: pkg.createdAt,
  parameters: pkg.parameters.map(p => ({ name: p.name, required: p.required, ...(p.description ? { description: p.description } : {}), ...(p.defaultValue === undefined ? {} : { default: p.defaultValue }) })),
})
