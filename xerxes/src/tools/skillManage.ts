// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, readdir, readFile, rm, stat } from 'node:fs/promises'
import { join, resolve } from 'node:path'

import { atomicWriteText, isMissingFileError } from '../core/atomicFs.js'
import { xerxesHome } from '../daemon/paths.js'
import { ToolRegistry } from '../executors/toolRegistry.js'
import { scanContextContent } from '../security/promptScanner.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { optionalString, requiredString } from './inputs.js'
import { sEnum, sStr, toolDef } from './schemaKit.js'

export type SkillManageIntent = 'create' | 'delete' | 'edit' | 'list' | 'view'
export interface SkillManageOptions { readonly authoredDirectory?: string }

/** Create, edit, view, delete, and list skills authored through the agent tool. */
export class AgentAuthoredSkillStore {
  readonly authoredDirectory: string

  constructor(options: SkillManageOptions = {}) {
    this.authoredDirectory = resolve(options.authoredDirectory ?? join(xerxesHome(), 'skills', 'agent-authored'))
  }

  async manage(
    intent: string,
    options: { readonly body?: string; readonly description?: string; readonly name?: string; readonly version?: string } = {},
  ): Promise<JsonObject> {
    if (intent === 'list') {
      await mkdir(this.authoredDirectory, { recursive: true })
      const entries = await readdir(this.authoredDirectory, { withFileTypes: true })
      return { ok: true, intent, skills: entries.filter(e => e.isFile() && e.name.endsWith('.md')).map(e => e.name.slice(0, -3)).sort((a, b) => a.localeCompare(b)) }
    }
    const name = options.name ?? ''
    if (!name || /[/\\\0]|\.\./.test(name)) return { ok: false, intent, name, error: `invalid skill name: ${JSON.stringify(name)}` }
    const path = join(this.authoredDirectory, `${name}.md`)

    if (intent === 'view' || intent === 'delete') {
      try {
        if (intent === 'view') return { ok: true, intent, name, path, body: await readFile(path, 'utf8') }
        await rm(path)
        return { ok: true, intent, name, path }
      } catch (error) {
        if (isMissingFileError(error)) return { ok: false, intent, name, error: 'not found' }
        throw error
      }
    }
    if (intent === 'create' || intent === 'edit') {
      const body = options.body ?? ''
      if (!body.trim()) return { ok: false, intent, name, error: 'body must be non-empty' }
      const scanned = scanContextContent(body, path)
      if (!scanned.trim()) return { ok: false, intent, name, error: 'security scan stripped all content' }
      if (intent === 'create' && await exists(path)) return { ok: false, intent, name, error: 'skill already exists; use intent=edit' }
      const fm = `---\nname: ${JSON.stringify(name)}\ndescription: ${JSON.stringify(options.description ?? 'Agent-authored skill')}\nversion: ${JSON.stringify(options.version ?? '0.1.0')}\nauthor: xerxes-agent\n---\n\n`
      await atomicWriteText(path, fm + scanned.trimStart())
      return { ok: true, intent, name, path }
    }
    return { ok: false, intent, name, error: `unknown intent: ${intent}` }
  }
}

export const SKILL_MANAGE_DEFINITION: ToolDefinition = toolDef(
  'skill_manage',
  'Create, edit, view, delete, or list security-scanned agent-authored Markdown skills.',
  { intent: sEnum(['list', 'view', 'create', 'edit', 'delete']), name: sStr(), body: sStr(), description: sStr(), version: sStr(undefined, { default: '0.1.0' }) },
  ['intent'],
)

export function registerSkillManageTool(registry: ToolRegistry, options: SkillManageOptions = {}): AgentAuthoredSkillStore {
  const store = new AgentAuthoredSkillStore(options)
  registry.register(SKILL_MANAGE_DEFINITION, inputs => {
    const name = optionalString(inputs, 'name'), body = optionalString(inputs, 'body'), description = optionalString(inputs, 'description'), version = optionalString(inputs, 'version')
    return store.manage(requiredString(inputs, 'intent'), {
      ...(name === undefined ? {} : { name }), ...(body === undefined ? {} : { body }),
      ...(description === undefined ? {} : { description }), ...(version === undefined ? {} : { version }),
    })
  })
  return store
}

async function exists(path: string): Promise<boolean> {
  try { await stat(path); return true }
  catch (error) { if (isMissingFileError(error)) return false; throw error }
}
