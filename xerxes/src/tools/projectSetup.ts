// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, writeFile } from 'node:fs/promises'
import { dirname } from 'node:path'

import { BUILTIN_AGENTS } from '../agents/definitions.js'
import { resolveCommand } from '../bridge/commands.js'
import { isAlreadyExistsError } from '../core/atomicFs.js'
import { isRecord } from '../core/parse.js'
import { ToolRegistry } from '../executors/toolRegistry.js'
import { parseSkillMarkdown, skillInstructionsAreSafe } from '../extensions/skills.js'
import { recordTrustedSkillContent, type SkillGuardPaths } from '../extensions/skillsGuard.js'
import type { JsonObject } from '../types/toolCalls.js'
import { WorkspacePathResolver } from './pathSafety.js'
import { sArr, sEnum, sObj, sStr, toolDef } from './schemaKit.js'

const SETUP_DEF = toolDef('create_project_setup', 'After inspecting the repository, create relevant project agents, reusable skills and slash commands under .xerxes. Use only when the user requests repository setup. Existing files are preserved. Newly created skills/commands are trusted by their exact content hash; editing them requires renewed trust. Run /reload after creation, or use /init which refreshes automatically. Does not execute the instructions.', {
  artifacts: sArr(sObj({
    kind: sEnum(['agent', 'skill', 'command']), name: sStr(undefined, { pattern: '^[a-z][a-z0-9-]{0,63}$' }),
    description: sStr('When to choose this specialist or workflow.', { minLength: 1, maxLength: 1000 }),
    instructions: sStr('Repository-specific Markdown instructions grounded in inspected paths and commands.', { minLength: 1, maxLength: 16000 }),
    tools: sArr(sStr(), 'Agent-only explicit tool allowlist. Omit for read-only file exploration tools. Use exact registered names.', { minItems: 1, maxItems: 32 }),
  }, ['kind', 'name', 'description', 'instructions']), undefined, { minItems: 1, maxItems: 24 }),
}, ['artifacts'])

export function registerProjectSetupTool(registry: ToolRegistry, paths: WorkspacePathResolver, trustPaths: SkillGuardPaths = {}): void {
  registry.register(SETUP_DEF, async (input, _context, signal) => {
    signal?.throwIfAborted()
    const targets = await Promise.all(prepareArtifacts(input, registry).map(async a => ({ ...a, path: await paths.resolve(a.relativePath) })))
    const created: string[] = [], skipped: string[] = []
    for (const t of targets) {
      signal?.throwIfAborted()
      await mkdir(dirname(await paths.recheck(t.path)), { recursive: true })
      const path = await paths.recheck(t.path)
      try { await writeFile(path, t.content, { encoding: 'utf8', flag: 'wx' }) }
      catch (err) { if (isAlreadyExistsError(err)) { skipped.push(t.relativePath); continue } throw err }
      created.push(t.relativePath)
      if (t.kind !== 'agent') await recordTrustedSkillContent(path, t.content, trustPaths)
    }
    return { created, skipped, next: 'Reload to discover the new agents, skills and commands. /init does this after its setup turn.' }
  }, 'default', { concurrencySafe: false, defer: false, destructive: false, interruptBehavior: 'block', maxResultBytes: 16000, openWorld: false, readOnly: false })
}

function prepareArtifacts(input: JsonObject, registry: ToolRegistry) {
  if (!Array.isArray(input.artifacts) || input.artifacts.length < 1 || input.artifacts.length > 24) throw new Error('Provide 1 to 24 setup artifacts')
  const seen = new Set<string>(), workflowNames = new Set<string>(), registered = new Set(registry.definitions().map(e => e.function.name))
  return input.artifacts.map(value => {
    if (!isRecord(value)) throw new Error('Each artifact must be an object')
    const { kind, name, description, instructions, tools } = value
    if (kind !== 'agent' && kind !== 'skill' && kind !== 'command') throw new Error('Unknown artifact kind')
    if (typeof name !== 'string' || !/^[a-z][a-z0-9-]{0,63}$/.test(name)) throw new Error('Artifact name must be a lowercase slug')
    if (kind === 'agent' && BUILTIN_AGENTS.has(name)) throw new Error(`Agent '${name}' is a shipped profile; choose a project-specific name such as repo-${name}`)
    if (typeof description !== 'string' || !description.trim() || description.length > 1000) throw new Error('Provide a description up to 1000 characters')
    if (typeof instructions !== 'string' || !instructions.trim() || instructions.length > 16000) throw new Error('Provide instructions up to 16000 characters')
    if (kind !== 'agent' && (resolveCommand(name) || workflowNames.has(name))) throw new Error(`Workflow name '${name}' collides with another command or skill`)
    if (kind !== 'agent') workflowNames.add(name)
    const relativePath = kind === 'skill' ? `.xerxes/skills/${name}/SKILL.md` : `.xerxes/${kind === 'agent' ? 'agents' : 'commands'}/${name}.md`
    if (seen.has(relativePath)) throw new Error(`Duplicate artifact ${relativePath}`)
    seen.add(relativePath)
    const selectedTools = tools ?? ['ReadFile', 'ListDir', 'GlobTool', 'GrepTool']
    if (kind === 'agent' && (!Array.isArray(selectedTools) || selectedTools.length < 1 || selectedTools.length > 32 || selectedTools.some(t => typeof t !== 'string' || !registered.has(t)))) throw new Error(`Agent '${name}' requires registered tool names`)
    const content = ['---', ...(kind === 'agent' ? [`tools: ${JSON.stringify(selectedTools)}`] : [`name: ${JSON.stringify(name)}`]), `description: ${JSON.stringify(description)}`, '---', instructions.trim(), ''].join('\n')
    if (!skillInstructionsAreSafe(parseSkillMarkdown(content, relativePath))) throw new Error(`Unsafe instructions in ${relativePath}`)
    return { kind, relativePath, content }
  })
}
