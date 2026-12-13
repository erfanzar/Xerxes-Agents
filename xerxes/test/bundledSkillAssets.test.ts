// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { existsSync } from 'node:fs'
import { chmod, mkdir, readFile, readdir, stat, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { BUNDLED_AGENTS_SOURCE_DIRECTORY, BUNDLED_SKILLS_SOURCE_DIRECTORY, copyBundledAgents, copyBundledSkills } from '../scripts/copyBundledSkills.js'
import { loadBuiltinAgentDefinitions } from '../src/agents/definitions.js'
import { SkillRegistry } from '../src/extensions/skills.js'
import { withTempDir } from './support/tempWorkspace.js'

const EXPECTED = ['arxiv', 'ascii-video', 'excalidraw', 'find-nearby', 'google-workspace', 'grpo-rl-training', 'ocr-and-documents', 'research-paper-writing', 'youtube-content'] as const
const NON_REDIST = ['creative-ideation', 'research/research-paper-writing/templates', 'training/axolotl', 'training/pytorch-fsdp', 'training/unsloth'] as const

async function walk(dir: string, prefix = ''): Promise<Array<{ abs: string; rel: string; name: string }>> {
  const out: Array<{ abs: string; rel: string; name: string }> = []
  for (const e of await readdir(dir, { withFileTypes: true })) {
    const abs = join(dir, e.name), rel = prefix ? `${prefix}/${e.name}` : e.name
    if (e.isDirectory()) out.push(...(await walk(abs, rel)))
    else if (e.isFile()) out.push({ abs, rel, name: e.name })
  }
  return out.sort((a, b) => a.rel.localeCompare(b.rel))
}

async function execFiles(dir: string): Promise<string[]> {
  const out: string[] = []
  for (const f of await walk(dir)) if (((await stat(f.abs)).mode & 0o111) !== 0) out.push(f.rel)
  return out
}

test('native bundled skills have unique names and preserve migrated safe assets', async () => {
  const registry = new SkillRegistry()
  const discovered = await registry.discover(BUNDLED_SKILLS_SOURCE_DIRECTORY)
  const files = await walk(BUNDLED_SKILLS_SOURCE_DIRECTORY)
  const skillFileCount = files.filter(f => f.name === 'SKILL.md').length

  expect(discovered).toEqual(expect.arrayContaining(EXPECTED))
  expect(discovered).toHaveLength(skillFileCount)
  expect(new Set(discovered).size).toBe(skillFileCount)
  expect(registry.get('godmode')).toBeUndefined()

  const deepScan = registry.get('deepscan')
  expect(deepScan?.metadata.requiredTools).toEqual(expect.arrayContaining(['SpawnAgents', 'agent_memory_status', 'agent_memory_read', 'agent_memory_write', 'agent_memory_append', 'agent_memory_journal']))
  for (const needle of ['SpawnAgents', 'timeout=1800', 'Do not compile the report while any returned agent has a non-terminal status', 'Do not fall back to `tmp-files`']) {
    expect(deepScan?.instructions).toContain(needle)
  }
  expect(deepScan?.instructions).not.toMatch(/mkdir\s+-p\s+tmp-files/u)
  expect(existsSync(join(BUNDLED_SKILLS_SOURCE_DIRECTORY, 'excalidraw', 'references', 'colors.md'))).toBeTrue()
  for (const d of NON_REDIST) expect(existsSync(join(BUNDLED_SKILLS_SOURCE_DIRECTORY, d))).toBeFalse()
  const ppt = join(BUNDLED_SKILLS_SOURCE_DIRECTORY, 'powerpoint')
  if (existsSync(ppt)) expect((await walk(ppt)).map(f => f.rel)).toEqual(['SKILL.md'])
  expect(existsSync(join(BUNDLED_SKILLS_SOURCE_DIRECTORY, 'research', 'research-paper-writing', 'references', 'checklists.md'))).toBeTrue()
  expect(files.some(f => f.name.endsWith('.py'))).toBe(false)
  expect(await execFiles(BUNDLED_SKILLS_SOURCE_DIRECTORY)).toEqual([])
  expect(existsSync(join(BUNDLED_SKILLS_SOURCE_DIRECTORY, 'github', 'github-auth', 'scripts', 'gh-env.sh'))).toBeFalse()

  const ghFiles = (await walk(join(BUNDLED_SKILLS_SOURCE_DIRECTORY, 'github'))).filter(f => /\.(?:md|sh|ts)$/u.test(f.name))
  const ghText = (await Promise.all(ghFiles.map(f => readFile(f.abs, 'utf8')))).join('\n')
  expect(ghText).toContain('host-injected')
  expect(ghText).not.toMatch(/source[^\n]*gh-env\.sh|grep[^\n]*(?:\.git-credentials|\.xerxes\/\.env)/u)
})

test('systematic debugging uses the Bun-native production harness', async () => {
  const registry = new SkillRegistry()
  await registry.discover(BUNDLED_SKILLS_SOURCE_DIRECTORY)
  const skill = registry.get('systematic-debugging')
  expect(skill).toBeDefined()
  expect(skill?.metadata.requiredTools).toEqual(['ReadFile', 'GrepTool', 'GlobTool', 'ListDir', 'exec_command', 'FileEditTool', 'WriteFile', 'AgentTool'])
  const instructions = skill?.instructions ?? ''
  for (const needle of [
    'exec_command(cmd="bun", args=["test", "xerxes/test/failing.test.ts"], workdir=".")',
    'title="Trace cache invalidation"',
    'reproduce -> trace -> hypothesize -> fix -> verify',
    'do not create Python runtime dependencies',
  ]) expect(instructions).toContain(needle)
  expect(instructions).not.toMatch(/\b(?:read_file|search_files|terminal)\b/u)
  expect(instructions).not.toMatch(/\b(?:python3|pytest|pip|uv|ruff|mypy)\b/iu)
  expect(new TextEncoder().encode(instructions).byteLength).toBeLessThan(7_000)
})

test('build asset copier creates a discoverable native dist skill tree', () => withTempDir(async root => {
  const dest = join(root, 'dist', 'skills')
  await copyBundledSkills({ destinationDirectory: dest })
  const srcNames = await new SkillRegistry().discover(BUNDLED_SKILLS_SOURCE_DIRECTORY)
  const pkgNames = await new SkillRegistry().discover(dest)
  expect([...pkgNames].sort()).toEqual([...srcNames].sort())
  expect(existsSync(join(dest, 'google-workspace', 'references', 'gmail-search-syntax.md'))).toBeTrue()
  expect(existsSync(join(dest, 'grpo-rl-training', 'README.md'))).toBeTrue()
  for (const d of NON_REDIST) expect(existsSync(join(dest, d))).toBeFalse()
  const ppt = join(dest, 'powerpoint')
  if (existsSync(ppt)) expect((await walk(ppt)).map(f => f.rel)).toEqual(['SKILL.md'])
  expect(await execFiles(dest)).toEqual([])
}, 'xerxes-bundled-skills-'))

test('build asset copier preserves the built-in agent family for installed runtimes', () => withTempDir(async root => {
  const dest = join(root, 'dist', 'default')
  await copyBundledAgents(BUNDLED_AGENTS_SOURCE_DIRECTORY, dest)
  const src = loadBuiltinAgentDefinitions(BUNDLED_AGENTS_SOURCE_DIRECTORY)
  const pkg = loadBuiltinAgentDefinitions(dest)
  expect([...pkg.keys()].sort()).toEqual([...src.keys()].sort())
  expect(pkg.get('default')?.tools).toContain('SpawnAgents')
  expect(pkg.get('default')?.tools).toContain('AwaitAgents')
  expect(pkg.get('coder')?.systemPrompt).toContain('software engineering implementation')
  expect(await execFiles(dest)).toEqual([])
}, 'xerxes-bundled-agents-'))

test('build asset copier rejects executable bundled skill files', () => withTempDir(async root => {
  const src = join(root, 'source')
  await mkdir(src, { recursive: true })
  const skillPath = join(src, 'SKILL.md')
  await writeFile(skillPath, '---\nname: executable-fixture\ndescription: fixture\n---\n', 'utf8')
  await chmod(skillPath, 0o755)
  await expect(copyBundledSkills({ destinationDirectory: join(root, 'destination'), sourceDirectory: src }))
    .rejects.toThrow('Bundled skill asset must not be executable: SKILL.md')
}, 'xerxes-bundled-skill-mode-'))
