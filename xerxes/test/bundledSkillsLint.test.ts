// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { basename, dirname, join } from 'node:path'
import { BUNDLED_AGENTS_SOURCE_DIRECTORY, BUNDLED_SKILLS_SOURCE_DIRECTORY } from '../scripts/copyBundledSkills.js'
import { loadBuiltinAgentDefinitions } from '../src/agents/definitions.js'
import { lintHarness, type HarnessSkillDocument } from '../src/extensions/harnessLint.js'
import { parseSkillMarkdown, SkillRegistry } from '../src/extensions/skills.js'
import { GOOGLE_TOOL_NAMES } from '../src/mcp/googleIsolation.js'
import { SKILL_COMMANDS } from '../src/skills/cli.js'

/** The office skills must work on a Mac with nothing added to it. */
const OFFICE = new Set(['action-items', 'apple-notes', 'apple-reminders', 'contract-review', 'data-analysis', 'decision-brief', 'docx', 'financial-model', 'google-workspace', 'hiring', 'invoices-and-expenses', 'maps', 'meeting-prep', 'pdf', 'powerpoint', 'sales-prep', 'status-report', 'weekly-review-planning', 'xlsx'])

const bundledDocuments = async (): Promise<HarnessSkillDocument[]> =>
  Promise.all([...new Bun.Glob('**/SKILL.md').scanSync({ cwd: BUNDLED_SKILLS_SOURCE_DIRECTORY, absolute: true })].sort()
    .map(async path => ({ path, content: await Bun.file(path).text() })))

const bundledSkill = async (dir: string) => {
  const path = join(BUNDLED_SKILLS_SOURCE_DIRECTORY, dir, 'SKILL.md')
  return parseSkillMarkdown(await Bun.file(path).text(), path)
}

test('every bundled skill is discoverable and has zero lint findings without user discovery roots', async () => {
  const documents = await bundledDocuments()
  expect(documents.length).toBeGreaterThan(0)
  expect(lintHarness(documents)).toEqual([])
  const registry = new SkillRegistry()
  expect(await registry.discover(BUNDLED_SKILLS_SOURCE_DIRECTORY)).toHaveLength(documents.length)
  expect(registry.discoveryNotes).toEqual([])
})

test('flattened bundled metadata preserves descriptions, tags, platform restrictions and configuration', async () => {
  const reminders = await bundledSkill('apple-reminders')
  expect(reminders.metadata.platforms).toEqual(['macos'])
  expect(reminders.metadata.tags).toEqual(['Reminders', 'tasks', 'todo', 'macOS', 'Apple', 'productivity'])
  for (const text of ['License: MIT', 'Nothing to install', 'unsandboxed: true']) expect(reminders.instructions).toContain(text)
  const wiki = await bundledSkill('research/llm-wiki')
  for (const text of ['Related skills: obsidian, arxiv, grounded-citations', 'Key: `wiki.path`', 'Default: `~/wiki`', 'Prompt: Wiki directory path']) expect(wiki.instructions).toContain(text)
})

test('a skill sends the agent only to skills, commands and tools that are there', async () => {
  const documents = await bundledDocuments(), skills = new Set(documents.map(d => basename(dirname(d.path)))), missing: string[] = []
  const tools = new Set(loadBuiltinAgentDefinitions(BUNDLED_AGENTS_SOURCE_DIRECTORY).get('default')?.tools ?? [])
  for (const { path, content } of documents) {
    const name = basename(dirname(path)), flag = (kind: string, what: string): void => { missing.push(`${name}: ${kind} ${what}`) }
    for (const related of /^- Related skills: (.+)$/mu.exec(content)?.[1]?.split(',') ?? []) if (!skills.has(related.trim())) flag('skill', related.trim())
    for (const [, skill] of content.matchAll(/`([a-z][a-z-]+)` skill\b/gu)) if (!skills.has(skill!) && !content.includes('Adapted from the `' + skill!)) flag('skill', skill!)
    for (const [, command] of content.matchAll(/\bxerxes skill ([a-z][a-z-]+)/gu)) if (!SKILL_COMMANDS.includes(command!)) flag('command', command!)
    if (OFFICE.has(name)) {
      for (const [, tool] of content.matchAll(/`((?:gmail|calendar)_[a-z]+|[A-Z][a-z]+(?:[A-Z][A-Za-z]+)+|manage_schedule|exec_command|transcribe_audio)`/gu)) if (!tools.has(tool!) && ![...GOOGLE_TOOL_NAMES].includes(tool!)) flag('tool', tool!)
      if (/\b(?:pip3? install |python3? |brew install |npm install )/u.test(content)) flag('install', 'something the user may not have')
      if (content.length > 5_000) flag('length', String(content.length))
    }
  }
  expect(missing).toEqual([])
  for (const name of OFFICE) expect(skills).toContain(name)
  // The Skills page opens with these, by their label.
  for (const { path, content } of documents) if (OFFICE.has(basename(dirname(path)))) expect(parseSkillMarkdown(content, path).metadata.tags).toContain('productivity')
})
