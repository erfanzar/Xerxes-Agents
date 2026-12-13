// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'
import { BUNDLED_SKILLS_SOURCE_DIRECTORY } from '../scripts/copyBundledSkills.js'
import { lintHarness, type HarnessSkillDocument } from '../src/extensions/harnessLint.js'
import { parseSkillMarkdown, SkillRegistry } from '../src/extensions/skills.js'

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
  expect(reminders.metadata.tags).toEqual(['Reminders', 'tasks', 'todo', 'macOS', 'Apple'])
  for (const text of ['License: MIT', 'Prerequisite commands: remindctl']) expect(reminders.instructions).toContain(text)
  const review = await bundledSkill('software-development/requesting-code-review')
  expect(review.metadata.description).toBe('Pre-commit verification pipeline — static security scan, baseline-aware quality gates, independent reviewer subagent, and auto-fix loop. Use after code changes and before committing, pushing, or opening a PR.')
  const wiki = await bundledSkill('research/llm-wiki')
  for (const text of ['Related skills: obsidian, arxiv, agentic-research-ideas', 'Key: `wiki.path`', 'Default: `~/wiki`', 'Prompt: Wiki directory path']) expect(wiki.instructions).toContain(text)
  const designs = await bundledSkill('popular-web-designs')
  expect(designs.instructions).toContain('make it look like stripe')
  expect(designs.metadata.description).toContain('layout rules, and ready-to-use CSS values.')
})

test('bundled skill names match their stable directories while retaining previous names in the body', async () => {
  for (const [dir, name, prev] of [
    ['training/trl-fine-tuning', 'trl-fine-tuning', 'fine-tuning-with-trl'], ['training/peft', 'peft', 'peft-fine-tuning'],
    ['models/audiocraft', 'audiocraft', 'audiocraft-audio-generation'], ['models/segment-anything', 'segment-anything', 'segment-anything-model'],
    ['models/stable-diffusion', 'stable-diffusion', 'stable-diffusion-image-generation'], ['cloud/modal', 'modal', 'modal-serverless-gpu'],
    ['inference/gguf', 'gguf', 'gguf-quantization'], ['inference/vllm', 'vllm', 'serving-llms-vllm'],
    ['evaluation/lm-evaluation-harness', 'lm-evaluation-harness', 'evaluating-llms-harness'],
  ] as const) {
    const skill = await bundledSkill(dir)
    expect(skill.metadata.name).toBe(name)
    expect(skill.instructions).toContain(`Previous skill name: ${prev}`)
  }
})

test('upstream and research example helpers are explicitly user-project paths, not missing bundled scripts', async () => {
  const sam = await bundledSkill('models/segment-anything')
  for (const text of ['not this skill bundle', '$SAM_REPOSITORY/scripts/export_onnx_model.py']) expect(sam.instructions).toContain(text)
  const paper = await bundledSkill('research/research-paper-writing')
  for (const text of ['example helpers in that user-owned project', '$RESEARCH_PROJECT/scripts/reproduce_table1.sh', '$RESEARCH_PROJECT/scripts/make_figure2.py']) expect(paper.instructions).toContain(text)
})
