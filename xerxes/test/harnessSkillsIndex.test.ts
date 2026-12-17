// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { SkillRegistry, bundledSkillDirectoryCandidates, parseSkillMarkdown } from '../src/extensions/skills.js'

async function bundled(): Promise<SkillRegistry> {
  const r = new SkillRegistry()
  for (const d of bundledSkillDirectoryCandidates()) {
    try { await r.refresh(d); if (r.all().length) break } catch { /* try next candidate */ }
  }
  return r
}

test('the bundled skills index keeps every name and fits a compact budget', async () => {
  const r = await bundled()
  const names = r.all().map(s => s.metadata.name)
  expect(names.length).toBeGreaterThan(50)
  const index = r.markdownIndex()
  // Before: 15,143 bytes for the 119 bundled skills (240-char descriptions plus tags); after: ~11,000.
  expect(Buffer.byteLength(index, 'utf8')).toBeLessThanOrEqual(11_500)
  for (const n of names) expect(index).toContain(`  - ${n}: `)
  expect(index).not.toContain('more skills omitted')
  expect(index.split('untrusted metadata only').length - 1).toBe(1)
  for (const line of index.split('\n').slice(1)) expect(line.length).toBeLessThanOrEqual(4 + 80 + 2 + 80)
})

test('descriptions are cut to their first sentence and tags are dropped', () => {
  const r = new SkillRegistry()
  r.register(parseSkillMarkdown('---\nname: deploy\ndescription: Ship the service safely. Then also do a lot of other things nobody needs every turn.\ntags: [release, ci]\n---\nBody.', '/virtual/deploy/SKILL.md'))
  const index = r.markdownIndex()
  expect(index).toContain('  - deploy: Ship the service safely.')
  expect(index).not.toContain('nobody needs')
  expect(index).not.toContain('[release, ci]')
})

test('the index is byte-stable across calls and registry rebuilds', async () => {
  const a = await bundled(), b = await bundled()
  expect(a.markdownIndex()).toBe(a.markdownIndex())
  expect(a.markdownIndex()).toBe(b.markdownIndex())
})
