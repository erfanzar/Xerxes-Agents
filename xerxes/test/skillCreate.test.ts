// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { SKILL_CREATE_AUTO, SkillCreateFlow, sanitizeSkillSlug, type SkillCreateTransition } from '../src/daemon/skillCreate.js'

const need = async (p: Promise<SkillCreateTransition | undefined>) => {
  const t = await p; if (!t) throw new Error('Expected skill-create transition'); return t
}

test('skill-create flow validates a deferred slug, creates only its bounded directory, and drafts after answers', async () => {
  const ensured: string[] = []
  const flow = new SkillCreateFlow({ skillsDirectory: '/skills', ensureDirectory: async d => { ensured.push(d) } })
  expect(await need(flow.start('', 'session-a'))).toEqual(expect.objectContaining({ kind: 'prompt', message: expect.stringContaining('What should this skill be called?') }))
  expect(flow.ownsSession('session-a')).toBeTrue()
  expect(await need(flow.answer('session-a', '***'))).toEqual(expect.objectContaining({ kind: 'prompt', message: expect.stringContaining("doesn't look like a valid slug") }))
  expect(await need(flow.answer('session-a', 'Commit Helper!'))).toEqual(expect.objectContaining({ kind: 'prompt', message: expect.stringContaining('What should this skill do?') }))
  expect(ensured).toEqual(['/skills/commithelper'])
  expect(await need(flow.answer('session-a', 'Prepare clean commits.'))).toEqual(expect.objectContaining({ kind: 'prompt', message: expect.stringContaining('When should') }))
  await need(flow.answer('session-a', 'When a user asks for a commit.'))
  expect(await need(flow.answer('session-a', 'git status, git diff'))).toEqual(expect.objectContaining({ kind: 'prompt', message: expect.stringContaining('pitfalls') }))
  const final = await need(flow.answer('session-a', ''))
  if (final.kind !== 'draft') throw new Error('Expected a final skill draft')
  expect(final.draft).toMatchObject({ name: 'commithelper', targetPath: '/skills/commithelper/SKILL.md', announcement: expect.stringContaining('Drafting skill `commithelper`') })
  expect(final.draft.prompt).toContain('Prepare clean commits.')
  expect(final.draft.prompt).toContain('User reported no pitfalls')
  expect(flow.active).toBeFalse()
})

test('skill-create auto completes remaining fields and cancellation cannot cross session boundaries', async () => {
  const flow = new SkillCreateFlow({ skillsDirectory: '/skills', ensureDirectory: async () => undefined })
  await flow.start('release-notes', 'owner')
  expect(await flow.answer('other', 'auto')).toBeUndefined()
  const t = await need(flow.answer('owner', 'auto'))
  if (t.kind !== 'draft') throw new Error('Expected an auto draft')
  expect(t.draft.announcement).toContain('what, when, tools, pitfalls')
  expect(t.draft.prompt).toContain('**What the skill should do:** _auto')
  expect(t.draft.prompt).not.toContain(SKILL_CREATE_AUTO)
  await flow.start('another', 'owner')
  expect(flow.cancel('other')).toBeFalse()
  expect(flow.cancel('owner')).toBeTrue()
  expect(flow.active).toBeFalse()
})

test('skill-create slug normalization rejects traversal and trims separator edges', () => {
  expect(sanitizeSkillSlug(' ../Not a Skill/ ')).toBe('notaskill')
  expect(sanitizeSkillSlug('__release-notes__')).toBe('release-notes')
  expect(sanitizeSkillSlug('...')).toBe('')
})
