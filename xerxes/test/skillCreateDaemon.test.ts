// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { stat } from 'node:fs/promises'
import { join } from 'node:path'

import { SkillCreateFlow, type SkillCreateTransition } from '../src/daemon/skillCreate.js'
import { eventFrame, withInMemoryDaemon, type DaemonRpcFrame } from './support/daemonHarness.js'
import { withTempDir } from './support/tempWorkspace.js'

const say = (t: SkillCreateTransition | undefined): string =>
  t?.kind === 'prompt' || t?.kind === 'cancelled' ? t.message : t?.kind === 'draft' ? t.draft.announcement : ''

test('daemon runs the native skill-create interview and submits its authored draft as a real turn', () => withTempDir(async root => {
  const skillsDir = join(root, 'skills')
  await withInMemoryDaemon(async ({ client }) => {
    expect(await client.init('skill-create')).toMatchObject({ ok: true })
    await client.nextEvent('init_done')
    await client.nextEvent('status_update')

    client.frames.length = 0
    expect(await client.call('slash', { command: '/skill-create release-notes' })).toEqual({ ok: true })
    expect((await client.nextEvent('notification')).body).toContain('What should this skill do?')
    expect((await stat(join(skillsDir, 'release-notes'))).isDirectory()).toBeTrue()

    for (const [text, expectedBody] of [
      ['Draft release notes from merged pull requests.', 'When should a future session activate'],
      ['', 'That field is required'],
    ] as const) {
      client.frames.length = 0
      expect(await client.call('turn.submit', { text })).toEqual({ ok: true, consumed_for: 'skill-create' })
      expect((await client.nextEvent('notification')).body).toContain(expectedBody)
      await client.nextEvent('turn_begin')
      await client.nextEvent('turn_end')
      await Bun.sleep(0)
    }

    client.frames.length = 0
    expect(await client.call('turn.submit', { text: 'auto' })).toEqual({ ok: true, consumed_for: 'skill-create' })
    expect((await client.nextEvent('notification')).body).toContain('Drafting skill `release-notes`')
    const draftBegin = await client.next((f: DaemonRpcFrame) =>
      f.method === 'event' && f.params?.type === 'turn_begin' && typeof f.params.payload?.text === 'string' && f.params.payload.text.includes('Write a reusable agent skill called'))
    expect(draftBegin.params?.payload?.text).toContain('SKILL.md')
    await client.nextEvent('text_part')
    const draftIdx = client.frames.indexOf(draftBegin)
    await client.next(f => eventFrame('turn_end')(f) && client.frames.indexOf(f) > draftIdx)
  }, { prefix: 'xerxes-bun-skill-create-daemon-', serverOptions: { skillDirectory: skillsDir } })
}, 'xerxes-skill-create-root-'))

test('the interview asks where to save only when both roots exist, and settles the directory with it', async () => {
  const created: string[] = []
  const ensureDirectory = async (path: string) => { created.push(path) }
  const userRoot = '/opt/dev/.xerxes/skills', projRoot = '/repo/.agents/skills'
  const flow = new SkillCreateFlow({ skillsDirectory: userRoot, projectSkillsDirectory: projRoot, ensureDirectory })

  expect(say(await flow.start('release-notes', 'session-1'))).toContain('Where should this skill be saved?')
  expect(created).toEqual([])
  expect(say(await flow.answer('session-1', 'somewhere else'))).toContain('Answer `project` or `user`')
  expect(say(await flow.answer('session-1', 'project'))).toContain('What should this skill do?')
  expect(created).toEqual([join(projRoot, 'release-notes')])

  const draft = await flow.answer('session-1', 'auto')
  expect(draft?.kind).toBe('draft')
  if (draft?.kind !== 'draft') throw new Error('expected a draft')
  expect(draft.draft.scope).toBe('project')
  expect(draft.draft.targetPath).toBe(join(projRoot, 'release-notes', 'SKILL.md'))
  for (const s of ['the observable signal that it worked', '`**Irreversible.**`', 'Do not restate the per-step signals here']) expect(draft.draft.prompt).toContain(s)

  const defaulted = new SkillCreateFlow({ skillsDirectory: userRoot, projectSkillsDirectory: projRoot, ensureDirectory })
  await defaulted.start('notes', 'session-2')
  expect(say(await defaulted.answer('session-2', ''))).toContain('What should this skill do?')
  expect(created.at(-1)).toBe(join(userRoot, 'notes'))

  const single = new SkillCreateFlow({ skillsDirectory: userRoot, ensureDirectory })
  expect(say(await single.start('solo', 'session-3'))).toContain('What should this skill do?')
  expect(created.at(-1)).toBe(join(userRoot, 'solo'))
})
