// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, realpath, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'

import { EXPORT_SCHEMA, SessionExportError, buildSessionExport, formatSessionExport, listSavedSessions, savedSessionSummary, selectSavedSession } from '../src/runtime/sessionExport.js'
import { withTempDir } from './support/tempWorkspace.js'

interface SessionFixture {
  readonly agentId?: string; readonly key?: string; readonly messages?: readonly unknown[]
  readonly metadata?: Record<string, unknown>; readonly project: string; readonly sessionId: string
  readonly toolExecutions?: readonly unknown[]; readonly turnCount?: number; readonly updatedAt: string
}

async function writeSession(dir: string, f: SessionFixture): Promise<string> {
  const path = join(dir, `${f.sessionId}.json`)
  await writeFile(path, JSON.stringify({
    session_id: f.sessionId, key: f.key ?? f.sessionId, agent_id: f.agentId ?? 'default', cwd: f.project,
    workspace: join(dir, 'workspace'), updated_at: f.updatedAt,
    messages: f.messages ?? [{ role: 'user', content: 'read project' }, { role: 'assistant', content: 'report complete' }],
    turn_count: f.turnCount ?? 1, interaction_mode: 'code', plan_mode: false, total_input_tokens: 10, total_output_tokens: 20,
    metadata: f.metadata ?? {}, thinking_content: ['thought'], tool_executions: f.toolExecutions ?? [],
  }, null, 2), 'utf8')
  return path
}

test('derived session titles are exported, clamped to one bounded line', () => withTempDir(async root => {
  const sessions = join(root, 'sessions'), project = join(root, 'project')
  await Promise.all([mkdir(sessions), mkdir(project)])
  await Promise.all([
    writeSession(sessions, { sessionId: 'untitled1', project, messages: [{ role: 'user', content: 'Provisional name' }], metadata: { title: 'Provisional name', title_derived: true }, updatedAt: '2026-06-27T12:00:00.000Z' }),
    writeSession(sessions, { sessionId: 'untitled2', project, messages: [{ role: 'user', content: 'legacy' }], metadata: { title: `${'x'.repeat(200)}\nsecond line`, title_derived: true }, updatedAt: '2026-06-27T13:00:00.000Z' }),
  ])
  const titles = new Map((await listSavedSessions({ storeDir: sessions, projectDir: project })).map(r => { const s = savedSessionSummary(r); return [s.session_id, s.title] }))
  expect(titles.get('untitled1')).toBe('Provisional name')
  const legacy = titles.get('untitled2') ?? ''
  expect(legacy.length).toBe(60)
  expect(legacy.endsWith('…')).toBe(true)
  expect(legacy).not.toContain('second line')
}, 'xerxes-session-export-title-'))

test('session export discovers real JSON records, filters projects, and selects exact or unique matches', () => withTempDir(async root => {
  const sessions = join(root, 'sessions'), project = join(root, 'project'), other = join(root, 'other')
  await Promise.all([mkdir(sessions), mkdir(project), mkdir(other)])
  await Promise.all([
    writeSession(sessions, { sessionId: 'old11111', project, key: 'worker-old', metadata: { title: 'old session' }, updatedAt: '2026-06-27T09:00:00.000Z' }),
    writeSession(sessions, { sessionId: 'new22222', project, key: 'worker-key', metadata: { title: 'target session' }, updatedAt: '2026-06-27T12:00:00.000Z' }),
    writeSession(sessions, { sessionId: 'other333', project: other, updatedAt: '2026-06-27T13:00:00.000Z' }),
    writeFile(join(sessions, '.hidden.json'), JSON.stringify({ messages: [{ role: 'user', content: 'hidden' }] }), 'utf8'),
    writeFile(join(sessions, 'broken.json'), '{not-json', 'utf8'),
    writeFile(join(sessions, 'empty.json'), JSON.stringify({ session_id: 'empty', messages: [] }), 'utf8'),
  ])

  const canonical = await realpath(project)
  const found = await listSavedSessions({ storeDir: sessions, projectDir: project })
  expect(found.map(s => savedSessionSummary(s).id)).toEqual(['new22222', 'old11111'])
  expect(savedSessionSummary(found[0]!).project_dir).toBe(canonical)
  expect((await selectSavedSession('', { storeDir: sessions, projectDir: project })).record.session_id).toBe('new22222')
  expect((await selectSavedSession('WORKER-key', { storeDir: sessions })).record.session_id).toBe('new22222')
  await expect(selectSavedSession('worker', { storeDir: sessions, projectDir: project })).rejects.toThrow('matched multiple sessions')
  await expect(selectSavedSession('old', { storeDir: sessions, projectDir: project })).resolves.toMatchObject({ record: { session_id: 'old11111' } })
  await expect(selectSavedSession('new', { storeDir: sessions, projectDir: 'virtual-project', pathResolver: p => p === 'virtual-project' || p === project ? canonical : resolve(p) })).resolves.toMatchObject({ record: { session_id: 'new22222' } })
  await expect(selectSavedSession('session', { storeDir: sessions, projectDir: project })).rejects.toThrow('No saved Xerxes session matched')
  await expect(selectSavedSession('', { storeDir: sessions, projectDir: join(root, 'missing') })).rejects.toThrow('No saved Xerxes sessions found')
}, 'xerxes-session-export-'))

test('session exports join archive and live data and render every supported trace format', () => withTempDir(async root => {
  const sessions = join(root, 'sessions'), project = join(root, 'lovely-pirate')
  await Promise.all([mkdir(sessions), mkdir(project)])
  const p = await writeSession(sessions, {
    sessionId: 'abc12345', project, key: 'abc12345', updatedAt: '2026-06-27T10:00:00.000Z',
    metadata: { title: 'clone lovely pirate', provider: 'claude-code', model: 'claude-code/opus', version: '0.3.0', tools: ['ReadFile'] },
    toolExecutions: [{ name: 'ReadFile', ok: true }],
    messages: [
      { role: 'user', content: [{ type: 'text', text: 'read lovely pirate' }] },
      { role: 'assistant', content: 'I will inspect the repo.', reasoning_content: 'brief plan', tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'ReadFile', arguments: '{"file":"README.md"}' } }] },
      { role: 'tool', tool_call_id: 'call_1', name: 'ReadFile', content: { text: 'README body' } },
    ],
  })
  await writeFile(p.replace(/\.json$/, '.archive.jsonl'), `${JSON.stringify({ role: 'system', content: 'archived setup' })}\nnot-json\n`, 'utf8')

  const saved = await selectSavedSession('abc12345', { storeDir: sessions, projectDir: project }), canonical = await realpath(project)
  const now = () => new Date('2026-06-28T01:02:03.000Z')
  const exported = await buildSessionExport(saved, { now })
  expect(exported).toMatchObject({
    schema: EXPORT_SCHEMA, exported_at: '2026-06-28T01:02:03.000Z', archive_included: true,
    session: { id: 'abc12345', project_dir: canonical }, usage: { total_input_tokens: 10, total_output_tokens: 20 },
    runtime: { model: 'claude-code/opus', model_provider: 'claude-code' },
    archive_messages: [{ role: 'system', content: 'archived setup' }], tool_executions: [{ name: 'ReadFile', ok: true }],
  })
  expect(exported.messages).toHaveLength(4)
  expect(exported.live_messages[0]).toEqual({ role: 'user', content: [{ type: 'text', text: 'read lovely pirate' }] })
  expect((JSON.parse(formatSessionExport(exported, 'json')) as { schema: string }).schema).toBe(EXPORT_SCHEMA)

  const jsonl = formatSessionExport(exported, 'jsonl').trim().split('\n').map(l => JSON.parse(l) as Record<string, unknown>)
  expect(jsonl.map(r => r.type)).toEqual(['session', 'message', 'message', 'message', 'message', 'tool_execution'])
  expect(jsonl[1]).toMatchObject({ source: 'archive', index: 0 })
  expect(jsonl[2]).toMatchObject({ source: 'live', index: 1 })

  const md = formatSessionExport(exported, 'md')
  for (const s of ['# Xerxes Session Export: abc12345', '### 2. user (live)', 'ReadFile']) expect(md).toContain(s)

  const pirate = formatSessionExport(exported, 'lovely-pirate').trim().split('\n').map(l => JSON.parse(l) as Record<string, unknown>)
  expect(pirate.map(r => r.type)).toEqual(['external_session_meta', 'external_message', 'external_message', 'external_message', 'external_message'])
  expect(pirate[0]).toMatchObject({ payload: { source: 'xerxes', cwd: canonical, model: 'claude-code/opus', total_tokens: 30 } })
  expect(pirate[2]).toMatchObject({ role: 'user', content: 'read lovely pirate', source: 'live' })
  expect(pirate[3]).toMatchObject({ reasoning_content: 'brief plan', tool_calls: [{ id: 'call_1' }] })
  expect(pirate[4]).toMatchObject({ role: 'tool', tool_call_id: 'call_1', name: 'ReadFile' })
  await expect(Promise.resolve().then(() => formatSessionExport(exported, 'yaml'))).rejects.toBeInstanceOf(SessionExportError)

  const withoutArchive = await buildSessionExport(saved, { includeArchive: false, now })
  expect(withoutArchive).toMatchObject({ archive_included: false, archive_messages: [] })
  expect(withoutArchive.archive_path).toContain('abc12345.archive.jsonl')
}, 'xerxes-session-trace-'))
