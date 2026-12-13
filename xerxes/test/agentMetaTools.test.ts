// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, readFile, symlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { parseSkillMarkdown, SkillRegistry } from '../src/extensions/skills.js'
import {
  SkillBundleStore, mixtureOfAgents, registerAgentMetaTools, registerSkillCatalogTools,
  sessionSearchPortFromIndex, type SessionSearchRequest,
} from '../src/tools/agentMetaTools.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { withTempDir } from './support/tempWorkspace.js'

const execute = async (registry: ToolRegistry, name: string, args: JsonObject): Promise<JsonObject> =>
  JSON.parse(await registry.execute({ id: crypto.randomUUID(), type: 'function', function: { name, arguments: args } }, { metadata: {} })) as JsonObject

test('mixture_of_agents uses configured real members, voting, synthesis, and explicit unavailable state', async () => {
  const registry = new ToolRegistry()
  registerAgentMetaTools(registry, {
    mixture: {
      members: { alpha: p => p === 'choose' ? 'same answer' : 'unexpected', beta: async () => ' same   answer ' },
      voting: true,
      synthesizer: p => p.includes('[alpha] same answer') ? 'combined outcome' : 'bad input',
    },
  })
  expect(await execute(registry, 'mixture_of_agents', { prompt: 'choose', members: ['alpha', 'beta', 'missing'] })).toEqual({
    members: ['alpha', 'beta', 'missing'],
    answers: { alpha: 'same answer', beta: ' same   answer ', missing: "[unknown member 'missing']" },
    voted: 'same answer', final: 'combined outcome',
  })
  expect(await mixtureOfAgents({ prompt: 'nothing' }, { members: {}, voting: false })).toEqual({ error: 'no MoA members configured', members: [], answers: {} })
})

test('session_search only calls an injected search port and adapts existing indexed history', async () => {
  let received: SessionSearchRequest | undefined
  const registry = new ToolRegistry()
  registerAgentMetaTools(registry, {
    sessionSearch: { search: req => { received = req; return { query: req.query, count: 1, hits: [{ session_id: 'session-1', text: 'real hit' }] } } },
  })
  expect(await execute(registry, 'session_search', { query: 'needle', limit: 3, agent_id: 'reviewer', session_id: 'session-1' }))
    .toEqual({ query: 'needle', count: 1, hits: [{ session_id: 'session-1', text: 'real hit' }] })
  expect(received).toEqual({ query: 'needle', limit: 3, agentId: 'reviewer', sessionId: 'session-1' })

  const unavailable = new ToolRegistry()
  registerAgentMetaTools(unavailable)
  expect(await execute(unavailable, 'session_search', { query: 'needle' })).toEqual({ error: 'no session searcher configured', hits: [] })

  const port = sessionSearchPortFromIndex({
    search: () => [{ sessionId: 'indexed-session', turnId: 'turn-1', agentId: null, prompt: 'Question', response: 'Answer', score: 0.87654, bm25Score: 1, semanticScore: 0, timestamp: '2026-07-13T00:00:00.000Z', metadata: {} }],
  })
  expect(await port.search({ query: 'Question', limit: 2 })).toEqual({
    query: 'Question', count: 1,
    hits: [{ session_id: 'indexed-session', turn_id: 'turn-1', agent_id: null, prompt: 'Question', response: 'Answer', score: 0.8765, timestamp: '2026-07-13T00:00:00.000Z' }],
  })
})

test('skills_list and skill_view use the injected SkillRegistry with transparent lexical fallback', async () => {
  const skills = new SkillRegistry()
  skills.register(parseSkillMarkdown('---\nname: deploy\ndescription: Release deployment workflow\nversion: 2.0.0\ntags: [release, ci]\n---\n\nVerify health checks before rollout.', '/tmp/deploy/SKILL.md'))
  const registry = new ToolRegistry()
  registerAgentMetaTools(registry, { skillRegistry: skills })

  expect(await execute(registry, 'skills_list', {})).toEqual({ count: 1, skills: [{ name: 'deploy', version: '2.0.0', description: 'Release deployment workflow', tags: ['release', 'ci'] }] })
  expect(await execute(registry, 'skills_list', { search: 'release deploy' })).toMatchObject({
    count: 1, query: 'release deploy', match_strategy: 'lexical',
    skills: [expect.objectContaining({ name: 'deploy', score: expect.any(Number) })],
  })
  expect(await execute(registry, 'skill_view', { name: 'deploy' })).toMatchObject({ name: 'deploy', instructions: 'Verify health checks before rollout.' })
  expect(await execute(registry, 'skill_view', { name: 'release deploy' })).toEqual({ candidates: ['deploy'], error: 'not_found', name: 'release deploy' })
  expect(await execute(registry, 'skill_view', { name: 'unrelated-zzz' })).toEqual({ candidates: [], error: 'not_found', name: 'unrelated-zzz' })

  const unavailable = new ToolRegistry()
  registerAgentMetaTools(unavailable)
  expect(await execute(unavailable, 'skills_list', {})).toEqual({ error: 'no skill registry configured', skills: [] })
})

test('registerSkillCatalogTools registers only the read-only skill catalog tools', async () => {
  const skills = new SkillRegistry()
  skills.register(parseSkillMarkdown('---\nname: deploy\ndescription: Release deployment workflow\n---\n\nVerify health checks before rollout.', '/tmp/deploy/SKILL.md'))
  const registry = new ToolRegistry()
  registerSkillCatalogTools(registry, skills)
  expect(registry.definitions().map(d => d.function.name).sort()).toEqual(['skill_view', 'skills_list'])
  expect(registry.capabilities('skills_list').readOnly).toBe(true)
  expect(await execute(registry, 'skills_list', {})).toMatchObject({ count: 1 })
  expect(await execute(registry, 'skill_view', { name: 'deploy' })).toMatchObject({ name: 'deploy' })
})

test('SkillBundleStore rejects symlink escapes for get, create, update, and delete', () => withTempDir(async directory => {
  await withTempDir(async outside => {
    await writeFile(join(outside, 'SKILL.md'), '---\nname: "escaped"\ndescription: "Outside bundle"\nversion: "0.1.0"\ntags: []\n---\n\noutside content')
    await symlink(outside, join(directory, 'escaped'))
    const store = new SkillBundleStore({ directory })
    await expect(store.get('escaped')).rejects.toThrow('workspace root')
    for (const action of ['create', 'update', 'delete'] as const) {
      await expect(store.manage({ action, name: 'escaped', description: '', instructions: action === 'delete' ? '' : 'replacement', tags: [], version: '0.1.0' })).rejects.toThrow('workspace root')
    }
    expect(await readFile(join(outside, 'SKILL.md'), 'utf8')).toContain('outside content')
    await mkdir(join(outside, 'created'))
    await symlink(join(outside, 'created'), join(directory, 'created'))
    await expect(store.manage({ action: 'create', name: 'created', description: '', instructions: 'must stay contained', tags: [], version: '0.1.0' })).rejects.toThrow('workspace root')
  }, 'xerxes-agent-meta-skills-outside-')
}, 'xerxes-agent-meta-skills-root-'))

test('skill_manage writes only through the explicit host-owned SkillBundleStore', () => withTempDir(async directory => {
  const registry = new ToolRegistry()
  registerAgentMetaTools(registry, { skillStore: new SkillBundleStore({ directory, registry: new SkillRegistry() }) })
  expect(await execute(registry, 'skill_manage', { action: 'create', name: 'incident-response', description: 'Handle incidents safely', version: '0.2.0', tags: ['ops', 'safety'], instructions: 'Escalate when impact is unknown.' }))
    .toMatchObject({ ok: true, name: 'incident-response', action: 'create', registry_updated: true })
  expect(await execute(registry, 'skills_list', {})).toMatchObject({ count: 1, skills: [expect.objectContaining({ name: 'incident-response', tags: ['ops', 'safety'] })] })
  expect(await execute(registry, 'skill_view', { name: 'incident-response' })).toMatchObject({ name: 'incident-response', instructions: 'Escalate when impact is unknown.' })
  expect(await execute(registry, 'skill_manage', { action: 'delete', name: 'incident-response' }))
    .toMatchObject({ ok: true, name: 'incident-response', registry_updated: false, registry_error: expect.stringContaining('no public removal API') })

  const unavailable = new ToolRegistry()
  registerAgentMetaTools(unavailable)
  expect(await execute(unavailable, 'skill_manage', { action: 'create', name: 'blocked', instructions: 'No implicit host writes.' }))
    .toEqual({ ok: false, error: 'no writable skill store configured; the host must provide SkillManagementStore explicitly' })
}, 'xerxes-agent-meta-skills-'))
