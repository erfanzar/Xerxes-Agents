// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { symlink } from 'node:fs/promises'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { ContextualMemory } from '../src/memory/contextualMemory.js'
import { LongTermMemory } from '../src/memory/longTermMemory.js'
import { SimpleStorage } from '../src/memory/storage.js'
import { findAndReplace, gitApplyPatch } from '../src/tools/codingTools.js'
import { deleteMemory, registerMemoryTools, saveMemory, searchMemory } from '../src/tools/memoryTools.js'
import { WorkspacePathResolver } from '../src/tools/pathSafety.js'
import { PublicWebClient, type WebFetch } from '../src/tools/webTools.js'
import type { ToolDefinition } from '../src/types/toolCalls.js'
import { toolCall } from './support/mockProvider.js'
import { withTempDir, withTempGitRepo, withTempWorkspace } from './support/tempWorkspace.js'

const def = (name: string): ToolDefinition => ({ type: 'function', function: { name, description: name + ' test double', parameters: { properties: {}, type: 'object' } } })
const ctxMem = () => new ContextualMemory({ longTerm: new LongTermMemory({ storage: new SimpleStorage() }) })
const pubClient = (fetcher: WebFetch) => new PublicWebClient({ fetcher, urlSafety: { dnsLookup: async () => ['93.184.216.34'] } })

test('PublicWebClient strips caller headers on cross-origin redirects and rejects scheme downgrades', async () => {
  const seen: Array<{ headers: unknown; url: string }> = []
  const redir = pubClient(async (url, init) => {
    seen.push({ headers: init.headers, url })
    if (url === 'https://one.example/start') return new Response(null, { headers: { location: 'https://two.example/next' }, status: 302 })
    if (url === 'https://two.example/next') return new Response(null, { headers: { location: 'https://one.example/back' }, status: 302 })
    return new Response('ok', { status: 200 })
  })
  const res = await redir.fetch('https://one.example/start', { headers: { authorization: 'Bearer secret', cookie: 'sid=1', 'x-custom': 'value' } })
  expect(res.url).toBe('https://one.example/back')
  expect(seen[0]?.headers).toEqual({ authorization: 'Bearer secret', cookie: 'sid=1', 'x-custom': 'value' })
  expect(seen[1]?.headers).toBeUndefined(); expect(seen[2]?.headers).toBeUndefined()

  const same = pubClient(async (url, init) => { seen.push({ headers: init.headers, url }); return url.endsWith('/start') ? new Response(null, { headers: { location: '/end' }, status: 302 }) : new Response('ok', { status: 200 }) })
  await same.fetch('https://three.example/start', { headers: { authorization: 'Bearer keep' } })
  expect(seen.at(-1)).toEqual({ headers: { authorization: 'Bearer keep' }, url: 'https://three.example/end' })

  let downgrades = 0
  await expect(pubClient(async () => { downgrades += 1; return new Response(null, { headers: { location: 'http://one.example/insecure' }, status: 302 }) }).fetch('https://one.example/start')).rejects.toThrow('downgrade')
  expect(downgrades).toBe(1)
})

test('memory tools scope agent_id to the execution context unless a privileged port authorizes cross-agent access', async () => {
  const memory = ctxMem(); const reg = new ToolRegistry()
  registerMemoryTools(reg, { resolveContext: () => ({ memory }) })
  const exec = { agentId: 'agent-a', metadata: {} }
  const run = async (r: ToolRegistry, name: string, args: Record<string, string>) => JSON.parse(await r.execute(toolCall(name, args), exec))

  const denied = await run(reg, 'save_memory', { agent_id: 'agent-b', content: 'poisoned note' }) as { message: string; status: string }
  expect(denied.status).toBe('error'); expect(denied.message).toContain('privileged host port')
  expect(memory.shortTerm.size + memory.longTerm.size).toBe(0)
  expect((await run(reg, 'search_memory', { agent_id: 'agent-b', query: 'poisoned' }) as { status: string }).status).toBe('error')

  expect((await run(reg, 'save_memory', { agent_id: 'agent-a', content: 'own note' }) as { status: string }).status).toBe('success')
  expect(await run(reg, 'search_memory', { query: 'own' })).toMatchObject({ status: 'success', count: 1 })

  const priv = new ToolRegistry(); registerMemoryTools(priv, { resolveContext: () => ({ memory }), allowCrossAgent: () => true })
  expect((await run(priv, 'save_memory', { agent_id: 'agent-b', content: 'shared note' }) as { status: string }).status).toBe('success')
  expect(await run(priv, 'search_memory', { agent_id: 'agent-b', query: 'shared' })).toMatchObject({ status: 'success', count: 1 })
})

test('delete_memory scopes bulk and by-ID deletion to the calling agent', () => {
  const memory = ctxMem(); const ctxA = { agentId: 'agent-a', memory }; const ctxB = { agentId: 'agent-b', memory }
  saveMemory({ content: 'alpha shared note', memoryType: 'long_term', tags: ['shared'] }, ctxA)
  const savedB = saveMemory({ content: 'beta shared note', memoryType: 'long_term', tags: ['shared'] }, ctxB) as { memory_id: string }

  expect(deleteMemory({ tags: ['shared'] }, ctxA)).toMatchObject({ status: 'success', deleted_count: 1 })
  expect((searchMemory({ query: 'beta' }, ctxB) as { count: number }).count).toBe(1)

  const byId = deleteMemory({ memoryId: savedB.memory_id }, ctxA) as { message: string; status: string }
  expect(byId.status).toBe('error'); expect(byId.message).toContain('another agent')
  expect((searchMemory({ query: 'beta' }, ctxB) as { count: number }).count).toBe(1)

  expect((deleteMemory({ agentId: 'agent-b', tags: ['shared'] }, ctxA) as { status: string }).status).toBe('error')
  expect(deleteMemory({ agentId: 'agent-b', tags: ['shared'] }, ctxA, () => true)).toMatchObject({ status: 'success', deleted_count: 1 })
  expect((searchMemory({ query: 'beta' }, ctxB) as { count: number }).count).toBe(0)
})

test('find_and_replace rejects catastrophic-backtracking regex shapes and over-long patterns', () => withTempWorkspace(async ({ dir, paths }) => {
  await Bun.write(join(dir, 'subject.txt'), 'a'.repeat(19) + 'b\nhttps://example.com\n')
  const reject = (search: string, msg: string) => expect(findAndReplace({ backup: false, file_path: 'subject.txt', regex: true, replace: 'x', search }, paths)).rejects.toThrow(msg)
  await reject('(a+)+$', 'unbounded quantifier'); await reject('(a?)+$', 'unbounded quantifier')
  await reject('.*.*b', 'adjacent unbounded wildcard'); await reject('a'.repeat(257), 'at most 256')
  expect(await findAndReplace({ backup: false, file_path: 'subject.txt', regex: true, replace: '', search: 'https?://' }, paths)).toContain('Replaced 1')
  expect(await findAndReplace({ backup: false, file_path: 'subject.txt', regex: true, replace: 'b', search: '(a?a)?b' }, paths)).toContain('Replaced 1')
  expect(await Bun.file(join(dir, 'subject.txt')).text()).toBe('a'.repeat(17) + 'b\nexample.com\n')
}, 'xerxes-tools-hardening-'))

test('git_apply_patch rejects patch paths that escape the workspace through an in-repo symlink', () => withTempGitRepo(async ({ dir }) => withTempDir(async outside => {
  const paths = new WorkspacePathResolver(dir)
  await Bun.write(join(outside, 'secret.txt'), 'original\n')
  await symlink(outside, join(dir, 'link'), 'dir')
  await expect(gitApplyPatch({ patch_content: '--- a/link/secret.txt\n+++ b/link/secret.txt\n@@ -1 +1 @@\n-original\n+pwned\n' }, paths)).rejects.toThrow('workspace root')
  expect(await Bun.file(join(outside, 'secret.txt')).text()).toBe('original\n')
  await expect(gitApplyPatch({ patch_content: '--- a/tracked.txt\n+++ b/../outside.txt\n@@ -1 +1 @@\n-before\n+pwned\n' }, paths)).rejects.toThrow('workspace root')
  expect(await gitApplyPatch({ patch_content: '--- a/tracked.txt\n+++ b/tracked.txt\n@@ -1 +1 @@\n-before\n+after\n' }, paths)).toBe('Patch applied successfully')
  expect(await Bun.file(join(dir, 'tracked.txt')).text()).toBe('after\n')
}, 'xerxes-git-apply-outside-'), { files: { 'tracked.txt': 'before\n' }, commitMessage: 'initial', prefix: 'xerxes-tools-hardening-' }))

test('ToolRegistry warns on duplicate registration while replace() stays the explicit override path', () => {
  const warnings: string[] = []
  const reg = new ToolRegistry({ onDuplicateRegistration: (n, a) => warnings.push(`${n}@${a}`) })
  reg.register(def('dup'), () => 'first'); reg.register(def('dup'), () => 'second')
  expect(warnings).toEqual(['dup@default']); expect(reg.get('dup')?.({}, { metadata: {} })).toBe('first')
  reg.replace(def('dup'), () => 'replaced'); expect(reg.get('dup')?.({}, { metadata: {} })).toBe('replaced'); expect(warnings).toHaveLength(1)
  reg.register(def('dup'), () => 'agent-a-variant', 'agent-a'); expect(warnings).toHaveLength(1)
  expect(reg.get('dup', 'agent-a')?.({}, { metadata: {} })).toBe('agent-a-variant')
})
