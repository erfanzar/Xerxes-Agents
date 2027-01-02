// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, beforeEach, expect, test } from 'bun:test'
import { mkdir, mkdtemp, realpath, rm, stat, symlink, utimes } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { hasSessionStart, toldDate, withSessionStart } from '../src/context/sessionStart.js'
import { RunSafetyRegistry } from '../src/runtime/runSafety.js'
import { runWithActiveSession } from '../src/runtime/sessionContext.js'
import { activeScratch, pruneScratch, removeScratch, SCRATCH_MAX_AGE_MS, sessionScratch } from '../src/runtime/sessionScratch.js'
import type { CommandSandboxPolicy } from '../src/security/commandSandbox.js'
import { WorkspacePathResolver } from '../src/tools/pathSafety.js'

const MINE = 'aaaaaaaa1111', OTHER = 'bbbbbbbb2222'
let base = '', home = '', project = ''

beforeEach(async () => {
  base = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-scratch-')))
  home = join(base, 'home'); project = join(base, 'project')
  await mkdir(home); await mkdir(project)
})
afterEach(() => rm(base, { recursive: true, force: true }))

test('only the running session, and helpers it started, can read its scratch folder', async () => {
  const paths = new WorkspacePathResolver(project, undefined, [], activeScratch(home))
  const mine = join(sessionScratch(home, MINE)!, 'shot.png'), other = join(sessionScratch(home, OTHER)!, 'shot.png')
  await Bun.write(mine, 'x'); await Bun.write(other, 'x')
  const read = (session: object | undefined, path: string) => runWithActiveSession(session, () => paths.resolveReadable(path))
  expect(await read({ id: MINE }, mine)).toBe(mine)
  expect(await read({ cwd: project, scratchSessionId: MINE }, mine)).toBe(mine)
  // ACP sessions name their ID differently.
  expect(await read({ cwd: project, sessionId: MINE }, mine)).toBe(mine)
  await expect(read({ id: MINE }, other)).rejects.toThrow('escapes workspace root')
  await expect(read(undefined, mine)).rejects.toThrow('escapes workspace root')
  // Reading is all it grants: the file tools still cannot write there.
  await expect(runWithActiveSession({ id: MINE }, () => paths.resolve(mine))).rejects.toThrow('escapes workspace root')
})

test('a refused temp file names the scratch folder, and links out of it are refused', async () => {
  const paths = new WorkspacePathResolver(project, undefined, [], activeScratch(home)), scratch = sessionScratch(home, MINE)!
  const outside = join(base, 'temp.png')
  await Bun.write(outside, 'x'); await symlink(outside, join(scratch, 'link.png'))
  const read = (path: string) => runWithActiveSession({ id: MINE }, () => paths.resolveReadable(path))
  await expect(read(outside)).rejects.toThrow(scratch)
  await expect(read(join(scratch, 'link.png'))).rejects.toThrow('escapes workspace root')
  await expect(read(join(scratch, '..', OTHER, 'x.png'))).rejects.toThrow('escapes workspace root')
})

test('the folder is private, and unsafe ids or a planted link are refused', async () => {
  const folder = sessionScratch(home, MINE)!
  if (process.platform !== 'win32') expect((await stat(folder)).mode & 0o777).toBe(0o700)
  for (const id of ['', '..', '../escape1', 'a/b/c/d/e', 'short']) expect(sessionScratch(home, id)).toBeUndefined()
  await symlink(project, join(home, 'scratch', OTHER))
  expect(sessionScratch(home, OTHER)).toBeUndefined()
})

test('cleanup removes only folders that are old, closed and untouched at every depth', async () => {
  const now = Date.now(), old = new Date(now - SCRATCH_MAX_AGE_MS - 60_000)
  const age = async (id: string) => {
    const folder = sessionScratch(home, id)!
    await Bun.write(join(folder, 'images', 'a.png'), 'x')
    for (const path of [join(folder, 'images', 'a.png'), join(folder, 'images'), folder]) await utimes(path, old, old)
    return folder
  }
  const stale = await age('cccccccc3333'), open = await age(MINE), busy = await age(OTHER)
  await utimes(join(busy, 'images', 'a.png'), new Date(now), new Date(now))
  expect(await pruneScratch(home, [MINE], now)).toBe(1)
  expect(await Bun.file(join(stale, 'images', 'a.png')).exists()).toBe(false)
  for (const folder of [open, busy]) expect(await Bun.file(join(folder, 'images', 'a.png')).exists()).toBe(true)
  expect(await pruneScratch(join(base, 'missing'), [], now)).toBe(0)
})

test('a run that saves nothing deletes only its own folder', async () => {
  const mine = join(sessionScratch(home, MINE)!, 'a.png'), other = join(sessionScratch(home, OTHER)!, 'a.png')
  await Bun.write(mine, 'x'); await Bun.write(other, 'x')
  await removeScratch(home, MINE)
  for (const id of ['', '.', '..', `../scratch/${OTHER}`]) await removeScratch(home, id)
  expect(await Bun.file(mine).exists()).toBe(false)
  expect(await Bun.file(other).exists()).toBe(true)
})

test('sandboxed commands may write to scratch, isolated checks may not', async () => {
  const policies: CommandSandboxPolicy[] = []
  const registry = new RunSafetyRegistry(async () => ({ sandbox: { runner: 'seatbelt', bind: policy => {
    policies.push(policy)
    return { runner: 'seatbelt', env: {}, wrap: argv => [...argv] }
  } } }), id => sessionScratch(home, id))
  const chat = await registry.forSession(MINE, project), check = await registry.forSession(MINE, project, 'worker')
  chat.commandSandbox(); check.commandSandbox()
  expect(policies[0]?.writable).toContain(sessionScratch(home, MINE)!)
  expect(policies[1]?.writable).not.toContain(sessionScratch(home, MINE)!)
  await check.dispose(); await registry.dispose()
})

test('the chat is told its scratch folder once, without confusing the saved date', () => {
  const text = withSessionStart('Hi', [], '2027-01-01 Friday', 'Branch: main', '/home/scratch/abc')
  expect(text).toContain('- Scratch folder: /home/scratch/abc')
  const messages = [{ role: 'user' as const, content: text }]
  expect(hasSessionStart(messages)).toBe(true); expect(toldDate(messages)).toBe('2027-01-01 Friday')
  expect(withSessionStart('More', messages, '2027-01-01 Friday', '', '/home/scratch/abc')).toBe('More')
})
