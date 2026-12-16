// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, beforeEach, expect, test } from 'bun:test'
import { mkdir, mkdtemp, readFile, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { copyFile, deleteFile, gitStatus, listDirectory as codingList, moveFile } from '../src/tools/codingTools.js'
import { globFiles, grepFiles, listDirectory, readFile as toolRead, writeFile as toolWrite } from '../src/tools/fileTools.js'
import { outlineFile } from '../src/tools/outlineTool.js'
import { WorkspacePathError, WorkspacePathResolver } from '../src/tools/pathSafety.js'

let root: string, home: string, paths: WorkspacePathResolver
const profile = 'owner/personalization/profile.json', key = 'owner/daemon/desktop-personal.key'
const marker = 'privateFixtureOnly'

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), 'private-workspace-'))
  home = join(root, 'owner')
  await mkdir(join(home, 'daemon'), { recursive: true })
  await mkdir(join(home, 'personalization'))
  await mkdir(join(root, 'personalization'))
  for (const candidate of [profile, key, key + '.temporary', 'owner/personalization/hidden.ts']) {
    await writeFile(join(root, candidate), `export const ${marker} = true`)
  }
  await writeFile(join(root, 'personalization/example.ts'), 'export const publicExample = true')
  paths = resolver(root)
})

function resolver(workspace: string): WorkspacePathResolver {
  const previous = process.env.XERXES_HOME
  try {
    process.env.XERXES_HOME = home
    return new WorkspacePathResolver(workspace, undefined, [home])
  } finally {
    if (previous === undefined) delete process.env.XERXES_HOME
    else process.env.XERXES_HOME = previous
  }
}
afterEach(async () => { await rm(root, { force: true, recursive: true }) })

test('workspace containing custom home denies profile, key, scratch and future children on read/write and recheck', async () => {
  for (const candidate of [profile, key, key + '.temporary', 'owner/personalization/new/file']) {
    await expect(paths.resolve(candidate)).rejects.toBeInstanceOf(WorkspacePathError)
    await expect(paths.resolveReadable(join(root, candidate))).rejects.toBeInstanceOf(WorkspacePathError)
    await expect(paths.recheck(join(root, candidate))).rejects.toBeInstanceOf(WorkspacePathError)
    await expect(toolWrite({ file_path: candidate, content: 'replacement', overwrite: true }, paths)).rejects.toBeInstanceOf(WorkspacePathError)
  }
  expect(await toolRead({ file_path: 'personalization/example.ts' }, paths)).toContain('publicExample')
  expect(await readFile(join(root, profile), 'utf8')).toContain(marker)
})

test.skipIf(process.platform === 'win32')('symlinks cannot redirect reads or writes into private data', async () => {
  await symlink(join(root, profile), join(root, 'alias.ts'))
  await symlink(join(home, 'daemon'), join(root, 'alias-dir'))
  await expect(toolRead({ file_path: 'alias.ts' }, paths)).rejects.toBeInstanceOf(WorkspacePathError)
  await expect(paths.resolve('alias-dir/desktop-personal.key')).rejects.toBeInstanceOf(WorkspacePathError)
  await expect(paths.recheck(join(root, 'alias.ts'))).rejects.toBeInstanceOf(WorkspacePathError)
  expect(await outlineFile({ file_path: '**/*.ts' }, paths)).not.toContain(marker)
})

test('both directory walkers, grep, glob and outline omit private candidates but keep ordinary project files', async () => {
  const opts = { show_hidden: true, recursive: true }
  for (const output of [
    (await listDirectory(opts, paths)).join('\n'), await codingList({ ...opts, pattern: '**/*' }, paths),
    (await globFiles({ pattern: '**/*', include_hidden: true, include_ignored: true }, paths)).join('\n'),
    await outlineFile({ file_path: '.' }, paths), await outlineFile({ file_path: '**/*.ts' }, paths),
    await grepFiles({ pattern: 'export', output_mode: 'content', include_ignored: true }, paths),
  ]) {
    expect(output).toContain('personalization/example.ts')
    expect(output).not.toContain('owner/personalization')
    expect(output).not.toContain('desktop-personal.key')
    expect(output).not.toContain(marker)
  }
})

test('whole-tree copies, moves and deletes cannot operate on private ancestors', async () => {
  await expect(copyFile({ source: 'owner', destination: 'copy' }, paths)).rejects.toBeInstanceOf(WorkspacePathError)
  await expect(moveFile({ source: 'owner/daemon', destination: 'copy' }, paths)).rejects.toBeInstanceOf(WorkspacePathError)
  await expect(deleteFile({ path: 'owner', force: true }, paths)).rejects.toBeInstanceOf(WorkspacePathError)
  expect(await readFile(join(root, key), 'utf8')).toContain(marker)
})

test('a parent repository containing private siblings is rejected before any Git process', async () => {
  await mkdir(join(root, '.git'))
  await expect(gitStatus({}, resolver(join(root, 'personalization')))).rejects.toBeInstanceOf(WorkspacePathError)
})
