// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { expect, test } from 'bun:test'

import { installerName } from '../scripts/buildDesktopInstaller.js'
import { loadDesktopWorkspaces, localDesktopWorkspaces, saveDesktopWorkspace } from '../src/desktop/main/workspaceSettings.js'
import { setupReadiness } from '../src/desktop/renderer/setupReadiness.js'
import { withTempDir } from './support/tempWorkspace.js'

test('setup requires a real workspace, connected runtime, and selected model', () => {
  expect(setupReadiness({ cwd: '/project', connection: 'online', model: 'model' }).ready).toBe(true)
  expect(setupReadiness({ cwd: '', connection: 'online', model: 'model' }).ready).toBe(false)
  expect(setupReadiness({ cwd: '/project', connection: 'offline', model: 'model' }).ready).toBe(false)
  expect(setupReadiness({ cwd: '/project', connection: 'online', model: '   ' }).ready).toBe(false)
})

test('installer naming distinguishes CPU architecture and rejects unsafe paths', () => {
  expect(installerName('0.4.5', 'arm64')).toBe('Xerxes-Agents-0.4.5-macOS-arm64.dmg')
  expect(installerName('0.4.5', 'x64')).toContain('x64.dmg')
  expect(() => installerName('../escape', 'arm64')).toThrow('version')
  expect(() => installerName('0.4.5', 'unknown')).toThrow('architecture')
})

test('first workspace selection creates settings and atomically replaces them', () => withTempDir(async root => {
  const file = join(root, 'new-home', 'desktop.json')
  saveDesktopWorkspace(file, '/first-project'); expect(JSON.parse(await readFile(file, 'utf8')).workspace).toBe('/first-project')
  saveDesktopWorkspace(file, '/second-project'); expect(JSON.parse(await readFile(file, 'utf8')).workspace).toBe('/second-project')
  expect(() => saveDesktopWorkspace(file, 'relative')).toThrow('absolute')
  expect(JSON.parse(await readFile(file, 'utf8')).workspace).toBe('/second-project')
  await writeFile(join(root, 'blocked'), 'file')
  expect(() => saveDesktopWorkspace(join(root, 'blocked', 'desktop.json'), '/project')).toThrow()
}, 'xerxes-setup-test-'))

test('workspace registry retains empty folders, deduplicates and migrates legacy settings', () => withTempDir(async root => {
  const file = join(root, 'desktop.json')
  expect(loadDesktopWorkspaces(file)).toEqual([])
  await writeFile(file, JSON.stringify({ workspace: '/old' }))
  saveDesktopWorkspace(file, '/empty'); saveDesktopWorkspace(file, '/old')
  expect(loadDesktopWorkspaces(file)).toEqual(['/empty', '/old'])
  expect(JSON.parse(await readFile(file, 'utf8')).workspace).toBe('/old')
  expect(() => saveDesktopWorkspace(file, 'relative')).toThrow()
  expect(loadDesktopWorkspaces(file)).toEqual(['/empty', '/old'])
  await writeFile(file, 'broken')
  expect(() => saveDesktopWorkspace(file, '/new')).toThrow()
  expect(await readFile(file, 'utf8')).toBe('broken')
}, 'xerxes-workspaces-'))

test('an unreadable workspace list degrades to empty instead of throwing', () => withTempDir(async root => {
  const file = join(root, 'desktop.json')
  for (const body of ['', 'broken', '{"directories":', 'null', '[]', '"a string"', '{"directories":{"not":"an array"}}']) {
    await writeFile(file, body); expect(loadDesktopWorkspaces(file)).toEqual([])
  }
  await writeFile(file, 'null')
  expect(() => loadDesktopWorkspaces(file)).not.toThrow()
  expect(() => saveDesktopWorkspace(file, '/new')).toThrow()
  await writeFile(file, JSON.stringify({ workspace: 42, directories: ['/good', 'relative', 7, null, '/good'] }))
  expect(loadDesktopWorkspaces(file)).toEqual(['/good'])
}, 'xerxes-workspaces-corrupt-'))

test('the sidebar lists only saved folders that exist on this computer', () => withTempDir(async root => {
  const file = join(root, 'desktop.json'), server = '/srv/xerxes-test-absent/prismcore'
  await writeFile(file, JSON.stringify({ workspace: root, directories: [server, root] }))
  expect(localDesktopWorkspaces(file)).toEqual([root])
  expect(localDesktopWorkspaces(file, p => p === server)).toEqual([server])
  expect(JSON.parse(await readFile(file, 'utf8')).directories).toEqual([server, root])
}, 'xerxes-workspaces-local-'))
