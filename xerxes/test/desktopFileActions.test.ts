// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { chmod, mkdir, realpath, symlink } from 'node:fs/promises'
import { join } from 'node:path'
import { createBridge } from '../src/desktop/bridgeApi.js'
import { FILE_ACTION_CHANNEL, asFileActionResult, fileActionRequestOf } from '../src/desktop/fileActionShared.js'
import { isLaunchable, performFileAction } from '../src/desktop/main/fileActions.js'
import { withTempDir } from './support/tempWorkspace.js'

const recorder = (failure = '') => {
  const calls: string[] = []
  return { calls, port: { openPath: async (p: string) => { calls.push(`open ${p}`); return failure }, showItemInFolder: (p: string) => { calls.push(`reveal ${p}`) } } }
}

test('open and reveal resolve inside the task folder, symlinks included', () => withTempDir(async root => {
  const ws = join(root, 'workspace'), out = join(ws, 'out'), file = join(out, 'report.xlsx'), priv = join(root, 'private.pdf')
  await mkdir(out, { recursive: true })
  await Promise.all([Bun.write(file, 'x'), Bun.write(priv, 'x'), Bun.write(join(root, 'private.env'), 'x')])
  await symlink(priv, join(ws, 'link.pdf'))
  const { calls, port } = recorder()
  expect(await performFileAction({ action: 'open', path: 'out/report.xlsx', cwd: ws }, port)).toEqual({ ok: true })
  expect(await performFileAction({ action: 'reveal', path: './out/report.xlsx', cwd: ws }, port)).toEqual({ ok: true })
  const real = await realpath(file)
  expect(calls).toEqual([`open ${real}`, `reveal ${real}`])
  for (const path of ['../private.pdf', 'link.pdf', join(root, 'private.env')]) expect(await performFileAction({ action: 'open', path, cwd: ws }, port)).toMatchObject({ ok: false, error: expect.stringContaining('inside this task') })
  expect(await performFileAction({ action: 'open', path: 'out', cwd: ws }, port)).toMatchObject({ ok: false, error: expect.stringContaining('Only files') })
  expect(await performFileAction({ action: 'open', path: 'gone.pdf', cwd: ws }, port)).toMatchObject({ ok: false, error: expect.stringContaining('no longer exists') })
  expect(calls.length).toBe(2)
  expect(await performFileAction({ action: 'reveal', path: '.', cwd: ws }, port)).toEqual({ ok: true })
  expect(await performFileAction({ action: 'reveal', path: 'out', cwd: ws }, port)).toEqual({ ok: true })
  expect(await performFileAction({ action: 'reveal', path: '..', cwd: ws }, port)).toMatchObject({ ok: false, error: expect.stringContaining('inside this task') })
  expect(calls.slice(2)).toEqual([`reveal ${await realpath(ws)}`, `reveal ${await realpath(out)}`])
}, 'file-actions-'))

test('a document a reply saved elsewhere opens by its full path; anything else outside the folder stays closed', () => withTempDir(async root => {
  const ws = join(root, 'workspace'), memo = join(root, 'Memo for Ana.docx'), script = join(root, 'setup.command'), plain = join(root, 'settings.json')
  await mkdir(ws)
  await Promise.all([Bun.write(memo, 'x'), Bun.write(script, 'echo hi'), Bun.write(plain, '{}')])
  await symlink(script, join(root, 'looks-like.docx'))
  const { calls, port } = recorder(), real = await realpath(memo)
  expect(await performFileAction({ action: 'open', path: memo, cwd: ws }, port)).toEqual({ ok: true })
  expect(await performFileAction({ action: 'reveal', path: memo, cwd: ws }, port)).toEqual({ ok: true })
  for (const path of [script, plain, root, join(root, 'looks-like.docx')]) for (const action of ['open', 'reveal'] as const) expect(await performFileAction({ action, path, cwd: ws }, port)).toMatchObject({ ok: false })
  expect(calls).toEqual([`open ${real}`, `reveal ${real}`])
}, 'file-actions-elsewhere-'))

test('a file that would run as a program is never opened, only shown', () => withTempDir(async ws => {
  await Promise.all([Bun.write(join(ws, 'report.command'), 'echo hi'), Bun.write(join(ws, 'run'), '#!/bin/sh\n'), Bun.write(join(ws, 'summary.pdf'), '%PDF-')])
  await Promise.all([chmod(join(ws, 'run'), 0o755), chmod(join(ws, 'summary.pdf'), 0o755)])
  const { calls, port } = recorder()
  for (const path of ['report.command', 'run']) {
    expect(await performFileAction({ action: 'open', path, cwd: ws }, port)).toMatchObject({ ok: false, error: expect.stringContaining('run as a program') })
    expect(await performFileAction({ action: 'reveal', path, cwd: ws }, port)).toEqual({ ok: true })
  }
  expect(await performFileAction({ action: 'open', path: 'summary.pdf', cwd: ws }, port)).toEqual({ ok: true })
  expect(calls.filter(c => c.startsWith('open')).length).toBe(1)
  expect(isLaunchable('/a/Setup.PKG', 0o644)).toBe(true)
  expect(isLaunchable('/a/notes.txt', 0o644)).toBe(false)
}, 'file-actions-launch-'))

test('a host failure to open is reported, not swallowed', () => withTempDir(async ws => {
  await Bun.write(join(ws, 'a.docx'), 'x')
  expect(await performFileAction({ action: 'open', path: 'a.docx', cwd: ws }, recorder('No application knows how to open it').port)).toEqual({ ok: false, error: 'The file could not be opened: No application knows how to open it' })
}, 'file-actions-fail-'))

test('requests are validated on both sides of the bridge, and the bridge never rejects', async () => {
  expect(fileActionRequestOf({ action: 'open', path: 'a.pdf', cwd: '/w' })).toEqual({ action: 'open', path: 'a.pdf', cwd: '/w' })
  expect(fileActionRequestOf({ action: 'delete', path: 'a.pdf', cwd: '/w' })).toMatchObject({ error: expect.any(String) })
  expect(fileActionRequestOf({ action: 'open', path: 'a\npdf', cwd: '/w' })).toMatchObject({ error: expect.stringContaining('path') })
  expect(fileActionRequestOf({ action: 'open', path: 'a.pdf', cwd: 'relative' })).toMatchObject({ error: expect.stringContaining('absolute') })
  expect(asFileActionResult({ ok: true, extra: 1 })).toEqual({ ok: true })
  expect(asFileActionResult(null)).toMatchObject({ ok: false })
  const sent: unknown[][] = []
  const bridge = createBridge({ invoke: async (ch, ...args) => { sent.push([ch, ...args]); if (args[0] && (args[0] as { path: string }).path === 'boom.pdf') throw new Error("Error invoking remote method 'x': Error: host died"); return { ok: true } }, on: () => () => {}, setZoomFactor: () => {} })
  expect(await bridge.fileAction('reveal', 'a.pdf', '/w')).toEqual({ ok: true })
  expect(sent).toEqual([[FILE_ACTION_CHANNEL, { action: 'reveal', path: 'a.pdf', cwd: '/w' }]])
  expect(await bridge.fileAction('open', 'boom.pdf', '/w')).toEqual({ ok: false, error: 'host died' })
  expect(await bridge.fileAction('open', '', '/w')).toMatchObject({ ok: false })
  expect(sent.length).toBe(2)
})
