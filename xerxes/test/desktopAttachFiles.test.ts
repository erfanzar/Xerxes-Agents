// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, readFile, realpath, symlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { attachFileRequestOf, MAX_PASTED_BYTES, withAttachedFiles } from '../src/desktop/attachFilesShared.js'
import { attachFile, attachmentName } from '../src/desktop/main/attachFiles.js'
import { withTempDir } from './support/tempWorkspace.js'

const withFolders = (body: (chat: string, elsewhere: string) => Promise<void>): Promise<void> => withTempDir(async root => {
  const real = await realpath(root), chat = join(real, 'chat'), elsewhere = join(real, 'Downloads')
  await mkdir(chat); await mkdir(elsewhere)
  await body(chat, elsewhere)
}, 'xerxes-attach-')

test('a file in the chat folder is used where it is; one from elsewhere is copied in and never replaces another', () => withFolders(async (chat, elsewhere) => {
  await mkdir(join(chat, 'notes')); await writeFile(join(chat, 'notes', 'plan.md'), 'plan')
  await writeFile(join(elsewhere, 'sales.csv'), 'a,b')
  expect(await attachFile({ cwd: chat, source: join(chat, 'notes', 'plan.md'), name: 'plan.md' })).toEqual({ ok: true, file: { name: 'plan.md', path: 'notes/plan.md' } })
  const copy = { cwd: chat, source: join(elsewhere, 'sales.csv'), name: 'sales.csv' }
  expect(await attachFile(copy)).toEqual({ ok: true, file: { name: 'sales.csv', path: 'Attachments/sales.csv' } })
  expect(await attachFile(copy)).toEqual({ ok: true, file: { name: 'sales 2.csv', path: 'Attachments/sales 2.csv' } })
  expect(await attachFile({ cwd: chat, source: new TextEncoder().encode('pasted'), name: 'clip.txt' })).toMatchObject({ ok: true })
  expect(await readFile(join(chat, 'Attachments', 'clip.txt'), 'utf8')).toBe('pasted')
  expect(await readFile(join(elsewhere, 'sales.csv'), 'utf8')).toBe('a,b')
}))

test('folders, missing files and a linked Attachments folder are refused with a reason', () => withFolders(async (chat, elsewhere) => {
  expect(await attachFile({ cwd: chat, source: elsewhere, name: 'Downloads' })).toMatchObject({ ok: false, error: expect.stringContaining('is a folder') })
  expect(await attachFile({ cwd: join(chat, 'moved-away'), source: join(elsewhere, 'gone.pdf'), name: 'gone.pdf' })).toMatchObject({ ok: false, error: expect.stringContaining('This chat’s folder is no longer there.') })
  expect(await attachFile({ cwd: chat, source: join(elsewhere, 'gone.pdf'), name: 'gone.pdf' })).toEqual({ ok: false, error: 'Could not attach “gone.pdf”. It is no longer there.' })
  await writeFile(join(elsewhere, 'a.txt'), 'x'); await symlink(elsewhere, join(chat, 'Attachments'))
  expect(await attachFile({ cwd: chat, source: join(elsewhere, 'a.txt'), name: 'a.txt' })).toMatchObject({ ok: false, error: expect.stringContaining('is not a folder') })
}))

test('a file from a private folder is not copied to where a cloud model could open it', () => withFolders(async (chat, elsewhere) => {
  await writeFile(join(elsewhere, 'fees.csv'), 'a'); await mkdir(join(elsewhere, 'inner'))
  const from = { source: join(elsewhere, 'fees.csv'), name: 'fees.csv', privateFolders: [join(elsewhere, 'gone'), elsewhere] }
  expect(await attachFile({ ...from, cwd: chat })).toMatchObject({ ok: false, error: expect.stringContaining('is in a folder you keep private') })
  expect(await Bun.file(join(chat, 'Attachments', 'fees.csv')).exists()).toBe(false)
  // A chat in the private folder works with it as with any other, and so does one whose other folders are private.
  expect(await attachFile({ ...from, cwd: elsewhere })).toEqual({ ok: true, file: { name: 'fees.csv', path: 'fees.csv' } })
  expect(await attachFile({ ...from, cwd: join(elsewhere, 'inner') })).toMatchObject({ ok: true })
  expect(await attachFile({ ...from, cwd: chat, privateFolders: [chat] })).toMatchObject({ ok: true })
}))

test('a name cannot leave the folder or hide the file', () => {
  expect(attachmentName('../../etc/passwd')).toBe('passwd')
  expect(attachmentName('..\\..\\boot.ini')).toBe('boot.ini')
  expect(attachmentName('.zshrc')).toBe('zshrc')
  expect(attachmentName('Q3: plan?.docx')).toBe('Q3- plan-.docx')
  expect(attachmentName('...')).toBe('file')
})

test('only a well-formed request from the window is acted on', () => {
  const good = { cwd: '/chat', source: '/tmp/a.csv', name: 'a.csv' }
  expect(attachFileRequestOf(good)).toEqual(good)
  for (const bad of [null, [], {}, { ...good, cwd: 'chat' }, { ...good, source: 'a.csv' }, { ...good, name: '' }, { ...good, name: 'a\0b' }, { ...good, privateFolders: 'x' }, { ...good, privateFolders: [3] }, { ...good, source: new Uint8Array(MAX_PASTED_BYTES + 1) }]) {
    expect(attachFileRequestOf(bad)).toHaveProperty('error')
  }
})

test('the message lists its files by their path in the chat folder', () => {
  expect(withAttachedFiles('Compare these', [])).toBe('Compare these')
  expect(withAttachedFiles('Compare these', [{ name: 'a.csv', path: 'Attachments/a.csv' }, { name: 'b.csv', path: 'b.csv' }])).toBe('Compare these\n\nAttached files:\n- Attachments/a.csv\n- b.csv')
  expect(withAttachedFiles('', [{ name: 'a.csv', path: 'a.csv' }])).toBe('Attached file:\n- a.csv')
})
