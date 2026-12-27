// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { appName, readerOf } from '../src/core/fileOpeners.js'
import { openDocument } from '../src/desktop/main/openDocument.js'

test('a note is never offered in Xcode; other files and other apps are left as they are', () => {
  expect(readerOf('/a/Notes.md', appName('Xcode.app\n'))).toBe('TextEdit')
  expect(readerOf('/a/list.TXT', 'Xcode-beta')).toBe('TextEdit')
  expect(readerOf('/a/Notes.md', 'Obsidian')).toBe('Obsidian')
  expect(readerOf('/a/build.json', 'Xcode')).toBe('Xcode')
  expect(readerOf('/a/Plan.docx', appName('Microsoft Word.app'))).toBe('Word')
  expect(readerOf('/a/Notes.md', '')).toBe('')
})

test('the open button does what the card says', async () => {
  const commands: string[] = [], opened: string[] = [], open = async (path: string): Promise<string> => { opened.push(path); return '' }
  const mac = (app: string) => ({ platform: 'darwin' as const, run: async (command: string, args: readonly string[]) => { commands.push([command.split('/').at(-1), args[0]].join(' ')); return app } })
  expect(await openDocument('/a/Notes.md', open, mac('Xcode.app'))).toBe('')
  expect([commands, opened]).toEqual([['osascript -l', 'open -e'], []])
  await openDocument('/a/Notes.md', open, mac('Obsidian.app'))
  await openDocument('/a/Notes.md', open, { platform: 'darwin', run: async () => { throw new Error('no') } })
  await openDocument('/a/Plan.docx', open, mac('Xcode.app'))
  await openDocument('/a/Notes.md', open, { ...mac('Xcode.app'), platform: 'linux' })
  expect(opened).toEqual(['/a/Notes.md', '/a/Notes.md', '/a/Plan.docx', '/a/Notes.md'])
})
