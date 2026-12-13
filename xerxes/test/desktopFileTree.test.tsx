// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { documentImages, htmlToMarkdown } from '../src/desktop/renderer/DesktopPanels.js'
import { fileAgeOf, fileTypeOf, sortTreeRows } from '../src/desktop/renderer/WorkspaceFileTree.js'

test('file rows show a compact age, and nothing when the runtime sent no time', () => {
  const now = Date.parse('2026-11-14T12:00:00Z')
  expect(fileAgeOf('2026-11-13T19:00:00Z', now)).toBe('17h')
  expect(fileAgeOf('2026-11-10T12:00:00Z', now)).toBe('4d')
  expect(fileAgeOf('', now)).toBe('')
})

test('README images: badges become links, remote images links, relative images resolve from the document folder', () => {
  const out = documentImages('[![npm](https://img.shields.io/npm/v/x)](https://npmjs.com/x)\n![logo](assets/logo.png)\n![shot](https://example.com/a.png)\n```\n![keep](a.png)\n```', './docs/README.md')
  for (const s of ['[npm](https://npmjs.com/x)', '![logo](docs/assets/logo.png)', '[shot](https://example.com/a.png)', '![keep](a.png)']) expect(out).toContain(s)
  expect(documentImages(htmlToMarkdown('<p align="center"><img src="assets/logo.png" alt="Xerxes logo"></p>'), 'README.md')).toContain('![Xerxes logo](assets/logo.png)')
})

test('the file tree lists folders first, then files, each by name ignoring case and a leading dot', () => {
  const rows = [
    { value: './README.md', meta: 'file' }, { value: './xerxes/', meta: 'dir' }, { value: './.gitignore', meta: 'file' },
    { value: './assets/', meta: 'dir' }, { value: './.github/', meta: 'dir' }, { value: './bun.lock', meta: 'file' }, { value: './Dockerfile', meta: 'file' },
  ]
  expect(sortTreeRows(rows).map(r => r.value)).toEqual(['./assets/', './.github/', './xerxes/', './bun.lock', './Dockerfile', './.gitignore', './README.md'])
})

test('file icons are typed by name so each kind gets its own icon colour', () => {
  for (const [name, type] of [['App.tsx', 'ts'], ['index.js', 'js'], ['package.json', 'json'], ['docker-compose.yml', 'config'], ['Dockerfile', 'docker'], ['AGENTS.md', 'doc'], ['shading.css', 'css'], ['bun.lock', 'lock'], ['LICENSE', 'plain']] as const) {
    expect(fileTypeOf(name).type).toBe(type)
  }
})
