// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, readFile, readdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { cleanupDuplicateDocstringFiles, cleanupDuplicateDocstrings } from '../src/maintenance/cleanupDuplicateDocstrings.js'
import { CANONICAL_COPYRIGHT_LINE, LICENSE_TRAILER, fixLicenseHeaders, fixLicenseText } from '../src/maintenance/fixLicenseHeaders.js'
import { removeDocstringsAndComments, removeDocstringsFromFiles } from '../src/maintenance/removeDocstrings.js'
import { withTempDir } from './support/tempWorkspace.js'

test('license-header maintenance normalizes targeted files, skips excluded directories, and honors dry runs', () => withTempDir(async root => {
  const source = '# Copyright 2026 Xerxes-Agents Author.\n#\n# Licensed under the Apache License, Version 2.0 (the "License");\n# you may not use this file except in compliance with the License.\n# You may obtain a copy of the License at\n#\n#     https://www.apache.org/licenses/LICENSE-2.0\nprint("hello")\n'
  const pkgDir = join(root, 'nested'), ignoredDir = join(root, 'node_modules', 'dependency')
  await Promise.all([mkdir(pkgDir, { recursive: true }), mkdir(ignoredDir, { recursive: true })])
  const pyPath = join(pkgDir, 'module.py'), dockerPath = join(root, 'Dockerfile'), ignoredPath = join(ignoredDir, 'ignored.py')
  await Promise.all([
    writeFile(pyPath, source, 'utf8'),
    writeFile(dockerPath, source.replace('.py', '.docker'), 'utf8'),
    writeFile(ignoredPath, source, 'utf8'),
    writeFile(join(root, 'notes.txt'), source, 'utf8'),
  ])

  const preview = await fixLicenseHeaders(root, { dryRun: true })
  expect(preview.map(c => c.path).sort()).toEqual([dockerPath, pyPath].sort())
  expect(preview.every(c => c.changed === false)).toBeTrue()
  expect(await readFile(pyPath, 'utf8')).toBe(source)

  expect(await fixLicenseHeaders(root)).toHaveLength(2)
  const normalized = await readFile(pyPath, 'utf8')
  expect(normalized).toContain(CANONICAL_COPYRIGHT_LINE)
  expect(normalized).toContain(LICENSE_TRAILER)
  expect(await readFile(ignoredPath, 'utf8')).toBe(source)
  expect(fixLicenseText(normalized).fixes).toEqual([])
  expect((await readdir(pkgDir)).some(n => n.endsWith('.tmp'))).toBeFalse()
}, 'xerxes-license-maintenance-'))

test('duplicate-docstring cleanup keeps official module and class docs while removing only extra literals', () => {
  const source = [
    '"""module documentation"""', '', '"module attribute"', '', 'if enabled:', '    "conditional literal stays"', '',
    'class Example:', '    """class documentation"""', '    "class attribute"', '', '    def method(self):',
    '        """function documentation"""', '        "function literal stays"', '        return "value"', '',
    'class Nested:', '    """nested documentation"""', '',
  ].join('\n')
  const res = cleanupDuplicateDocstrings(source)
  expect(res).toMatchObject({ changed: true, removed: 2, valid: true })
  for (const keep of ['"""module documentation"""', '"""class documentation"""', '"""function documentation"""', '"function literal stays"', '"conditional literal stays"']) expect(res.text).toContain(keep)
  for (const drop of ['"module attribute"', '"class attribute"']) expect(res.text).not.toContain(drop)
  expect(cleanupDuplicateDocstrings('"unterminated\n')).toEqual({ changed: false, removed: 0, text: '"unterminated\n', valid: false })
})

test('duplicate-docstring cleanup previews then atomically writes explicitly named files', () => withTempDir(async root => {
  const p = join(root, 'sample.py'), src = '"""docs"""\n"attribute"\n'
  await writeFile(p, src, 'utf8')
  expect((await cleanupDuplicateDocstringFiles([p], { dryRun: true }))[0]).toMatchObject({ changed: true, removed: 1, valid: true })
  expect(await readFile(p, 'utf8')).toBe(src)
  expect((await cleanupDuplicateDocstringFiles([p]))[0]).toMatchObject({ changed: true, removed: 1, valid: true })
  expect(await readFile(p, 'utf8')).toBe('"""docs"""\n')
}, 'xerxes-docstring-cleanup-'))

test('docstring and comment removal preserves ordinary string values and syntactically nonempty suites', () => {
  const source = [
    '#!/usr/bin/env python3', '# module comment', '"""module documentation"""', '"module attribute"', '',
    'class OnlyDocs:', '    """class documentation"""', '    "class attribute"', '',
    'class Example:', '    """class documentation"""', '    "class attribute"  # attribute comment', '',
    '    def method(self):', '        """function documentation"""', '        # function comment',
    '        "function literal stays"', '        value = "# not a comment"  # inline comment', '        return value', '',
    'if enabled:', '    "conditional literal stays"  # conditional comment', '',
  ].join('\n')
  const res = removeDocstringsAndComments(source)
  expect(res).toMatchObject({ changed: true, docstringsRemoved: 7, emptySuitesPreserved: 1, valid: true })
  for (const keep of ['class OnlyDocs:\n    pass\n', '"function literal stays"', '"conditional literal stays"', 'value = "# not a comment"']) expect(res.text).toContain(keep)
  for (const drop of ['module documentation', 'class attribute', 'function documentation', 'inline comment', 'conditional comment']) expect(res.text).not.toContain(drop)
  const invalid = removeDocstringsAndComments("'''unterminated\n")
  expect(invalid).toMatchObject({ valid: false, text: "'''unterminated\n" })
})

test('docstring removal supports dry runs before an atomic write', () => withTempDir(async root => {
  const p = join(root, 'only-docstring.py'), src = 'def documented():\n    """only documentation"""\n'
  await writeFile(p, src, 'utf8')
  expect((await removeDocstringsFromFiles([p], { dryRun: true }))[0]).toMatchObject({ changed: true, emptySuitesPreserved: 1, valid: true })
  expect(await readFile(p, 'utf8')).toBe(src)
  await removeDocstringsFromFiles([p])
  expect(await readFile(p, 'utf8')).toBe('def documented():\n    pass\n')
}, 'xerxes-docstring-removal-'))
