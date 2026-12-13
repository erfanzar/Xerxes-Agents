// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { applyDiff, createUnifiedDiff, findAndReplace } from '../src/tools/codingTools.js'
import { withTempWorkspace } from './support/tempWorkspace.js'

test('applyDiff matches LF diff context against a CRLF original and preserves CRLF', () => {
  const diff = createUnifiedDiff('alpha\nbeta\ngamma\n', 'alpha\nBETA\ngamma\n')
  expect(applyDiff({ original: 'alpha\r\nbeta\r\ngamma\r\n', diff })).toBe('alpha\r\nBETA\r\ngamma\r\n')
})

test('applyDiff tolerates a CRLF diff against an LF original', () => {
  const diff = createUnifiedDiff('one\ntwo\n', 'one\nTWO\n').replaceAll('\n', '\r\n')
  expect(applyDiff({ original: 'one\ntwo\n', diff })).toBe('one\nTWO\n')
})

test('find_and_replace retries an LF search against a CRLF file and keeps CRLF', () =>
  withTempWorkspace(async ({ dir, paths, write }) => {
    await write('target.txt', 'alpha\r\nbeta\r\ngamma\r\n')
    expect(await findAndReplace({ backup: false, file_path: 'target.txt', replace: 'delta\nepsilon', search: 'beta\ngamma' }, paths)).toContain('Replaced 1')
    expect(await Bun.file(join(dir, 'target.txt')).text()).toBe('alpha\r\ndelta\r\nepsilon\r\n')
  }, 'xerxes-crlf-tools-'))

test('find_and_replace case-insensitive mode is CRLF tolerant as well', () =>
  withTempWorkspace(async ({ dir, paths, write }) => {
    await write('target.txt', 'one\r\nTWO\r\nthree\r\n')
    expect(await findAndReplace({ backup: false, case_sensitive: false, file_path: 'target.txt', replace: 'two\nthree', search: 'TWO\nthree' }, paths)).toContain('Replaced 1')
    expect(await Bun.file(join(dir, 'target.txt')).text()).toBe('one\r\ntwo\r\nthree\r\n')
  }, 'xerxes-crlf-tools-'))

test('find_and_replace reports zero replacements when neither EOL variant matches', () =>
  withTempWorkspace(async ({ dir, paths, write }) => {
    await write('target.txt', 'alpha\r\nbeta\r\n')
    expect(await findAndReplace({ backup: false, file_path: 'target.txt', replace: 'x', search: 'missing\ntext' }, paths)).toContain('Replaced 0')
    expect(await Bun.file(join(dir, 'target.txt')).text()).toBe('alpha\r\nbeta\r\n')
  }, 'xerxes-crlf-tools-'))
