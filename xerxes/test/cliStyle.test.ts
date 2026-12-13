// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { CliWriter, createCliStyle, detectColorDepth, supportsUnicode, terminalWidth } from '../src/runtime/cliStyle.js'

const ESC = '\u001B'
const plainWriter = (unicode = true) => { const lines: string[] = []; return { lines, w: new CliWriter({ style: createCliStyle('none'), unicode, write: l => lines.push(l) }) } }

test('NO_COLOR disables colour regardless of terminal capability', () => {
  expect(detectColorDepth({ env: { NO_COLOR: '1', COLORTERM: 'truecolor', TERM: 'xterm-256color' }, isTTY: true })).toBe('none')
  expect(detectColorDepth({ env: { NO_COLOR: '', COLORTERM: 'truecolor' }, isTTY: true })).toBe('none')
})
test('a non-TTY stdout is plain even on a capable terminal', () => {
  for (const opts of [{ env: { COLORTERM: 'truecolor', TERM: 'xterm-256color' }, isTTY: false }, { env: { TERM: 'dumb' }, isTTY: true }, { env: {}, isTTY: true }]) expect(detectColorDepth(opts)).toBe('none')
})
test('FORCE_COLOR overrides capability detection in both directions', () => {
  for (const [opts, want] of [[{ env: { FORCE_COLOR: '0', COLORTERM: 'truecolor' }, isTTY: true }, 'none'], [{ env: { FORCE_COLOR: '1' }, isTTY: false }, 'ansi16'], [{ env: { FORCE_COLOR: '2' }, isTTY: false }, 'ansi256'], [{ env: { FORCE_COLOR: '3' }, isTTY: false }, 'truecolor'], [{ env: { FORCE_COLOR: '3', NO_COLOR: '1' }, isTTY: true }, 'none']] as const) expect(detectColorDepth(opts)).toBe(want)
})
test('terminal capability maps to the expected depth', () => {
  for (const [env, want] of [[{ COLORTERM: 'truecolor', TERM: 'xterm' }, 'truecolor'], [{ COLORTERM: '24bit', TERM: 'xterm' }, 'truecolor'], [{ TERM: 'xterm-256color' }, 'ansi256'], [{ TERM: 'xterm' }, 'ansi16']] as const) expect(detectColorDepth({ env, isTTY: true })).toBe(want)
})
test('a disabled styler is exactly the identity function', () => {
  const style = createCliStyle('none'); expect(style.enabled).toBe(false)
  for (const s of ['plain', '', 'with spaces', 'Git: current (HEAD abc)']) { expect(style.bold(s)).toBe(s); expect(style.dim(s)).toBe(s); expect(style.color('error', s)).toBe(s) }
})
test('each depth emits the escape form that depth actually supports', () => {
  expect(createCliStyle('truecolor').color('error', 'x')).toBe(`${ESC}[38;2;224;85;107mx${ESC}[39m`)
  expect(createCliStyle('ansi256').color('error', 'x')).toBe(`${ESC}[38;5;174mx${ESC}[39m`)
  expect(createCliStyle('ansi16').color('error', 'x')).toBe(`${ESC}[91mx${ESC}[39m`)
})
test('a nested colour does not strip the enclosing bold', () => {
  const style = createCliStyle('ansi16'), rendered = style.bold(`a${style.color('ok', 'b')}c`)
  expect(rendered).toBe(`${ESC}[1ma${ESC}[92mb${ESC}[39mc${ESC}[22m`); expect(rendered).not.toContain(`${ESC}[0m`)
})
test('styling an empty string adds nothing', () => {
  for (const depth of ['truecolor', 'ansi256', 'ansi16'] as const) { expect(createCliStyle(depth).color('ok', '')).toBe(''); expect(createCliStyle(depth).bold('')).toBe('') }
})
test('status rows keep their glyph and message when colour is off', () => {
  const { lines, w } = plainWriter(); w.status('ok', 'bun', 'Bun 1.3.12'); w.status('warn', 'provider-keys', 'No provider API key is set', 'Set OPENAI_API_KEY')
  expect(lines[0]).toBe('✓ bun: Bun 1.3.12'); expect(lines[1]).toBe('! provider-keys: No provider API key is set'); expect(lines[2]).toBe('    → Set OPENAI_API_KEY')
})
test('status rows fall back to ASCII markers when unicode is not trusted', () => {
  const { lines, w } = plainWriter(false); w.status('fail', 'daemon', 'not reachable', 'start it with xerxes daemon')
  expect(lines[0]).toBe('x daemon: not reachable'); expect(lines[1]).toBe('    -> start it with xerxes daemon')
})
test('a multi-line hint indents every line, not just the first', () => {
  const { lines, w } = plainWriter(); w.status('warn', 'config', 'two sources disagree', 'first line\nsecond line')
  expect(lines[1]).toBe('    → first line'); expect(lines[2]).toBe('    → second line')
})
test('colour never carries meaning on its own', () => {
  for (const depth of ['truecolor', 'ansi256', 'ansi16'] as const) {
    const styled: string[] = [], plain: string[] = []
    for (const [sink, style] of [[styled, createCliStyle(depth)], [plain, createCliStyle('none')]] as const) {
      const w = new CliWriter({ style, unicode: true, write: l => (sink as string[]).push(l) }); w.status('warn', 'label', 'message', 'hint'); w.field('key', 'value', 8); w.step('a step', 2)
    }
    expect(styled.map(l => l.replaceAll(/\u001B\[[0-9;]*m/g, ''))).toEqual(plain)
  }
})
test('headings fill the available width without exceeding it', () => {
  const { lines, w } = plainWriter(); w.heading('Update', 40); expect(lines[0]).toHaveLength(40); expect(lines[0]?.startsWith('Update ─')).toBe(true)
  w.heading('a'.repeat(50), 40); expect(lines[1]).toBe('a'.repeat(50))
})
test('terminal width is clamped so unknown or extreme sizes stay readable', () => {
  for (const [input, want] of [[undefined, 80], [0, 80], [20, 40], [300, 100], [72, 72]] as const) expect(terminalWidth(input)).toBe(want)
})
test('unicode support requires evidence rather than being assumed', () => {
  for (const [env, want] of [[{ LANG: 'en_US.UTF-8' }, true], [{ LC_ALL: 'C.utf8' }, true], [{ LANG: 'C' }, false], [{}, false], [{ WT_SESSION: '1' }, true], [{ LANG: 'en_US.UTF-8', XERXES_CLI_ASCII: '1' }, false]] as const) expect(supportsUnicode({ env })).toBe(want)
})
