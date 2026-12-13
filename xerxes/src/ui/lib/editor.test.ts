// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { delimiter, join } from 'node:path'
import { afterEach, beforeEach, expect, it } from 'vitest'
import { resolveEditor } from './editor.js'

const dirs: string[] = []
const tmpDir = (prefix = 'editor-test-') => { const d = mkdtempSync(join(tmpdir(), prefix)); dirs.push(d); return d }
const exe = (dir: string, name: string): string => { const p = join(dir, name); writeFileSync(p, '#!/bin/sh\nexit 0\n'); chmodSync(p, 0o755); return p }
let dir = ''
beforeEach(() => { dir = tmpDir() })
afterEach(() => { for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true }) })

it.each([
  ['honors $VISUAL above all else', (d: string) => ({ EDITOR: 'vim', PATH: d, VISUAL: 'helix' }), ['helix'], undefined],
  ['falls back to $EDITOR when $VISUAL is unset', (d: string) => ({ EDITOR: 'nvim', PATH: d }), ['nvim'], undefined],
  ['shell-tokenizes $EDITOR with arguments', (d: string) => ({ EDITOR: 'code --wait', PATH: d }), ['code', '--wait'], undefined],
  ['shell-tokenizes $VISUAL with arguments', (d: string) => ({ PATH: d, VISUAL: 'emacsclient -t' }), ['emacsclient', '-t'], undefined],
  ['returns ["vi"] when $PATH is empty', () => ({ PATH: '' }), ['vi'], undefined],
  ['uses notepad.exe on Windows when no env override', (d: string) => ({ PATH: d }), ['notepad.exe'], 'win32' as const],
])('%s', (_n, env, want, plat) => expect(resolveEditor(env(dir), plat)).toEqual(want))

it('ignores whitespace-only env vars', () => { const want = exe(dir, 'editor'); expect(resolveEditor({ EDITOR: '   ', PATH: dir, VISUAL: '' })).toEqual([want]) })
it('prefers `editor` over nano over vi on $PATH', () => { exe(dir, 'nano'); exe(dir, 'vi'); const want = exe(dir, 'editor'); expect(resolveEditor({ PATH: dir })).toEqual([want]) })
it('falls back to nano before vi when both exist', () => { exe(dir, 'vi'); const want = exe(dir, 'nano'); expect(resolveEditor({ PATH: dir })).toEqual([want]) })
it('walks multi-entry $PATH', () => { const a = tmpDir('editor-a-'), b = tmpDir('editor-b-'), want = exe(b, 'editor'); expect(resolveEditor({ PATH: [a, b].join(delimiter) })).toEqual([want]) })
