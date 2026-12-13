// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { SurfaceSession } from '../src/desktop/main/surfaceSession.js'

test("a reload the renderer starts itself resumes the surface's own session every time", () => {
  const s = new SurfaceSession('goal-session')
  expect(s.current).toBe('goal-session')
  expect(s.observe('initialize', { session: { id: 'goal-session' }, cwd: '/repo' })).toBe(false)
  expect(s.current).toBe('goal-session'); expect(s.current).toBe('goal-session'); expect(s.cwd).toBe('/repo')
})

test('in-place navigation and rebinding move the surface; malformed results do not', () => {
  const s = new SurfaceSession(null)
  expect(s.current).toBeNull()
  expect(s.observe('initialize', { session: { id: 'fresh', cwd: '/repo' } })).toBe(true)
  expect(s.observe('session.open', { session: { id: 'other' } })).toBe(true); expect(s.current).toBe('other')
  for (const result of [{}, { session: { id: '../escape' } }, { session: { id: 7 } }]) expect(s.observe('initialize', result)).toBe(false)
  expect(s.observe('session.list', { session: { id: 'listed' } })).toBe(false)
  expect(s.current).toBe('other'); expect(s.cwd).toBe('/repo')
  s.bind(null); expect(s.current).toBeNull(); expect(s.cwd).toBeNull()
  s.bind('picked'); expect(s.current).toBe('picked')
})

test("the main process answers every page load of a surface with that surface's session", async () => {
  const main = await readFile(join(import.meta.dir, '..', 'src', 'desktop', 'main.ts'), 'utf8')
  expect(main).toContain("handle('desktop:resume', () => session.current)")
  expect(main).not.toContain('resumeSession = null')
})
