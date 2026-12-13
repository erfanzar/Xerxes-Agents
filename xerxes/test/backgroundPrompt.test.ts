// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { withTempDir } from './support/tempWorkspace.js'

const inRuntime = (run: (rt: InMemoryDaemonRuntime) => Promise<void>) =>
  withTempDir(dir => run(new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: dir, model: 'claude-code/default' })), 'xerxes-bg-')

test('a background session is distinct from the foreground one', () =>
  inRuntime(async rt => {
    const fg = await rt.openSession('main'), bg = await rt.openSession('bg-abc123')
    expect(bg.id).not.toBe(fg.id)
    expect(rt.sessionStatus('main')?.id).toBe(fg.id)
    expect(rt.sessionStatus('bg-abc123')?.id).toBe(bg.id)
  }))

test('a background session inherits the model the user is working with', () =>
  inRuntime(async rt => {
    await rt.openSession('main')
    await rt.setSessionModel('main', 'codex/gpt-5.5')
    const parent = rt.sessionStatus('main')
    const bg = await rt.openSession('bg-inherit', undefined, { ...(parent?.model ? { model: parent.model } : {}) })
    expect(bg.model).toBe('codex/gpt-5.5')
  }))

test('a background session keeps its inherited model when the default moves', () =>
  inRuntime(async rt => {
    await rt.openSession('main')
    await rt.setSessionModel('main', 'codex/gpt-5.5')
    await rt.openSession('bg-pinned', undefined, { model: 'codex/gpt-5.5' })
    rt.reload({ model: 'claude-sonnet-4-6' })
    expect(rt.sessionStatus('bg-pinned')?.model).toBe('codex/gpt-5.5')
    expect(rt.sessionStatus('main')?.model).toBe('codex/gpt-5.5')
  }))
