// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'

import { HooksView, hookTitle, loadedHooks } from '../src/desktop/renderer/HooksPanel.js'
import { libraryRows, matchPlugins } from '../src/desktop/renderer/pluginLibrary.js'
import { PopularSkills } from '../src/desktop/renderer/PluginsLibrary.js'

const noop = () => {}
const choice = (id: string, extra: Record<string, unknown> = {}) => ({ id, event: 'Stop', matcher: '', command: `/opt/${id} hook`, added: false, ...extra })

describe('Hooks', () => {
  test('a guarded command reads as the program it runs', () => {
    expect(hookTitle("[ ! -f '/a b/impeccable' ] || '/a b/impeccable' hook")).toBe('impeccable hook')
    expect(hookTitle('/bin/rex __internal session-start --agent claude')).toBe('rex __internal session-start')
    expect(hookTitle("/bin/sh -c 'rex __internal session-start --agent claude 2>/dev/null || true'")).toBe('rex __internal session-start')
    expect(hookTitle('')).toBe('Hook')
  })

  test('shows the last result, and only hooks the app can change have an ID', () => {
    const rows = loadedHooks({
      hooks: [{ event: 'after_tool_call', agentEvent: 'PostToolUse', command: 'check', matcher: 'Edit|Write' }, { event: 'after_tool_call', command: 'own', matcher: null }, { event: 'on_stop', agentEvent: 'Stop', command: 'finish', matcher: null }],
      recent: [{ event: 'after_tool_call', hookIndex: 1, status: 'completed', durationMs: 26 }, { event: 'after_tool_call', hookIndex: 2, status: 'failed', failureKind: 'timeout', durationMs: 5000 }],
    }, [{ id: 'a1', event: 'PostToolUse', matcher: 'Edit|Write', command: 'check' }])
    expect(rows.map(row => [row.when, row.result, row.failed, row.id])).toEqual([
      ['After a tool runs · Edit, Write', 'Last run took 26 ms', false, 'a1'], ['After a tool runs', 'Took too long last time', true, ''], ['When the agent finishes', 'Has not run yet', false, ''],
    ])
  })

  test('says where a hook comes from, and why one is not running', () => {
    const html = renderToStaticMarkup(<HooksView busy={false} change={noop} inspection={{ hooks: [], errors: ['Bad file'] }}
      choices={{ saved: [], hooks: [choice('one'), choice('two'), choice('three', { added: true }), choice('four', { problem: 'No such event' })] }} />)
    expect(html).toContain('No hooks running')
    expect(html).toContain('Bad file')
    expect(html).toContain('No such event')
    expect(html).not.toContain('/opt/three')
    expect(html.match(/>Turn on</g)).toHaveLength(2)
    const running = renderToStaticMarkup(<HooksView busy={false} change={noop} inspection={{ hooks: [{ event: 'on_stop', agentEvent: 'Stop', command: '/s/impeccable hook', matcher: null }], errors: [] }} choices={{ saved: [], hooks: [
      choice('one', { command: '/s/impeccable hook', added: true, origin: 'skill', skill: 'impeccable', state: 'on' }), choice('two', { origin: 'claude-code', state: 'off' }), choice('three', { origin: 'claude-code', state: 'other-app' }),
    ] }} />)
    expect(running).toContain('From the Impeccable skill')
    expect(running.match(/>Turn off</g)).toHaveLength(1)
    expect(running).toContain('Turned off')
    expect(running).toContain('Meant for another app')
  })

  test('the search finds hooks by moment, source and command', () => {
    const view = (query: string) => renderToStaticMarkup(<HooksView busy={false} change={noop} query={query} inspection={{ hooks: [{ event: 'on_stop', agentEvent: 'Stop', command: '/s/tidy hook', matcher: null }], errors: [] }} choices={{ saved: [], hooks: [
      choice('one', { command: '/s/tidy hook', added: true, origin: 'skill', skill: 'tidy', state: 'on' }), choice('two', { command: 'beep', origin: 'claude-code', state: 'off' }),
    ] }} />)
    for (const query of ['TIDY', 'agent finishes']) expect(view(query)).toContain('/s/tidy hook')
    expect(view('claude code')).toContain('beep')
    expect(view('beep')).toContain('No running hook matches')
    expect(view('beep')).not.toContain('No hooks running')
  })
})

describe('Popular skills', () => {
  const entry = (name: string, extra: Record<string, unknown> = {}) => ({ name, title: name.toUpperCase(), description: `About ${name}`, category: 'Design', repo: 'owner/repo', license: 'MIT', url: `https://github.com/owner/repo/tree/x/${name}`, installed: false, ...extra })
  const catalog = [entry('one'), entry('two', { installed: true }), entry('three'), ...Array.from({ length: 12 }, (_, i) => entry(`more-${i}`))]
  const rows = libraryRows({ connections: [], google: null, plugins: [], servers: [], skills: [{ name: 'three' }], catalog }).filter(row => row.target === 'catalog')

  test('leaves out what is there already and can be searched and filtered', () => {
    expect(rows.map(row => row.id).slice(0, 2)).toEqual(['one', 'more-0'])
    expect(rows).toHaveLength(13)
    expect(matchPlugins(rows, 'about ONE', 'Skills', 'Design').map(row => row.id)).toEqual(['one'])
    expect(matchPlugins(rows, '', 'Connectors', '')).toEqual([])
  })

  test('each row has a source link and its own install state', () => {
    const html = renderToStaticMarkup(<PopularSkills rows={rows} install={noop} states={{ one: 'installing', 'more-0': 'installed', 'more-1': { error: 'Could not reach GitHub' } }} />)
    expect(html).toContain('Show all 13')
    expect(html).toContain('href="https://github.com/owner/repo/tree/x/one"')
    expect(html).toMatch(/aria-label="Install: ONE" disabled=""[^>]*>Installing…/)
    expect(html).toMatch(/aria-label="Installed: MORE-0" disabled=""/)
    expect(html).toMatch(/role="alert"[^>]*>Could not reach GitHub/)
    expect(html).toContain('aria-label="Try again: MORE-1"')
  })
})
