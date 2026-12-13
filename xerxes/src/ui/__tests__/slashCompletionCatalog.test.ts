// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { describe, expect, it, vi } from 'vitest'

import { getOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { findSlashCommand } from '../app/slash/registry.js'
import type { SlashContext } from '../app/slash/types.js'
import { completionRequestForInput, mergeCompletionItems, slashCompletionsFromCatalog, tuiSlashCompletions } from '../hooks/useCompletion.js'
import { rankCompletionItems } from '../lib/completion.js'
import type { SlashCatalog } from '../types.js'

const catalog: SlashCatalog = {
  canon: { '/deepscan': '/deepscan', '/eternal-army': '/eternal-army', '/help': '/help', '/provider': '/provider' },
  categories: [
    { name: 'info', pairs: [['/help', 'show help']] },
    { name: 'config', pairs: [['/provider', 'pick a model']] },
    { name: 'project skills', pairs: [['/deepscan', 'deep codebase scan'], ['/eternal-army', 'swarm of subagents']] }
  ],
  pairs: [['/help', 'show help'], ['/provider', 'pick a model'], ['/deepscan', 'deep codebase scan'], ['/eternal-army', 'swarm of subagents']],
  skillCount: 2, sub: {}
}
const ranked = (input: string) => rankCompletionItems(slashCompletionsFromCatalog(input, catalog), input.slice(1))

describe('slash catalog completions', () => {
  it.each(['/xerxes ', '/xerxes pr', '/xerxes show ', '/xerxes approve abc', '/xerxes reject abc'])('requests daemon-owned argument completion for %s', input => {
    expect(completionRequestForInput(input)).toEqual({ method: 'complete.slash', params: { text: input }, replaceFrom: 1 })
  })

  it.each([null, catalog])('keeps activity panels in the first menu page with a missing or older catalog', oldCatalog => {
    expect(rankCompletionItems(tuiSlashCompletions('/', oldCatalog), '').slice(0, 8).map(r => r.display)).toEqual(['activity', 'agents', 'goal', 'immortals', 'loop', 'monitors', 'runs', 'schedules'])
  })

  it.each(['agents', 'artifacts', 'goal', 'loop', 'monitors', 'runs', 'schedules', 'terminals', 'config', 'context', 'snapshots', 'workspaces', 'machine', 'custom-agents', 'xerxes'])('finds the local %s command by prefix without daemon discovery', name => {
    expect(tuiSlashCompletions('/' + name.slice(0, 3), null)).toContainEqual(expect.objectContaining({ text: '/' + name }))
  })

  it('keeps one entry per panel when the daemon advertises it too', () => {
    expect(tuiSlashCompletions('/', { ...catalog, pairs: [...catalog.pairs, ['/runs', 'Run history']] }).filter(r => r.display === 'runs')).toHaveLength(1)
  })

  it('tags each completion with the category that owns it', () => {
    const byName = new Map(slashCompletionsFromCatalog('/', catalog).map(i => [i.display, i.group]))
    expect(byName.get('help')).toBe('info'); expect(byName.get('provider')).toBe('config'); expect(byName.get('deepscan')).toBe('skills')
  })

  it('orders the bare slash menu by command group, not alphabetically', () => {
    expect(ranked('/').map(i => i.display)).toEqual(['provider', 'help', 'deepscan', 'eternal-army'])
  })

  it('filters skills by typed slash prefix', () => {
    expect(slashCompletionsFromCatalog('/dee', catalog)).toEqual([{ display: 'deepscan', group: 'skills', meta: 'deep codebase scan', text: '/deepscan' }])
  })

  it('puts a skill first when its name is what was typed', () => {
    expect(ranked('/deep')[0]?.display).toBe('deepscan'); expect(ranked('/eter')[0]?.display).toBe('eternal-army')
  })

  it('prefers an exact name over a longer one that merely shares the prefix', () => {
    const items = [{ display: 'helper-skill', group: 'skills', text: '/helper-skill' }, { display: 'help', group: 'info', text: '/help' }]
    expect(rankCompletionItems(items, 'help').map(i => i.display)).toEqual(['help', 'helper-skill'])
  })

  it('sorts a group alphabetically when nothing has been typed yet', () => {
    const items = [{ display: 'undo', group: 'session', text: '/undo' }, { display: 'btw', group: 'session', text: '/btw' }, { display: 'clear', group: 'session', text: '/clear' }]
    expect(rankCompletionItems(items, '').map(i => i.display)).toEqual(['btw', 'clear', 'undo'])
  })

  it('dedupes daemon completions, keeping the local entry', () => {
    const merged = mergeCompletionItems(slashCompletionsFromCatalog('/', catalog), [{ display: 'help', meta: 'Show help', text: 'help' }, { display: 'tools', meta: 'List tools', text: 'tools' }])
    expect(merged.map(i => i.display)).toEqual(['help', 'provider', 'deepscan', 'eternal-army', 'tools'])
    expect(merged.find(i => i.display === 'help')?.meta).toBe('show help')
  })

  it('ranks a description-only hit below every name hit', () => {
    const local = slashCompletionsFromCatalog('/dee', catalog)
    expect(local.map(i => i.display)).toEqual(['deepscan'])
    const remote = [{ display: 'army', meta: 'deploys scouts deep into a repo', text: '/army' }]
    expect(rankCompletionItems(mergeCompletionItems(local, remote), 'dee').map(i => i.display)).toEqual(['deepscan', 'army'])
  })

  it('surfaces a skill whose description matches but whose name does not', () => {
    expect(slashCompletionsFromCatalog('/swarm', catalog).map(i => i.display)).toEqual(['eternal-army'])
    const remote = [{ display: 'eternal-army', meta: 'swarm of subagents', text: '/eternal-army' }, { display: 'model', meta: 'pick a model', text: '/model' }]
    expect(rankCompletionItems(remote, 'swarm').map(i => i.display)).toEqual(['eternal-army', 'model'])
  })

  it('deduplicates daemon skill completions that carry trailing spaces against local catalog entries', () => {
    const pairs: [string, string][] = [
      ['/claude-design', 'Design one-off HTML artifacts (landing pages, decks, prototypes).'],
      ['/generative-ui', 'Render rich interactive HTML widgets and live 2D/3D visualizations.']
    ]
    const skillCatalog: SlashCatalog = { ...catalog, categories: [...catalog.categories, { name: 'project skills', pairs }], pairs: [...catalog.pairs, ...pairs] }
    const remote = pairs.map(([t, meta]) => ({ display: t.slice(1), meta, text: `${t} ` }))
    const merged = rankCompletionItems(mergeCompletionItems(tuiSlashCompletions('/artifacts', skillCatalog), remote), 'artifacts')
    expect(merged.filter(i => i.display === 'artifacts')).toHaveLength(1)
    expect(merged.filter(i => i.display === 'claude-design')).toHaveLength(1)
    expect(merged.filter(i => i.display === 'generative-ui')).toHaveLength(1)
    expect(merged[0]?.display).toBe('artifacts')
  })

  it('resolves /effort as an alias for /reasoning and suggests /effort on /eff prefix completion', () => {
    resetOverlayState()
    const cmd = findSlashCommand('effort')
    expect(cmd).toBeDefined(); expect(cmd?.name).toBe('reasoning')
    const rpc = vi.fn(async () => ({ value: 'high', info: { reasoning_effort: 'high' } }))
    const ctx = { gateway: { rpc }, guarded: <T,>(fn: (v: T) => void) => fn, guardedErr: vi.fn(), sid: 'sess-1', transcript: { config: vi.fn() } } as unknown as SlashContext
    cmd!.run('', ctx); expect(getOverlayState().reasoningPicker).toBe(true); resetOverlayState()
    cmd!.run('high', ctx); expect(rpc).toHaveBeenCalledWith('config.set', { key: 'reasoning', session_id: 'sess-1', value: 'high' })
    const matches = rankCompletionItems(tuiSlashCompletions('/eff', null), 'eff')
    expect(matches[0]).toMatchObject({ display: 'effort', group: 'config', text: '/effort' })
    expect(matches[0]?.meta).toContain('/reasoning')
  })

  it.each([['/god', 'god'], ['/superagent', 'superagent'], ['/effort', 'effort'], ['/reasoning', 'reasoning'], ['/model', 'model'], ['/immortals', 'immortals'], ['/artifacts', 'artifacts'], ['/usage', 'usage'], ['/resume', 'resume']])(
    'includes %s cleanly with zero duplicates in local slash completion',
    (query, expectedDisplay) => {
      const matches = rankCompletionItems(tuiSlashCompletions(query, null), query.slice(1))
      expect(matches.filter(i => i.display === expectedDisplay)).toHaveLength(1)
      expect(matches[0]?.display).toBe(expectedDisplay)
    }
  )
})
