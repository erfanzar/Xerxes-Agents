// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'
import { BuildActivity } from '../src/desktop/renderer/BuildActivity.js'

const view = (activity: readonly string[]): string => renderToStaticMarkup(<BuildActivity activity={activity} />)
const occurrences = (html: string, value: string): number => html.split(value).length - 1

describe('BuildActivity', () => {
  test('shows an honest empty state and no view chrome or inferred status', () => {
    const html = view([])
    expect(html).toContain('No activity recorded yet')
    expect(html).not.toContain('<details')
    expect(html).not.toMatch(/<h[1-6]|role="(?:tab|status|alert)"|aria-live|style=/)
  })

  test('an expanded 64-event history shows one breakdown per worker, never a second disclosure or a tool dump', () => {
    const activity = Object.freeze([
      ...Array.from({ length: 27 }, () => ['planner · ReadFile', 'scout · GrepTool']).flat(),
      ...Array.from({ length: 10 }, () => 'scout · ReadFile'),
    ])
    const html = view(activity)
    expect(html).not.toMatch(/<details|<ol|ReadFile|GrepTool|64 tool calls/)
    expect(occurrences(html, '<dl')).toBe(2)
    const scout = html.slice(html.indexOf('>Scout<'), html.indexOf('>Planner<'))
    expect(scout).toContain('<dt>File reads</dt><dd>10</dd>')
    expect(scout).toContain('<dt>Text searches</dt><dd>27</dd>')
    expect(html.slice(html.indexOf('>Planner<'))).toContain('<dt>File reads</dt><dd>27</dd>')
    expect(html).toContain('>Copy log</button>')
  })

  test('preserves ordinary progress, check and error rows verbatim between separate runs', () => {
    const activity = ['Starting build', 'builder · WriteFile', 'builder · FileEditTool', 'bun test · exit 0',
      'verifier · exec_command', 'Check failed · exit 1', 'reviewer · ReadFile', 'Stopped by owner']
    const html = view(activity)
    expect(occurrences(html, '<dl')).toBe(3)
    let previous = -1
    for (const event of ['Starting build', 'bun test · exit 0', 'Check failed · exit 1', 'Stopped by owner']) {
      const position = html.indexOf(`>${event}</li>`, previous + 1)
      expect(position).toBeGreaterThan(previous)
      previous = position
    }
    for (const name of ['File writes', 'File edits', 'Commands']) expect(html).toContain(`<dt>${name}</dt><dd>1</dd>`)
    expect(html).not.toMatch(/data-status|role="(?:status|alert)"|aria-live/)
  })

  test('recognizes only exact known role and tool pairs, leaving ambiguous text untouched', () => {
    const ordinary = ['bun test · exit 0', 'planner · FutureTool', 'someone · ReadFile',
      'planner · ReadFile failed', 'planner · ReadFile · denied', ' planner · ReadFile', 'planner·ReadFile', '']
    const html = view(ordinary)
    expect(html).not.toContain('<details')
    for (const row of ordinary) expect(html).toContain(`>${row}</li>`)
  })

  test('covers every current worker role and tool without claiming outcomes', () => {
    const html = view(['scout · ListDir', 'planner · FileOutlineTool', 'builder · ApplyPatchTool',
      'verifier · exec_command', 'reviewer · ReadFile', 'discussion · GrepTool'])
    expect(occurrences(html, '<dl')).toBe(6)
    for (const label of ['Directory listings', 'File outlines', 'Patches', 'Commands']) expect(html).toContain(`<dt>${label}</dt><dd>1</dd>`)
    expect(html).not.toMatch(/completed|successful|passed|finished/i)
  })

  test('escapes untrusted activity and retains multiline text without executing markup', () => {
    const html = view(['<script>alert("x")</script>\nFailure & recovery', 'planner · ReadFile'])
    expect(html).toContain('&lt;script&gt;')
    expect(html).toContain('\nFailure &amp; recovery')
    expect(html).not.toContain('<script>')
    expect(html).not.toMatch(/role="tab|style=/)
  })
})
