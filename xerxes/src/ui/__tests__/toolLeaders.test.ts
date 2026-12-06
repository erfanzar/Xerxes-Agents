// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest'
import { cleanToolDisplayArgs, displayToolName, isQuietToolName } from '../opentui/messageLine.js'

describe('quiet read-only calls', () => {
  it('tints display names of read-only tools faint', () => {
    for (const name of ['Read File', 'Glob', 'Grep', 'List', 'View']) {
      expect(isQuietToolName(name)).toBe(true)
    }
  })

  it('leaves mutating and network calls at full outcome colour', () => {
    for (const name of ['Bash', 'Edit', 'Write', 'WebFetch', 'Browser Click']) {
      expect(isQuietToolName(name)).toBe(false)
    }
  })

  it('maps verbose internal tool labels to concise display names', () => {
    expect(displayToolName('Read File')).toBe('Read')
    expect(displayToolName('Edit File')).toBe('Edit')
    expect(displayToolName('File Edit Tool')).toBe('Edit')
    expect(displayToolName('Write File')).toBe('Write')
    expect(displayToolName('Exec Command')).toBe('Bash')
    expect(displayToolName('Grep Tool')).toBe('Grep')
    expect(displayToolName('Todo Write Tool')).toBe('Todo')
    expect(displayToolName('Artifact Tool')).toBe('Artifact')
    expect(displayToolName('mcp__github__list_issues')).toBe('github: list issues')
    expect(displayToolName('Spawn Agents')).toBe('Spawn Agents')
  })

  it('deduplicates repeated verbs and strips legacy raw goal UUIDs on display', () => {
    expect(cleanToolDisplayArgs('Apply Patch', 'apply patch')).toBe('')
    expect(cleanToolDisplayArgs('Write', 'write docs/report.md · 14 chars')).toBe('docs/report.md · 14 chars')
    expect(cleanToolDisplayArgs('Write', 'write content')).toBe('')
    expect(
      cleanToolDisplayArgs('Update Goal', 'goal_id=goal_e543b2dd-1017-4cdf-90ad-c8ef65552f41 · revision=16…')
    ).toBe('rev 16')
    expect(
      cleanToolDisplayArgs('Agent Memory Journal', 'scope=project · note=Harness-audit round 68 (no change)')
    ).toBe('Harness-audit round 68 (no change)')
    expect(cleanToolDisplayArgs('Weird', '{"nested":true}')).toBe('')
  })
})
