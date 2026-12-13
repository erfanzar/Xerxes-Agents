// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it } from 'vitest'
import { cleanToolDisplayArgs, displayToolName, isQuietToolName } from '../opentui/messageLine.js'

it('tints display names of read-only tools faint', () => { for (const n of ['Read File', 'Glob', 'Grep', 'List', 'View']) expect(isQuietToolName(n)).toBe(true) })
it('leaves mutating and network calls at full outcome colour', () => { for (const n of ['Bash', 'Edit', 'Write', 'WebFetch', 'Browser Click']) expect(isQuietToolName(n)).toBe(false) })
it('maps verbose internal tool labels to concise display names', () => {
  for (const [raw, want] of [
    ['Read File', 'Read'], ['Edit File', 'Edit'], ['File Edit Tool', 'Edit'], ['Write File', 'Write'], ['Exec Command', 'Bash'],
    ['Grep Tool', 'Grep'], ['Todo Write Tool', 'Todo'], ['Artifact Tool', 'Artifact'], ['mcp__github__list_issues', 'github: list issues'], ['Spawn Agents', 'Spawn Agents'],
  ] as const) expect(displayToolName(raw)).toBe(want)
})
it('deduplicates repeated verbs and strips legacy raw goal UUIDs on display', () => {
  for (const [tool, args, want] of [
    ['Apply Patch', 'apply patch', ''], ['Write', 'write docs/report.md · 14 chars', 'docs/report.md · 14 chars'], ['Write', 'write content', ''],
    ['Update Goal', 'goal_id=goal_e543b2dd-1017-4cdf-90ad-c8ef65552f41 · revision=16…', 'rev 16'],
    ['Agent Memory Journal', 'scope=project · note=Harness-audit round 68 (no change)', 'Harness-audit round 68 (no change)'], ['Weird', '{"nested":true}', ''],
  ] as const) expect(cleanToolDisplayArgs(tool, args)).toBe(want)
})
