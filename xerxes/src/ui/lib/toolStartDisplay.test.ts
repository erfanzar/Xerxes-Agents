// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest'

import { buildToolTrailLine } from './text.js'
import { reconcileSpawnRoster, spawnRosterFromLine, summarizeToolStartDisplay } from './toolStartDisplay.js'

const j = (v: unknown) => JSON.stringify(v)
const ctx = (name: string, payload: unknown, raw = '') => summarizeToolStartDisplay(name, raw, j(payload)).context

describe('summarizeToolStartDisplay', () => {
  it('preserves comma-rich agent titles and overflow through transcript summaries', () => {
    const titles = ['SFT, embedding, reward, PRM trainers', 'On-policy/seq KD, GOLD, SSD', 'Review "quoted" code', ...Array.from({ length: 6 }, (_, i) => `worker-${i}`)]
    const display = summarizeToolStartDisplay('SpawnAgents', '', j({ agents: titles.map(title => ({ title })), wait: true }))
    expect(spawnRosterFromLine(buildToolTrailLine('SpawnAgents', display.context))).toEqual({ names: titles.slice(0, 8), extra: 1 })
  })

  it('does not cut off identities in a long roster', () => {
    const titles = Array.from({ length: 8 }, (_, i) => `${i}: ${'long title '.repeat(12)}, end`)
    const display = summarizeToolStartDisplay('SpawnAgents', '', j({ agents: titles.map(title => ({ title })) }))
    expect(spawnRosterFromLine(buildToolTrailLine('SpawnAgents', display.context))?.names).toEqual(titles)
    expect(summarizeToolStartDisplay('SpawnAgents', display.context, '{"agents":[')).toEqual(display)
  })

  it('reconciles legacy title fragments against real agents', () => {
    expect(reconcileSpawnRoster(['SFT', 'embedding', 'reward', 'PRM trainers', 'reviewer'], new Map([['sft, embedding, reward, prm trainers', {}], ['reviewer', {}]]))).toEqual(['SFT, embedding, reward, PRM trainers', 'reviewer'])
  })

  it('summarizes SpawnAgents without exposing prompt arguments', () => {
    const display = summarizeToolStartDisplay('SpawnAgents', '', j({ agents: [{ name: 'runtime', prompt: 'read every runtime file and produce a long report' }, { name: 'tools', prompt: 'read every tool file and produce a long report' }], wait: true }))
    expect(display).toEqual({ context: '2 agents: runtime, tools · wait=true' })
    expect('verboseArgs' in display).toBe(false)
    expect(display.context).not.toContain('long report')
    expect(spawnRosterFromLine(`Spawn Agents("${display.context}") ✓`)).toEqual({ extra: 0, names: ['runtime', 'tools'] })
  })

  it('uses agent titles and a safe reattach context when raw SpawnAgents JSON was truncated', () => {
    expect(summarizeToolStartDisplay('Spawn Agents', '2 agents: Analyze structure, Audit security', '{"agents":[{"title":"Analyze structure","prompt":"truncated…')).toEqual({ context: '2 agents: Analyze structure, Audit security' })
    expect(summarizeToolStartDisplay('SpawnAgents', '', j({ agents: [{ title: 'Analyze structure' }, { title: 'Audit security' }] }))).toEqual({ context: '2 agents: Analyze structure, Audit security' })
  })

  it.each<[string, string, string, string, string]>([
    ['reduces ordinary file args to a one-line path without retaining raw JSON', 'ReadFile', 'x.py', '{"file_path":"x.py"}', 'x.py'],
    ['formats command tools like a compact Grok row', 'ExecCommand', '', j({ args: ['-la'], cmd: 'ls', cwd: '.', timeout_ms: 10_000 }), 'ls -la'],
    ['keeps search intent and path but drops unrelated argument fields', 'GrepTool', '', j({ include: '*.ts', path: 'xerxes/src/ui', pattern: 'streamSegments' }), 'streamSegments in xerxes/src/ui'],
    ['summarizes lowercase write_file calls', 'write_file', '', j({ file_path: 'docs/report.md', content: 'updated report' }), 'write docs/report.md · 14 chars'],
    ['summarizes file moves without exposing raw args', 'move_file', '', j({ source: '/repo/src/old-name.ts', destination: '/repo/src/new-name.ts', overwrite: false }), '/repo/src/old-name.ts -> /repo/src/new-name.ts'],
    ['summarizes FileSystemTools move operations', 'FileSystemTools', '', j({ operation: 'move', path: 'tmp/a.txt', destination: 'tmp/b.txt' }), 'tmp/a.txt -> tmp/b.txt'],
    ['renders unrecognized scalar payloads as key=value, never as a blob', 'list_things', '', j({ limit: 20, offset: 5, ascending: true }), 'limit=20 · offset=5 · ascending=true'],
    ['still prefers a path or query over an identifier', 'read_file', '', j({ id: 'abc123', file_path: 'src/one.ts' }), 'src/one.ts']
  ])('%s', (_label, tool, raw, args, expected) => {
    expect(summarizeToolStartDisplay(tool, raw, args)).toEqual({ context: expected })
  })

  it('summarizes WriteFile without exposing full content', () => {
    const display = summarizeToolStartDisplay('WriteFile', '', j({ file_path: '/workspace/Xerxes-Agents/AGENT_NOTES.md', content: 'hello\n'.repeat(600), overwrite: true }))
    expect(display.context).toBe('write /workspace/Xerxes-Agents/AGENT_NOTES.md · 3.6k chars · overwrite=true')
    expect('verboseArgs' in display).toBe(false)
    expect(display.context).not.toContain('hello')
  })

  it('names an identifier-addressed call instead of echoing its JSON', () => {
    expect(summarizeToolStartDisplay('Task Output Tool', '{"task_id":"r9-timeout"}')).toEqual({ context: 'r9-timeout' })
    expect(summarizeToolStartDisplay('subagent_status', '', j({ agent_id: 'reviewer-3' }))).toEqual({ context: 'reviewer-3' })
  })

  it('never carries a serialized object into the transcript', () => {
    const args = j({ filter: { nested: true } })
    expect(summarizeToolStartDisplay('weird_tool', args, args).context).toBe('')
  })
})

it('summarizes legacy JSON contexts and recovers bounded argument prefixes', () => {
  expect(summarizeToolStartDisplay('Exec Command', '{"cmd":"ssh","args":["host","uptime"]}').context).toBe('ssh host uptime')
  expect(summarizeToolStartDisplay('File Edit Tool', '{"file_path":"work.py","old_string":"SECRET","new_string":"NEW"}').context).toBe('work.py')
  expect(summarizeToolStartDisplay('Exec Command', '{"cmd":"scp","args":["very long…').context).toBe('scp')
  expect(summarizeToolStartDisplay('Write File', '{"content":"truncated secret').context).toBe('arguments truncated')
})

describe('domain tool summaries and UUID/patch hygiene', () => {
  it('extracts patched file paths instead of repeating apply patch', () => {
    const display = summarizeToolStartDisplay('apply_patch', '', j({ patch: '*** Begin Patch\n*** Update File: xerxes/skills/software-development/subagent-driven-development/SKILL.md\n@@\n-old\n+new\n*** End Patch' }))
    expect(display.context).toContain('SKILL.md'); expect(display.context.length).toBeLessThanOrEqual(60); expect(display.context).not.toBe('apply patch')
    expect(ctx('apply_patch', { patch: '*** Begin Patch\n*** Update File: src/a.ts\n*** Update File: src/b.ts\n*** Add File: src/c.ts\n*** End Patch' })).toBe('src/a.ts (+2 files)')
    expect(ctx('apply_patch', { diff: '--- a/src/app.ts\n+++ b/src/app.ts\n@@ -1 +1 @@\n-a\n+b' })).toBe('src/app.ts')
    expect(ctx('apply_patch', { patch: 'malformed' })).toBe('')
  })

  it('formats goal tools cleanly without leaking raw internal goal_id UUIDs', () => {
    const goal_id = 'goal_e543b2dd-1017-4cdf-90ad-c8ef65552f41'
    expect(ctx('update_goal', { goal_id, revision: 16, action: 'milestone', current_milestone: 'Audit skills lint' })).toBe('milestone: Audit skills lint')
    expect(ctx('update_goal', { goal_id, revision: 16, action: 'record_evidence', criterion_id: 'crit_1234', evidence_summary: 'bundledSkillsLint passed' })).toBe('evidence: bundledSkillsLint passed')
    expect(ctx('update_goal', { goal_id, revision: 16, action: 'resume' })).toBe('resume (rev 16)')
    expect(ctx('create_goal', { objective: 'Verify all bundled skills' })).toBe('Verify all bundled skills')
    expect(ctx('get_goal', {})).toBe('')
  })

  it('formats TodoWrite, Artifact, Skill, Lesson, and Agent calls cleanly', () => {
    expect(ctx('TodoWriteTool', { todos: [{ content: 'Read skills', status: 'completed' }, { content: 'Fix lint errors', status: 'in_progress' }, { content: 'Run tests', status: 'pending' }] })).toBe('Fix lint errors (1/3)')
    expect(ctx('ArtifactTool', { action: 'create', id: 'art-123', title: 'Audit Report', kind: 'markdown', content: '# body' })).toBe('create Audit Report')
    expect(ctx('SkillTool', { skill_name: 'test-driven-development' })).toBe('test-driven-development')
    expect(ctx('lesson_record', { cue: 'Bun workspace tests', lesson: 'Run via bun run', confidence: 0.9 })).toBe('Bun workspace tests')
    expect(ctx('AgentTool', { subagent_type: 'reviewer', description: 'Check protocol contract' })).toBe('reviewer: Check protocol contract')
  })

  it('preserves the tail filename for long paths within the 64-char tool row budget', () => {
    const display = summarizeToolStartDisplay('read_file', '', j({ file_path: 'xerxes/skills/software-development/requesting-code-review/SKILL.md' }))
    expect(display.context).toBe('…/requesting-code-review/SKILL.md'); expect(display.context.length).toBeLessThanOrEqual(60)
  })

  it('formats check_command cleanly without raw proc_id or max_output_chars noise', () => {
    expect(ctx('check_command', { proc_id: '3ba17e5d1ab5', wait_ms: 60000, max_output_chars: 300 })).toBe('waiting 60s')
    expect(ctx('check_command', { proc_id: '3ba17e5d1ab5' })).toBe('checking shell')
  })

  it('formats agent_memory_journal cleanly without raw scope= or note= prefixes', () => {
    expect(ctx('agent_memory_journal', { scope: 'project', note: 'Harness-audit round 68 (no change)' })).toBe('Harness-audit round 68 (no change)')
    expect(ctx('memory_journal', { scope: 'project' })).toBe('project')
  })
})
