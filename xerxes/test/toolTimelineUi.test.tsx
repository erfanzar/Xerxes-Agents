// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createElement, type ReactElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { ToolCallRow, ToolCallsSection, classifyToolItem, keptOnComputer } from '../src/desktop/renderer/Execution.js'
import { FileToolRow, fileToolOf, fileToolStats, parseOutlineSymbols, parsePatchDiffs } from '../src/desktop/renderer/FileToolRow.js'
import { SideQuestionModelPicker, SideQuestionPanel, buildSideQuestionModelChoices } from '../src/desktop/renderer/SideQuestion.js'
import { Store, type Snapshot } from '../src/desktop/renderer/store.js'
import { ImmortalsUpdates, SwarmToolCard, immortalsUpdate, isSwarmToolName, swarmSpawnSummaryOf } from '../src/desktop/renderer/SwarmToolCard.js'
import { ToolTimelineGroup, summarizeToolTimeline } from '../src/desktop/renderer/ToolTimeline.js'
import type { Block, ToolItem } from '../src/desktop/renderer/types.js'
import { XerxesBrandEmblem, XerxesStatusMark, XerxesThinkingMark } from '../src/desktop/renderer/XerxesSprites.js'
import { DataBoundary, parseDataBoundaryConfig } from '../src/security/dataBoundary.js'
import { sensitiveRefusal } from '../src/security/sensitiveAccess.js'
import { SideQuestionCard } from '../src/vscode/ui/SideQuestionCard.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const render = (el: ReactElement): string => renderToStaticMarkup(el)
const expectNone = (html: string, needles: readonly string[]): void => { for (const n of needles) expect(html).not.toContain(n) }
const readSrc = (rel: string): string => readFileSync(join(import.meta.dir, rel), 'utf8')
const noop = (): void => {}

const makeTool = (name: string, input: Record<string, unknown> | string = {}, overrides: Partial<ToolItem> = {}): ToolItem => ({
  id: overrides.id ?? `call-${name.toLowerCase()}`, verb: overrides.verb ?? name, arg: overrides.arg ?? '',
  dur: overrides.dur ?? '0.4s', state: overrides.state ?? 'done', name,
  input: typeof input === 'string' ? input : JSON.stringify(input), output: overrides.output ?? '',
  ...(overrides.error ? { error: overrides.error } : {}), ...(overrides.path ? { path: overrides.path } : {}), ...(overrides.diff ? { diff: overrides.diff } : {}),
})

describe('ToolTimelineGroup', () => {
  test('renders borderless inline thinking mark and 1–3 item live rolling preview strip while running and collapsed', () => {
    const blocks: Block[] = [
      { kind: 'thinking', id: 1, text: '**Updating SwarmBoard**', streaming: false },
      { kind: 'tools', id: 2, running: true, items: [
        makeTool('ReadFile', { file_path: 'src/SwarmBoard.tsx' }, { id: 't1', dur: '0.2s', output: 'export const x = 1\n' }),
        makeTool('FileEditTool', { file_path: 'src/SwarmBoard.tsx', old_string: 'a\n', new_string: 'b\nc\n' }, { id: 't2', state: 'working', path: 'src/SwarmBoard.tsx' }),
        makeTool('exec_command', { cmd: 'bun', args: ['test', 'xerxes/test/swarm.test.ts'] }, { id: 't3', state: 'working' }),
      ] },
    ]
    const html = render(createElement(ToolTimelineGroup, { blocks, active: true, turnActive: true }))
    expectMarkupContainsAll(html, ['class="tool-timeline-wrap tool-timeline is-running"', '<details class="activity-group is-running">', 'Working', 'tool-timeline__mark', 'tool-timeline__live-strip', 'SwarmBoard.tsx', '$ bun test xerxes/test/swarm.test.ts', '4 steps'])
    expectNone(html, ['<details class="activity-group is-running" open', 'tool-timeline__status-icon--done', 'tool-timeline__metrics', 'tool-timeline__pill--failed'])
  })

  test('a step the person kept from the cloud model is not a failure, and its instructions to the model are not shown', () => {
    const file = { path: '/w/Taxes/W-2 2025.txt', name: 'Taxes/W-2 2025.txt', says: 'is in the folder “Taxes”' }, says = sensitiveRefusal({ files: [file] }, 'person')
    const boundary = new DataBoundary(parseDataBoundaryConfig({ data_boundary: 'hybrid', private_folders: ['/w/Clients'], boundary: { commands: 'hide' } }, {}, { root: '/w' }), '/w')
    const folder = (name: string, args: object): string => boundary.toolVerdict({ function: { name, arguments: args as never } }, { trust: 'cloud' })?.reason ?? ''
    const kept = (id: string, name: string, error: string): ToolItem => makeTool(name, {}, { id, state: 'failed', error, output: error })
    const items = [
      kept('k1', 'ReadFile', says),
      kept('k2', 'exec_command', `Permission denied for exec_command by policy. Do not retry it unchanged; use a permitted alternative or report the blocker. Reason: ${says}`),
      kept('k3', 'ReadFile', folder('ReadFile', { file_path: '/w/Clients/fees.csv' })),
    ]
    expect(items.map(keptOnComputer)).toEqual(['Taxes/W-2 2025.txt', 'Taxes/W-2 2025.txt', '/w/Clients/fees.csv'])
    expect(keptOnComputer(kept('k4', 'exec_command', folder('exec_command', { cmd: 'cat', args: ['/w/Clients/fees.csv'] })))).toBeString()
    expect(keptOnComputer(kept('k5', 'exec_command', sensitiveRefusal({ files: [], result: 'has what look like 3 Social Security numbers' }, 'person')))).toBe('')
    expect(keptOnComputer(kept('k6', 'ReadFile', 'The file was not found.'))).toBeUndefined()

    const one: Block[] = [{ kind: 'tools', id: 7, running: false, items: [makeTool('ReadFile', { file_path: 'notes.md' }, { id: 'n1', output: 'x' }), ...items.slice(0, 2)] }]
    expect(summarizeToolTimeline(one, false)).toMatchObject({ failures: 0, headline: expect.stringMatching(/^Read 1 file · kept Taxes\/W-2 2025\.txt on this (Mac|computer)$/) })
    expect(summarizeToolTimeline([{ kind: 'tools', id: 8, running: false, items }], false).headline).toMatch(/^Kept 2 files on this (Mac|computer)$/)
    const html = render(createElement(ToolCallRow, { item: items[1]!, label: 'Exec command' }))
    expect(html).toMatch(/Kept on this (Mac|computer)/); expectMarkupContainsAll(html, ['data-state="done"', 'Taxes/W-2 2025.txt'])
    expectNone(html, ['Failed', 'Permission denied', 'intelligence', 'execution-row__error'])
  })

  test('renders plain borderless settled headline (zero checkmark, zero pill, rich tooltip) and full stats in expanded toolbar', () => {
    const blocks: Block[] = [{
      kind: 'tools', id: 10, running: false,
      items: [
        makeTool('FileEditTool', { file_path: 'src/a.ts', old_string: 'one\ntwo\n', new_string: 'one\nTWO\nthree\nfour\n' }, { id: 'e1', dur: '0.5s' }),
        makeTool('WriteFile', { file_path: 'src/b.ts', content: 'line1\nline2\nline3\n' }, { id: 'e2', dur: '0.3s' }),
        makeTool('exec_command', { command: 'bun run check' }, { id: 'c1', dur: '1.2s', output: JSON.stringify({ stdout: 'ok', exitCode: 0 }) }),
        makeTool('exec_command', { command: 'bun test' }, { id: 'c2', dur: '2.0s', state: 'failed', output: JSON.stringify({ stderr: 'boom', exitCode: 1 }) }),
        makeTool('ReadFile', { file_path: 'src/c.ts' }, { id: 'r1', dur: '0.2s', output: 'abc' }),
      ],
    }]
    const stats = summarizeToolTimeline(blocks, false)
    expect(stats.adds).toBe(6)
    expect(stats.dels).toBe(1)
    expect(stats.stepCount).toBe(5)
    expect(stats.failures).toBe(1)
    expect(stats.durationLabel).toBe('4.2s')
    expectMarkupContainsAll(stats.headline, ['Edited 2 files', 'Ran 2 commands', 'Read 1 file'])

    const collapsedHtml = render(createElement(ToolTimelineGroup, { blocks, active: false, turnActive: false }))
    expectMarkupContainsAll(collapsedHtml, ['Edited 2 files · Ran 2 commands · Read 1 file', '1 failed', 'tool-timeline__failed', '+6 −1 · 5 steps · 4.2s · 1 failed'])
    expectNone(collapsedHtml, ['tool-timeline__status-icon--done', 'tool-timeline__status-icon--failed', 'tool-timeline__pill--failed', 'tool-timeline__metrics', 'tool-timeline__live-strip'])

    const cleanHtml = render(createElement(ToolTimelineGroup, { blocks: [{ kind: 'tools', id: 11, running: false, items: [makeTool('FileEditTool', { file_path: 'src/a.ts', old_string: 'one\n', new_string: 'one\ntwo\n' }, { id: 'ok1', dur: '0.4s' })] }], active: false, turnActive: false }))
    expect(cleanHtml).toContain('Edited 1 file')
    expectNone(cleanHtml, ['tool-timeline__status-icon', 'M173.66,98.34'])

    const expandedHtml = render(createElement(ToolTimelineGroup, { blocks, active: false, turnActive: false, defaultOpen: true }))
    expectMarkupContainsAll(expandedHtml, ['tool-timeline__toolbar', '>+6<', '>−1<', '5 steps', '4.2s', 'Expand all diffs'])
    expect(expandedHtml).not.toContain('>Collapse<')
  })

  test('renders standalone error-notice-only groups directly inline without Runtime error box, triangle, or 1 failed pill', () => {
    const shortHtml = render(createElement(ToolTimelineGroup, { blocks: [{ kind: 'notice', id: 50, error: true, text: 'Rate limit exceeded — try again in 30s.' }], active: false, turnActive: false }))
    expectMarkupContainsAll(shortHtml, ['tool-timeline__inline-error', 'Rate limit exceeded — try again in 30s.'])
    expectNone(shortHtml, ['Runtime error', '1 failed', '1 step', '<details', 'tool-timeline__status-icon', 'tool-timeline__pill--failed'])

    const longHtml = render(createElement(ToolTimelineGroup, { blocks: [{ kind: 'notice', id: 51, error: true, text: 'Provider request failed (500)\nline 2\nline 3\nline 4\nstack trace detail' }], active: false, turnActive: false }))
    expectMarkupContainsAll(longHtml, ['tool-timeline__inline-error-fold', 'Provider request failed (500)'])
    expectNone(longHtml, ['Runtime error', '1 failed', 'tool-timeline__status-icon'])
  })

  test('keeps artifacts visible and summarizes workers inside the activity header', () => {
    const blocks: Block[] = [{
      kind: 'tools', id: 20, running: false,
      items: [
        makeTool('swarm', { action: 'add', name: 'verifier', model: 'claude-sonnet-4-6', workspace: 'share', brief: 'Verify the tool timeline UI.' }, { id: 'sw1', output: JSON.stringify({ status: 'added', added: [{ name: 'verifier', role: 'worker', model: 'claude-sonnet-4-6', model_display_name: 'Claude Sonnet 4.6', workspace: 'share' }], brief_seqs: [12] }) }),
        makeTool('ArtifactTool', { action: 'create', kind: 'markdown' }, { id: 'art1', output: 'Created artifact "UX Verification Report" (id rep123, version 1)' }),
        makeTool('ReadFile', { file_path: 'secret-collapsed.ts' }, { id: 'r1', output: 'hidden' }),
      ],
    }]
    const html = render(createElement(ToolTimelineGroup, { blocks, active: false, turnActive: false }))
    expectNone(html, ['secret-collapsed.ts', 'share · worktree', 'Verify the tool timeline UI.'])
    expectMarkupContainsAll(html, ['class="tool-timeline__outside"', 'Started verifier', 'View board', 'class="artifact-card"', 'UX Verification Report'])
  })

  test('four Immortals launches share one action without repeating briefs or model settings', () => {
    const tools = ['terms-researcher', 'acp-turn-auditor', 'env-brain-auth-auditor', 'monitor'].map(name => makeTool('swarm', { action: 'add', name, model: 'gemini-4-neon-xhigh', workspace: 'inherit', brief: 'A private worker assignment' }, { id: name }))
    const blocks: Block[] = [{ kind: 'tools', id: 21, running: false, items: tools }]
    for (const defaultOpen of [false, true]) {
      const html = render(createElement(ToolTimelineGroup, { blocks, active: false, turnActive: false, defaultOpen }))
      expect(html).toContain('4 workers started')
      expect(html.match(/aria-label="Open Immortals Board"/g)).toHaveLength(1)
      expect(html).not.toMatch(/gemini-4-neon|inherit|private worker assignment|Spawned/)
      expect(html.includes('env-brain-auth-auditor')).toBe(defaultOpen)
    }
  })

  test('board notifications share a disclosure and surface worker errors before expanding', () => {
    const updates = ['Immortals · #194 from @reviewer', 'Immortals · worker error from @monitor'].map(t => immortalsUpdate(t)!)
    expect(immortalsUpdate('Read the Immortals · #194 from @reviewer message')).toBeNull()
    const html = render(createElement(ImmortalsUpdates, { updates }))
    expectMarkupContainsAll(html, ['2 board updates', '1 failed', '@reviewer', 'posted #194', '@monitor'])
    expect(html.match(/View board/g)).toHaveLength(1)
  })

  test('worker count excludes failed calls and includes all members of a batch', () => {
    const stats = summarizeToolTimeline([{ kind: 'tools', id: 8, running: false, items: [makeTool('swarm', { action: 'add', name: 'review', tasks: ['one', 'two', 'three'] }, { id: 'group' }), makeTool('swarm', { action: 'add', name: 'fail' }, { id: 'bad', state: 'failed' })] }], false)
    expect(stats.headline).toBe('3 workers started')
    expect(stats.failures).toBe(1)
  })

  test('renders whisper-thin vertical timeline rail (zero dots on settled steps), reasoning, checkpoints, and bulk toolbar when expanded with > 4 tools', () => {
    const blocks: Block[] = [
      { kind: 'thinking', id: 1, text: '**Planning changes**\nInspecting renderer.', streaming: false },
      { kind: 'tools', id: 2, running: false, items: [
        makeTool('ReadFile', { file_path: 'src/a.ts' }, { id: 't1', output: 'const a = 1' }),
        makeTool('GrepTool', { pattern: 'ToolCallRow', path: 'xerxes/src' }, { id: 't2', output: 'a.ts:1\nb.ts:2\n' }),
        makeTool('FileEditTool', { file_path: 'src/a.ts', old_string: '1', new_string: '2' }, { id: 't3' }),
        makeTool('exec_command', { command: 'bun test' }, { id: 't4', output: JSON.stringify({ stdout: 'pass', exitCode: 0 }) }),
        makeTool('swarm', { action: 'status' }, { id: 't5', output: JSON.stringify({ head: 5, members: [{ name: 'coordinator', state: 'waiting' }] }) }),
      ] },
      { kind: 'checkpoint', id: 3, turn: 2, adds: 14, dels: 3 },
    ]
    const html = render(createElement(ToolTimelineGroup, { blocks, active: false, turnActive: false, defaultOpen: true }))
    expectMarkupContainsAll(html, ['tool-timeline__toolbar', 'Expand all diffs', 'tool-timeline__rail', 'data-kind="thinking"', 'data-kind="tool"', 'data-kind="checkpoint"', 'turn 2 end', 'Checked roster · 1 member'])
    expectNone(html, ['>Collapse<', 'tool-timeline__node'])
    expect(summarizeToolTimeline([{ kind: 'tools', id: 99, running: false, items: [makeTool('swarm', { action: 'status' }, { id: 'im1' }), makeTool('post_message', { text: '@all Ready' }, { id: 'im2' })] }], false).headline).toBe('Immortals · 2 actions')
  })
})

describe('SwarmToolCard', () => {
  test('isSwarmToolName matches all native Swarm tools case-insensitively and strips prefixes', () => {
    for (const name of ['swarm', 'Swarm', 'mcp.xerxes:swarm', 'post_message', 'tools.post_message', 'read_board', 'swarm_wait', 'swarm_overview', 'SwarmWaitTool']) expect(isSwarmToolName(name)).toBe(true)
    for (const other of ['ReadFile', 'exec_command', 'GrepTool', 'ArtifactTool', 'send_message']) expect(isSwarmToolName(other)).toBe(false)
  })

  test('renders swarm add (single & sharded group) with Simurgh sprite, model pill, workspace badge, brief, and Open Swarm button', () => {
    const single = makeTool('swarm', { action: 'add', name: 'tool-ux', model: 'claude-opus-4-6', workspace: 'share', brief: 'Overhaul @desktop-wire tool groups cleanly.' }, { output: JSON.stringify({ status: 'added', added: [{ name: 'tool-ux', role: 'worker', model: 'claude-opus-4-6', model_display_name: 'Claude Opus 4.6', workspace: 'share' }], brief_seqs: [136] }) })
    expectMarkupContainsAll(render(createElement(SwarmToolCard, { item: single, defaultExpanded: true })), ['Started', 'tool-ux', 'Claude Opus 4.6', 'share · worktree', '#136', 'swarm-tool__assignment', 'Overhaul @desktop-wire tool groups cleanly.', 'View board', '<svg'])
    expect(swarmSpawnSummaryOf(single)?.displayTarget).toBe('tool-ux')
    const group = makeTool('swarm', { action: 'add', name: 'worker', n: 3, workspace: 'branch', brief: 'Run parallel shard tests' }, { output: JSON.stringify({ status: 'added', added: [{ name: 'worker-1', workspace: 'branch' }, { name: 'worker-2', workspace: 'branch' }, { name: 'worker-3', workspace: 'branch' }] }) })
    expectMarkupContainsAll(render(createElement(SwarmToolCard, { item: group, defaultExpanded: true })), ['worker-1..3', 'branch · clone'])
  })

  test('renders swarm model, kill, title, status, models, and channel actions cleanly', () => {
    const card = (input: Record<string, unknown>, out: Record<string, unknown>) => render(createElement(SwarmToolCard, { item: makeTool('swarm', input, { output: JSON.stringify(out) }) }))
    expectMarkupContainsAll(card({ action: 'model', name: 'tool-ux', model: 'claude-sonnet-4-6', reason: 'Quota exhausted on opus' }, { status: 'switched', name: 'tool-ux', previous_model: 'claude-opus-4-6', model: 'claude-sonnet-4-6', model_display_name: 'Claude Sonnet 4.6', resumed: true, reason: 'Quota exhausted on opus' }), ['Switched', '@tool-ux', 'Claude Sonnet 4.6', 'Quota exhausted on opus'])
    expectMarkupContainsAll(card({ action: 'kill', name: 'old-worker' }, { status: 'killed', killed: ['old-worker'] }), ['Retired', '@old-worker', 'retired'])
    expectMarkupContainsAll(card({ action: 'title', title: 'Tool UX Wave' }, { status: 'titled', title: 'Tool UX Wave' }), ['Named Immortals', 'Tool UX Wave'])
    expectMarkupContainsAll(card({ action: 'status' }, { head: 24, members: [{ name: 'coordinator', state: 'waiting' }, { name: 'tool-ux', state: 'working' }] }), ['Checked roster · 2 members', '1 working'])
    expect(card({ action: 'models', all: true }, { models: [{ id: 'a' }, { id: 'b' }, { id: 'c' }] })).toContain('Listed 3 models')
    expectMarkupContainsAll(card({ action: 'channel', op: 'create', channel: 'ui-review', topic: 'Visual QA' }, { status: 'created', channel: { name: 'ui-review', topic: 'Visual QA' } }), ['Channel', '#ui-review', 'Visual QA'])
  })

  test('renders post_message, read_board, swarm_wait, and swarm_overview with semantic pills and expandable JSON', () => {
    expectMarkupContainsAll(render(createElement(SwarmToolCard, { item: makeTool('post_message', { text: '@desktop-wire @graph-verifier [done] Tool timeline shipped cleanly (#136)' }, { output: JSON.stringify({ status: 'posted', seq: 145, channel: 'main', woken: ['desktop-wire'] }) }), defaultExpanded: true })), ['#145', 'swarm-tool__mention', '@desktop-wire', 'swarm-tool__done-tag', 'View board', 'Raw JSON'])
    expectMarkupContainsAll(render(createElement(SwarmToolCard, { item: makeTool('read_board', { since: 130 }, { output: JSON.stringify({ head: 138, messages: [{ seq: 136, agent: 'coordinator', text: 'Go' }, { seq: 137, agent: 'acp-bridge', text: 'Working' }] }) }) })), ['Read board', '#130 → #138', '2 messages'])
    expect(render(createElement(SwarmToolCard, { item: makeTool('read_board', { status: true }, { output: JSON.stringify({ head: 138, active: true, title: 'Swarm', members: [{ name: 'coordinator' }, { name: 'tool-ux' }, { name: 'brand-sprites' }] }) }) }))).toContain('Roster status · 3 members')
    expectMarkupContainsAll(render(createElement(SwarmToolCard, { item: makeTool('swarm_wait', { since: 145 }, { state: 'working' }) })), ['Waiting for board activity', '#145'])
    expectMarkupContainsAll(render(createElement(SwarmToolCard, { item: makeTool('swarm_wait', { since: 145 }, { output: JSON.stringify({ status: 'woken', wake_seq: 149, head: 149, message: '@tool-ux please verify' }) }) })), ['Woken by', '#149'])
    expectMarkupContainsAll(render(createElement(SwarmToolCard, { item: makeTool('swarm_overview', { summary: 'All 4 UI waves converging', markdown: '## Wave\n- Tool UX done' }, { output: JSON.stringify({ status: 'updated', head: 150 }) }) })), ['Updated live overview', 'All 4 UI waves converging'])
  })

  test('ToolCallRow routes Swarm tools directly to SwarmToolCard instead of generic row', () => {
    const html = render(createElement(ToolCallRow, { item: makeTool('post_message', { text: '@all Ready for verification' }, { output: JSON.stringify({ status: 'posted', seq: 9 }) }), label: 'Post message' }))
    expect(html).toContain('class="swarm-tool"')
    expect(html).not.toContain('execution-row')
  })
})

describe('FileToolRow (Read, Edit, Write, ApplyPatchTool, FileOutlineTool)', () => {
  test('parses and renders ApplyPatchTool V4A multi-file and unified diff hunks with +N −M badges', () => {
    const v4aPatch = ['*** Begin Patch', '*** Update File: xerxes/src/desktop/renderer/Execution.tsx', '@@ export function ToolCallRow', ' const x = 1', '-const old = true', '+const next = true', '+const extra = 2', '*** Add File: xerxes/src/desktop/renderer/NewCard.tsx', '+export const NewCard = () => null', '*** End Patch'].join('\n')
    const parsed = parsePatchDiffs(v4aPatch)
    expect(parsed).toHaveLength(2)
    expect(parsed[0]).toMatchObject({ path: 'xerxes/src/desktop/renderer/Execution.tsx', action: 'update', adds: 2, dels: 1 })
    expect(parsed[1]).toMatchObject({ path: 'xerxes/src/desktop/renderer/NewCard.tsx', action: 'add', adds: 1, dels: 0 })

    const patchItem = makeTool('ApplyPatchTool', { patch: v4aPatch })
    const tool = fileToolOf(patchItem)
    expect(tool?.kind).toBe('patch')
    expect(fileToolStats(patchItem)).toEqual({ adds: 3, dels: 1 })
    expectMarkupContainsAll(render(createElement(FileToolRow, { item: patchItem, tool: tool!, failed: false, defaultExpanded: true })), ['>Patch<', 'Execution.tsx', '+1 file', '>+3<', '>−1<', 'filetool__line--add', 'filetool__line--del'])

    const uniItem = makeTool('apply_patch', { patch: ['--- a/src/foo.ts', '+++ b/src/foo.ts', '@@ -10,3 +10,3 @@ export function foo()', ' const a = 1', '-return a', '+return a + 1'].join('\n') })
    expect(fileToolOf(uniItem)?.kind).toBe('patch')
    expect(fileToolStats(uniItem)).toEqual({ adds: 1, dels: 1 })
  })

  test('parses and renders FileOutlineTool with clickable path, symbol count pill, and expandable symbol list', () => {
    const outlineOutput = ['# xerxes/src/desktop/renderer/Execution.tsx (typescript, 180 lines)', 'imports [4-14] (11): react, ./types.js, ./Icon.js', '[23-31] export function toolHasFailed(item: ToolItem): boolean', '[35-49] export function executionView(item: ToolItem)', '[71-85] export const ToolCallRow', '  [76-80] method renderBody()'].join('\n')
    const parsed = parseOutlineSymbols(outlineOutput)
    expect(parsed.symbols).toHaveLength(4)
    expect(parsed.symbols[0]).toMatchObject({ kind: 'function', exported: true, lineRange: '23–31', depth: 0 })
    expect(parsed.symbols[3]).toMatchObject({ kind: 'method', exported: false, depth: 1 })

    const item = makeTool('FileOutlineTool', { file_path: 'xerxes/src/desktop/renderer/Execution.tsx' }, { output: outlineOutput })
    const tool = fileToolOf(item)
    expect(tool).toEqual({ kind: 'outline', path: 'xerxes/src/desktop/renderer/Execution.tsx', exportedOnly: false })
    expectMarkupContainsAll(render(createElement(FileToolRow, { item, tool: tool!, failed: false, defaultExpanded: true })), ['>Outline<', 'xerxes/src/desktop/renderer/', 'Execution.tsx', '4 symbols', 'filetool__symbols', 'toolHasFailed', 'L23–31'])
  })

  test('renders ReadFile, FileEditTool, and WriteFile with basename/dir split and diff chrome', () => {
    const readItem = makeTool('ReadFile', { file_path: 'xerxes/src/cli.ts', offset: 10 }, { output: 'line 1\nline 2\n' })
    expectMarkupContainsAll(render(createElement(FileToolRow, { item: readItem, tool: fileToolOf(readItem)!, failed: false })), ['>Read<', 'filetool__dir', 'cli.ts', 'lines 11–12'])
    const writeItem = makeTool('WriteFile', { file_path: 'docs/guide.md', content: '# Guide\nBody\n' })
    expectMarkupContainsAll(render(createElement(FileToolRow, { item: writeItem, tool: fileToolOf(writeItem)!, failed: false })), ['>Write<', 'guide.md', '>+2<'])
  })
})

describe('Semantic Tool Formatting (Shell, Search, Web, Skill, MCP, Memory, Schedule, Monitor)', () => {
  test('formats Shell, Search (Grep/Glob/ListDir/LSP), Web, Skill, MCP, Memory, Schedule, and Monitor without raw JSON', () => {
    expectMarkupContainsAll(render(createElement(ToolCallRow, { item: makeTool('bash', { command: 'bun test xerxes/test/toolTimelineUi.test.tsx' }, { output: JSON.stringify({ stdout: '12 pass', exitCode: 0 }) }), label: 'Bash' })), ['data-category="shell"', '$ ', 'bun test xerxes/test/toolTimelineUi.test.tsx', 'exit 0'])
    const grepHtml = render(createElement(ToolCallRow, { item: makeTool('GrepTool', { pattern: 'ToolTimelineGroup', path: 'xerxes/src' }, { arg: '{"pattern":"ToolTimelineGroup"}', output: 'a.ts:1\nb.ts:2\nc.ts:3\n' }), label: 'Grep' }))
    expectMarkupContainsAll(grepHtml, ['data-category="search"', '>Search<', 'ToolTimelineGroup', 'xerxes/src', '3 matches'])
    expect(grepHtml).not.toContain('{"pattern"')
    expectMarkupContainsAll(render(createElement(ToolCallRow, { item: makeTool('GlobTool', { pattern: '**/*.tsx', path: 'xerxes/src/desktop' }, { output: JSON.stringify({ files: ['a.tsx', 'b.tsx'] }) }), label: 'Glob' })), ['>Find files<', '**/*.tsx', '2 files'])
    expectMarkupContainsAll(render(createElement(ToolCallRow, { item: makeTool('web_search', { query: 'bun sqlite fts5', domain: 'bun.sh' }, { output: JSON.stringify({ results: [{ title: '1' }, { title: '2' }] }) }), label: 'Web search' })), ['data-category="web"', '>Web search<', 'bun sqlite fts5', 'bun.sh'])
    expect(classifyToolItem(makeTool('web_fetch', { url: 'https://docs.anthropic.com/en/docs/claude-code' }))).toMatchObject({ category: 'web', badge: 'Web fetch', target: 'docs.anthropic.com/en/docs/claude-code' })
    expectMarkupContainsAll(render(createElement(ToolCallRow, { item: makeTool('skill_manage', { skill: 'swarm-coordinator', action: 'load' }), label: 'Skill manage' })), ['data-category="skill"', '>Skill<', 'swarm-coordinator'])
    expectMarkupContainsAll(render(createElement(ToolCallRow, { item: makeTool('mcp.github:list_pull_requests', { repo: 'erfanzar/xerxes-agents' }), label: 'List pull requests' })), ['data-category="mcp"', '>MCP<', 'github', 'List pull requests · erfanzar/xerxes-agents'])
    expect(classifyToolItem(makeTool('recall_memory', { query: 'desktop css tokens' }))).toMatchObject({ category: 'memory', badge: 'Memory', target: 'desktop css tokens' })
    expect(classifyToolItem(makeTool('manage_schedule', { cron: '*/5 * * * *', name: 'build-check' }))).toMatchObject({ category: 'schedule', badge: 'Schedule', target: '*/5 * * * * · build-check' })
    expect(classifyToolItem(makeTool('monitor_file', { file_path: 'xerxes/src/cli.ts' }))).toMatchObject({ category: 'monitor', badge: 'Monitor', target: 'xerxes/src/cli.ts' })
    const unknownInfo = classifyToolItem(makeTool('custom_widget', { target: 'dashboard', count: 3 }, { arg: '{"target":"dashboard","count":3}' }))
    expect(unknownInfo.target).toBe('dashboard')
    expect(unknownInfo.target).not.toContain('{"target"')
  })

  test('ToolCallsSection shows aggregate diff stats and live active-step preview while collapsed', () => {
    expectMarkupContainsAll(render(createElement(ToolCallsSection, { items: [makeTool('FileEditTool', { file_path: 'src/a.ts', old_string: 'x\n', new_string: 'y\nz\n' }, { id: 'f1' }), makeTool('exec_command', { command: 'bun run test' }, { id: 'c1', state: 'working' })] })), ['<details class="toolcalls">', '>2<', '>+2<', '>−1<', '1 running', 'tool-timeline__live-strip', '$ bun run test'])
  })

  test('layout.css provides dynamic theme tokens with zero hardcoded purple/cyan accents, borderless Claude Code disclosures, and prefers-reduced-motion', () => {
    const css = readSrc('../src/desktop/renderer/layout.css')
    expectMarkupContainsAll(css, [
      '--tx-accent:var(--x-accent);', '--tx-violet:var(--tx-accent);', '--tx-cyan:var(--x-activity);', '--tx-emerald:var(--x-done);', '--tx-rose:var(--x-failed);', '--tx-amber:var(--x-needs);',
      '.tool-timeline-wrap>.activity-group{margin:0;padding:0;border:0;border-radius:0;background:transparent;box-shadow:none;overflow:visible}',
      'summary.tool-timeline__header{display:inline-flex;align-items:center;justify-content:flex-start;gap:6px;min-height:24px;max-width:100%;padding:3px 0;margin:0;border:0;border-radius:0;background:transparent;',
      '.tool-timeline__working{display:inline;font-weight:500;color:inherit}', '@keyframes live-text-shine',
      '.tool-timeline__meta{display:inline-flex;align-items:center;gap:5px;padding:0;border:0;background:transparent;',
      '.tool-timeline-wrap>.activity-group>.tool-timeline__body{margin:4px 0 8px 4px;padding:2px 0 2px 14px;border:0;border-left:1px solid var(--x-hairline);border-radius:0;background:transparent;',
      '.tool-timeline__live-strip{display:flex;flex-direction:column;gap:2px;margin:2px 0 4px 4px;padding:2px 0 2px 14px;border:0;border-left:1px solid var(--x-hairline);border-radius:0;background:transparent}',
      '.tool-timeline-wrap>button.immortals-board-link', '@container immortals',
      '.execution-row__main{display:flex;align-items:center;flex-wrap:nowrap;', '.execution-row[open][data-command] .execution-row__target',
      '.tool-timeline__rail', '.swarm-tool{display:flex;flex-direction:column;gap:4px;padding:2px 0;border:0;border-radius:0;background:transparent;',
      '.swarm-tool__mention', ":root[data-theme='light']:not(#layout):not(#tool-ux)", '@media (prefers-reduced-motion:reduce)',
    ])
    expect(css).not.toMatch(/#a855f7|#8b5cf6|#7e22ce|rgba\(168,\s*85,\s*247|#38bdf8|#0284c7/i)
    expectNone(css, ['.tool-timeline__status-icon--done', '.tool-timeline__pill--failed', '.swarm-spawn-summary'])
  })

  test('XerxesThinkingMark, XerxesStatusMark, and Hero XerxesBrandEmblem adapt 100% dynamically to CSS theme tokens', () => {
    const HEX_RE = /#[0-9a-fA-F]{6}\b/g
    for (const [el, needles] of [
      [createElement(XerxesThinkingMark, { size: 15, active: true }), ['var(--x-title', 'xerxes-dot-grid']],
      [createElement(XerxesStatusMark, { state: 'working', size: 20, live: true }), ['var(--x-title', 'xerxes-dot-grid']],
      [createElement(XerxesStatusMark, { state: 'done', size: 18, live: false }), ['var(--x-done']],
      [createElement(XerxesStatusMark, { state: 'failed', size: 18, live: true }), ['var(--x-failed']],
      [createElement(XerxesStatusMark, { state: 'approval', size: 18, live: true }), ['var(--x-title', 'xerxes-dot-grid']],
      [createElement(XerxesStatusMark, { state: 'working', size: 48, live: true }), ['var(--x-title', 'xerxes-dot-grid']],
    ] as const) {
      const html = render(el)
      expectMarkupContainsAll(html, needles)
      expect(html.match(HEX_RE) ?? []).toEqual([])
    }
    const heroEmblem = render(createElement(XerxesBrandEmblem, { size: 48, animate: true }))
    expect(heroEmblem).toContain('src="./logo-128.png"')
    expect(heroEmblem).not.toContain('<svg')
    expect(heroEmblem.match(HEX_RE) ?? []).toEqual([])
  })
})

describe('Side Question Vibes Model Popover (Desktop & VS Code)', () => {
  const sampleModels = [
    { id: 'claude-opus-4-6', provider: 'Anthropic', label: 'Claude Opus 4.6' },
    { id: 'claude-haiku-4-5', provider: 'Anthropic', label: 'Claude Haiku 4.5' },
    { id: 'gemini-2.5-flash', provider: 'Google', label: 'Gemini 2.5 Flash' },
    { id: 'claude-opus-4-6', provider: 'Anthropic', label: 'Duplicate' },
  ]
  const makeSideQuestionSnapshot = (overrides: Partial<Snapshot> = {}): Snapshot => ({ ...new Store().getSnapshot(), connection: 'online', cwd: '/workspace/xerxes', model: 'gpt-6.2-sol', models: sampleModels, sideQuestionModel: '', ...overrides })

  test('dedupes discovered models and preserves custom model selections', () => {
    const choices = buildSideQuestionModelChoices(sampleModels, 'openai/gpt-5-mini')
    expect(choices.map(c => c.id)).toEqual(['openai/gpt-5-mini', 'claude-opus-4-6', 'claude-haiku-4-5', 'gemini-2.5-flash'])
    expect(choices[0]).toMatchObject({ id: 'openai/gpt-5-mini', label: 'gpt-5-mini', provider: 'openai' })
  })

  test('renders sleek Vibes popover button (zero raw <select>) with Session default, models, search (>6), loading state, and custom ID input', () => {
    const closedHtml = render(createElement(SideQuestionPanel, { snap: makeSideQuestionSnapshot() }))
    expectNone(closedHtml, ['<select', 'btw-model-pop'])
    expectMarkupContainsAll(closedHtml, ['side-question__model-btn', 'aria-label="Side question model"', 'Session default (gpt-6.2-sol)'])

    const openHtml = render(createElement(SideQuestionPanel, { snap: makeSideQuestionSnapshot({ sideQuestionModel: 'claude-haiku-4-5' }), defaultModelPickerOpen: true }))
    expectNone(openHtml, ['<select', 'btw-model-pop__filter'])
    expectMarkupContainsAll(openHtml, ['Claude Haiku 4.5', 'class="btw-model-pop"', 'Side question model', 'Session default', 'gpt-6.2-sol', 'Gemini 2.5 Flash', 'Anthropic', 'Google', 'placeholder="Custom model ID…"'])

    const manyModels = Array.from({ length: 8 }, (_, idx) => ({ id: `model-${idx + 1}`, provider: 'Provider', label: `Model ${idx + 1}` }))
    expectMarkupContainsAll(render(createElement(SideQuestionModelPicker, { models: manyModels, sessionModel: 'gpt-6.2-sol', defaultOpen: true })), ['btw-model-pop__filter', 'placeholder="Filter models…"'])
    expectMarkupContainsAll(render(createElement(SideQuestionModelPicker, { models: [], modelsLoading: true, sessionModel: 'gpt-6.2-sol', defaultOpen: true })), ['Loading models…', 'Session default'])

    const vscodeHtml = render(createElement(SideQuestionCard, { snap: makeSideQuestionSnapshot(), entries: [], defaultModelPickerOpen: true, onEntriesChange: noop, onClear: noop, onClose: noop }))
    expect(vscodeHtml).not.toContain('<select')
    expectMarkupContainsAll(vscodeHtml, ['xv-btw__model-btn', 'class="btw-model-pop"', 'Session default', 'Claude Haiku 4.5', 'Custom model ID…'])
  })

  test('SideQuestion auto-loads models via store.loadModels() and atelier.css/vscode.css style hairline focus & portal layer', () => {
    expect(readSrc('../src/desktop/renderer/SideQuestion.tsx')).toContain('store.loadModels(')
    expect(readSrc('../src/vscode/ui/SideQuestionCard.tsx')).toContain('store.loadModels(')
    expectMarkupContainsAll(readSrc('../src/desktop/renderer/atelier.css'), ['.picker-layer>.btw-model-pop{pointer-events:auto;z-index:1}', '.side-question__model-btn:focus-visible{outline:none;box-shadow:0 0 0 1px var(--x-accent)}'])
    expectMarkupContainsAll(readSrc('../src/vscode/ui/vscode.css'), ['.xv-btw__model-btn:focus-visible{outline:none;box-shadow:0 0 0 1px var(--x-accent)}', ":root[data-host='vscode'] .btw-model-pop{"])
  })
})
