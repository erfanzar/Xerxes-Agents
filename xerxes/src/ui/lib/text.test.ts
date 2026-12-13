// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest'

import { copyPreview } from './copyText.js'
import { buildToolTrailLine, compactPreview, formatAbandonedClarify, formatToolCall, inlineToolDisplay, parseToolTrailResultLine, stripTrailingPasteNewlines, toolTrailParts } from './text.js'

describe('compactPreview', () => {
  it.each<[string, string, number, string]>([
    ['collapses whitespace onto one line', '  alpha \n beta\tgamma  ', 40, 'alpha beta gamma'],
    ['returns empty for blank input', '   \n\t ', 10, ''],
    ['leaves text that already fits untouched', 'alpha', 5, 'alpha'],
    ['strips the trailing space before the ellipsis', 'alpha beta', 7, 'alpha…']
  ])('%s', (_label, input, width, expected) => { expect(compactPreview(input, width)).toBe(expected) })

  it('keeps at least one character in a very narrow column', () => {
    expect(compactPreview('alpha', 1)).toBe('a…'); expect(compactPreview('alpha', 0)).toBe('a…')
  })
  it('is the single implementation behind copyPreview', () => { expect(copyPreview).toBe(compactPreview) })
})

describe('stripTrailingPasteNewlines', () => {
  it('removes trailing newline runs from pasted text', () => {
    expect(stripTrailingPasteNewlines('alpha\n')).toBe('alpha')
    expect(stripTrailingPasteNewlines('alpha\nbeta\n\n')).toBe('alpha\nbeta')
  })
  it('preserves interior newlines', () => { expect(stripTrailingPasteNewlines('alpha\nbeta\ngamma')).toBe('alpha\nbeta\ngamma') })
  it('preserves newline-only pastes', () => { expect(stripTrailingPasteNewlines('\n\n')).toBe('\n\n') })
})

describe('formatAbandonedClarify', () => {
  it('renders the question, numbered options, and reason', () => {
    expect(formatAbandonedClarify('How do you want to scope?', ['Option A', 'Option B', 'Option C'], 'timed out')).toBe(
      ['ask How do you want to scope?', '  1. Option A', '  2. Option B', '  3. Option C', '  (timed out — no selection)'].join('\n')
    )
  })
  it('handles a prompt with no choices (free-text clarify)', () => {
    expect(formatAbandonedClarify('What is the target branch?', null, 'cancelled')).toBe('ask What is the target branch?\n  (cancelled — no selection)')
  })
  it('trims surrounding whitespace on the question', () => {
    expect(formatAbandonedClarify('  trailing space  ', [], 'timed out').split('\n')[0]).toBe('ask trailing space')
  })
  it('numbers options 1-based to match the live ClarifyPrompt', () => {
    const out = formatAbandonedClarify('q', ['first'], 'timed out')
    expect(out).toContain('  1. first'); expect(out).not.toContain('  0.')
  })
})

describe('inlineToolDisplay', () => {
  it('renders persisted calls as compact Grok-style rows', () => {
    expect(inlineToolDisplay('Exec Command("ls -la") (0.1s)')).toBe('Exec Command ls -la')
    expect(inlineToolDisplay('Read File("src/app.ts") (0.2s)')).toBe('Read File src/app.ts')
    expect(inlineToolDisplay('Tool (12.4s)')).toBe('Tool')
    expect(inlineToolDisplay(formatToolCall('ReadFile', 'package.json'))).toBe('Read File package.json')
  })
  it('keeps a bounded Spawn Agents roster intact for live cube parsing', () => {
    const names = Array.from({ length: 8 }, (_, i) => `specialist-${i}-analyzer`)
    expect(formatToolCall('SpawnAgents', `8 agents: ${names.join(', ')}`)).toContain(names.at(-1))
  })
})

describe('parseToolTrailResultLine', () => {
  it('does not mistake a separator-shaped tool argument for result detail', () => {
    expect(parseToolTrailResultLine(buildToolTrailLine('exec_command', 'printf "left :: right"', true, 'command failed', 0.2))).toEqual({
      call: 'Exec Command("printf "left :: right"") (0.2s)', detail: 'command failed', mark: '✗'
    })
  })
  it('does not split on ": " inside quoted tool arguments like Update Goal milestone summaries', () => {
    const parsed = parseToolTrailResultLine(buildToolTrailLine('update_goal', 'milestone: Round 63 verified by thirty-eighth full gate (7995 passed)', false, '', 0))!
    expect(parsed.detail).toBe(''); expect(parsed.mark).toBe('✓')
    const parts = toolTrailParts(parsed.call)
    expect(parts.name).toBe('Update Goal'); expect(parts.args).toContain('milestone: Round 63 verified'); expect(parts.duration).toBe('0.0s')
  })
})

describe('toolTrailParts', () => {
  it('separates the tool name, its arguments, and how long it took', () => {
    const parsed = parseToolTrailResultLine(buildToolTrailLine('read_file', 'src/one.ts', false, '', 0.2))!
    expect(toolTrailParts(parsed.call)).toEqual({ args: 'src/one.ts', duration: '0.2s', name: 'Read File' })
  })
  it('handles a call with no context and no duration', () => {
    expect(toolTrailParts('Task Output Tool')).toEqual({ args: '', duration: '', name: 'Task Output Tool' })
  })
  it('keeps arguments that themselves contain parentheses', () => {
    const parts = toolTrailParts(parseToolTrailResultLine(buildToolTrailLine('exec', 'bun test (unit)', false, '', 1.5))!.call)
    expect(parts).toEqual({ args: 'bun test (unit)', duration: '1.5s', name: 'Exec' })
  })
})

it('keeps the reason visible on a failed tool row', () => {
  const line = buildToolTrailLine('ReadFile', 'xerxes/src/daemon/server.ts', true, 'Tool execution failed: Function ReadFile: Validation error for file_path: must refer to an existing regular file', 0.1)
  expect(line).toContain('must refer to an existing regular file')
  expect(line).not.toContain('Tool execution failed'); expect(line).not.toContain('Function ReadFile:')
  expect(line.endsWith('✗')).toBe(true)
})
