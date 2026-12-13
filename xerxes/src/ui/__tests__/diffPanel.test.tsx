// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { parseColor, type CapturedFrame, type CapturedLine } from '@opentui/core'
import { act } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { getPanelWidthDelta, resetPanelWidth } from '../app/panelSizeStore.js'
import { collectGitDiff, type GitDiffResult } from '../lib/gitDiff.js'
import { DiffPanelHotkey, DiffPanelOverlay, toRenderableColor } from '../opentui/diffPanel.js'
import { DEFAULT_THEME } from '../theme.js'
import { expectFrame, makeDiffFixtures, pressKey, pressKeys, type RenderScreen, settle, withScreen } from './support/overlayRenderHarness.js'

const { contextRows, multiFile: MULTI_FILE_DIFF, simple: DIFF_RESULT } = makeDiffFixtures()
const BASE_DIFF = DIFF_RESULT.kind === 'ok' ? DIFF_RESULT.diff : undefined!
const okDiff = (over: Partial<typeof BASE_DIFF>): GitDiffResult => ({ kind: 'ok', diff: { ...BASE_DIFF, ...over } })

let activeDiffResult: GitDiffResult = DIFF_RESULT
let selectedDiffResult: GitDiffResult | undefined
let expandedDiffResult: GitDiffResult | undefined

vi.mock('../lib/gitDiff.js', async importOriginal => ({
  ...(await importOriginal<typeof import('../lib/gitDiff.js')>()),
  collectGitDiff: vi.fn(async (opts: { path?: string; maxUntracked?: number }) =>
    opts.path && selectedDiffResult ? selectedDiffResult : (opts.maxUntracked ?? 50) > 50 && expandedDiffResult ? expandedDiffResult : activeDiffResult),
}))

afterEach(() => { resetPanelWidth(); activeDiffResult = DIFF_RESULT; selectedDiffResult = undefined; expandedDiffResult = undefined })

const settleLoad = async (screen: RenderScreen): Promise<void> => {
  await act(async () => { await (vi.mocked(collectGitDiff).mock.results.at(-1)?.value as unknown) })
  await settle(screen)
}

const withDiffOverlay = <T,>(
  fn: (screen: RenderScreen) => Promise<T>,
  { height = 32, onClose = () => {}, width = 120 }: { height?: number; onClose?: () => void; width?: number } = {},
) => withScreen(<DiffPanelOverlay onClose={onClose} t={DEFAULT_THEME} />, async ({ screen }) => { await settleLoad(screen); return fn(screen) }, { height, width })

describe('DiffPanelHotkey', () => {
  it.each([['toggles with F7', false, [true]], ['ignores F7 when disabled', true, []]] as const)('%s', async (_label, disabled, expected) => {
    const transitions: boolean[] = []
    await withScreen(
      <box><DiffPanelHotkey disabled={disabled} onToggle={open => transitions.push(open)} open={false} /><text>ready</text></box>,
      async ({ screen }) => { await pressKey(screen, 'F7'); expect(transitions).toEqual([...expected]) },
      { height: 4, width: 30 },
    )
  })
})

describe('DiffPanelOverlay', () => {
  it('loads additional new files and keeps a long index navigable', () => {
    const names = Array.from({ length: 65 }, (_, i) => `new-${i}.ts`)
    activeDiffResult = okDiff({ untracked: names.slice(0, 50), untrackedTruncated: true, truncated: true })
    expandedDiffResult = okDiff({ untracked: names, untrackedTruncated: false, truncated: true })
    selectedDiffResult = okDiff({ lines: [{ kind: 'file', text: 'new-64.ts' }, { kind: 'add', text: '+LAST_NEW_FILE', newLine: 1 }] })
    return withDiffOverlay(async screen => {
      expectFrame(screen, ['FILE INDEX · 51'])
      await pressKey(screen, 'm'); await settleLoad(screen)
      expectFrame(screen, ['FILE INDEX · 66'], ['Load more new files'])
      for (let i = 0; i < 65; i++) { act(() => screen.mockInput.pressKey(']')); await settleLoad(screen) }
      expectFrame(screen, ['LAST_NEW_FILE', 'new-63.ts', 'new-64.ts'])
    })
  })

  it('loads an omitted new file separately and returns from a failed preview', () => {
    activeDiffResult = okDiff({ truncated: true })
    selectedDiffResult = okDiff({ lines: [{ kind: 'file', text: 'draft.ts' }, { kind: 'add', text: '+NEW_FILE_CONTENT', newLine: 1 }] })
    return withDiffOverlay(async screen => {
      await pressKey(screen, ']'); await settleLoad(screen)
      expectFrame(screen, ['NEW_FILE_CONTENT'])
      selectedDiffResult = { kind: 'error', message: 'The new file was removed' }
      await pressKey(screen, 'r'); await settleLoad(screen)
      expectFrame(screen, ['The new file was removed'], ['NEW_FILE_CONTENT'])
      await pressKey(screen, 'BACKSPACE')
      expectFrame(screen, ['src/a.ts'], ['The new file was removed'])
    })
  })

  it('opens an untracked file section with keyboard navigation at desktop width', () => {
    activeDiffResult = okDiff({
      files: 2, insertions: 1, deletions: 0, untracked: ['new.ts'],
      lines: [{ kind: 'file', text: 'tracked.ts' }, ...contextRows(1, 100), { kind: 'file', text: 'new.ts' }, { kind: 'hunk', text: '@@ -0,0 +1 @@' }, { kind: 'add', text: '+visible untracked content', newLine: 1 }],
    })
    return withDiffOverlay(async screen => { await pressKey(screen, ']'); expectFrame(screen, ['visible untracked content']) }, { height: 65, width: 220 })
  })

  it('renders the diff rows and closes with F7', () => {
    let closed = 0
    return withDiffOverlay(async screen => {
      expectFrame(screen, ['Working changes', 'vs HEAD', '+1', '−1', '1 file', 'src/a.ts', 'OLD', 'NEW', 'UNTRACKED FILES'])
      await pressKey(screen, 'F7'); expect(closed).toBe(1)
    }, { height: 24, onClose: () => { closed++ }, width: 80 })
  })

  it('reveals long code with horizontal scrolling without clipping its contents', () => {
    activeDiffResult = okDiff({ lines: [{ kind: 'file', text: 'src/long.ts' }, { kind: 'add', newLine: 1, text: '+' + 'x'.repeat(110) + 'END_OF_CODE' }] })
    return withDiffOverlay(async screen => {
      expectFrame(screen, [], ['END_OF_CODE'])
      await pressKeys(screen, [{ arrow: 'right', repeat: 12 }]); expectFrame(screen, ['END_OF_CODE'])
      await pressKeys(screen, [{ arrow: 'left', repeat: 12 }]); expectFrame(screen, ['src/long.ts'])
    }, { height: 24, width: 80 })
  })

  it('resizes the shared panel width with Shift+Ctrl+Left/Right', () =>
    withDiffOverlay(async screen => {
      expect(getPanelWidthDelta()).toBe(0)
      await pressKeys(screen, [{ arrow: 'right', mods: { ctrl: true, shift: true } }]); expect(getPanelWidthDelta()).toBe(4)
      await pressKeys(screen, [{ arrow: 'left', mods: { ctrl: true, shift: true }, repeat: 2 }]); expect(getPanelWidthDelta()).toBe(-4)
    }, { height: 24, width: 80 }))
})

const rgb = (color: string): number[] => {
  const native = toRenderableColor(color)
  const ints = (typeof native === 'string' ? parseColor(native) : native).toInts()
  return [ints[0]!, ints[1]!, ints[2]!]
}
const chanEq = (a: number[], b: number[]) => a[0] === b[0] && a[1] === b[1] && a[2] === b[2]
const hasFg = (span: { fg: { toInts(): number[] } }, color: string) => chanEq(span.fg.toInts(), rgb(color))
const hasBg = (span: { bg: { toInts(): number[] } }, color: string) => chanEq(span.bg.toInts(), rgb(color))
const lineWith = (frame: CapturedFrame, needle: string): CapturedLine | undefined => frame.lines.find(l => l.spans.some(s => s.text.includes(needle)))
const lineText = (line: CapturedLine) => line.spans.map(s => s.text).join('')

describe('DiffPanel file index and word highlights (mockup 07)', () => {
  it('renders per-file +/− badge chips with word roles on diff tints', () => {
    activeDiffResult = MULTI_FILE_DIFF
    return withDiffOverlay(async screen => {
      expectFrame(screen, ['FILE INDEX · 3'])
      const caps = screen.captureSpans()
      const t = DEFAULT_THEME
      const middleware = lineWith(caps, 'middleware.ts')
      expect(middleware).toBeDefined()
      expect(lineText(middleware!)).toMatch(/\+1/)
      expect(lineText(middleware!)).toMatch(/−1/)
      expect(middleware!.spans.some(s => hasFg(s, t.ds.done))).toBe(true)
      expect(middleware!.spans.some(s => hasFg(s, t.ds.failed))).toBe(true)

      const testFile = lineWith(caps, 'auth.test.ts')
      expect(testFile).toBeDefined()
      expect(lineText(testFile!)).toMatch(/\+1/)
      expect(lineText(testFile!)).not.toMatch(/−\d/)

      const allSpans = caps.lines.flatMap(l => l.spans)
      expect(allSpans.filter(s => /^\s*\+1\s*$/.test(s.text) && hasFg(s, t.ds.done))).toHaveLength(3)
      expect(allSpans.filter(s => /[-−]\s*0$/.test(s.text.trim()))).toHaveLength(0)
    }, { height: 40 })
  })

  it('highlights exactly the changed words within paired del/add lines', () => {
    activeDiffResult = MULTI_FILE_DIFF
    return withDiffOverlay(async screen => {
      const caps = screen.captureSpans()
      const t = DEFAULT_THEME
      const addLine = lineWith(caps, 'parseTokenHeader')!
      expect(addLine).toBeDefined()
      const addWord = addLine.spans.find(s => s.text.includes('parseTokenHeader'))!
      expect(addWord).toBeDefined()
      expect(hasFg(addWord, t.color.diffAddedWord)).toBe(true)
      expect(hasBg(addWord, t.color.diffAddedWordBg)).toBe(true)

      const keptAdd = addLine.spans.find(s => s.text.includes('const token ='))!
      expect(keptAdd).toBeDefined()
      expect(hasFg(keptAdd, t.ds.prose)).toBe(true)
      expect(hasBg(keptAdd, t.color.diffAddedWordBg)).toBe(false)

      const delLine = lineWith(caps, 'raw.split')!
      expect(delLine).toBeDefined()
      const delWord = delLine.spans.find(s => s.text.includes('raw.split'))!
      expect(delWord).toBeDefined()
      expect(hasFg(delWord, t.color.diffRemovedWord)).toBe(true)
      expect(hasBg(delWord, t.color.diffRemovedWordBg)).toBe(true)

      const docsDelLine = caps.lines.find(l => /−\s*old docs/.test(lineText(l)))!
      expect(docsDelLine).toBeDefined()
      const docsWord = docsDelLine.spans.find(s => s.text === 'old')!
      expect(docsWord).toBeDefined()
      expect(hasFg(docsWord, t.color.diffRemovedWord) && hasBg(docsWord, t.color.diffRemovedWordBg)).toBe(true)

      const hunkLine = lineWith(caps, '@@ -1,2')!
      expect(hunkLine).toBeDefined()
      expect(hunkLine.spans.some(s => hasFg(s, t.color.diffHunk))).toBe(true)
    }, { height: 40 })
  })

  it('follows the viewport with the selection while [ ] jumps stay authoritative', () => {
    activeDiffResult = MULTI_FILE_DIFF
    return withDiffOverlay(async screen => {
      const selected = () => {
        const caps = screen.captureSpans()
        return Object.fromEntries(['middleware.ts', 'auth.test.ts', 'guide.md'].map(base => [
          base,
          caps.lines.some(r => r.spans.some(s => s.text.trim() === '>' && hasFg(s, DEFAULT_THEME.color.accent)) && r.spans.some(s => s.text.trim() === base)),
        ]))
      }
      expect(selected()).toEqual({ 'auth.test.ts': false, 'guide.md': false, 'middleware.ts': true })
      await pressKeys(screen, [{ arrow: 'down', repeat: 23 }])
      expect(selected()).toEqual({ 'auth.test.ts': false, 'guide.md': true, 'middleware.ts': false })
      await pressKey(screen, 'HOME'); expect(selected()['middleware.ts']).toBe(true)
      await pressKey(screen, ']'); expect(selected()['auth.test.ts']).toBe(true)
      await pressKey(screen, '['); expect(selected()['middleware.ts']).toBe(true)
    }, { height: 30 })
  })

  it('keeps the followed file in view when loading more new files remounts the index', () => {
    const lines = Array.from({ length: 40 }, (_, i) => [{ kind: 'file' as const, text: `src/mod-${i}.ts` }, { kind: 'add' as const, newLine: 1, text: `+row ${i}` }]).flat()
    activeDiffResult = okDiff({ deletions: 0, files: 40, insertions: 40, lines, untracked: ['new-0.ts'], untrackedTruncated: true })
    expandedDiffResult = okDiff({ deletions: 0, files: 40, insertions: 40, lines, untracked: ['new-0.ts', 'new-1.ts'], untrackedTruncated: false })
    return withDiffOverlay(async screen => {
      const selectedIndexRow = () => {
        const line = screen.captureSpans().lines.find(r => r.spans.some(s => s.text.trim() === '>' && hasFg(s, DEFAULT_THEME.color.accent)))
        return line && lineText(line).match(/mod-\d+\.ts/)?.[0]
      }
      await pressKey(screen, 'END')
      const followed = selectedIndexRow()
      expect(followed).toMatch(/mod-(1[5-9]|[23]\d)\.ts/)
      await pressKey(screen, 'm'); await settleLoad(screen)
      expectFrame(screen, ['FILE INDEX · 42'])
      expect(selectedIndexRow()).toBe(followed)
    }, { height: 40 })
  })
})
