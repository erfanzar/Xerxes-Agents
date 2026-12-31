// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createElement, type ReactElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { ActionDialog } from '../src/desktop/renderer/ActionDialog.js'
import { CONVERSATION_COLUMN_WIDTH, FailedCard, FilesChangedCard, QuestionCard, Shell, THREAD_DETAILS_MIN_GUTTER, TaskModal, isDetailsInlineEligible, pruneRailTabsForContext, withoutActiveQuestionTool } from '../src/desktop/renderer/App.js'
import { AppUpdatePrompt } from '../src/desktop/renderer/AppUpdatePrompt.js'
import { RASTER_BRAND_MIN_SIZE, RuntimeBrandIcon, XerxesLogoMark } from '../src/desktop/renderer/BrandMark.js'
import { isAntigravityAcpSession } from '../src/desktop/renderer/GitPanel.js'
import { Markdown, clearMarkdownCache, hasOpenStreamingBlock, splitTableRow } from '../src/desktop/renderer/markdown.js'
import { Store, appUpdateView, type Snapshot } from '../src/desktop/renderer/store.js'
import { T3ModelPicker } from '../src/desktop/renderer/T3ModelPicker.js'
import { T3Sidebar, clampSidebarPopoverPosition } from '../src/desktop/renderer/T3Sidebar.js'
import { ThreadDetailsCard } from '../src/desktop/renderer/ThreadDetailsCard.js'
import { parseThreadInboxState } from '../src/desktop/renderer/threadInbox.js'
import { REPIN_BOTTOM_THRESHOLD_PX, captureHistoryScrollAnchor, nextTranscriptFollowState, restoreHistoryScrollAnchor } from '../src/desktop/renderer/transcriptScroll.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const RENDERER_DIR = join(import.meta.dir, '../src/desktop/renderer')
const readR = (f: string): string => readFileSync(join(RENDERER_DIR, f), 'utf8')
const render = (el: ReactElement): string => renderToStaticMarkup(el)
const noop = (): void => {}
const holder = globalThis as { document?: unknown; window?: unknown }
const origDocument = holder.document, origWindow = holder.window

const stampStyle = (style: string | null): void => { holder.document = { documentElement: { dataset: {}, getAttribute: (n: string) => (n === 'data-style' ? style : null) } } }

const makeSnapshot = (overrides: Partial<Snapshot> = {}): Snapshot => ({
  ...new Store().getSnapshot(),
  connection: 'online', noWorkspace: false, cwd: '/workspace/Xerxes-Agents', branch: 'main', model: 'claude-sonnet-4-6',
  models: [{ id: 'claude-sonnet-4-6', label: 'Claude Sonnet 4.6', provider: 'Anthropic' }, { id: 'claude-opus-4-6', label: 'Claude Opus 4.6', provider: 'Anthropic' }],
  currentId: 'sess-1', currentTitle: 'Fix desktop shell UX', sessionKey: 'key-1', permissionMode: 'auto', ...overrides,
})

afterEach(() => { holder.document = origDocument; holder.window = origWindow; clearMarkdownCache() })

describe('Fix 1: GlobalKeys, Store.toggleSideQuestion & TaskModal', () => {
  test('Store.toggleSideQuestion opens and closes side question cleanly', () => {
    const s = new Store()
    expect(s.getSnapshot().sideQuestionOpen).toBeFalsy()
    s.toggleSideQuestion()
    expect(s.getSnapshot().sideQuestionOpen).toBe(true)
    const rev1 = s.getSnapshot().sideQuestionOpenRevision ?? 0
    expect(rev1).toBeGreaterThan(0)
    s.toggleSideQuestion()
    expect(s.getSnapshot().sideQuestionOpen).toBe(false)
    s.toggleSideQuestion()
    expect(s.getSnapshot().sideQuestionOpen).toBe(true)
    expect(s.getSnapshot().sideQuestionOpenRevision).toBe(rev1 + 1)
  })

  test('TaskModal renders btn--solid CTA, icon instead of raw Unicode square, accessible labels, and backdrop/Escape handlers', () => {
    const html = render(createElement(TaskModal, { snap: makeSnapshot({ taskModalOpen: true }) }))
    expectMarkupContainsAll(html, ['class="btn btn--solid"', 'Start task', 'for="task-objective"', 'id="task-objective"', 'for="task-model"', 'id="task-model"'])
    expect(html).not.toContain('▣')
    const appSrc = readR('App.tsx')
    expectMarkupContainsAll(appSrc.slice(appSrc.indexOf('function TaskModal('), appSrc.indexOf('function copyText(')), ['handleDialogEscape(event, () => store.closeTaskModal()', 'event.target === event.currentTarget && !starting'])
    expectMarkupContainsAll(appSrc.slice(appSrc.indexOf('function GlobalKeys(')), ['store.toggleSideQuestion()', '[role="dialog"][aria-modal="true"]', 'if (store.getSnapshot().settingsOpen) store.closeSettings()'])
  })
})

describe('Fix 2: Sidebar Popovers Portaled & Viewport-Clamped', () => {
  test('clampSidebarPopoverPosition prevents -31px left clip at default 270px sidebar width and flips snooze menus upward at viewport bottom', () => {
    const scopePos = clampSidebarPopoverPosition({ anchor: { left: 171, right: 199, top: 56, bottom: 84 }, popup: { width: 230, height: 240 }, viewport: { width: 1440, height: 900 }, align: 'right' })
    expect(scopePos.left).toBe(8)
    expect(scopePos.top).toBe(90)
    const snoozePos = clampSidebarPopoverPosition({ anchor: { left: 210, right: 232, top: 740, bottom: 762 }, popup: { width: 186, height: 170 }, viewport: { width: 1440, height: 800 }, align: 'right' })
    expect(snoozePos.left).toBe(46)
    expect(snoozePos.top).toBe(740 - 170 - 6)
  })

  test('T3Sidebar portals .t3-scope-pop, .t3-add-pop, and .t3-snooze-menu through PickerLayer', () => {
    const src = readR('T3Sidebar.tsx')
    expect(src).toContain("import { PickerLayer } from './Overlays.js'")
    expect(src).toMatch(/<PickerLayer>\s*<div ref=\{scopePopRef\} className="t3-scope-pop"/)
    expect(src).toMatch(/<PickerLayer>\s*<div ref=\{addProjectPopRef\} className="t3-add-pop"/)
    expect(src).toMatch(/<PickerLayer>\s*<div ref=\{snoozeRef\} className="t3-snooze-menu"/)
  })
})

describe('Fix 3: T3ModelPicker snap.pickerOpen sync, keyboard navigation & safe rail browsing', () => {
  test('opens when snap.pickerOpen is true and renders combobox ARIA + keyboard focus attributes', () => {
    expectMarkupContainsAll(render(createElement(T3ModelPicker, { snap: makeSnapshot({ pickerOpen: true }) })), ['data-t3-model-picker="true"', 'role="combobox"', 'aria-activedescendant=', 'data-option-index="0"', 'is-focused'])
  })

  test('calls store.closePicker() on close, binds ArrowDown/ArrowUp/Enter, and never mutates live ACP runtime on rail clicks', () => {
    const src = readR('T3ModelPicker.tsx')
    expectMarkupContainsAll(src, ['store.closePicker()', "event.key === 'ArrowDown'", "event.key === 'ArrowUp'", "event.key === 'Enter'"])
    const railFn = src.slice(src.indexOf('const selectRailProvider ='), src.indexOf('const activeCursor ='))
    expect(railFn.length).toBeGreaterThan(20)
    expect(railFn).not.toContain('disconnectAcpAgent')
    expect(railFn).not.toContain('connectAcpAgent')
  })
})

describe('Fix 4: Topbar Breadcrumb double-click rename & dedicated actions trigger', () => {
  test('separates double-clickable thread title from Thread actions menu button', () => {
    stampStyle('vibes')
    const html = render(createElement(Shell, { snap: makeSnapshot() }))
    expectMarkupContainsAll(html, ['title="Double-click to rename thread"', 'aria-label="Thread actions"', 't3-breadcrumb__actions'])
    expect(html).not.toContain('Double-click to rename · Click for thread actions')
  })
})

describe('Fix 5: Markdown streaming fences/math, <ol>, and pipe-in-backticks tables', () => {
  const caret = createElement('span', { className: 'caret' })
  test('hasOpenStreamingBlock tracks unclosed code fences and display math blocks', () => {
    for (const [lines, open] of [
      [['intro', '```ts', 'const x = 1'], true], [['intro', '```ts', 'const x = 1', '```', 'after'], false],
      [['~~~py', 'def f():'], true], [['````md', '```ts', 'code', '```', 'still inside'], true],
      [['$$', '\\int_0^1 x dx'], true], [['$$', '\\int_0^1 x dx', '$$', 'done'], false],
      [['\\[', 'a^2 + b^2 = c^2'], true], [['$$x^2$$', 'plain text'], false],
    ] as const) expect(hasOpenStreamingBlock(lines)).toBe(open)
  })

  test('streaming unclosed fenced code and display math never collapse into a single-line <p>', () => {
    const codeHtml = render(createElement(Markdown, { text: 'Example:\n\n```ts\nfunction sum(a: number, b: number) {\n  return a + b', tail: caret }))
    expectMarkupContainsAll(codeHtml, ['class="md__code"', 'function'])
    expect(codeHtml).not.toContain('<p>function sum')
    const mathHtml = render(createElement(Markdown, { text: 'Formula:\n\n$$\nE = mc^2\n+ p^2', tail: caret }))
    expect(mathHtml).toContain('class="md__mathblock"')
    expect(mathHtml).not.toContain('<p>$$')
  })

  test('ordered lists emit <ol> with start attribute when != 1 and separate from <ul>', () => {
    expectMarkupContainsAll(render(createElement(Markdown, { text: '1. First\n2. Second\n\n3. Third\n4. Fourth\n- Bullet' })), [
      '<ol><li><span class="md__item">First</span></li><li><span class="md__item">Second</span></li></ol>',
      '<ol start="3"><li><span class="md__item">Third</span></li><li><span class="md__item">Fourth</span></li></ol>',
      '<ul><li><span class="md__item">Bullet</span></li></ul>',
    ])
  })

  test('splitTableRow preserves pipes inside backticks and escaped pipes', () => {
    expect(splitTableRow('| Type | Fallback |')).toEqual(['Type', 'Fallback'])
    expect(splitTableRow('| `string | number` | `a \\| b` |')).toEqual(['`string | number`', '`a | b`'])
    expect(splitTableRow('| foo \\| bar | baz |')).toEqual(['foo | bar', 'baz'])
    expectMarkupContainsAll(render(createElement(Markdown, { text: '| Type | Notes |\n| --- | --- |\n| `string | number` | union \\| pipe |' })), ['<td><code>string | number</code></td>', '<td>union | pipe</td>'])
  })
})

describe('Fix 6: QuestionCard ⌘↵ submission and valid ARIA', () => {
  test('the answer controls replace only their own live tool and keep other activity accessible', () => {
    const call = (id: string, state: 'working' | 'done') => ({ id, name: 'AskUserQuestionTool', state, verb: 'Ask', arg: '', dur: '', input: '', output: '' })
    const group = { kind: 'tools' as const, id: 8, running: true, items: [call('done', 'done'), call('ask', 'working')] }
    const original = [group]
    expect(withoutActiveQuestionTool(original, 'ask')).toEqual([{ ...group, running: false, items: [group.items[0]] }])
    expect(withoutActiveQuestionTool(original, 'done')).toBe(original)
    expect(withoutActiveQuestionTool(original, undefined)).toBe(original)
    expect(withoutActiveQuestionTool([{ ...group, items: [call('ask', 'working')] }], 'ask')).toHaveLength(0)
    expect(original[0]?.items).toHaveLength(2)
  })
  test('workspace views use the original thread request and plan shortcuts stay inside it', () => {
    const source = readR('App.tsx')
    expect(source).not.toContain('decision-dock')
    expect(source).toContain('onClick={reviewRequest}>Review request')
    expect(source).toContain('aria-label="Plan review" onKeyDown={onKey}')
  })
  test('a failed lookup offers retry and no answer shortcuts', () => {
    stampStyle('vibes')
    const html = render(createElement(QuestionCard, { plan: null, question: { requestId: 'native', toolCallId: 'tool', replyState: 'unavailable', replyError: 'Answer not sent', canDelegate: true, items: [{ id: 'answer', question: 'Ready to start?', options: ['Go now', 'Not now'], allowFreeform: true }] } }))
    expectMarkupContainsAll(html, ['Try again', 'Ready to start?', 'Answer not sent', 'role="alert"'])
    for (const action of ['Send answer', 'Ask Superagent', 'decision-edge', 'Go now', 'Skip']) expect(html).not.toContain(action)
  })
  test('a locked question offers recovery without a retry loop, immediate stop or answer controls', () => {
    stampStyle('vibes')
    const card = (replyState: 'locked' | 'stopping' | 'checking') => render(createElement(QuestionCard, { plan: null, question: {
      requestId: 'native', toolCallId: 'tool', replyState, items: [{ id: 'answer', question: 'Ready to start?', options: ['Go now'], allowFreeform: true }],
    } }))
    const html = card('locked')
    expectMarkupContainsAll(html, ['Ready to start?', 'original connection', 'Recover turn…'])
    for (const action of ['Check access', 'Try again', 'Stop only', 'Stop and ask again', 'Send answer', 'Go now', 'Skip']) expect(html).not.toContain(action)
    for (const state of ['checking', 'stopping'] as const) {
      expect(card(state)).toContain('role="status"')
      expect(card(state)).not.toContain('<button')
    }
  })
  test('the short choice layout has one prompt, a custom answer and an explicit submit', () => {
    stampStyle('vibes')
    const card = (options: string[]) => render(createElement(QuestionCard, { plan: null, question: { requestId: 'native', items: [{ id: 'answer', question: 'Ready to start?', options, allowFreeform: true }] } }))
    const html = card(['Go now', 'Not now'])
    expectMarkupContainsAll(html, ['data-compact="true"', 'Write your own answer…', 'Send answer', 'disabled=""'])
    expect(html.match(/class="decision-edge"/g)).toHaveLength(1)
    expect(html.match(/aria-checked="false"/g)).toHaveLength(3)
    expect(html).not.toContain('Needs your input')
    expect(card(['First — A detailed explanation', 'Second'])).not.toContain('data-compact="true"')
  })
  test('renders sibling radio/checkbox toggle button beside freeform input (no <input> inside <label role="radio">)', () => {
    stampStyle('vibes')
    const html = render(createElement(QuestionCard, { plan: null, question: { requestId: 'q-1', items: [{ id: 'approach', question: 'Which approach should we take?', options: ['Option A — Fast', 'Option B — Thorough'], allowFreeform: true, placeholder: 'Describe another approach' }] } }))
    expect(html).not.toContain('<label class="vq__opt vq__opt--other"')
    expectMarkupContainsAll(html, ['class="vq__other-toggle"', 'aria-label="Other answer"', 'class="vq__other-input"', '<textarea'])
    const appSrc = readR('App.tsx')
    expectMarkupContainsAll(appSrc.slice(appSrc.indexOf('export function QuestionCard('), appSrc.indexOf('function PlanReviewCard(')), ['handleCardKeyDown', 'if (modEnter)'])

    const multiQuestion = {
      requestId: 'q-multi',
      items: [
        { id: 'q1', question: 'Which commit should be exported?', options: ['(Recommended) Current main — clean mirror', 'Exact commit'], allowFreeform: true },
        { id: 'q2', question: 'How should we handle Ray?', options: ['Stop Ray', 'Leave running'], allowFreeform: true },
      ],
    }
    const step1Html = render(createElement(QuestionCard, { plan: null, question: multiQuestion }))
    expectMarkupContainsAll(step1Html, ['Question 1 of 2', 'Which commit should be exported?', 'class="vq__rec">Recommended<', 'class="vq__step is-current"', '0 of 2 answered', '>Next<'])
    expect(step1Html).not.toContain('Stop Ray')
    expect(step1Html.match(/class="vq__other-input"/g)).toHaveLength(1)

    const step2Html = render(createElement(QuestionCard, { plan: null, question: multiQuestion, initialIndex: 1 }))
    expectMarkupContainsAll(step2Html, ['Question 2 of 2', 'How should we handle Ray?', '>Back<', 'Submit'])
    expect(step2Html).not.toContain('Current main')
    expectMarkupContainsAll(readR('vibes.css'), ['.vq__stepper{', '.vq__other-input{flex:1 1 auto;width:100%;min-width:0;'])
  })
})

describe('Fix 7: Stale filesExpanded & railTabs pruning across context changes', () => {
  test('pruneRailTabsForContext prunes files:* on cwd change and docs:* on session change', () => {
    const tabs = [{ panel: 'terminal' as const }, { panel: 'files' as const, item: 'src/a.ts', title: 'a.ts' }, { panel: 'docs' as const, item: 'art-1', title: 'Spec' }]
    const onCwd = pruneRailTabsForContext(tabs, 'files:src/a.ts', { cwdChanged: true, sessionChanged: false })
    expect(onCwd.tabs.map(t => (t.item ? `${t.panel}:${t.item}` : t.panel))).toEqual(['terminal', 'docs:art-1'])
    expect(onCwd.activeKey).toBe('docs:art-1')
    const onSession = pruneRailTabsForContext(tabs, 'docs:art-1', { cwdChanged: false, sessionChanged: true })
    expect(onSession.tabs.map(t => (t.item ? `${t.panel}:${t.item}` : t.panel))).toEqual(['terminal', 'files:src/a.ts'])
    expect(onSession.activeKey).toBe('files:src/a.ts')
    const onlyScoped = pruneRailTabsForContext([{ panel: 'files', item: 'src/a.ts' }], 'files:src/a.ts', { cwdChanged: true, sessionChanged: false })
    expect(onlyScoped.tabs).toEqual([])
    expect(onlyScoped.activeKey).toBeNull()
  })
})

describe('Fix 8: ThreadDetailsCard overlap math, agent gating & T3Icon standardization', () => {
  test('a restored active chat has a direct details toggle beside the view links once the work sheet is closed', () => {
    const snap = makeSnapshot({ turnActive: true, blocks: [{ kind: 'user', text: 'Continue', id: 1 }] })
    // A wide window opens the work sheet beside an active thread, so the floating card stays away.
    stampStyle('vibes')
    holder.window = { innerWidth: 1440, localStorage: { getItem: () => null } }
    const wide = render(createElement(Shell, { snap }))
    expectMarkupContainsAll(wide, ['data-desk-bar="true"', 'class="desktop-rail', '>Changes<', 'aria-label="Resize conversation"'])
    expect(wide).not.toContain('data-thread-details-')
    for (const style of ['vibes', 'neo']) {
      stampStyle(style)
      for (const [innerWidth, visible] of [[700, false], [820, false]] as const) {
        holder.window = { innerWidth, localStorage: { getItem: (key: string) => key === 'xerxes.desktop.layout.v1' ? '{"sidebarWidth":316}' : null } }
        const html = render(createElement(Shell, { snap }))
        expectMarkupContainsAll(html, ['aria-label="Toggle thread details"', `data-thread-details-toggle="true" aria-pressed="${visible}"`, 'aria-label="Open a view"'])
        expect(html.includes('data-thread-details-mode="inline"')).toBe(visible)
        expect(html).not.toContain('data-right-panel-launcher="true"')
      }
      holder.document = { documentElement: { dataset: { host: 'vscode' }, getAttribute: (key: string) => key === 'data-style' ? style : null } }
      expect(render(createElement(Shell, { snap }))).not.toContain('data-thread-details-')
    }
  })

  test('isDetailsInlineEligible requires sidebarWidth + 728 + 2*276 and rejects agentOpen', () => {
    const base = { vibesStyle: true, isVscode: false, noWorkspace: false, railOpen: false, railLauncherOpen: false, agentOpen: false, focused: false, sidebarWidth: 270 }
    expect(270 + CONVERSATION_COLUMN_WIDTH + 2 * THREAD_DETAILS_MIN_GUTTER).toBe(1550)
    for (const [patch, ok] of [[{ windowWidth: 1220 }, false], [{ windowWidth: 1440 }, false], [{ windowWidth: 1518 }, false], [{ windowWidth: 1550 }, true], [{ focused: true, windowWidth: 1280 }, true], [{ windowWidth: 1800, agentOpen: true }, false]] as const) {
      expect(isDetailsInlineEligible({ ...base, ...patch })).toBe(ok)
    }
  })

  test('ThreadDetailsCard uses strictly T3Icon with zero Phosphor Icon imports', () => {
    const src = readR('ThreadDetailsCard.tsx')
    expect(src).not.toContain("from './Icon.js'")
    expect(src).not.toContain('<Icon ')
    const html = render(createElement(ThreadDetailsCard, { snap: makeSnapshot({ swarm: { active: true, session_id: 's1', title: 'S', board: 'local', open_board: '', head: 1, overview: null, channels: [], members: [] }, todos: [{ id: '1', content: 'Verify', status: 'completed' }] }), mode: 'popover', onClose: noop, onNavigate: noop, onOpenTerminal: noop }))
    expect(html).toContain('t3-icon')
    expect(html).not.toContain('app-icon')
    const [immIdx, artIdx, termIdx, actIdx] = ['>Immortals<', '>Artifacts<', '>Terminal<', '>Activity<'].map(s => html.indexOf(s))
    expect(immIdx!).toBeGreaterThan(-1)
    expect(artIdx!).toBeGreaterThan(immIdx!)
    expect(termIdx!).toBeGreaterThan(artIdx!)
    expect(actIdx!).toBeGreaterThan(termIdx!)
  })
})

describe('Fix 9: Transcript Scroll anchoring, deduplication & trackpad disengagement', () => {
  test('captureHistoryScrollAnchor + restoreHistoryScrollAnchor preserve reading offset across prepends', () => {
    let anchorTop = 140
    const anchorNode = { dataset: { historyAnchor: 'blk-42' }, getBoundingClientRect: () => ({ top: anchorTop, bottom: anchorTop + 40 }) }
    const container = { scrollTop: 80, scrollHeight: 1200, getBoundingClientRect: () => ({ top: 100, bottom: 700 }), querySelectorAll: () => [anchorNode] as unknown as NodeListOf<HTMLElement> }
    const snap = captureHistoryScrollAnchor(container)
    expect(snap.anchorId).toBe('blk-42')
    expect(snap.anchorOffset).toBe(40)
    anchorTop = 1740; container.scrollHeight = 2800
    expect(restoreHistoryScrollAnchor(container, snap)).toBe(1680)
  })

  test('nextTranscriptFollowState unpins on 1px upward scroll and keeps repin threshold at 24px', () => {
    expect(REPIN_BOTTOM_THRESHOLD_PX).toBe(24)
    expect(nextTranscriptFollowState({ wasFollowing: true, prevScrollTop: 1000, scrollTop: 999, clientHeight: 600, scrollHeight: 1600, lastFollowTop: 1000 }).following).toBe(false)
    expect(nextTranscriptFollowState({ wasFollowing: true, prevScrollTop: 519, scrollTop: 518.5, clientHeight: 696, scrollHeight: 1215, lastFollowTop: 519 }).following).toBe(true)
    expect(readR('App.tsx')).toContain('automatic: !snap.historyError && hiddenGroupCount === 0')
    expect(readR('transcriptScroll.ts')).toContain('pendingPromise.current')
  })
})

describe('Fix 10: ActionDialog, OutputViewer, FindBar, AppUpdatePrompt, SessionMenu & Brand Cohesion', () => {
  test('ActionDialog portals inside .atelier and uses btn--solid primary CTA', () => {
    const html = render(createElement(ActionDialog, { title: 'Confirm action', confirmLabel: 'Proceed', onConfirm: noop, onCancel: noop, children: createElement('p', null, 'Details') }))
    expectMarkupContainsAll(html, ['class="atelier action-dialog-layer"', 'class="btn btn--solid"'])
    expect(html).not.toContain('btn-primary')
  })

  test('OutputViewer uses copyToClipboard with timer cleanup; FindBar collapses selection on query change', () => {
    expectMarkupContainsAll(readR('OutputViewer.tsx'), ["from './CopyButton.js'", 'copyToClipboard(text)', 'clearTimeout(copyTimer.current)'])
    expectMarkupContainsAll(readR('FindBar.tsx'), ['window.getSelection()?.removeAllRanges()', 'lastQuery.current'])
  })

  test('AppUpdatePrompt guards missing total bytes and registers window Escape listener', () => {
    const unknownTotal = render(createElement(AppUpdatePrompt, { update: appUpdateView({ phase: 'downloading', release: { version: '0.9.0' } }) }))
    expect(unknownTotal).toContain('Downloading…')
    expect(unknownTotal).not.toContain('( of )')
    const partialOnly = render(createElement(AppUpdatePrompt, { update: appUpdateView({ phase: 'downloading', received: 12_582_912, release: { version: '0.9.0' } }) }))
    expect(partialOnly).toContain('Downloading… 12 MB')
    expect(partialOnly).not.toContain(' of ')
    expect(readR('AppUpdatePrompt.tsx')).toContain("window.addEventListener('keydown', onWindowKeyDown)")
  })

  test('SessionMenu clamps viewport height when Delete confirmation expands', () => {
    const appSrc = readR('App.tsx')
    expectMarkupContainsAll(appSrc.slice(appSrc.indexOf('function SessionMenu('), appSrc.indexOf('// ── Statusline')), ['confirmingDelete, menu?.pending, menu?.error', 'new ResizeObserver(place)'])
  })

  test('Brand cohesion: the thread list has a plain title and micro brand icons render crisp vector glyphs instead of smudged PNGs', () => {
    const sidebarHtml = render(createElement(T3Sidebar, {
      snap: makeSnapshot(), page: null, sections: [], allRows: [], filter: '', setFilter: noop, inbox: parseThreadInboxState(null),
      undo: null, onUndo: noop, onDismissUndo: noop, onSetViewMode: noop, onToggleProjectScope: noop, onClearProjectScope: noop,
      onTogglePin: noop, onSnooze: noop, onToggleShelf: noop, canGoBack: false, canGoForward: false, onGoBack: noop, onGoForward: noop, onOpen: noop,
      sidebarToggle: createElement('button', { type: 'button' }, 'Toggle'), runtimeStatus: createElement('span', null, 'Connected'),
    }))
    expect(sidebarHtml).toContain('<h2 class="t3-side__title">Threads</h2>')
    expect(sidebarHtml).not.toContain('Xerxes Code')
    expect(RASTER_BRAND_MIN_SIZE).toBe(0)
    const microIcon = render(createElement(RuntimeBrandIcon, { provider: 'xerxes', size: 13 }))
    expect(microIcon).toContain('./logo-128.png')
    expect(microIcon).not.toContain('<svg')
    expect(render(createElement(RuntimeBrandIcon, { provider: 'xerxes', size: 18 }))).toContain('./logo-128.png')
    expectMarkupContainsAll(render(createElement(XerxesLogoMark, { size: 64 })), ['./logo-128.png', 'decoding="async"'])

    holder.document = { documentElement: { dataset: { host: 'vscode' }, getAttribute: (n: string) => (n === 'data-host' ? 'vscode' : n === 'data-style' ? 'vibes' : null) } }
    const vscodeLogo = render(createElement(XerxesLogoMark, { size: 44 }))
    expect(vscodeLogo).toContain('./logo-128.png')
    expect(vscodeLogo).not.toContain('<svg')
    const vscodeWelcome = render(createElement(Shell, { snap: makeSnapshot({ blocks: [] }) }))
    expectMarkupContainsAll(vscodeWelcome, ['What should Xerxes do', './logo-128.png'])
    expect(vscodeWelcome).not.toContain('data-emblem="xerxes-mark"')
  })
})

describe('Fix 11: Production audit UI/UX regressions (ACP saved state, FilesChangedCard, FailedCard, Reveal)', () => {
  test('isAntigravityAcpSession recognizes disconnected savedAcpBinding and T3ModelPicker displays saved ACP model', () => {
    const snap = makeSnapshot({ model: 'claude-opus-4-6', acpBinding: null, savedAcpBinding: { session_id: 's-agy', agent_id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp', cwd: '/workspace/Xerxes-Agents', connected: false, current_model: 'gemini-3-pro', current_model_name: 'Gemini 3 Pro' } })
    expect(isAntigravityAcpSession(snap)).toBe(true)
    stampStyle('vibes')
    const pickerHtml = render(createElement(T3ModelPicker, { snap }))
    expect(pickerHtml).toContain('Gemini 3 Pro')
    expect(pickerHtml).not.toContain('claude-opus')
  })

  test('FilesChangedCard renders files edited across multiple turns on earlier turn checkpoints', () => {
    stampStyle('vibes')
    expectMarkupContainsAll(render(createElement(FilesChangedCard, { group: [{ kind: 'checkpoint', id: 10, turn: 1, adds: 4, dels: 1 }], changes: [{ path: '/workspace/Xerxes-Agents/src/app.ts', adds: 9, dels: 2, isNew: false, hunks: [], turn: 2, turns: [1, 2] }], cwd: '/workspace/Xerxes-Agents' })), ['Files changed in turn 1', '1 changed file', '>src<'])
  })

  test('FailedCard keeps Retry enabled even when failed.lastUser is empty', () => {
    const html = render(createElement(FailedCard, { failed: { error: 'ACP exited unexpectedly', turn: 3, lastUser: '' } }))
    expect(html).toContain('Retry')
    expect(html).not.toContain('disabled=""')
  })
})
