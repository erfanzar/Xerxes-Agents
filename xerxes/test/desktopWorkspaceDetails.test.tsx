// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { renderToStaticMarkup as render } from 'react-dom/server'

import { Deliveries } from '../src/desktop/renderer/Deliveries.js'
import { PluginSetup, SnapshotConfirmation, readFilePreview } from '../src/desktop/renderer/DesktopPanels.js'
import { RunHistory } from '../src/desktop/renderer/RunHistory.js'
import { SideQuestionView } from '../src/desktop/renderer/SideQuestion.js'
import { store } from '../src/desktop/renderer/store.js'
import { SwarmBoard } from '../src/desktop/renderer/SwarmBoard.js'
import { UnifiedRuns } from '../src/desktop/renderer/UnifiedRuns.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const snap = store.getSnapshot(), ignore = () => {}

test('the first history load allows exit and hides unavailable paging', () => {
  const html = render(<UnifiedRuns snap={snap} close={ignore} />)
  expectMarkupContainsAll(html, ['Loading run history', 'id="workspace-page-description"', 'Back to schedules'])
  expect(html.split('</button>').find(p => p.includes('Back to schedules'))).not.toContain('disabled')
  expect(html).not.toContain('Older runs'); expect(html).not.toContain('No runs yet')
  const delivery = render(<Deliveries snap={snap} scheduleId="sample" close={ignore} />)
  expect(delivery).toContain('Loading deliveries'); expect(delivery).not.toContain('No deliveries recorded')
})

test('an expanded schedule can be closed or refreshed without dropping its output', () => {
  const first = { id: 'a', startedAt: 500, state: 'succeeded' }
  const html = render(<RunHistory page={{ job: { prompt: 'Morning report' }, runs: [first], hasMore: false }} result={{ ...first, output: 'Daily report' }} busy={false} onClose={ignore} onCollapse={ignore} onInspect={ignore} onMore={ignore} />)
  expectMarkupContainsAll(html, ['Daily report', 'Morning report', 'Hide result', 'Refresh result', 'aria-expanded="true"'])
  expect(html).not.toContain('Load earlier runs')
})

test('the module picker fills a separate install form and remains optional on remote hosts', () => {
  const props = { path: '', busy: false, offline: false, setPath: ignore, create: ignore, install: ignore }
  const html = render(<PluginSetup {...props} browse={ignore} />)
  expectMarkupContainsAll(html, ['Browse…', 'Open Creator mode'])
  expect(html).toMatch(/type="submit"[^>]*disabled/)
  const remote = render(<PluginSetup {...props} path="/workspace/tool.ts" />)
  expect(remote).not.toContain('Browse…'); expect(remote).not.toMatch(/type="submit"[^>]*disabled/)
})

test('confirmation identifies a removal and rejects incomplete or mismatched previews', () => {
  const result = { snapshot_id: 's1', revision: 'a'.repeat(64), action: 'remove', diff: '-old' }
  const renderChange = (action: string) => render(<SnapshotConfirmation file={readFilePreview({ ...result, action }, 's1', 'old.txt')} busy={false} disabled={false} error="" onConfirm={ignore} onCancel={ignore} />)
  expectMarkupContainsAll(renderChange('remove'), ['Remove file from workspace?', 'old.txt'])
  expect(renderChange('restore')).toContain('Restore file from snapshot?')
  expect(() => renderChange('unknown')).toThrow()
  expect(() => readFilePreview(result, 's2', 'old.txt')).toThrow()
  expect(() => readFilePreview({ ...result, revision: '' }, 's1', 'old.txt')).toThrow()
})

test('side questions start with the prompt and let the next draft wait while an answer streams', () => {
  const view = { turnActive: true, online: true, draft: 'Follow up', copied: 'idle' as const, onChangeDraft: ignore, onClear: ignore, onSubmit: ignore, onCopyAll: ignore }
  const empty = render(<SideQuestionView {...view} turns={[]} streaming={false} />)
  expectMarkupContainsAll(empty, ['Read-only', 'Summarize changes'])
  expect(empty.indexOf('Side question prompt')).toBeLessThan(empty.indexOf('Try a question'))
  const active = render(<SideQuestionView {...view} streaming turns={[{ requestId: 'live', model: 'test', status: 'streaming', question: 'Where is this?', answer: '' }]} />)
  expect(active).not.toContain('Try a question'); expect(active).toContain('Draft a follow-up')
  expect(active).not.toMatch(/<textarea[^>]*disabled/)
  expect(active).toMatch(/<button[^>]*aria-label="Send side question"[^>]*disabled/)
  expect(active).toMatch(/<button[^>]*aria-label="Clear side questions"[^>]*disabled/)
})

test('an empty Immortals board prepares work without presenting active team controls', () => {
  const html = render(<SwarmBoard status={null} messages={[]} models={[]} />)
  expectMarkupContainsAll(html, ['Immortals objective', 'Review in chat', 'Investigate a failure'])
  expect(html).not.toContain('Stop all'); expect(html).not.toContain('role="tablist"')
  const offline = render(<SwarmBoard status={null} messages={[]} models={[]} online={false} />)
  expect(offline).toContain('Reconnect to prepare'); expect(offline).not.toContain('Immortals ready')
})

test('the live side question lists unique files, counts repeated reads and folds the list on reply', () => {
  const view = { turnActive: true, online: true, draft: '', copied: 'idle' as const, onChangeDraft: ignore, onClear: ignore, onSubmit: ignore, onCopyAll: ignore }
  const turn = { requestId: 'live', model: 'test', question: 'Which files?', startedAt: Date.now(), tools: ['src/run.ts', 'src/long-name.ts', 'src/report.ts', 'src/run.ts', 'src/check.ts', 'src/check.ts'].map(target => ({ name: 'read_file', target, status: 'done' as const })) }
  const waiting = render(<SideQuestionView {...view} streaming turns={[{ ...turn, status: 'streaming', answer: '' }]} />)
  expectMarkupContainsAll(waiting, ['4 files read · 6 reads', 'Waiting for test', 'question-elapsed', 'question-activity__toggle" aria-expanded="true"'])
  expect(waiting.match(/<li data-status="done"/g)).toHaveLength(4)
  expect(waiting.match(/aria-label="2 times"/g)).toHaveLength(2)
  const done = render(<SideQuestionView {...view} streaming={false} turns={[{ ...turn, status: 'done', answer: 'Here they are.' }]} />)
  expectMarkupContainsAll(done, ['question-activity__toggle" aria-expanded="false"', 'Copy answer'])
  expect(done).not.toContain('question-elapsed')
})

test('side question file details preserve matching basenames, failures and the running operation', () => {
  const html = render(<SideQuestionView turnActive online draft="" copied="idle" streaming onChangeDraft={ignore} onClear={ignore} onSubmit={ignore} onCopyAll={ignore} turns={[{ requestId: 'mixed', question: 'What happened?', status: 'streaming', model: 'test', answer: '', tools: [{ name: 'Read', target: 'one/app.ts', status: 'done' }, { name: 'Read', target: 'two/app.ts', status: 'error' }, { name: 'Read', target: 'config.json', status: 'running' }] }]} />)
  expectMarkupContainsAll(html, ['3 actions · 1 failed', '>one/app.ts<', '>two/app.ts<', 'Reading config.json'])
})
