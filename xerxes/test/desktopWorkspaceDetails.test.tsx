// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { renderToStaticMarkup as render } from 'react-dom/server'
import { PluginSetup, SnapshotConfirmation, readFilePreview } from '../src/desktop/renderer/DesktopPanels.js'
import { Deliveries } from '../src/desktop/renderer/Deliveries.js'
import { RunHistory } from '../src/desktop/renderer/RunHistory.js'
import { UnifiedRuns } from '../src/desktop/renderer/UnifiedRuns.js'
import { SideQuestionView } from '../src/desktop/renderer/SideQuestion.js'
import { SwarmBoard } from '../src/desktop/renderer/SwarmBoard.js'
import { store } from '../src/desktop/renderer/store.js'

const snap = store.getSnapshot()
const ignore = () => {}

test('the first history load allows exit and hides unavailable paging', () => {
  const html = render(<UnifiedRuns snap={snap} close={ignore} />)
  expect(html).toContain('Loading run history')
  expect(html).toContain('id="workspace-page-description"')
  expect(html).toContain('Back to schedules')
  const back = html.split("</button>").find(part => part.includes("Back to schedules"))
  expect(back).not.toContain("disabled")
  expect(html).not.toContain('Older runs')
  expect(html).not.toContain('No runs yet')
  const delivery = render(<Deliveries snap={snap} scheduleId="sample" close={ignore} />)
  expect(delivery).toContain('Loading deliveries')
  expect(delivery).not.toContain('No deliveries recorded')
})

test('an expanded schedule can be closed or refreshed without dropping its output', () => {
  const first = { id: 'a', startedAt: 500, state: 'succeeded' }
  const html = render(<RunHistory page={{ job: { prompt: 'Morning report' }, runs: [first], hasMore: false }}
    result={{ ...first, output: 'Daily report' }} busy={false} onClose={ignore} onCollapse={ignore}
    onInspect={ignore} onMore={ignore} />)
  for (const label of ['Daily report', 'Morning report', 'Hide result', 'Refresh result', 'aria-expanded="true"']) expect(html).toContain(label)
  expect(html).not.toContain('Load earlier runs')
})

test('the module picker fills a separate install form and remains optional on remote hosts', () => {
  const props = { path: '', busy: false, offline: false, setPath: ignore, create: ignore, install: ignore }
  const html = render(<PluginSetup {...props} browse={ignore} />)
  expect(html).toContain('Browse…')
  expect(html).toContain('Open Creator mode')
  expect(html).toMatch(/type="submit"[^>]*disabled/)
  const remote = render(<PluginSetup {...props} path="/workspace/tool.ts" />)
  expect(remote).not.toContain('Browse…')
  expect(remote).not.toMatch(/type="submit"[^>]*disabled/)
})

test('confirmation identifies a removal and rejects incomplete or mismatched previews', () => {
  const result = { snapshot_id: 's1', revision: 'a'.repeat(64), action: 'remove', diff: '-old' }
  const renderChange = (action: string) => render(<SnapshotConfirmation
    file={readFilePreview({ ...result, action }, 's1', 'old.txt')} busy={false} disabled={false}
    error="" onConfirm={ignore} onCancel={ignore} />)
  expect(renderChange('remove')).toContain('Remove file from workspace?')
  expect(renderChange('remove')).toContain('old.txt')
  expect(renderChange('restore')).toContain('Restore file from snapshot?')
  expect(() => renderChange('unknown')).toThrow()
  expect(() => readFilePreview(result, 's2', 'old.txt')).toThrow()
  expect(() => readFilePreview({ ...result, revision: '' }, 's1', 'old.txt')).toThrow()
})

test('side questions start with the prompt and let the next draft wait while an answer streams', () => {
  const view = { turnActive: true, online: true, draft: 'Follow up', copied: 'idle' as const,
    onChangeDraft: ignore, onClear: ignore, onSubmit: ignore, onCopyAll: ignore }
  const empty = render(<SideQuestionView {...view} turns={[]} streaming={false} />)
  expect(empty).toContain('Read-only')
  expect(empty).toContain('Summarize changes')
  expect(empty.indexOf('Side question prompt')).toBeLessThan(empty.indexOf('Try a question'))
  const active = render(<SideQuestionView {...view} streaming turns={[
    { requestId: 'live', model: 'test', status: 'streaming', question: 'Where is this?', answer: '' },
  ]} />)
  expect(active).not.toContain('Try a question')
  expect(active).toContain('Draft a follow-up')
  expect(active).not.toMatch(/<textarea[^>]*disabled/)
  expect(active).toMatch(/<button[^>]*aria-label="Send side question"[^>]*disabled/)
  expect(active).toMatch(/<button[^>]*aria-label="Clear side questions"[^>]*disabled/)
})

test('an empty Immortals board prepares work without presenting active team controls', () => {
  const html = render(<SwarmBoard status={null} messages={[]} models={[]} />)
  expect(html).toContain('Immortals objective')
  expect(html).toContain('Review in chat')
  expect(html).toContain('Investigate a failure')
  expect(html).not.toContain('Stop all')
  expect(html).not.toContain('role="tablist"')
  const offline = render(<SwarmBoard status={null} messages={[]} models={[]} online={false} />)
  expect(offline).toContain('Reconnect to prepare')
  expect(offline).not.toContain('Immortals ready')
})

test('the live side question lists unique files, counts repeated reads and folds the list on reply', () => {
  const view = { turnActive: true, online: true, draft: '', copied: 'idle' as const,
    onChangeDraft: ignore, onClear: ignore, onSubmit: ignore, onCopyAll: ignore }
  const turn = { requestId: 'live', model: 'test', question: 'Which files?', startedAt: Date.now(),
    tools: ['src/run.ts', 'src/long-name.ts', 'src/report.ts', 'src/run.ts', 'src/check.ts', 'src/check.ts']
      .map(target => ({ name: 'read_file', target, status: 'done' as const })) }
  const waiting = render(<SideQuestionView {...view} streaming turns={[{ ...turn, status: 'streaming', answer: '' }]} />)
  expect(waiting).toContain('4 files read · 6 reads')
  expect(waiting.match(/<li data-status="done"/g)).toHaveLength(4)
  expect(waiting.match(/aria-label="2 times"/g)).toHaveLength(2)
  expect(waiting).toContain('Waiting for test')
  expect(waiting).toContain('question-elapsed')
  expect(waiting).toContain('question-activity__toggle" aria-expanded="true"')
  const done = render(<SideQuestionView {...view} streaming={false} turns={[{ ...turn, status: 'done', answer: 'Here they are.' }]} />)
  expect(done).toContain('question-activity__toggle" aria-expanded="false"')
  expect(done).toContain('Copy answer')
  expect(done).not.toContain('question-elapsed')
})

test('side question file details preserve matching basenames, failures and the running operation', () => {
  const html = render(<SideQuestionView turnActive online draft="" copied="idle" streaming
    onChangeDraft={ignore} onClear={ignore} onSubmit={ignore} onCopyAll={ignore}
    turns={[{ requestId: 'mixed', question: 'What happened?', status: 'streaming', model: 'test', answer: '', tools: [
      { name: 'Read', target: 'one/app.ts', status: 'done' },
      { name: 'Read', target: 'two/app.ts', status: 'error' },
      { name: 'Read', target: 'config.json', status: 'running' },
    ] }]} />)
  expect(html).toContain('3 actions · 1 failed')
  expect(html).toContain('>one/app.ts<')
  expect(html).toContain('>two/app.ts<')
  expect(html).toContain('Reading config.json')
})
