// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'
import { LearnedPanel } from '../src/desktop/renderer/LearnedPanel.js'
import { Store } from '../src/desktop/renderer/store.js'
import { FakeDesktopBridge, withDesktopWindow } from './support/desktopHarness.js'

const source = crypto.randomUUID(), steps = ['read', 'edit', 'test']
const proposal = { id: 'preview-id', workspace: '/repo', trigger: 'user_workflow', status: 'pending', createdAt: 1, updatedAt: 1,
  proposal: { kind: 'skill_create', target: 'fix-module', rationale: 'Verified [ACTION]', evidence: ['[ACTION] read → edit → test'], skill: { description: 'Fix module', instructions: 'Check {test_target}' } } }

test('Learned panel offers an owner-only task draft and opens its exact proposal for individual review', async () => {
  const bridge = new FakeDesktopBridge((method, params) => {
    if (method === 'initialize') return { ok: true, session_id: 's1', personalization_supported: true, cwd: '/repo', session: { id: 's1', key: 'desktop-test', cwd: '/repo' } }
    if (method === 'learning.list') return { ok: true, workspace: '/repo', proposals: [proposal], lessons: [], counts: { pending_proposals: 1, pending_lessons: 0 } }
    if (method === 'slash') return String(params.command).endsWith('--preview') ? { ok: true, source, steps } : { ok: true, proposal }
    return { ok: true, sessions: [] }
  })
  const restore = withDesktopWindow(bridge)
  try {
    const store = new Store(); store.start(bridge)
    for (let n = 0; n < 20; n++) await Promise.resolve()
    const snap = store.getSnapshot()
    const panel = renderToStaticMarkup(<LearnedPanel snap={snap} actions={store} />)
    expect(panel).toContain('Learn from this task')
    expect(panel).not.toContain('Approve all')
    expect(renderToStaticMarkup(<LearnedPanel snap={{ ...snap, personalizationSupported: false }} actions={store} />)).not.toContain('Learn from this task')
    expect(renderToStaticMarkup(<LearnedPanel snap={{ ...snap, storageScope: 'ssh:host' }} actions={store} />)).not.toContain('Learn from this task')
    const draft = await store.previewWorkflow('fix-module')
    expect(draft).toEqual({ source, steps })
    await store.proposeWorkflow('fix-module', draft, '012')
    expect(bridge.calls.filter(c => c.method === 'slash').map(c => c.params.command)).toEqual(['/xerxes learn fix-module --preview', `/xerxes learn fix-module --source ${source} --modes 012`])
    expect(store.getSnapshot().learningProposalId).toBe('preview-id')
    const pending = store.getSnapshot()
    const review = renderToStaticMarkup(<LearnedPanel snap={pending} actions={store} />)
    expect(review).toContain('Check {test_target}')
    expect(review).toContain('>Approve</button>')
    for (const context of [{ storageScope: 'ssh:host' }, { navigating: 'session' }, { acpConnecting: true }, { noWorkspace: true }] as const) {
      const ineligible = renderToStaticMarkup(<LearnedPanel snap={{ ...pending, ...context }} actions={store} />)
      expect(ineligible).not.toContain('Learn from this task')
      expect(ineligible).not.toContain('>Approve</button>')
    }
    await store.reviewAllLearning('proposal')
    expect(bridge.calls.some(c => c.method === 'learning.review')).toBe(false)
  } finally { restore() }
})
