// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'

import { createBridge } from '../src/desktop/bridgeApi.js'
import { macNotificationDelivered, parseMacOsNotificationPlistXml } from '../src/desktop/main/macosNotifyStatus.js'
import { notificationDedupKey, notificationFor, shouldNotify, unwrapAttentionEvent } from '../src/desktop/main/notify.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

describe('native notification decisions', () => {
  test('local Supervisor replies, inbox items and approvals notify once without leaking scripts or echoing the user', () => {
    const event = (payload: Record<string, unknown>) => ({ type: 'superagent_event', payload })
    const reply = (id: string, role = 'xerxes') => event({ kind: 'message', message: { id, role, text: 'Done.\n All passed.' } })
    const decision = notificationFor(reply('1'))!
    expect(decision).toMatchObject({ title: 'Xerxes replied', body: 'Done. All passed.', target: { panel: 'xerxes' } })
    expect(shouldNotify(reply('1'), { enabled: false, anyWindowFocused: false })).toBeNull()
    expect(notificationDedupKey(reply('1'), decision)).toBe(notificationDedupKey(event({ ...reply('1').payload, session_id: 'attached' }), decision))
    expect(notificationDedupKey(reply('2'), decision)).not.toBe(notificationDedupKey(reply('1'), decision))
    for (const e of [reply('3', 'user'), reply('4', 'system'), event({ kind: 'status', working: false }), event({ kind: 'step' })]) expect(notificationFor(e)).toBeNull()
    expect(notificationFor(event({ kind: 'inbox', item: { title: 'New review' } }))).toMatchObject({ body: 'New review' })
    const approval = (state: string) => event({ kind: 'confirmation', confirmation: { id: 'a', state, summary: 'secret command' } })
    expect(notificationFor(approval('pending'))).toMatchObject({ kind: 'attention', urgent: true, target: { panel: 'xerxes' } })
    expect(notificationFor(approval('pending'))?.body).not.toContain('secret')
    expect(notificationFor(approval('confirmed'))).toBeNull()
  })

  test('the attached turn and the background observer share one completion alert', () => {
    const direct = { type: 'turn_end', payload: { session_id: 's', turn_id: 't' } }
    const observer = { type: 'session_attention', payload: { event_type: 'turn_end', session_title: 'Review', payload: direct.payload } }
    expect(notificationDedupKey(direct, notificationFor(direct)!)).toBe(notificationDedupKey(observer, notificationFor(observer)!))
  })
  test('turn_end, approval and question events earn pings; others stay quiet', () => {
    expect(notificationFor({ type: 'turn_end', payload: {} })).toMatchObject({ title: 'Task finished' })
    expect(notificationFor({ type: 'approval_request', payload: { description: 'rm -rf build' } })).toMatchObject({ title: 'Approval needed', body: 'rm -rf build' })
    const q = { session_id: 'local', questions: [{ question: 'Which database?' }] }
    expect(notificationFor({ type: 'question_request', payload: { ...q, superagent_review: 'reviewing' } })).toBeNull()
    expect(notificationFor({ type: 'question_request', payload: { ...q, superagent_review: 'needs_user' } })).toMatchObject({ title: 'Superagent needs your input', body: 'Which database?', target: { sessionId: 'local' } })
    expect(notificationFor({ type: 'question_request', payload: { questions: [{ question: 'Which database?' }] } })).toMatchObject({ title: 'Xerxes has a question', body: 'Which database?' })
    expect(notificationFor({ type: 'text_part', payload: { text: 'partial' } })).toBeNull()
    expect(notificationFor({ type: 'status_update', payload: {} })).toBeNull()
  })

  test('an approval without a describable action stays quiet instead of pinging vaguely', () => {
    expect(notificationFor({ type: 'approval_request', payload: {} })).toBeNull()
    expect(notificationFor({ type: 'question_request', payload: { questions: [{}] } })).toBeNull()
  })

  test('long descriptions truncate with an ellipsis', () => {
    const ping = notificationFor({ type: 'approval_request', payload: { description: 'x'.repeat(300) } })
    expect(ping?.body.length).toBeLessThanOrEqual(140)
    expect(ping?.body.endsWith('…')).toBe(true)
  })

  test('the gate: preference first, then window focus', () => {
    const event = { type: 'turn_end', payload: {} }, fg = { enabled: true, anyWindowFocused: true }
    expect(shouldNotify(event, { enabled: false, anyWindowFocused: false })).toBeNull()
    expect(shouldNotify(event, fg)?.title).toBe('Task finished')
    expect(shouldNotify({ type: 'approval_request', payload: { name: 'WriteFile' } }, fg)?.title).toBe('Approval needed')
    expect(shouldNotify({ type: 'question_request', payload: { questions: [{ question: 'Which?' }] } }, fg)?.body).toBe('Which?')
    const goal = { type: 'status_update', payload: { goal_phase: 'blocked' } }
    expect(shouldNotify(goal, fg, 'active')?.title).toBe('Goal blocked — needs you')
    expect(shouldNotify(goal, fg, 'blocked')).toBeNull()
    expect(shouldNotify(goal, { ...fg, enabled: false }, 'active')).toBeNull()
    const artifact = { type: 'tool_result', payload: { name: 'ArtifactTool', result: 'Created artifact "Plan" (id a, version 1)' } }
    expect(shouldNotify(artifact, fg)?.title).toBe('New artifact')
    expect(shouldNotify(artifact, { ...fg, enabled: false })).toBeNull()
    expect(shouldNotify(artifact, { ...fg, anyWindowFocused: false })?.title).toBe('New artifact')
    expect(shouldNotify(event, { enabled: true, anyWindowFocused: false })).toMatchObject({ title: 'Task finished' })
  })

  test('a saved artifact pings with a click target that opens it; its task is the target session', () => {
    const created = notificationFor({ type: 'tool_result', payload: { session_id: 's1', name: 'ArtifactTool', permitted: true, result: 'Created artifact "Plan (v2)" (id c2b490e7ea, version 1). It is in the Artifacts panel.' } })
    expect(created).toMatchObject({ title: 'New artifact', target: { sessionId: 's1', panel: 'docs', artifactId: 'c2b490e7ea' } })
    expect(created?.body).toContain('Plan (v2)')
    expect(notificationFor({ type: 'tool_result', payload: { name: 'ArtifactTool', result: 'Updated artifact "Plan" (id abc, version 3).' } })).toMatchObject({ title: 'Artifact updated', body: expect.stringContaining('(v3)') })
    for (const payload of [{ name: 'exec_command', result: 'Created artifact "x" (id a, version 1)' }, { name: 'ArtifactTool', permitted: false, result: 'Created artifact "x" (id a, version 1)' }, { name: 'ArtifactTool', result: 'Tool execution failed: no session' }]) {
      expect(notificationFor({ type: 'tool_result', payload })).toBeNull()
    }
  })

  test('a finished, failed or waiting task carries its session as the click target', () => {
    expect(notificationFor({ type: 'turn_end', payload: { session_id: 's9' } })).toMatchObject({ title: 'Task finished', target: { sessionId: 's9' } })
    expect(notificationFor({ type: 'turn_end', payload: { session_id: 's9', error: 'provider 500' } })).toMatchObject({ title: 'Task failed', body: 'provider 500' })
    expect(notificationFor({ type: 'question_request', payload: { session_id: 's9', questions: [{ question: 'Which?' }] } })).toMatchObject({ target: { sessionId: 's9' } })
  })

  test.each([['completed', 'Task finished'], ['objective_verified', 'Task finished'], ['provider_failed', 'Task failed'], ['turn_failed', 'Task failed'], ['aborted', 'Task stopped'], ['tool_budget_exhausted', 'Task stopped']])(
    'daemon turn_end stop_reason %s reports %s in foreground',
    (stop_reason, title) => { expect(shouldNotify({ type: 'turn_end', payload: { session_id: 's1', stop_reason } }, { enabled: true, anyWindowFocused: true })).toMatchObject({ title, target: { sessionId: 's1' } }) },
  )

  test('interrupted turns report stopped, unstarted turns stay quiet', () => {
    expect(notificationFor({ type: 'turn_end', payload: { cancelled: true } })).toMatchObject({ title: 'Task stopped' })
    expect(notificationFor({ type: 'turn_end', payload: { cancelled: true, unstarted: true } })).toBeNull()
    expect(notificationFor({ type: 'turn_end', payload: { unstarted: true } })).toBeNull()
  })

  test('ArtifactTool return_value and external ACP artifact_id both notify with clickable artifact targets', () => {
    expect(notificationFor({ type: 'tool_result', payload: { session_id: 's2', name: 'ArtifactTool', permitted: true, return_value: 'Created artifact "Design Spec" (id spec123, version 1).' } })).toMatchObject({ title: 'New artifact', kind: 'artifact', target: { sessionId: 's2', panel: 'docs', artifactId: 'spec123' } })
    expect(notificationFor({ type: 'tool_result', payload: { session_id: 's3', name: 'Write implementation_plan.md', title: 'Write implementation_plan.md', artifact_id: 'agy:implementation_plan.md', permitted: true } })).toMatchObject({ title: 'New artifact', kind: 'artifact', body: 'implementation plan — click to read it', target: { sessionId: 's3', panel: 'docs', artifactId: 'agy:implementation_plan.md' } })
    expect(notificationFor({ type: 'tool_result', payload: { session_id: 's3', name: 'Edit walkthrough.md', artifact_id: 'agy:walkthrough.md', permitted: true } })).toMatchObject({ title: 'Artifact updated', kind: 'artifact', target: { sessionId: 's3', panel: 'docs', artifactId: 'agy:walkthrough.md' } })
  })

  test('session_attention unwraps background thread events, enriches titles, and dedups with direct events', () => {
    const fg = { enabled: true, anyWindowFocused: true }
    const wrappedFinished = { type: 'session_attention', payload: { session_id: 'bg-1', session_title: 'Refactor auth', event_type: 'turn_end', payload: { stop_reason: 'completed' } } }
    expect(unwrapAttentionEvent(wrappedFinished)).toEqual({ type: 'turn_end', payload: { session_id: 'bg-1', session_title: 'Refactor auth', stop_reason: 'completed' } })
    expect(shouldNotify(wrappedFinished, fg)).toMatchObject({ title: 'Task finished', body: 'Refactor auth — Completed.', kind: 'finished', target: { sessionId: 'bg-1' } })

    const wrappedApproval = { type: 'session_attention', payload: { session_id: 'bg-2', session_title: 'Deploy fix', event_type: 'approval_request', payload: { id: 'req-9', title: 'Run bun test' } } }
    const approvalDecision = shouldNotify(wrappedApproval, fg)
    expect(approvalDecision).toMatchObject({ title: 'Approval needed', body: 'Deploy fix — Run bun test', kind: 'attention', urgent: true, target: { sessionId: 'bg-2' } })

    const directApproval = { type: 'approval_request', payload: { session_id: 'bg-2', id: 'req-9', title: 'Run bun test' } }
    expect(notificationDedupKey(wrappedApproval, approvalDecision!)).toBe(notificationDedupKey(directApproval, shouldNotify(directApproval, fg)!))

    expect(shouldNotify({ type: 'session_attention', payload: { session_id: 'bg-3', session_title: 'Schema migration', event_type: 'question_request', payload: { message: 'Drop legacy index?' } } }, fg)).toMatchObject({ title: 'Xerxes has a question', body: 'Schema migration — Drop legacy index?', kind: 'attention', urgent: true, target: { sessionId: 'bg-3' } })
  })

  test('macOS delivery checks the new ID, retries delayed delivery and handles denied history', async () => {
    let calls = 0
    const skip = async () => {}
    expect(await macNotificationDelivered('new', async () => ++calls === 2 ? [{ id: 'new' }] : [{ id: 'old' }], skip)).toBe(true)
    expect(calls).toBe(2)
    expect(await macNotificationDelivered('new', async () => [{ id: 'old' }], skip)).toBe(false)
    expect(await macNotificationDelivered('new', async () => { throw new Error('denied') }, skip)).toBe(false)
    expect(await macNotificationDelivered('', async () => [{ id: '' }], skip)).toBe(false)
  })

  test('fallback notifications carry session and Supervisor targets back to the source view', async () => {
    let push: ((payload: unknown) => void) | undefined
    const calls: unknown[][] = []
    const bridge = createBridge({
      on(channel, handler) { expect(channel).toBe('desktop:toast'); push = handler; return () => { push = undefined } },
      async invoke(...args) { calls.push(args) },
      setZoomFactor() {},
    })
    const off = bridge.onToast(toast => { void bridge.activateToast(toast.surfaceId, toast.target) })
    push?.({ id: 't1', title: 'Finished', surfaceId: 7, target: { sessionId: 'task-1' } })
    push?.({ id: 't2', title: 'Reply', surfaceId: 9, target: { panel: 'xerxes' } })
    off()
    expect(push).toBeUndefined()
    expect(calls).toEqual([
      ['desktop:activate-toast', 7, { sessionId: 'task-1' }],
      ['desktop:activate-toast', 9, { panel: 'xerxes' }],
    ])
  })

  test('desktop alerts use native notifications and the visible view, with a link back to the source', async () => {
    const [mainSrc, bridgeSrc, appSrc] = await Promise.all(['../src/desktop/main.ts', '../src/desktop/bridgeApi.ts', '../src/desktop/renderer/App.tsx'].map(p => Bun.file(new URL(p, import.meta.url)).text()))
    expectMarkupContainsAll(mainSrc!, ["visible.send('desktop:toast'", 'surfaceId: contents.id', 'new Notification(', 'surface.host !== window'])
    expectMarkupContainsAll(mainSrc!, ['macNotificationDelivered(ping.id, () => Notification.getHistory())', 'if (delivered || !notificationsEnabled'])
    expectMarkupContainsAll(mainSrc!, ["handle('native:notifications:open-settings'", "handle('native:notifications:status'"])
    expectMarkupContainsAll(bridgeSrc!, ['native:notifications:open-settings', 'openNotificationSettings()', 'getNotificationStatus()'])
    expectMarkupContainsAll(appSrc!, ['<DesktopNotifications />', 'onToast?.(', 'activateToast?.(toast.surfaceId, toast.target)'])
  })

  test('parses macOS Notification Center plist flags accurately for allowed, disabled, and alertStyle=none', () => {
    const xml = '<plist><dict><key>apps</key><array><dict><key>bundle-id</key><string>dev.xerxes.agents</string><key>flags</key><integer>276832270</integer></dict><dict><key>bundle-id</key><string>com.superlogical.rex</string><key>flags</key><integer>310386702</integer></dict><dict><key>bundle-id</key><string>dev.xerxes.none</string><key>flags</key><integer>33554438</integer></dict></array></dict></plist>'
    expect(parseMacOsNotificationPlistXml(xml, 'dev.xerxes.agents')).toMatchObject({ permission: 'disabled', bundleId: 'dev.xerxes.agents', alertStyle: 'banner' })
    expect(parseMacOsNotificationPlistXml(xml, 'com.superlogical.rex')).toMatchObject({ permission: 'allowed', bundleId: 'com.superlogical.rex', alertStyle: 'banner' })
    expect(parseMacOsNotificationPlistXml(xml, 'dev.xerxes.none')).toMatchObject({ permission: 'none_style', alertStyle: 'none' })
    expect(parseMacOsNotificationPlistXml(xml, 'dev.xerxes.missing')).toMatchObject({ permission: 'not_determined' })
  })

  test('maps superagent_event inbox decisions into urgent desktop notifications', () => {
    expect(shouldNotify({ type: 'superagent_event', payload: { kind: 'decision_needed', data: { title: 'Approve deploy', body: 'Ready to promote v0.9.1' } } }, { enabled: true, anyWindowFocused: false })).toMatchObject({ title: 'Superagent — action needed', body: 'Approve deploy — Ready to promote v0.9.1', kind: 'attention', urgent: true })
  })
})
