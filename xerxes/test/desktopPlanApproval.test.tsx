// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { isGroupedActivity } from '../src/desktop/renderer/activityGroups.js'
import { ApprovalCard, BlockView, PlanApprovalCard, isPlanExitApproval } from '../src/desktop/renderer/App.js'
import { approvalTitle } from '../src/desktop/renderer/activityPhrase.js'
import { SUPERAGENT_IN_APP } from '../src/desktop/superagentSwitch.js'

const approval = { id: 'r1', action: '', description: '', toolName: 'ExitPlanModeTool', permissionMode: 'plan' }

test('only an ExitPlanMode request is a plan decision', () => {
  expect(isPlanExitApproval({ toolName: 'ExitPlanModeTool', action: '' })).toBe(true)
  expect(isPlanExitApproval({ action: 'ExitPlanMode' })).toBe(true)
  expect(isPlanExitApproval({ toolName: 'exec_command', action: '' })).toBe(false)
  expect(isPlanExitApproval({ toolName: 'ExitPlanModeToolX', action: '' })).toBe(false)
})

test('the plan card keeps saved Auto by default and preserves its other shortcuts', () => {
  const html = renderToStaticMarkup(createElement(ApprovalCard, { approval, policy: 'auto', blocks: [] }))
  expect(html.match(/class="decision-edge"/g)).toHaveLength(1)
  for (const s of ['<h2 class="plancard__title">Review plan</h2>', 'Current approval mode: Auto', 'Continue with the plan', 'Open the plan']) expect(html).toContain(s)
  for (const gone of ['Plan ready', 'Would you like to proceed?', 'aria-label="Refine the plan"', 'Allow once', 'Deny']) expect(html).not.toContain(gone)
  expect(html).toMatch(/role="radio" aria-keyshortcuts="4" aria-checked="true"[^>]*><kbd>4<\/kbd>[^]*?Yes, keep current permissions/)
  expect(html).toMatch(/aria-keyshortcuts="1" aria-checked="false"[^>]*><kbd>1<\/kbd>[^]*?Yes, use Accept all/)
  expect(html).toMatch(/aria-keyshortcuts="2" aria-checked="false"[^>]*><kbd>2<\/kbd>[^]*?Yes, manually approve edits/)
  expect(html).toMatch(/aria-keyshortcuts="3" aria-checked="false"[^>]*><kbd>3<\/kbd>[^]*?No, keep planning/)
})

test('an unreported policy is not presented as Accept all', () => {
  const html = renderToStaticMarkup(createElement(PlanApprovalCard, { approval }))
  expect(html).toContain('Continue without changing the approval mode')
  expect(html).not.toContain('Current approval mode: Accept all')
})

test('tool discovery is distinct from searching files in the workspace', () => {
  expect(approvalTitle('ToolSearchTool')).toBe('Look up available tools?')
  expect(approvalTitle('GrepTool')).toBe('Search the workspace?')
})

test('external plan approval does not offer native approval policy changes', () => {
  const html = renderToStaticMarkup(createElement(PlanApprovalCard, { approval, policy: 'auto', external: true }))
  expect(html).toContain('Yes, keep current permissions')
  expect(html).toContain('No, keep planning')
  expect(html).not.toContain('Current approval mode: Auto')
  expect(html).not.toContain('Yes, use Accept all')
  expect(html).not.toContain('Yes, manually approve edits')
})

test('only a delegable native exit card offers XERXES alongside manual choices', () => {
  const eligible = { ...approval, canDelegatePlan: true }
  const render = (card: typeof approval & { canDelegatePlan?: boolean }, external = false) => renderToStaticMarkup(createElement(PlanApprovalCard, { approval: card, external }))
  expect(render(eligible).includes('Ask XERXES to review')).toBe(SUPERAGENT_IN_APP)
  expect(render(eligible)).toContain('Continue with the plan')
  expect(render(eligible)).toContain('No, keep planning')
  expect(render(eligible, true)).not.toContain('Ask XERXES')
  expect(render(approval)).not.toContain('Ask XERXES')
  expect(render({ ...eligible, toolName: 'ExitPlanMode' })).not.toContain('Ask XERXES')
})

test('the decided card stays outside collapsed tool groups and treats feedback as plain text', () => {
  const block = { kind: 'notice' as const, id: 1, error: false, text: '<em>Verify recovery.</em>', planDecision: 'revise' as const }
  expect(isGroupedActivity(block)).toBe(false)
  const html = renderToStaticMarkup(createElement(BlockView, { block }))
  expect(html).toContain('Decided by XERXES: sent back')
  expect(html).toContain('&lt;em&gt;Verify recovery.&lt;/em&gt;')
  expect(html).not.toContain('<button')
  expect(renderToStaticMarkup(createElement(BlockView, { block: { ...block, planDecision: 'continue', text: '' } }))).toContain('Decided by XERXES: continued')
})
