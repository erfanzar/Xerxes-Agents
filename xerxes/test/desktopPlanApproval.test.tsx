// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { PlanApprovalCard, isPlanExitApproval } from '../src/desktop/renderer/App.js'

test('only an ExitPlanMode request is a plan decision', () => {
  expect(isPlanExitApproval({ toolName: 'ExitPlanModeTool', action: '' })).toBe(true)
  expect(isPlanExitApproval({ action: 'ExitPlanMode' })).toBe(true)
  expect(isPlanExitApproval({ toolName: 'exec_command', action: '' })).toBe(false)
  expect(isPlanExitApproval({ toolName: 'ExitPlanModeToolX', action: '' })).toBe(false)
})

test('the plan card shows a single review heading and three numbered choices', () => {
  const html = renderToStaticMarkup(createElement(PlanApprovalCard, { approval: { id: 'r1', action: '', description: '', toolName: 'ExitPlanModeTool' } }))
  expect(html.match(/class="decision-edge"/g)).toHaveLength(1)
  for (const s of ['<h2 class="plancard__title">Review plan</h2>', 'Yes, and auto-accept edits', 'Yes, manually approve edits', 'No, keep planning', 'Continue with the plan', 'Open the plan']) expect(html).toContain(s)
  for (const gone of ['Plan ready', 'Would you like to proceed?', 'aria-label="Refine the plan"', 'Allow once', 'Deny']) expect(html).not.toContain(gone)
  expect(html).toMatch(/role="radio" aria-checked="true"[^>]*><kbd>2<\/kbd>/)
})
