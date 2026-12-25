// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { afterEach, expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { createElement } from 'react'
import { renderToStaticMarkup as render } from 'react-dom/server'
import { ApprovalCard, PlanApprovalCard, QuestionCard } from '../src/desktop/renderer/App.js'
import { AgentOrb } from '../src/desktop/renderer/AgentOrb.js'

const holder = globalThis as { document?: unknown }
const original = holder.document
afterEach(() => { holder.document = original })
const approval = { id: 'command', action: 'exec_command', description: 'pwd' }
const question = { requestId: 'q', toolCallId: 'tool', items: [{ id: 'one', question: 'Continue?', options: ['Yes', 'No'], allowFreeform: true }] }
const cube = render(createElement(AgentOrb, { state: 'needs', size: 20 }))

for (const style of [null, 'vibes', 'neo']) {
  test(`${style ?? 'default'}: a native input shows the focus notice once alongside the exact arguments`, () => {
    holder.document = { documentElement: { dataset: {}, getAttribute: (key: string) => key === 'data-style' ? style : null } }
    const reason = 'May bring the target window to the foreground if needed.'
    const inputs = { action: 'type', text: 'sample input', element: 7 }
    const native = { id: 'input', action: 'computer_use', toolName: 'computer_use', inputs, reason, description: `Approve this invocation only: computer_use\n${reason}\n${JSON.stringify(inputs)}`, allowPermanent: false }
    const html = render(createElement(ApprovalCard, { approval: native, policy: 'accept-all', inline: true }))
    expect(html.split(reason)).toHaveLength(2)
    expect(html).toContain('sample input')
    expect(html).toContain('Allow once')
    expect(html).not.toMatch(/this session|for this session/i)
  })

  test(`${style ?? 'default'}: the command header and each pending decision have one normal waiting cube`, () => {
    holder.document = { documentElement: { dataset: {}, getAttribute: (key: string) => key === 'data-style' ? style : null } }
    const command = render(createElement(ApprovalCard, { approval, policy: 'default' }))
    const link = render(createElement(QuestionCard, { question: { ...question, mode: 'url', url: 'https://example.org' }, plan: null }))
    if (style) {
      const banner = `<span class="vq__pill">${cube}Needs your input</span>`
      expect(command).toContain(`${banner}<div class="vq__card">`)
      expect(command.indexOf('Run this command?')).toBeGreaterThan(command.indexOf(banner))
      expect(link).toContain(`<span class="vq__pill">${cube}External link requested</span>`)
    } else expect(command).toContain(`<div class="approval__head">${cube}`)
    const plan = render(createElement(PlanApprovalCard, { approval: { ...approval, toolName: 'ExitPlanModeTool' } }))
    const review = render(createElement(QuestionCard, { question: { ...question, items: [{ ...question.items[0]!, question: 'Approve plan?' }] }, plan: null }))
    expect(review).toContain('aria-label="Plan review"')
    for (const html of [command, link, plan, review, render(createElement(QuestionCard, { question, plan: null }))]) {
      expect(html).toContain(cube)
      expect(html.match(/data-tone="waiting"/g)).toHaveLength(1)
      expect(html).not.toMatch(/vq__ring|approval__dot|plancard__dot/)
    }
    const sending = render(createElement(QuestionCard, { question: { ...question, replyState: 'sending' }, plan: null }))
    expect(sending).not.toContain('data-tone="waiting"')
  })
}

test('the decorative waiting grid replaces the ring and its CSS ping, not just the dot inside the card', () => {
  expect(cube).toContain('aria-hidden="true"')
  expect(cube).toContain('xerxes-dot-grid xerxes-mark-spin')
  expect(cube.match(/<circle /g)).toHaveLength(4)
  for (const name of ['app', 'atelier', 'vibes', 'layout', 'neo']) {
    const css = readFileSync(`${import.meta.dir}/../src/desktop/renderer/${name}.css`, 'utf8')
    expect(css).not.toMatch(/vq__ring|approval__dot|plancard__dot|vq__pill::(?:before|after)/)
  }
})
