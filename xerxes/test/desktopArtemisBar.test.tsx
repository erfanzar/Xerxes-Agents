// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'
import { ArtemisBar } from '../src/desktop/renderer/artemisBar.js'
import { workspaceAction } from '../src/desktop/artemis.js'

test('Artemis starts text-only, discloses the destination, and has separate voice, cancel and close buttons', () => {
  const html = renderToStaticMarkup(<ArtemisBar request={async () => { throw new Error('No requests on render') }} />)
  for (const label of ['Ask Artemis', 'Start live voice', 'Stop Superagent', 'No screen', 'Window', 'Region', 'Display', 'Close Artemis', 'Other requests go to Superagent']) expect(html).toContain(label)
  expect(html).not.toContain('Approve')
  expect(html).not.toContain('autoplay')
})

test('workspace events use a closed vocabulary and cannot address arbitrary actions or session paths', () => {
  for (const value of [{ kind: 'act' }, { kind: 'stop-task', sessionId: '/other' }, { kind: 'navigate', page: 'http://example.test' }, { kind: 'guide', target: 3 }]) expect(workspaceAction(value)).toBeNull()
  expect(workspaceAction({ kind: 'voice', text: 'injected' })).toBeNull()
  const requestId = crypto.randomUUID()
  expect(workspaceAction({ kind: 'voice', requestId, text: 'injected' })).toEqual({ kind: 'voice', requestId })
})
