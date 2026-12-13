// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { InstallHint } from '../components/InstallHint.js'
import { liveState } from './helpers.js'
import { plainHtml as plain, render, renderEl } from './renderHelpers.js'

describe('install hint', () => {
  it('tells an iPhone browser tab to Add to Home Screen and pair from the installed app', () => {
    const html = renderEl(<InstallHint env={{ standalone: false, ios: true, dismissed: false }} />)
    for (const s of ['Install Xerxes as an app.', '<strong>Add to Home Screen</strong>', 'Safari keeps a separate sign-in', '>Not now</button>']) expect(html).toContain(s)
  })
  it('uses the browser install wording off iOS', () => { expect(renderEl(<InstallHint env={{ standalone: false, ios: false, dismissed: false }} />)).toContain('<strong>Install app</strong>') })
  it('never shows inside the installed app or after it was dismissed', () => {
    expect([renderEl(<InstallHint env={{ standalone: true, ios: true, dismissed: false }} />), renderEl(<InstallHint env={{ standalone: false, ios: true, dismissed: true }} />)]).toEqual(['', ''])
  })
  it('is part of the app shell when running in a browser tab', () => {
    expect(plain(render(liveState(), '/', { install: { standalone: false, ios: true, dismissed: false } }))).toContain('aria-label="Install Xerxes"')
    expect(plain(render(liveState(), '/', { install: { standalone: true, ios: true, dismissed: false } }))).not.toContain('aria-label="Install Xerxes"')
  })
})
