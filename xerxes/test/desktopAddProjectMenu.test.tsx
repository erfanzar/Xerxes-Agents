// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { requestWorkspaceSshForm } from '../src/desktop/renderer/DesktopPanels.js'

const rendererDir = join(import.meta.dir, '../src/desktop/renderer')

describe('T3Sidebar Add project (Local vs SSH) & native WorkspacePanel SSH trust', () => {
  test('offers Local folder and Connect via SSH choices from the Add project toolbar button', () => {
    const sidebar = readFileSync(join(rendererDir, 'T3Sidebar.tsx'), 'utf8'), vibes = readFileSync(join(rendererDir, 'vibes.css'), 'utf8')
    for (const s of ['aria-label="Add project"', 'aria-haspopup="menu"', 'aria-label="Add project source"', 'Local folder', 'Connect via SSH', 'requestWorkspaceSshForm()', "onOpen('workspace')"]) expect(sidebar).toContain(s)
    for (const s of ['.t3-add-pop', '.t3-add-pop__option']) expect(vibes).toContain(s)
  })

  test('requestWorkspaceSshForm dispatches the workspace SSH add event when window is present', () => {
    const events: string[] = [], holder = globalThis as { window?: unknown }, orig = holder.window
    try {
      holder.window = { dispatchEvent: (e: Event) => { events.push(e.type); return true } }
      requestWorkspaceSshForm()
      expect(events).toEqual(['xerxes:workspace-add-ssh'])
    } finally { if (orig === undefined) delete holder.window; else holder.window = orig }
  })

  test('desktop remote browse verifies first-time SSH host keys before batch browsing', () => {
    const main = readFileSync(join(import.meta.dir, '../src/desktop/main.ts'), 'utf8')
    const idx = main.indexOf("else if (action === 'browse')")
    expect(idx).toBeGreaterThan(-1)
    const slice = main.slice(idx, idx + 900)
    for (const s of ['verifyRemoteHost(', 'confirmSshHostKey', 'SSH host key was not trusted']) expect(slice).toContain(s)
  })

  test('WorkspacePanel renders native token-styled SSH and Local tabs with inline errors and Save & connect', () => {
    const panels = readFileSync(join(rendererDir, 'DesktopPanels.tsx'), 'utf8'), css = readFileSync(join(rendererDir, 'atelier.css'), 'utf8')
    for (const s of ['workspace-panel', 'SSH &amp; Remote', 'Save &amp; connect', 'Verifying SSH host key']) expect(panels).toContain(s)
    expect(panels).not.toContain('ws-gemini')
    for (const s of ['.workspace-sheet.studio-sheet', '.workspace-panel .ws-card{']) expect(css).toContain(s)
    for (const gone of ['--g-primary', '#a8c7fa']) expect(css).not.toContain(gone)
  })
})
