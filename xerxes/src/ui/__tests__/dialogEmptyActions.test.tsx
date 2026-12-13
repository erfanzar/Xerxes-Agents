// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ReactNode } from 'react'
import { expect, it } from 'vitest'
import { CustomAgentEditor } from '../opentui/customAgentEditor.js'
import { LspSettingsOverlay } from '../opentui/lspSettingsOverlay.js'
import { McpSettingsOverlay } from '../opentui/mcpSettingsOverlay.js'
import { MonitorOverlay } from '../opentui/monitorOverlay.js'
import { ScheduleOverlay } from '../opentui/scheduleOverlay.js'
import { DARK_THEME as t } from '../theme.js'
import { expectFrame, pressEscape, pressKey, waitForFrame, withGateway } from './support/overlayRenderHarness.js'

const fixtures: [string, ReactNode, string, string, string][] = [
  ['schedules', <ScheduleOverlay t={t} />, 'No workspace schedules.', 'n', 'New schedule'],
  ['monitors', <MonitorOverlay t={t} />, 'No watches in this session.', 'n', 'New monitor'],
  ['agents', <CustomAgentEditor t={t} onClose={() => undefined} />, 'No custom agents.', 'n', 'new-agent'],
  ['mcp', <McpSettingsOverlay t={t} />, 'No MCP servers configured', 'F2', 'New server'],
  ['lsp', <LspSettingsOverlay t={t} />, 'No LSP servers configured', 'F2', 'New server'],
]

it.each(fixtures)('%s empty state exposes a working creation path and preserves cancellation', async (_name, component, empty, key, editor) => {
  const calls: string[] = []
  const rpc = async (m: string) => { calls.push(m); return { ok: true, revision: 'a'.repeat(64), jobs: [], monitors: [], agents: [], servers: [] } }
  for (const [width, height] of [[220, 65], [40, 18]] as const) {
    await withGateway(component, async ({ screen }) => {
      await waitForFrame(screen, empty); const before = calls.length
      await pressKey(screen, key); expectFrame(screen, [editor]); await pressEscape(screen)
      expect(calls.slice(before).some(m => /(?:\.set|\.create|\.projectWrite)$/.test(m))).toBe(false)
    }, { width, height, rpc })
  }
})
