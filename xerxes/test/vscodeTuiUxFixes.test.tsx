// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { parseColor, RGBA } from '@opentui/core'
import { afterEach, describe, expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import type { Snapshot } from '../src/desktop/renderer/store.js'
import type { OverlayState } from '../src/ui/app/interfaces.js'
import { getOverlayState, openOverlayIfUnblocked, OVERLAY_FLAG_KEYS, patchOverlayState, resetOverlayState } from '../src/ui/app/overlayStore.js'
import { resetSideQuestionStore } from '../src/ui/app/sideQuestionStore.js'
import { resetUiState } from '../src/ui/app/uiStore.js'
import { dismissOverlayForCtrlC, shouldFallThroughForScroll } from '../src/ui/app/useInputHandlers.js'
import { shortenWorkspacePath } from '../src/ui/opentui/appChrome.js'
import { toRenderableColor } from '../src/ui/opentui/primitives.js'
import { collectSideQuestionModelOptions, filterSideQuestionModels } from '../src/ui/opentui/sideQuestionOverlay.js'
import { DARK_THEME, LIGHT_THEME, normalizeThemeForAnsiLightTerminal } from '../src/ui/theme.js'
import { pickTargetHost, type TargetHostCandidate } from '../src/vscode/hostTarget.js'
import { SideQuestionCard } from '../src/vscode/ui/SideQuestionCard.js'
import { nextHistoryCursor, VscodeChat } from '../src/vscode/ui/VscodeApp.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const SRC_ROOT = join(import.meta.dir, '../src')
const readSrc = (rel: string): string => readFileSync(join(SRC_ROOT, rel), 'utf8')
const makeSnapshot = (o: Partial<Snapshot> = {}): Snapshot => ({
  connection: 'online', cwd: '/repo', model: 'claude-opus-4-6', currentAgentPreset: 'default', agentPresets: [],
  models: [{ id: 'claude-opus-4-6', label: 'Claude Opus 4.6', provider: 'Anthropic' }, { id: 'gemini-2.5-flash', label: 'Gemini 2.5 Flash', provider: 'Google' }],
  reasoningLevels: [], contextTokens: null, contextMax: null, ttftMs: null, tokensPerSecond: null, llmDurationMs: 0, llmSteps: 0,
  toolDurationMs: 0, toolSteps: 0, inputTokens: 0, outputTokens: 0, metricPhase: null, metricPhaseStartedAt: null, cacheHitRate: null,
  sessions: [], live: [], fleet: [], skillSuggestions: [], creatorTrace: [], backgroundJobs: [], currentId: 's1',
  currentTitle: 'Refactor extension sidebar', sessionKey: 'sk-1', branch: 'main', daemonWarning: null, costUsd: null, mcpStatus: {},
  goal: '', approval: null, question: null, interactionHidden: false, planMode: false, turnActive: false, turnFailed: false,
  turnSeconds: 0, blocks: [], error: null, tab: 'activity', turnCount: 0, queue: [], changes: [], plan: null, log: [], failed: null,
  settingsOpen: false, settingsTab: 'general', paletteOpen: false, commands: [], pickerOpen: false, wsMenuOpen: false,
  sessionMenu: null, streamThinking: true, taskModalOpen: false, providers: [], providerModels: {}, providerModelLoading: [],
  providerModelWarnings: {}, providerTypes: [], permissionMode: '', snippets: {},
  runMode: null, runModeKnown: true, runModeSaving: false, featuredModels: [], heldMessages: [], unfinishedLocal: null, pickerTab: null, localSetup: { status: null, job: null, then: null, last: null, error: '', loading: false }, ...o,
})
const renderChat = (o?: Partial<Snapshot>) => renderToStaticMarkup(createElement(VscodeChat, { snap: makeSnapshot(o) }))

afterEach(() => { resetOverlayState(); resetUiState(); resetSideQuestionStore() })

describe('VS Code extension UI/UX fixes', () => {
  test('extension.ts loads vscode.css LAST and vscode.css outranks desktop :not(#id) styles', () => {
    const ext = readSrc('vscode/extension.ts')
    const [layoutIdx, vibesIdx, neoIdx, vscodeIdx] = ['renderer/layout.css', 'renderer/vibes.css', 'renderer/neo.css', 'vscode.css'].map(f => ext.indexOf(`asset('${f}')`))
    expect(layoutIdx).toBeGreaterThan(-1)
    expect(vibesIdx).toBeGreaterThan(layoutIdx!)
    expect(neoIdx).toBeGreaterThan(vibesIdx!)
    expect(vscodeIdx).toBeGreaterThan(neoIdx!)
    expectMarkupContainsAll(readSrc('vscode/ui/vscode.css'), [
      ":root[data-host='vscode']:not(#vscode-host):not(#vscode-layer){",
      ":root[data-host='vscode'][data-high-contrast]:not(#vscode-host):not(#vscode-layer){",
      'width:100%;max-width:none;height:100%;max-height:none;flex-direction:column;border:0;border-radius:0',
      'padding:14px 14px 24px', 'display:flex;flex-direction:column;gap:6px',
    ])
  })

  test('VscodeChat drives SideQuestionCard from store with no duplicate local btwBySession or ⌘; listener', () => {
    const src = readSrc('vscode/ui/VscodeApp.tsx')
    expect(src).not.toContain('btwBySession')
    expect(src).not.toContain("event.key === ';'")
    const openHtml = renderChat({ sideQuestionOpen: true, sideQuestionTurns: [{ requestId: 'sq-store-1', question: 'Where does CSS load?', answer: 'In `extension.ts`.', model: 'gemini-2.5-flash', status: 'done' }] })
    expectMarkupContainsAll(openHtml, ['class="xv-btw"', 'Where does CSS load?', 'extension.ts'])
    expect(renderChat({ sideQuestionOpen: false })).not.toContain('class="xv-btw"')
  })

  test('SideQuestionCard places model picker on dedicated .xv-btw__bar subrow so Copy/Clear/Close stay visible in 300px sidebars', () => {
    const html = renderToStaticMarkup(createElement(SideQuestionCard, { snap: makeSnapshot({ sideQuestionOpen: true, sideQuestionTurns: [{ requestId: 'sq-1', question: 'Check sidebar?', answer: 'Looks clean.', status: 'done' }] }) }))
    const headEnd = html.indexOf('</header>'), head = html.slice(0, headEnd), barIdx = html.indexOf('class="xv-btw__bar"')
    expectMarkupContainsAll(head, ['class="xv-btw__actions"', 'Copy', 'Clear', 'aria-label="Close side question"'])
    expect(head).not.toContain('xv-btw__model-btn')
    expect(barIdx).toBeGreaterThan(headEnd)
    expect(html.slice(barIdx)).toContain('xv-btw__model-btn')
    expectMarkupContainsAll(readSrc('vscode/ui/vscode.css'), ['@container (max-width:420px)', '.xv-btw__badge{display:none}'])
  })

  test('pickTargetHost routes commands to active/visible host instead of broadcasting, and extension.ts uses it', () => {
    const mk = (id: string, o: Partial<TargetHostCandidate>): TargetHostCandidate & { id: string } => ({ id, surface: 'panel', isVisible: () => false, isActive: () => false, lastActiveAt: 1, ...o })
    const view = mk('sidebar', { surface: 'view', isVisible: () => true, lastActiveAt: 2 })
    const panelActive = mk('panel-1', { isVisible: () => true, isActive: () => true, lastActiveAt: 3 })
    const panelBg = mk('panel-2', { lastActiveAt: 10 })
    expect(pickTargetHost([view, panelActive, panelBg])?.id).toBe('panel-1')
    expect(pickTargetHost([view, panelBg])?.id).toBe('sidebar')
    expect(pickTargetHost([mk('sidebar', { surface: 'view' }), panelBg])?.id).toBe('sidebar')
    expect(pickTargetHost([])).toBeUndefined()
    const ext = readSrc('vscode/extension.ts')
    expect(ext).toContain('const target = pickTargetHost(hosts)')
    for (const ch of ['desktop:menu', 'desktop:compose']) expect(ext).not.toContain(`for (const entry of hosts) void entry.webview.postMessage({ kind: 'push', channel: '${ch}'`)
  })

  test('History cursor never becomes -1 on empty list and 300px header drops duplicate Ask aside pill', () => {
    for (const [args, out] of [[[0, 0, 1], 0], [[0, 0, -1], 0], [[-1, 0, 1], 0], [[0, 3, 1], 1], [[2, 3, 1], 2], [[0, 3, -1], 0]] as const) {
      expect(nextHistoryCursor(args[0], args[1], args[2])).toBe(out)
    }
    const html = renderChat(), s = html.indexOf('<header class="xv-head">'), header = html.slice(s, html.indexOf('</header>', s))
    expect(header).not.toContain('Ask aside')
    expect(header).toContain('class="xv-dot"')
  })
})

describe('OpenTUI terminal UI/UX pure invariants', () => {
  test('Apple Terminal light mode emits valid #rrggbb hex strings (never ansi256 / neon magenta) and primitives coerce defensively', () => {
    const normalized = normalizeThemeForAnsiLightTerminal(LIGHT_THEME, { TERM_PROGRAM: 'Apple_Terminal' } as NodeJS.ProcessEnv, true)
    for (const [role, value] of Object.entries(normalized.color)) {
      expect(value, `role ${role} must not emit ansi256(...)`).not.toMatch(/^ansi256\(/i)
      expect(value, `role ${role} must be valid hex`).toMatch(/^#[0-9a-f]{6}$/i)
      const parsed = parseColor(value)
      expect(parsed.r === 1 && parsed.g === 0 && parsed.b === 1, `role ${role} fell back to magenta`).toBe(false)
    }
    expect(toRenderableColor('ansi256(240)')).toBeInstanceOf(RGBA)
    expect(toRenderableColor('rgb(16, 32, 48)')).toBeInstanceOf(RGBA)
  })

  test('Ctrl+C declaratively dismisses ALL 36 OVERLAY_FLAG_KEYS without silently swallowing any', () => {
    expect(OVERLAY_FLAG_KEYS.length).toBeGreaterThanOrEqual(36)
    const fixtures: Record<string, unknown> = {
      approval: { command: 'rm -rf /tmp/x', description: 'test', requestId: 'req-a' },
      clarify: { question: 'Choose?', requestId: 'req-c' }, confirm: { title: 'Confirm?', onConfirm: () => undefined },
      copyPicker: { items: [] }, pager: { lines: ['line'], offset: 0 },
      secret: { envVar: 'API_KEY', prompt: 'Key', requestId: 'req-sec' }, sudo: { prompt: 'sudo', requestId: 'req-sudo' },
    }
    const directHandled = new Set(['clarify', 'approval', 'sudo', 'secret'])
    for (const key of OVERLAY_FLAG_KEYS) {
      resetOverlayState()
      patchOverlayState({ [key]: fixtures[key] ?? true } as Partial<OverlayState>)
      const calls: string[] = []
      const handled = dismissOverlayForCtrlC(getOverlayState(), {
        answerClarify: () => calls.push('clarify'), denyApproval: () => calls.push('approval'),
        cancelSudo: () => calls.push('sudo'), cancelSecret: () => calls.push('secret'),
        patchOverlay: patch => { calls.push(`patch:${Object.keys(patch).join(',')}`); patchOverlayState(patch) },
      })
      expect(handled, `Ctrl+C must handle overlay key "${key}"`).toBe(true)
      expect(calls.length, `Ctrl+C must invoke handler for "${key}"`).toBe(1)
      if (!directHandled.has(key)) expect(Boolean(getOverlayState()[key]), `overlay "${key}" should be closed`).toBe(false)
    }
  })

  test('approval PgUp/PgDn scroll isolation, openOverlayIfUnblocked, workspace path shortening, theme scrims, and side-question model filtering', () => {
    const base = { downArrow: false, pageDown: false, pageUp: true, shift: false, upArrow: false, wheelDown: false, wheelUp: false }
    for (const [k, a, out] of [[base, true, false], [{ ...base, pageUp: false, pageDown: true }, true, false], [{ ...base, shift: true }, true, true], [base, false, true], [{ ...base, pageUp: false, wheelUp: true }, true, true]] as const) {
      expect(shouldFallThroughForScroll(k, { approvalActive: a })).toBe(out)
    }
    resetOverlayState()
    expect(openOverlayIfUnblocked({ goal: true })).toBe(true)
    expect(openOverlayIfUnblocked({ modelPicker: true })).toBe(false)
    expect(getOverlayState().modelPicker).toBe(false)
    expect(shortenWorkspacePath('~/Documents/Projects/Xerxes-Agents', 22)).toBe('~/…/Xerxes-Agents')
    expect(shortenWorkspacePath('~/short', 22)).toBe('~/short')
    expect(DARK_THEME.ds.scrim).toBe('#000000cc')
    expect(LIGHT_THEME.ds.scrim).not.toBe('#000000cc')
    expect(DARK_THEME.color.overlayBg).not.toBe(DARK_THEME.color.statusBg)
    expect(LIGHT_THEME.color.overlayBg).not.toBe(LIGHT_THEME.color.statusBg)
    const dir = join(SRC_ROOT, 'ui/opentui')
    for (const file of readdirSync(dir).filter(n => n.endsWith('.tsx'))) {
      expect(readFileSync(join(dir, file), 'utf8'), `${file} must use t.ds.scrim instead of hardcoded #000000cc`).not.toContain('#000000cc')
    }
    const candidates = collectSideQuestionModelOptions({ model: 'claude-opus-4-6', providers: [{ slug: 'anthropic', name: 'Anthropic', models: ['claude-opus-4-6', 'claude-haiku-4-5'] }, { slug: 'google', name: 'Google', models: ['gemini-2.5-flash', 'gemini-2.5-pro'] }] } as never, 'claude-opus-4-6', '')
    expect(filterSideQuestionModels(candidates, 'flash').map(i => i.id)).toEqual(['gemini-2.5-flash'])
  })
})
