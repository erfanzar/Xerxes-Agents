// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { NO_CONFIRM_DESTRUCTIVE } from '../../../config/env.js'
import { dailyFortune, randomFortune } from '../../../content/fortunes.js'
import { HOTKEYS } from '../../../content/hotkeys.js'
import { isSectionName, nextDetailsMode, parseDetailsMode, SECTION_NAMES } from '../../../domain/details.js'
import type {
  ConfigGetValueResponse, NativeUpdateStatusResponse, SessionGoalResponse, SessionSaveResponse,
  SessionStatusResponse, SessionSteerResponse, SessionTitleResponse, SessionUndoResponse
} from '../../../gatewayTypes.js'
import { COPY_USAGE, copyableMessages, copyTextToClipboard, formatCopyOutcome, resolveCopyArg } from '../../../lib/copyText.js'
import { parseRemoteMachine } from '../../../lib/machineHandoff.js'
import { detectTerminalNotifyProtocol, sendTerminalNotification } from '../../../lib/terminalNotify.js'
import { applyMouseTracking, forceRedraw } from '../../../lib/terminalRuntime.opentui.js'
import { configureDetectedTerminalKeybindings, configureTerminalKeybindings } from '../../../lib/terminalSetup.js'
import type { MouseTrackingMode } from '../../../lib/terminalTypes.js'
import type { Msg, PanelSection } from '../../../types.js'
import type { StatusBarMode, UiState } from '../../interfaces.js'
import { patchOverlayState } from '../../overlayStore.js'
import { patchUiState } from '../../uiStore.js'
import { runNativeSlash } from '../nativeSlash.js'
import type { SlashCommand, SlashRunCtx } from '../types.js'
import { clip50, confirmAction, overlayCmd, persistDisplayPref, requireSid, rpcCall } from './helpers.js'

const flagFromArg = (arg: string, current: boolean): boolean | null => {
  const m = arg.trim().toLowerCase()
  return !m || m === 'toggle' ? !current : m === 'on' ? true : m === 'off' ? false : null
}
const MOUSE_MODES: Record<string, MouseTrackingMode> = {
  all: 'all', any: 'all', button: 'buttons', buttons: 'buttons', click: 'buttons',
  full: 'all', off: 'off', on: 'all', scroll: 'wheel', wheel: 'wheel'
}
const STATUSBAR_MODES: Record<string, StatusBarMode> = { on: 'top', top: 'top', off: 'off', bottom: 'bottom' }
const RESET_WORDS = new Set(['reset', 'clear', 'default']), CYCLE_WORDS = new Set(['cycle', 'toggle'])
const DETAILS_USAGE = 'usage: /details [hidden|collapsed|expanded|cycle]  or  /details <section> [hidden|collapsed|expanded|reset]'
const DETAILS_SECTION_USAGE = 'usage: /details <section> [hidden|collapsed|expanded|reset]'
const BUN_UPDATE_NEXT_STEPS = [
  'Preview: bun run xerxes update --dry-run --spec <package-or-source-spec>',
  'Apply:   bun run xerxes update --apply --spec <package-or-source-spec>'
]
const HELP_PAGE_WIDTH = 88
const HELP_TUI_ROWS: [string, string][] = [
  ['/details [hidden|collapsed|expanded|cycle]', 'set global agent detail visibility mode'],
  ['/details <section> [hidden|collapsed|expanded|reset]', 'override one section (thinking/tools/activity; agents use /agents)'],
  ['/immortals [<task>|board|status|channels|kill <name|all>|stop]', 'open the Immortals Board or coordinate a multi-agent Immortals force (alias /swarm)'],
  ['/acp [status|list|use|connect|disconnect|model|mode|config|catalog|skills|capabilities|sessions|fork|auth]', 'connect, inspect, or configure external ACP runtimes'],
  ['/artifacts [id-or-name]', 'browse, read, pin, and copy session and goal artifacts (alias /artifact)'],
  ['/btw [question]', 'ask an ephemeral side question without interrupting or polluting chat (alias /side)'],
  ['/appearance [transparent|chrome]', 'toggle or select the locally saved terminal background (default: transparent)'],
  ['/fortune [random|daily]', 'show a random or daily local fortune']
]

/** Format the read-only native daemon update status without implying that an update ran. */
export function formatBunUpdateStatus(response: NativeUpdateStatusResponse): string {
  const summary = response.summary?.trim() || 'local update status was unavailable'
  const steps = response.next_steps?.filter(s => s.trim()) ?? BUN_UPDATE_NEXT_STEPS
  const command = response.command?.trim() || 'bun run xerxes update'
  return ['Bun update status', summary, '', 'No update was run from the TUI.', `Status command: ${command}`, ...steps].join('\n')
}

function formatCommandsPage(sections: PanelSection[]): string {
  const lines: string[] = []
  for (const s of sections) {
    if (lines.length) lines.push('')
    if (s.title) { const h = s.title.toUpperCase(); lines.push(`${h} ${'─'.repeat(Math.max(1, HELP_PAGE_WIDTH - h.length - 1))}`) }
    for (const [cmd, desc] of s.rows ?? []) lines.push(`${desc}${' '.repeat(Math.max(1, HELP_PAGE_WIDTH - desc.length - cmd.length))}${cmd}`)
    if (s.items) lines.push(...s.items)
    if (s.text) lines.push(s.text)
  }
  return lines.join('\n')
}

function displayPrefCmd<T>(spec: {
  name: string; aliases: string[]; help: string; usage: string; prefKey: string
  parse: (arg: string, ui: UiState) => T | null; patch: (next: T) => Partial<UiState>
  prefVal: (next: T) => string; say: (next: T) => string; after?: (next: T) => void
}): SlashCommand {
  return {
    name: spec.name, aliases: spec.aliases, help: spec.help,
    run: (arg, ctx) => {
      const next = spec.parse(arg, ctx.ui)
      if (next === null) return ctx.transcript.sys(spec.usage)
      patchUiState(spec.patch(next))
      persistDisplayPref(ctx, spec.prefKey, spec.prefVal(next), spec.name)
      spec.after?.(next)
      queueMicrotask(() => ctx.transcript.sys(spec.say(next)))
    }
  }
}

const undoExchange = (ctx: SlashRunCtx, sid: string, emptyMsg: string, onRemoved: (removed: number) => void) =>
  rpcCall<SessionUndoResponse>(ctx, 'session.undo', { session_id: sid }, r => {
    const removed = r.removed ?? 0
    if (removed <= 0) return ctx.transcript.sys(emptyMsg)
    ctx.transcript.setHistoryItems((prev: Msg[]) => ctx.transcript.trimLastExchange(prev))
    onRemoved(removed)
  })

export const coreCommands: SlashCommand[] = [
  overlayCmd('features', 'explore capabilities, entry points and current limitations', { capabilities: true }, { group: 'info' }),
  {
    name: 'help', help: 'list commands + hotkeys',
    run: (_arg, ctx) => {
      const sections: PanelSection[] = (ctx.local.catalog?.categories ?? []).map(c => ({ rows: c.pairs, title: c.name }))
      if (ctx.local.catalog?.skillCount) sections.push({ text: `${ctx.local.catalog.skillCount} skill commands available — /skills to browse` })
      sections.push({ rows: HELP_TUI_ROWS, title: 'TUI' }, { rows: HOTKEYS, title: 'Hotkeys' })
      ctx.transcript.page(formatCommandsPage(sections), ctx.ui.theme.brand.helpHeader)
    }
  },
  { name: 'quit', aliases: ['exit'], help: 'exit xerxes', run: (_arg, ctx) => ctx.session.die() },
  {
    name: 'update', help: 'show Bun update status (does not update or exit)',
    run: (_arg, ctx) => {
      ctx.transcript.sys('checking Bun update status…')
      rpcCall<NativeUpdateStatusResponse>(ctx, 'runtime.update_status', {}, r => ctx.transcript.page(formatBunUpdateStatus(r), 'Bun Update'))
    }
  },
  {
    name: 'notify', aliases: ['notifications', 'bell'], help: 'configure or test terminal notifications [on|off|test|status]',
    run: (arg, ctx) => {
      const sub = arg.trim().toLowerCase(), current = ctx.local.bellOnComplete !== false, protocol = detectTerminalNotifyProtocol()
      if (!sub || sub === 'status') {
        const term = process.env.TERM_PROGRAM || process.env.TERM || 'unknown'
        const mux = process.env.TMUX ? ' (tmux passthrough)' : process.env.STY ? ' (screen passthrough)' : ''
        return ctx.transcript.sys(`notifications: ${current ? 'on' : 'off'} · protocol: ${protocol}${mux} · terminal: ${term} · use /notify test to send a banner`)
      }
      if (sub === 'test') {
        const res = sendTerminalNotification({ title: 'Xerxes CLI', body: 'Terminal notifications are working.', bell: true })
        return ctx.transcript.sys(res.sent ? `sent test notification via ${res.protocol}${res.wrapped ? ` (${res.wrapped} passthrough)` : ''}` : 'notifications: stdout is not a TTY; could not emit terminal notification')
      }
      const next = flagFromArg(sub, current)
      if (next === null) return ctx.transcript.sys('usage: /notify [on|off|toggle|test|status]')
      ctx.local.setBellOnComplete?.(next)
      persistDisplayPref(ctx, 'bell_on_complete', next ? 'true' : 'false', 'notify')
      ctx.transcript.sys(`notifications ${next ? 'enabled' : 'disabled'} (${protocol})`)
    }
  },
  displayPrefCmd<MouseTrackingMode>({
    name: 'mouse', aliases: ['scroll'], help: 'set mouse tracking preset [on|off|toggle|wheel|buttons|all]',
    usage: 'usage: /mouse [on|off|toggle|wheel|buttons|all]', prefKey: 'mouse',
    parse: (arg, ui) => { const k = arg.trim().toLowerCase(); return !k || k === 'toggle' ? (ui.mouseTracking === 'off' ? 'all' : 'off') : (MOUSE_MODES[k] ?? null) },
    patch: mouseTracking => ({ mouseTracking }), prefVal: m => m, say: m => `mouse tracking ${m}`, after: applyMouseTracking
  }),
  {
    name: 'clear', aliases: ['new'], help: 'start a new session',
    run: (arg, ctx, cmd) => {
      if (ctx.session.guardBusySessionSwitch('switch sessions')) return
      const isNew = cmd.startsWith('/new'), requestedTitle = isNew ? arg.trim() : ''
      confirmAction({
        cancelLabel: 'No, keep going', confirmLabel: isNew ? 'Yes, start a new session' : 'Yes, clear the session',
        danger: true, detail: 'This ends the current conversation and clears the transcript.',
        title: isNew ? 'Start a new session?' : 'Clear the current session?',
        onConfirm: () => { patchUiState({ status: 'forging session…' }); ctx.session.newSession(isNew ? 'new session started' : undefined, requestedTitle || undefined) }
      }, NO_CONFIRM_DESTRUCTIVE)
    }
  },
  { name: 'redraw', help: 'force a full UI repaint', run: (_arg, ctx) => { forceRedraw(process.stdout); ctx.transcript.sys('ui redrawn') } },
  {
    name: 'status', help: 'show live session info',
    run: (_arg, ctx) => { const sid = requireSid(ctx); if (sid) rpcCall<SessionStatusResponse>(ctx, 'session.status', { session_id: sid }, r => ctx.transcript.page(r.output || '(no status)', 'Status')) }
  },
  {
    name: 'goal', group: 'activity',
    help: 'set or view a goal; unlimited removes limits; --duration 30m or --tokens 100000 sets limits',
    usage: '/goal [<objective>|clear|edit <objective>|pause|resume|unlimited|milestone [<text>|clear]|--duration <Ns|Nm|Nh>|--tokens <count>]',
    run: (arg, ctx) => { const sid = requireSid(ctx); if (sid) rpcCall<SessionGoalResponse>(ctx, 'session.goal', { input: arg, session_id: sid }, r => ctx.transcript.page(r?.text || 'no goal state returned', 'Goal')) }
  },
  {
    name: 'machine', group: 'tools', help: 'remote workspaces: choose SSH config hosts and browse project folders',
    usage: '/machine [add <name> <ssh-target> <absolute-path>|remove <name>|connect <name>|list]',
    run: async (arg, ctx) => {
      const trimmed = arg.trim()
      if (!trimmed) { patchOverlayState({ machinePicker: true }); return }
      if (/^connect\s/.test(trimmed)) {
        try {
          const result = await ctx.gateway.rpc('slash.exec', { command: `machine ${trimmed}` })
          if (ctx.stale()) return
          if (!result?.ok) throw new Error(String(result?.error ?? 'Could not resolve machine'))
          patchOverlayState({ machinePicker: parseRemoteMachine(result.machine).alias })
        } catch (error) { ctx.guardedErr(error) }
        return
      }
      runNativeSlash(ctx, `machine ${trimmed}`, 'Remote workspaces')
    }
  },
  overlayCmd('custom-agents', 'create and edit project specialist definitions', { customAgentEditor: true }, { group: 'config', usage: '/custom-agents' }),
  {
    name: 'title', help: 'set or show current session title',
    run: (arg, ctx) => {
      const sid = requireSid(ctx)
      if (!sid) return
      if (!arg) return rpcCall<SessionTitleResponse>(ctx, 'session.title', { session_id: sid }, r => ctx.transcript.sys((r?.title ?? '').trim() ? `title: ${(r?.title ?? '').trim()}` : 'no title set'))
      const title = arg.trim()
      if (!title) return ctx.transcript.sys('usage: /title <your session title>')
      rpcCall<SessionTitleResponse>(ctx, 'session.title', { session_id: sid, title }, r =>
        ctx.transcript.sys(`session title set: ${(r?.title ?? title).trim()}${r?.pending ? ' (queued while session initializes)' : ''}`)
      )
    }
  },
  displayPrefCmd<boolean>({
    name: 'ui-compact', aliases: ['transcript-compact'], help: 'toggle compact transcript display',
    usage: 'usage: /ui-compact [on|off|toggle]', prefKey: 'compact',
    parse: (arg, ui) => flagFromArg(arg, ui.compact), patch: compact => ({ compact }),
    prefVal: v => (v ? 'on' : 'off'), say: v => `transcript compact display ${v ? 'on' : 'off'}`
  }),
  {
    name: 'details', aliases: ['detail'], help: 'control agent detail visibility (global or per-section)',
    run: (arg, ctx) => {
      const { gateway, transcript, ui } = ctx
      if (!arg) {
        gateway.rpc<ConfigGetValueResponse>('config.get', { key: 'details_mode' }).then(r => {
          if (ctx.stale()) return
          const mode = parseDetailsMode(r?.value) ?? ui.detailsMode
          patchUiState({ detailsMode: mode, detailsModeCommandOverride: false })
          const overrides = SECTION_NAMES.filter(s => ui.sections[s]).map(s => `${s}=${ui.sections[s]}`).join(' ')
          transcript.sys(`details: ${mode}${overrides ? `  (${overrides})` : ''}`)
        }).catch(() => !ctx.stale() && transcript.sys(`details: ${ui.detailsMode}`))
        return
      }
      const [first, second] = arg.trim().toLowerCase().split(/\s+/)
      if (second && isSectionName(first)) {
        const reset = RESET_WORDS.has(second), mode = reset ? null : parseDetailsMode(second)
        if (!reset && !mode) return transcript.sys(DETAILS_SECTION_USAGE)
        const { [first]: _drop, ...rest } = ui.sections
        patchUiState({ sections: mode ? { ...rest, [first]: mode } : rest })
        persistDisplayPref(ctx, `details_mode.${first}`, mode ?? '', `details ${first}`)
        return transcript.sys(`details ${first}: ${mode ?? 'reset'}`)
      }
      const next = CYCLE_WORDS.has(first ?? '') ? nextDetailsMode(ui.detailsMode) : parseDetailsMode(first)
      if (!next) return transcript.sys(DETAILS_USAGE)
      patchUiState({ detailsMode: next, detailsModeCommandOverride: true, sections: Object.fromEntries(SECTION_NAMES.map(s => [s, next])) })
      persistDisplayPref(ctx, 'details_mode', next, 'details')
      transcript.sys(`details: ${next}`)
    }
  },
  {
    name: 'fortune', help: 'local fortune',
    run: (arg, ctx) => {
      const key = arg.trim().toLowerCase()
      ctx.transcript.sys(!arg || key === 'random' ? randomFortune() : key === 'daily' || key === 'stable' || key === 'today' ? dailyFortune(ctx.sid) : 'usage: /fortune [random|daily]')
    }
  },
  {
    name: 'copy', help: 'copy transcript text: /copy [n] · user [n] · last · all (bare = message picker)',
    run: async (arg, ctx) => {
      const { sys } = ctx.transcript
      if (!arg.trim() && ctx.composer.hasSelection) {
        const text = await ctx.composer.selection.copySelection()
        return sys(text ? `copied ${text.length} characters` : `clipboard copy failed — ${COPY_USAGE}`)
      }
      const res = resolveCopyArg(arg, copyableMessages(ctx.local.getHistoryItems()))
      if (res.kind === 'usage') return sys(COPY_USAGE)
      if (res.kind === 'empty') return sys(res.message)
      if (res.kind === 'picker') return patchOverlayState({ copyPicker: { items: res.items } })
      void copyTextToClipboard(res.text)
        .then(o => { if (!ctx.stale()) sys(formatCopyOutcome(o)) })
        .catch(e => { if (!ctx.stale()) sys(`copy failed: ${String(e)}`) })
    }
  },
  { name: 'paste', help: 'attach clipboard image', run: (arg, ctx) => (arg ? ctx.transcript.sys('usage: /paste') : ctx.composer.paste()) },
  overlayCmd('diff', 'open the git diff viewer (F7)', { diff: true }, { rejectArgs: true }),
  overlayCmd('terminals', 'open the terminal viewer (F8)', { terminals: true }, { aliases: ['shells'], group: 'activity', rejectArgs: true }),
  {
    name: 'terminal-setup', help: 'configure IDE terminal keybindings for multiline + undo/redo',
    run: (arg, ctx) => {
      const target = arg.trim().toLowerCase()
      if (target && !['auto', 'cursor', 'vscode', 'windsurf'].includes(target)) return ctx.transcript.sys('usage: /terminal-setup [auto|vscode|cursor|windsurf]')
      const run = !target || target === 'auto' ? configureDetectedTerminalKeybindings() : configureTerminalKeybindings(target as 'cursor' | 'vscode' | 'windsurf')
      void run.then(res => {
        if (ctx.stale()) return
        ctx.transcript.sys(res.message)
        if (res.success && res.requiresRestart) ctx.transcript.sys('restart the IDE terminal for the new keybindings to take effect')
      }).catch(e => { if (!ctx.stale()) ctx.transcript.sys(`terminal setup failed: ${String(e)}`) })
    }
  },
  {
    name: 'logs', help: 'view gateway logs',
    run: (arg, ctx) => {
      const text = ctx.gateway.gw.getLogTail(Math.min(80, Math.max(1, parseInt(arg, 10) || 20)))
      text ? ctx.transcript.page(text, 'Logs') : ctx.transcript.sys('no gateway logs')
    }
  },
  {
    name: 'history', help: 'view current transcript (user + assistant messages)',
    run: (arg, ctx) => {
      const items = ctx.local.getHistoryItems().filter(m => m.role === 'user' || m.role === 'assistant')
      if (!items.length) return ctx.transcript.sys('no conversation yet')
      const preview = Math.max(80, parseInt(arg, 10) || 400)
      ctx.transcript.page(items.map((m, i) => {
        const body = m.text.trim() || (m.tools?.length ? `(${m.tools.length} tool calls)` : '(empty)')
        return `[${m.role === 'user' ? 'You' : 'Xerxes'} #${i + 1}]\n${body.length > preview ? `${body.slice(0, preview).trimEnd()}…` : body}`
      }).join('\n\n'), 'History')
    }
  },
  {
    name: 'save', help: 'save the current transcript to JSON',
    run: (_arg, ctx) => {
      if (!ctx.local.getHistoryItems().some(m => m.role === 'user' || m.role === 'assistant' || m.role === 'tool')) return ctx.transcript.sys('no conversation yet')
      const sid = requireSid(ctx, 'no active session — nothing to save')
      if (sid) rpcCall<SessionSaveResponse>(ctx, 'session.save', { session_id: sid }, r => ctx.transcript.sys(r?.file ? `conversation saved to: ${r.file}` : 'failed to save'))
    }
  },
  displayPrefCmd<StatusBarMode>({
    name: 'statusbar', aliases: ['sb'], help: 'status bar position (on|off|top|bottom)',
    usage: 'usage: /statusbar [on|off|top|bottom|toggle]', prefKey: 'statusbar',
    parse: (arg, ui) => { const m = arg.trim().toLowerCase(); return !m || m === 'toggle' ? (ui.statusBar === 'off' ? 'top' : 'off') : (STATUSBAR_MODES[m] ?? null) },
    patch: statusBar => ({ statusBar }), prefVal: m => m, say: m => `status bar ${m}`
  }),
  {
    name: 'queue', aliases: ['q'], help: 'inspect or enqueue a message',
    run: (arg, ctx) => arg ? (ctx.composer.enqueue(arg), ctx.transcript.sys(`queued: "${clip50(arg)}"`)) : ctx.transcript.sys(`${ctx.composer.queueRef.current.length} queued message(s)`)
  },
  {
    name: 'steer', help: 'inject a message after the next tool call (no interrupt)',
    run: (arg, ctx) => {
      const payload = arg?.trim() ?? ''
      if (!payload) return ctx.transcript.sys('usage: /steer <prompt>')
      if (!ctx.ui.busy || !ctx.sid) { ctx.composer.enqueue(payload); return ctx.transcript.sys(`no active turn — queued for next: "${clip50(payload)}"`) }
      rpcCall<SessionSteerResponse>(ctx, 'session.steer', { session_id: ctx.sid, text: payload }, r =>
        ctx.transcript.sys(r?.status === 'queued' ? `steer queued — arrives after next tool call: "${clip50(payload)}"` : 'steer rejected')
      )
    }
  },
  {
    name: 'undo', help: 'undo last exchange',
    run: (_arg, ctx) => { const sid = requireSid(ctx, 'nothing to undo'); if (sid) undoExchange(ctx, sid, 'nothing to undo', n => ctx.transcript.sys(`undid ${n} messages`)) }
  },
  {
    name: 'retry', help: 'retry last user message',
    run: (_arg, ctx) => {
      const last = ctx.local.getLastUserMsg()
      if (!last) return ctx.transcript.sys('nothing to retry')
      ctx.sid ? undoExchange(ctx, ctx.sid, 'nothing to retry', () => ctx.transcript.send(last)) : ctx.transcript.send(last)
    }
  }
]
