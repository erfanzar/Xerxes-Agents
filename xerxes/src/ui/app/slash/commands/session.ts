// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { $appearance, saveAppearance } from '../../appearance.js'
import { introMsg, toTranscriptMessages } from '../../../domain/messages.js'
import { TUI_SESSION_MODEL_FLAG } from '../../../domain/slash.js'
import type { ConfigSetResponse, SessionCompressResponse } from '../../../gatewayTypes.js'
import { appendTranscriptMessage, capTranscriptHistory } from '../../../lib/messages.js'
import { fmtK } from '../../../lib/text.js'
import type { SessionInfo } from '../../../types.js'
import { DEFAULT_INDICATOR_STYLE, INDICATOR_STYLES, type IndicatorStyle } from '../../interfaces.js'
import { patchOverlayState } from '../../overlayStore.js'
import { patchUiState } from '../../uiStore.js'
import type { SlashCommand } from '../types.js'
import { configModeCmd, confirmAction, nativeCmd, overlayCmd, rpcCall } from './helpers.js'

const TUI_SESSION_RE = new RegExp(`(?:^|\\s)${TUI_SESSION_MODEL_FLAG}(?=\\s|$)`, 'g')
const stripModelFlag = (arg: string) => arg.trim().replace(TUI_SESSION_RE, ' ').replace(/\s+/g, ' ').trim()
const FAST_MODES = new Set(['', 'status', 'normal', 'fast', 'on', 'off', 'toggle'])
const BUSY_MODES = new Set(['', 'status', 'queue', 'steer', 'interrupt'])
const VOICE_MODES = new Set(['', 'on', 'off', 'tts', 'status'])
const INDICATOR_SET = new Set<string>(['', ...INDICATOR_STYLES])
const withModel = (info: SessionInfo | null | undefined, model: string): SessionInfo => info ? { ...info, model } : { model, skills: {}, tools: {} }
let savingAppearance = false

export const sessionCommands: SlashCommand[] = [
  {
    name: 'appearance', group: 'session', usage: '/appearance [transparent|chrome]',
    help: 'toggle Transparent (default) / Chrome terminal background (saved locally)',
    run: (arg, ctx) => {
      const value = arg.trim().toLowerCase() || ($appearance.get() === 'chrome' ? 'transparent' : 'chrome')
      if (value !== 'chrome' && value !== 'transparent') return ctx.transcript.sys('Usage: /appearance [transparent|chrome] — no argument toggles the design.')
      if (savingAppearance) return
      savingAppearance = true
      void saveAppearance(value)
        .then(() => patchUiState({ notice: { level: 'info', text: value === 'transparent' ? 'Transparent appearance saved locally. Uses your terminal background; window opacity is controlled by your terminal.' : 'Chrome appearance saved locally.' } }))
        .catch(() => patchUiState({ notice: { level: 'error', text: 'Could not save appearance. Check permissions on your local Xerxes home and retry.' } }))
        .finally(() => { savingAppearance = false })
    }
  },
  {
    name: 'background', aliases: ['bg'], help: 'detach this chat into Agent View; optionally send an instruction first',
    run: (arg, ctx) => { if (arg.trim()) ctx.transcript.dispatch(arg.trim()); patchOverlayState({ sessions: true }) }
  },
  {
    name: 'model', group: 'config', help: 'change or show model',
    run: (arg, ctx) => {
      if (ctx.session.guardBusySessionSwitch('change models')) return
      if (!arg.trim()) return patchOverlayState({ modelPicker: true })
      const switchModel = (confirm_expensive_model = false) =>
        rpcCall<ConfigSetResponse>(ctx, 'config.set', { confirm_expensive_model, key: 'model', session_id: ctx.sid, value: stripModelFlag(arg) }, r => {
          if (r.confirm_required) {
            return confirmAction({
              confirmLabel: 'Switch anyway', danger: true, title: 'Expensive model selection',
              detail: r.confirm_message || r.warning || 'This model has unusually high known pricing.',
              onConfirm: () => switchModel(true)
            })
          }
          if (!r.value) return ctx.transcript.sys('error: invalid response: model switch')
          const model = r.value
          ctx.transcript.config(`model → ${model}`); ctx.local.maybeWarn(r)
          patchUiState(s => ({ ...s, info: withModel(s.info, model) }))
          ctx.transcript.setHistoryItems(items => items.map(item => item.kind === 'intro' ? { ...item, info: withModel(item.info, model) } : item))
        })
      switchModel()
    }
  },
  {
    name: 'sessions', aliases: ['switch', 'session', 'resume'], group: 'session', help: 'browse, switch, or resume sessions',
    run: (arg, ctx) => {
      const trimmed = arg.trim()
      if (trimmed.toLowerCase() === 'new') return ctx.session.newLiveSession()
      if (!trimmed) return patchOverlayState({ sessions: true })
      if (!ctx.session.guardBusySessionSwitch('switch sessions')) ctx.session.resumeById(trimmed)
    }
  },
  {
    name: 'personality', help: 'switch personality for this session',
    run: (arg, ctx) => {
      if (!arg) return
      rpcCall<ConfigSetResponse>(ctx, 'config.set', { key: 'personality', session_id: ctx.sid, value: arg }, r => {
        if (r.history_reset) ctx.session.resetVisibleHistory(r.info ?? null)
        ctx.transcript.sys(`personality: ${r.value || 'default'}${r.history_reset ? ' · transcript cleared' : ''}`)
        ctx.local.maybeWarn(r)
      })
    }
  },
  {
    name: 'compress', help: 'compress transcript',
    run: (arg, ctx) => rpcCall<SessionCompressResponse>(ctx, 'session.compress', { session_id: ctx.sid, ...(arg ? { focus_topic: arg } : {}) }, r => {
      if (Array.isArray(r.messages)) {
        const rows = toTranscriptMessages(r.messages)
        ctx.transcript.setHistoryItems(capTranscriptHistory(r.info ? [introMsg(r.info), ...rows] : rows))
      }
      if (r.info) patchUiState({ info: r.info })
      if (r.usage) patchUiState(s => ({ ...s, usage: { ...s.usage, ...r.usage } }))
      if (r.summary?.headline) {
        if (!r.summary.noop) {
          const detail = r.summary.token_line ? `Conversation compacted · ${r.summary.token_line}` : 'Conversation compacted'
          ctx.transcript.setHistoryItems(prev => appendTranscriptMessage(prev, { kind: 'compaction', role: 'system', text: detail }))
        } else {
          ctx.transcript.setHistoryItems(prev => {
            const last = prev[prev.length - 1]
            return last?.kind === 'compaction' && /^Compaction ended\.?$/i.test(last.text.trim()) ? prev.slice(0, -1) : prev
          })
          ctx.transcript.sys(r.summary.headline)
          if (r.summary.token_line) ctx.transcript.sys(`  ${r.summary.token_line}`)
        }
        if (r.summary.note) ctx.transcript.sys(`  ${r.summary.note}`)
        return
      }
      ctx.transcript.sys((r.removed ?? 0) <= 0 ? 'nothing to compress' : `compressed ${r.removed} messages${r.usage?.total ? ` · ${fmtK(r.usage.total)} tok` : ''}`)
    })
  },
  {
    name: 'branch', aliases: ['fork'], help: 'branch the session; --through-turn N selects a completed retained turn',
    run: (arg, ctx) => {
      if (ctx.session.guardBusySessionSwitch('branch the session')) return
      rpcCall<{ ok?: boolean; error?: string; session?: { id?: string } }>(ctx, 'slash', { command: `/branch ${arg}`.trim() }, r => {
        if (r.ok !== true || typeof r.session?.id !== 'string' || !r.session.id) throw new Error(r.error ?? 'Branch creation returned no session')
        ctx.session.resumeById(r.session.id, { keepCurrent: true })
      })
    }
  },
  {
    name: 'voice', help: 'report voice capture availability in this client',
    run: (arg, ctx) => ctx.transcript.sys(VOICE_MODES.has((arg ?? '').trim().toLowerCase()) ? 'voice capture is not implemented in this native Bun TUI; recording shortcuts are disabled.' : 'usage: /voice [on|off|tts|status]')
  },
  configModeCmd({
    name: 'skin', help: 'switch theme skin (fires skin.changed)', normalize: a => a,
    formatGet: v => `skin: ${v || 'default'}`, onSet: (r, _v, ctx) => { if (r.value) ctx.transcript.sys(`skin → ${r.value}`) }
  }),
  configModeCmd({
    name: 'indicator', help: 'pick the busy indicator: kaomoji (default), emoji, unicode (braille), or ascii',
    usage: `/indicator [${INDICATOR_STYLES.join('|')}]`, valid: INDICATOR_SET, usageMsg: `usage: /indicator [${INDICATOR_STYLES.join('|')}]`,
    formatGet: v => `indicator: ${v || DEFAULT_INDICATOR_STYLE}`,
    onSet: (r, val, ctx) => { if (r.value) { patchUiState({ indicatorStyle: val as IndicatorStyle }); ctx.transcript.sys(`indicator → ${r.value}`) } }
  }),
  nativeCmd('delegate', 'how eagerly this task uses agents and workflows: /delegate off|auto|eager (auto by default)', 'Agents'),
  nativeCmd('yolo', 'toggle accept-all tool approvals for the live daemon', 'YOLO', { fixed: true }),
  nativeCmd('ultra', 'turn ultra mode on: maximum thinking every turn (use /ultra off to disable)', 'ultra'),
  {
    name: 'reasoning', aliases: ['thinking', 'effort'], group: 'config', help: 'pick reasoning effort from the levels this model supports',
    run: (arg, ctx) => {
      if (!arg) return patchOverlayState({ reasoningPicker: true })
      rpcCall<ConfigSetResponse>(ctx, 'config.set', { key: 'reasoning', session_id: ctx.sid, value: arg }, r => {
        if (!r.value) return
        const effort = r.info?.reasoning_effort || (!['hide', 'show'].includes(r.value) ? r.value : '')
        if (effort) patchUiState(s => ({ ...s, info: s.info ? { ...s.info, reasoning_effort: effort } : s.info }))
        if (r.value === 'hide' || r.value === 'show') {
          const show = r.value === 'show'
          patchUiState(s => ({ ...s, sections: { ...s.sections, thinking: show ? 'expanded' : 'hidden' }, showReasoning: show }))
        }
        ctx.transcript.config(`reasoning: ${r.value}`)
      })
    }
  },
  configModeCmd({
    name: 'fast', help: 'toggle fast mode [normal|fast|status|on|off|toggle]', withSession: true, statusWord: true,
    valid: FAST_MODES, usageMsg: 'usage: /fast [normal|fast|status|on|off|toggle]', formatGet: v => `fast mode: ${v === 'fast' ? 'fast' : 'normal'}`,
    onSet: (r, _v, ctx) => {
      const next = r.value === 'fast' ? 'fast' : 'normal'
      ctx.transcript.sys(`fast mode: ${next}`)
      patchUiState(s => ({ ...s, info: s.info ? { ...s.info, fast: next === 'fast', service_tier: next === 'fast' ? 'priority' : '' } : s.info }))
    }
  }),
  configModeCmd({
    name: 'busy', help: 'control busy enter mode [queue|steer|interrupt|status]', statusWord: true,
    valid: BUSY_MODES, usageMsg: 'usage: /busy [queue|steer|interrupt|status]', formatGet: v => `busy input mode: ${v || 'interrupt'}`,
    onSet: (r, val, ctx) => ctx.transcript.sys(`busy input mode: ${r.value || val}`)
  }),
  {
    name: 'verbose', help: 'cycle verbose tool-output mode (updates live agent)',
    run: (arg, ctx) => rpcCall<ConfigSetResponse>(ctx, 'config.set', { key: 'verbose', session_id: ctx.sid, value: arg || 'cycle' }, r => r.value && ctx.transcript.sys(`verbose: ${r.value}`))
  },
  overlayCmd('usage', 'session statistics + plan limits for every imported provider (opens a popup; works mid-turn)', { usage: true }, { group: 'info' })
]
