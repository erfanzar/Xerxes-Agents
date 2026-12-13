// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { RpcResult } from '../../../lib/rpc.js'
import { patchOverlayState } from '../../overlayStore.js'
import type { SlashCommand } from '../types.js'
import { panelOrNative, rpcCall, words } from './helpers.js'

interface PresetRow extends RpcResult { id: string; name?: string; description?: string; trust?: string; is_default?: boolean; broken?: string }

const sessionPresetCmd = (name: string, help: string, busyWhat: string, msg: string, title: string, preset: string): SlashCommand => ({
  name, help, run: (_arg, ctx) => { if (!ctx.session.guardBusySessionSwitch(busyWhat)) ctx.session.newSession(msg, title, preset) }
})

export const presetCommands: SlashCommand[] = [
  panelOrNative('forge', 'discover, define and run reusable text-template packages', { forge: true }, 'Forge packages', { group: 'tools', usage: '/forge [list|inspect <name> [version]]' }),
  sessionPresetCmd('plugin-creator', 'start a plugin authoring session with examples and Bun verification', 'start Plugin Creator mode', 'Plugin Creator ready — describe the tool you want. Example: build a text-statistics plugin with tests and installation instructions.', 'Plugin Creator', 'plugin-creator'),
  sessionPresetCmd('creator', 'start a fresh visible Creator mode session', 'start Creator mode', 'Creator mode started — describe the agent preset you want to build.', 'Creator mode', 'creator'),
  {
    name: 'preset', group: 'config', aliases: ['presets'],
    help: 'inspect/edit full compositions, select, duplicate, or manage agent presets',
    usage: '/preset [manage|list|use <id>|default <id>|copy <from> <id> [name]|remove <id>|creator]',
    run: (argument, ctx) => {
      const [verb = 'list', ...parts] = words(argument)
      if (verb === 'manage') return patchOverlayState({ presetEditor: true })
      if (verb === 'list') {
        return rpcCall(ctx, 'agentPreset.list', {}, result => {
          if (result.ok === false) return ctx.transcript.sys(String(result.error ?? 'could not load agent presets'))
          const lines = (Array.isArray(result.presets) ? (result.presets as PresetRow[]) : []).map(row => {
            const flags = [row.trust, row.is_default ? 'default' : '', row.broken ? 'broken' : ''].filter(Boolean).join(' · ')
            return `${row.is_default ? '●' : '○'} ${row.name || row.id} \`${row.id}\`${flags ? ` — ${flags}` : ''}${row.broken ? `\n  ${row.broken}` : row.description ? `\n  ${row.description}` : ''}`
          })
          ctx.transcript.page(lines.join('\n') || 'No agent presets are available.', 'Agent presets')
        })
      }
      if (verb === 'use' || verb === 'select' || verb === 'creator' || verb === 'default' || verb === 'remove') {
        const id = verb === 'creator' ? 'creator' : parts[0]
        const label = verb === 'select' || verb === 'creator' ? 'use' : verb
        if (!id) return ctx.transcript.sys(`usage: /preset ${label} <id>`)
        const method = label === 'use' ? 'agentPreset.select' : label === 'default' ? 'agentPreset.setDefault' : 'agentPreset.remove'
        const fallback = label === 'use' ? 'preset selection refused' : label === 'default' ? 'could not set default preset' : 'could not remove preset'
        return rpcCall(ctx, method, { agent_preset: id }, r => {
          const text = r.ok === false ? String(r.error ?? fallback)
            : label === 'use' ? `agent preset \`${String(r.agent_preset ?? id)}\` selected — fixed after the first turn`
            : label === 'default' ? `default agent preset: ${id} (future sessions only)`
            : `removed agent preset \`${id}\``
          label === 'default' ? ctx.transcript.config(text) : ctx.transcript.sys(text)
        })
      }
      if (verb === 'copy') {
        const [from, id, ...name] = parts
        if (!from || !id) return ctx.transcript.sys('usage: /preset copy <from> <id> [display name]')
        return rpcCall(ctx, 'agentPreset.copy', { from, agent_preset: id, ...(name.length ? { name: name.join(' ') } : {}) }, r =>
          ctx.transcript.sys(r.ok === false ? String(r.error ?? 'could not duplicate preset') : `created agent preset \`${id}\`${typeof r.path === 'string' && r.path ? ` at ${r.path}` : ''}`)
        )
      }
      ctx.transcript.sys('usage: /preset [manage|list|use <id>|default <id>|copy <from> <id> [name]|remove <id>|creator]')
    }
  }
]
