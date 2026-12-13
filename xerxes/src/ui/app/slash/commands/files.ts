// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { getTurnState } from '../../turnStore.js'
import type { SlashCommand } from '../types.js'
import { confirmAction, rpcCall } from './helpers.js'

const SEARCH_USAGE = 'Usage: /search [--session <id>] [--limit 1–500] <text>'

export const fileCommands: SlashCommand[] = [
  {
    name: 'tool-output', group: 'tools', help: 'read tool calls and full received output [list|last|number|id]',
    run: (argument, ctx) => {
      const records = Object.assign({}, ...ctx.local.getHistoryItems().map(m => m.toolRecords ?? {}), getTurnState().toolRecords) as ReturnType<typeof getTurnState>['toolRecords']
      const entries = Object.entries(records), wanted = argument.trim()
      if (!entries.length) return ctx.transcript.sys('No retained tool output in this view. Saved legacy sessions may contain only tool summaries.')
      if (!wanted || wanted === 'list') return ctx.transcript.page(entries.map(([id, rec], i) => `${i + 1}. ${rec.name}${rec.error ? ' · failed' : ''}\n   ${id}`).join('\n') + '\n\n/tool-output last or /tool-output <number> opens a result.', 'Tool outputs')
      const found = wanted === 'last' ? entries.at(-1) : /^\d+$/.test(wanted) ? entries[Number(wanted) - 1] : entries.find(([id]) => id === wanted)
      if (!found) return ctx.transcript.sys('Tool output not found. Use /tool-output list.')
      const [id, rec] = found
      ctx.transcript.page([rec.name, id, rec.args ? `Call\n${rec.args}` : '', rec.reasoning ? `Context\n${rec.reasoning}` : '', rec.error ? `Error\n${rec.error}` : '', `Output\n${rec.result ?? 'No output was retained.'}`].filter(Boolean).join('\n\n'), 'Tool output')
    }
  },
  {
    name: 'search', group: 'session', help: 'search transcripts [--session <id>] [--limit <count>] <text>',
    run: (argument, ctx) => {
      let query = argument.trim(), sessionId: string | undefined, limit = 20
      while (/^--(?:session|limit)(?:\s|$)/.test(query)) {
        const opt = /^--(session|limit)\s+(\S+)(?:\s+|$)/.exec(query)
        if (!opt) return ctx.transcript.sys(SEARCH_USAGE)
        opt[1] === 'session' ? (sessionId = opt[2]) : (limit = Number(opt[2]))
        query = query.slice(opt[0].length).trim()
      }
      if (!query || !Number.isSafeInteger(limit) || limit < 1 || limit > 500) return ctx.transcript.sys(SEARCH_USAGE)
      ctx.transcript.sys('Searching saved conversations…')
      rpcCall(ctx, 'session.search', { query, limit, ...(sessionId ? { session_id: sessionId } : {}) }, result => {
        if (result.ok !== true || !Array.isArray(result.results)) throw new Error(String(result.error ?? 'Search unavailable'))
        const rows = result.results.map((item: unknown) => {
          if (!item || typeof item !== 'object') throw new Error('Invalid search result')
          const h = item as Record<string, unknown>
          return `${h.title || h.session_id} · ${h.updated_at || 'date unavailable'}\n${h.session_id} · message ${h.message_index} · ${h.role}\n${h.excerpt}\n/resume ${h.session_id}`
        })
        const stats = result.stats as Record<string, unknown> | undefined
        ctx.transcript.page([
          `${result.results.length} matches for ${query}${sessionId ? ` in ${sessionId}` : ''} · limit ${limit}`, ...rows,
          stats ? `Search coverage: ${stats.sessions ?? 0} sessions · ${stats.searchable_messages ?? 0} searchable / ${stats.indexed_messages ?? 0} indexed messages · ${stats.truncated_messages ?? 0} truncated` : '',
          stats?.unrecognized_messages ? `${stats.unrecognized_messages} messages could not be indexed.` : '',
          !rows.length ? 'No matching messages.' : 'Use /resume <session id> to open a conversation.'
        ].filter(Boolean).join('\n\n'), 'Transcript search')
      })
    }
  },
  {
    name: 'file', group: 'tools', help: 'preview a workspace text file with line numbers', usage: '/file <path>',
    run: (argument, ctx) => {
      const path = argument.trim()
      if (!path) return ctx.transcript.sys('Usage: /file <workspace-relative path>')
      ctx.transcript.sys(`Reading ${path}…`)
      rpcCall(ctx, 'workspace.filePreview', { path, session_id: ctx.sid }, result => {
        if (result.ok !== true || typeof result.content !== 'string' || typeof result.path !== 'string') throw new Error(String(result.error ?? 'Invalid file preview response'))
        const lines = result.content.split('\n'), w = String(lines.length).length
        ctx.transcript.page(`${result.path}${result.truncated ? '\nPreview limited to 128 KiB; file continues.' : ''}\n\n${lines.map((l, i) => `${String(i + 1).padStart(w)}  ${l}`).join('\n')}`, 'Workspace file')
      })
    }
  },
  {
    name: 'undo-edits', group: 'tools', help: 'reverse recorded agent edits after confirmation', usage: '/undo-edits <recorded path|--all>',
    run: (argument, ctx) => {
      const path = argument.trim()
      if (!path) return ctx.transcript.sys('Usage: /undo-edits <exact recorded path|--all>. Use /diff to review first.')
      confirmAction({
        title: 'Reverse recorded agent edits?', danger: true, confirmLabel: 'Reverse edits',
        detail: `${path === '--all' ? 'All files with reversible edits in this session' : path}. This changes files on disk. Only recorded text edits can be reversed; mismatching files are refused. Use /diff to review first.`,
        onConfirm: () => {
          if (ctx.stale()) return
          rpcCall(ctx, 'changes.undo', { session_id: ctx.sid, path: path === '--all' ? '' : path }, result => {
            const lines = (Array.isArray(result.results) ? result.results : []).map((item: unknown) => {
              if (!item || typeof item !== 'object') return 'Invalid file result'
              const r = item as Record<string, unknown>
              return `${String(r.path ?? 'File')}: ${r.ok === true ? `${String(r.reverted ?? 0)} edits reversed` : String(r.error ?? 'not reversed')}`
            })
            ctx.transcript.page(lines.join('\n') || String(result.error ?? 'No edits reversed.'), 'Recorded edit results')
          })
        }
      })
    }
  }
]
