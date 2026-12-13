// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { parseSlashCommand } from '../domain/slash.js'
import type { SlashExecResponse } from '../gatewayTypes.js'
import { promoteSlashToUserMessage } from '../lib/messages.js'
import { asCommandDispatch, rpcErrorMessage } from '../lib/rpc.js'
import type { SlashHandlerContext } from './interfaces.js'
import { isSkillTurnCommand } from './skillCatalog.js'
import { renderSlashText } from './slash/nativeSlash.js'
import { findSlashCommand } from './slash/registry.js'
import type { SlashRunCtx } from './slash/types.js'
import { getUiState } from './uiStore.js'

export function createSlashHandler(ctx: SlashHandlerContext): (cmd: string) => boolean {
  const { gw } = ctx.gateway, { catalog } = ctx.local, { send, sys } = ctx.transcript

  const dispatch = (cmd: string, flight: number, visited: ReadonlySet<string>): boolean => {
    const ui = getUiState(), sid = ui.sid, parsed = parseSlashCommand(cmd)
    const argTail = parsed.arg ? ` ${parsed.arg}` : ''
    const pageTitle = parsed.name ? parsed.name[0]!.toUpperCase() + parsed.name.slice(1) : 'Command'
    const nextVisited = parsed.name ? new Set([...visited, parsed.name.toLowerCase()]) : visited

    const followAlias = (rawTarget: string): boolean => {
      const target = rawTarget.startsWith('/') ? rawTarget : `/${rawTarget}`
      const targetName = parseSlashCommand(target).name
      if (!targetName || nextVisited.has(targetName)) {
        sys(`error: command alias loop for /${parsed.name || targetName || 'command'}`)
        return true
      }
      return dispatch(`${target}${argTail}`, flight, nextVisited)
    }

    const stale = () => flight !== ctx.slashFlightRef.current || getUiState().sid !== sid
    const guarded = <T>(fn: (r: T) => void) => (r: null | T): void => { if (!stale() && r) fn(r) }
    const guardedErr = (e: unknown) => { if (!stale()) sys(`error: ${rpcErrorMessage(e)}`) }
    const runCtx: SlashRunCtx = { ...ctx, flight, guarded, guardedErr, sid, stale, ui }

    const found = findSlashCommand(parsed.name)
    if (found) { found.run(parsed.arg, runCtx, cmd); return true }

    if (catalog?.canon) {
      const needle = `/${parsed.name}`.toLowerCase(), entries = Object.entries(catalog.canon)
      const exact = entries.find(([alias]) => alias.toLowerCase() === needle)?.[1]
      if (exact) {
        if (exact.toLowerCase() !== needle) return followAlias(exact)
      } else {
        const matches = [...new Set(entries.filter(([alias]) => alias.startsWith(needle)).map(([, canon]) => canon))]
        if (matches.length === 1 && matches[0]!.toLowerCase() !== needle) return followAlias(matches[0]!)
        if (matches.length > 1) {
          sys(`ambiguous command: ${matches.slice(0, 6).join(', ')}${matches.length > 6 ? ', …' : ''}`)
          return true
        }
      }
    }

    if (isSkillTurnCommand(catalog, cmd)) {
      ctx.transcript.setHistoryItems(items => promoteSlashToUserMessage(items, cmd.trim()))
    }

    gw.request<SlashExecResponse>('slash.exec', { command: cmd.slice(1), session_id: sid })
      .then(r => { if (!stale()) renderSlashText(ctx.transcript, r, pageTitle) })
      .catch(() => {
        gw.request('command.dispatch', { arg: parsed.arg, name: parsed.name, session_id: sid })
          .then((raw: unknown) => {
            if (stale() || renderSlashText(ctx.transcript, raw as SlashExecResponse, pageTitle)) return
            const d = asCommandDispatch(raw)
            if (!d) return
            if (d.type === 'exec' || d.type === 'plugin') { if (d.output?.trim()) sys(d.output.trim()) }
            else if (d.type === 'alias') followAlias(d.target)
            else if (d.type === 'skill') {
              sys(`⚡ loading skill: ${d.name}`)
              d.message?.trim() ? send(d.message) : sys(`/${parsed.name}: skill payload missing message`)
            } else if (d.type === 'send') {
              if (d.notice?.trim()) sys(d.notice)
              d.message?.trim() ? send(d.message) : sys(`/${parsed.name}: empty message`)
            } else if (d.type === 'prefill') {
              if (d.notice?.trim()) sys(d.notice)
              if (d.message) ctx.composer.setInput(d.message)
            }
          })
          .catch(guardedErr)
      })
    return true
  }

  return (cmd: string): boolean => dispatch(cmd, ++ctx.slashFlightRef.current, new Set())
}
