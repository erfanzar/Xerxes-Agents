// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { ConfigGetValueResponse, ConfigSetResponse } from '../../../gatewayTypes.js'
import type { RpcResult } from '../../../lib/rpc.js'
import type { OverlayState } from '../../interfaces.js'
import { patchOverlayState } from '../../overlayStore.js'
import { runNativeSlash } from '../nativeSlash.js'
import type { SlashCommand, SlashRunCtx } from '../types.js'

export type CommandMeta = Omit<SlashCommand, 'name' | 'run'>
export const words = (arg: string): string[] => arg.trim().split(/\s+/).filter(Boolean)
export const clip50 = (s: string): string => (s.length > 50 ? `${s.slice(0, 50)}…` : s)

export const rpcCall = <T extends RpcResult = RpcResult>(
  ctx: SlashRunCtx, method: string, params: Record<string, unknown>, onOk: (result: T) => void
): void => { void ctx.gateway.rpc<T>(method, params).then(ctx.guarded<T>(onOk)).catch(ctx.guardedErr) }

export const confirmAction = (
  confirm: Omit<NonNullable<OverlayState['confirm']>, 'cancelLabel'> & { cancelLabel?: string }, skip = false
): void => { const full = { cancelLabel: 'Cancel', ...confirm }; skip ? full.onConfirm() : patchOverlayState({ confirm: full }) }

export const requireSid = (ctx: SlashRunCtx, msg = 'no active session'): string | null =>
  ctx.sid ? ctx.sid : (ctx.transcript.sys(msg), null)

export const persistDisplayPref = (ctx: SlashRunCtx, key: string, value: string, label: string): void => {
  void ctx.gateway.rpc<ConfigSetResponse>('config.set', { key, value }).catch(error => {
    if (!ctx.stale()) ctx.transcript.sys(`${label}: could not save preference (${error instanceof Error ? error.message : String(error)})`)
  })
}

export const nativeCmd = (
  name: string, help: string, title: string, opts?: CommandMeta & { bare?: string; cmd?: string; fixed?: boolean }
): SlashCommand => {
  const { bare, cmd, fixed, ...meta } = opts ?? {}
  return { name, help, ...meta, run: (arg, ctx) => {
    const t = arg.trim(), base = cmd ?? name
    runNativeSlash(ctx, fixed ? base : t ? `${base} ${t}` : (bare ?? base), title)
  } }
}

export const overlayCmd = (
  name: string, help: string, patch: Partial<OverlayState>, opts?: CommandMeta & { rejectArgs?: boolean | 'trim' }
): SlashCommand => {
  const { rejectArgs, ...meta } = opts ?? {}
  return { name, help, ...meta, run: (arg, ctx) => {
    if (rejectArgs && (rejectArgs === 'trim' ? arg.trim() : arg)) return ctx.transcript.sys(`usage: /${name}`)
    patchOverlayState(patch)
  } }
}

export const panelOrNative = (
  name: string, help: string, patch: Partial<OverlayState>, title: string, opts?: CommandMeta
): SlashCommand => ({
  name, help, ...opts,
  run: (arg, ctx) => { const t = arg.trim(); t ? runNativeSlash(ctx, `${name} ${t}`, title) : patchOverlayState(patch) }
})

export const nativeUnavailable = (ctx: SlashRunCtx, detail: string): void =>
  ctx.transcript.sys(`unavailable in the native Bun daemon: ${detail}`)

export const configModeCmd = (spec: {
  name: string; help: string; usage?: string; withSession?: boolean; statusWord?: boolean
  valid?: ReadonlySet<string>; usageMsg?: string; normalize?: (arg: string) => string
  formatGet: (val: string) => string; onSet: (r: ConfigSetResponse, val: string, ctx: SlashRunCtx) => void
}): SlashCommand => ({
  name: spec.name, help: spec.help, ...(spec.usage ? { usage: spec.usage } : {}),
  run: (arg, ctx) => {
    const val = spec.normalize ? spec.normalize(arg) : arg.trim().toLowerCase()
    const base = spec.withSession ? { key: spec.name, session_id: ctx.sid } : { key: spec.name }
    if (spec.valid && !spec.valid.has(val)) return ctx.transcript.sys(spec.usageMsg ?? `usage: /${spec.name}`)
    if (!val || (spec.statusWord && val === 'status')) {
      return rpcCall<ConfigGetValueResponse>(ctx, 'config.get', base, r => ctx.transcript.sys(spec.formatGet(r.value ?? '')))
    }
    rpcCall<ConfigSetResponse>(ctx, 'config.set', { ...base, value: val }, r => spec.onSet(r, val, ctx))
  }
})
