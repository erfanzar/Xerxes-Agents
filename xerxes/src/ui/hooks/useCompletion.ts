// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import type { CompletionItem } from '../app/interfaces.js'
import { acpSubcommandCompletions } from '../app/slash/commands/acp.js'
import { SLASH_COMMANDS } from '../app/slash/registry.js'
import { getActiveSwarmSlice } from '../app/swarmStore.js'
import { getUiState } from '../app/uiStore.js'
import { looksLikeSlashCommand } from '../domain/slash.js'
import type { GatewayClient } from '../gatewayClient.js'
import type { CompletionResponse } from '../gatewayTypes.js'
import { rankCompletionItems } from '../lib/completion.js'
import { asRpcResult } from '../lib/rpc.js'
import { swarmSubcommandCompletions } from '../lib/swarmFormat.js'
import type { SlashCatalog } from '../types.js'

interface SkillSuggestionsWire { ok?: boolean; suggestions?: { description?: string; skill_name?: string }[] }
interface IndexedEntry { bare: string; item: CompletionItem; metaLower: string }

const TAB_PATH_RE = /((?:["']?(?:[A-Za-z]:[\\/]|\.{1,2}\/|~\/|\/|@|[^"'`\s]+\/))[^\s]*)$/
const SKILL_ARG_RE = /^\/skill\s+(\S*)$/
const FILE_ARG_RE = /^\/file\s+(.*)$/
const SLASH_ARG_1_RE = /^\/(?:acp|forge|presets?|config|plugins|skills|immortals|swarm|xerxes)\s+\S*$/
const SLASH_ARG_2_RE =
  /^\/(?:acp\s+(?:use|connect|model|mode|config|auth)|forge\s+inspect|presets?\s+(?:use|default|copy|remove)|plugins\s+(?:inspect|enable|disable)|skills\s+inspect|(?:immortals|swarm)\s+kill|xerxes\s+(?:show|approve|reject))\s+\S*(?:\s+\S*)?$/

const isSlashToken = (input: string) => looksLikeSlashCommand(input) && !/\s/.test(input.slice(1))
const commandToken = (input: string) => input.slice(1).split(/\s+/, 1)[0]?.toLowerCase() ?? ''
const bareSlashKey = (value: string) => value.trim().replace(/^\/+/, '').toLowerCase()
const completionKey = (item: CompletionItem) => bareSlashKey(item.text || item.display)

const catalogIndexCache = new WeakMap<SlashCatalog, readonly IndexedEntry[]>()

function indexCatalog(catalog: SlashCatalog): readonly IndexedEntry[] {
  const cached = catalogIndexCache.get(catalog)
  if (cached) return cached
  const groupOf = new Map<string, string>()
  let skillPairs: readonly [string, string][] | undefined
  for (const cat of catalog.categories) {
    const group = cat.name === 'project skills' ? 'skills' : cat.name
    if (!skillPairs && cat.name === 'project skills') skillPairs = cat.pairs
    for (const [name] of cat.pairs) groupOf.set(bareSlashKey(name), group)
  }
  const seen = new Set<string>()
  const entries: IndexedEntry[] = []
  for (const list of [catalog.pairs, skillPairs ?? []]) {
    for (const [name, meta] of list) {
      const bare = bareSlashKey(name)
      if (!bare || seen.has(bare)) continue
      seen.add(bare)
      const trimmed = name.trim(), group = groupOf.get(bare)
      entries.push({
        bare, metaLower: meta.toLowerCase(),
        item: { display: trimmed.replace(/^\/+/, ''), ...(group ? { group } : {}), meta, text: trimmed.startsWith('/') ? trimmed : `/${trimmed}` }
      })
    }
  }
  catalogIndexCache.set(catalog, entries)
  return entries
}

export function slashCompletionsFromCatalog(input: string, catalog: null | SlashCatalog): CompletionItem[] {
  if (!catalog || !isSlashToken(input)) return []
  const prefix = commandToken(input)
  const out: CompletionItem[] = []
  for (const e of indexCatalog(catalog)) {
    if (!prefix || e.bare.startsWith(prefix) || e.bare.includes(prefix) || e.metaLower.includes(prefix)) out.push(e.item)
  }
  return out
}

export function mergeCompletionItems(primary: CompletionItem[], secondary: CompletionItem[]): CompletionItem[] {
  const seen = new Set<string>(), merged: CompletionItem[] = []
  for (const list of [primary, secondary]) {
    for (const item of list) {
      const key = completionKey(item)
      if (!key || seen.has(key)) continue
      seen.add(key); merged.push(item)
    }
  }
  return merged
}

const panelCommands = SLASH_COMMANDS.filter(c => c.group)
const panelCatalog: SlashCatalog = {
  canon: Object.fromEntries(panelCommands.map(c => [`/${c.name}`, `/${c.name}`])),
  pairs: panelCommands.map(c => [`/${c.name}`, c.help ?? '']),
  categories: [...new Set(panelCommands.map(c => c.group!))].map(name => ({
    name, pairs: panelCommands.filter(c => c.group === name).map(c => [`/${c.name}`, c.help ?? ''])
  })),
  skillCount: 0, sub: {}
}

const ALIAS_ENTRIES: readonly { bare: string; item: CompletionItem }[] = SLASH_COMMANDS.flatMap(cmd =>
  (cmd.aliases ?? []).flatMap(alias => {
    const bare = bareSlashKey(alias)
    return bare
      ? [{ bare, item: { display: bare, ...(cmd.group ? { group: cmd.group } : {}), meta: cmd.help ? `${cmd.help} (alias for /${cmd.name})` : `alias for /${cmd.name}`, text: `/${bare}` } }]
      : []
  })
)

const slashAliasCompletions = (input: string): CompletionItem[] => {
  const prefix = isSlashToken(input) ? commandToken(input) : ''
  if (!prefix) return []
  const items: CompletionItem[] = []
  for (const e of ALIAS_ENTRIES) if (e.bare.startsWith(prefix) || e.bare.includes(prefix)) items.push(e.item)
  return items
}

export function tuiSlashCompletions(input: string, catalog: null | SlashCatalog): CompletionItem[] {
  if (/^\/(?:immortals|swarm)\s+/i.test(input)) return swarmSubcommandCompletions(input, getActiveSwarmSlice().status)
  if (/^\/acp\s+/i.test(input)) return acpSubcommandCompletions(input, getUiState().acpBinding)
  return mergeCompletionItems(mergeCompletionItems(slashCompletionsFromCatalog(input, panelCatalog), slashAliasCompletions(input)), slashCompletionsFromCatalog(input, catalog))
}

export function completionRequestForInput(input: string):
  | { method: 'complete.path'; params: { word: string; path_prefix?: string }; replaceFrom: number }
  | { method: 'complete.slash'; params: { text: string }; replaceFrom: number }
  | { method: 'skill_suggestions'; params: { prefix: string }; replaceFrom: number }
  | null {
  const isSlash = looksLikeSlashCommand(input), isSlashName = isSlash && !/\s/.test(input.slice(1))
  const skillArg = input.match(SKILL_ARG_RE)
  if (skillArg) {
    const prefix = skillArg[1] ?? ''
    return { method: 'skill_suggestions', params: { prefix }, replaceFrom: input.length - prefix.length }
  }
  if (SLASH_ARG_1_RE.test(input) || SLASH_ARG_2_RE.test(input)) return { method: 'complete.slash', params: { text: input }, replaceFrom: 1 }
  const fileArg = input.match(FILE_ARG_RE)
  if (fileArg) {
    const word = fileArg[1] || './'
    return { method: 'complete.path', params: { word, path_prefix: word }, replaceFrom: input.length - (fileArg[1]?.length ?? 0) }
  }
  const pathWord = isSlashName ? null : (input.match(TAB_PATH_RE)?.[1] ?? null)
  if ((!isSlashName && !pathWord) || pathWord === '@' || (isSlash && /^\/model(?:\s|$)/.test(input))) return null
  if (isSlashName) return { method: 'complete.slash', params: { text: input }, replaceFrom: 1 }
  return { method: 'complete.path', params: { word: pathWord! }, replaceFrom: input.length - pathWord!.length }
}

const sameItems = (a: readonly CompletionItem[], b: readonly CompletionItem[]): boolean =>
  a.length === b.length && a.every((x, i) => { const y = b[i]!; return x === y || (x.text === y.text && x.display === y.display && x.meta === y.meta && x.group === y.group) })

export function useCompletion(input: string, blocked: boolean, gw: GatewayClient, catalog: null | SlashCatalog = null) {
  const [completions, setCompletions] = useState<CompletionItem[]>([])
  const [compIdx, setCompIdx] = useState(0)
  const [compReplace, setCompReplace] = useState(0)
  const st = useRef({ catalog: null as SlashCatalog | null, dismissed: null as null | string, input: '', latest: '' }).current
  st.latest = input

  const dismissCompletions = useCallback(() => {
    st.dismissed = st.latest
    setCompletions(prev => (prev.length ? [] : prev)); setCompIdx(prev => (prev ? 0 : prev)); setCompReplace(prev => (prev ? 0 : prev))
  }, [st])

  useEffect(() => {
    const setRows = (next: CompletionItem[], replaceFrom: number) => {
      setCompletions(prev => (sameItems(prev, next) ? prev : next))
      setCompIdx(prev => (prev ? 0 : prev))
      setCompReplace(prev => (prev === replaceFrom ? prev : replaceFrom))
    }
    const clear = () => setRows([], 0)

    if (blocked) { st.input = ''; clear(); return }
    if (input === st.input && catalog === st.catalog) return
    st.input = input; st.catalog = catalog

    if (st.dismissed !== null && st.dismissed !== input) st.dismissed = null
    if (st.dismissed === input) { clear(); return }

    const request = completionRequestForInput(input)
    if (!request) { clear(); return }

    const isSlash = request.method === 'complete.slash', isSkill = request.method === 'skill_suggestions'
    const token = isSlash ? commandToken(input) : ''
    const initialLocal = isSlash ? tuiSlashCompletions(input, catalog) : []
    const initialRanked = initialLocal.length ? rankCompletionItems(initialLocal, token) : []
    if (initialRanked.length) setRows(initialRanked, request.replaceFrom)
    else clear()

    const t = setTimeout(() => {
      if (st.input !== input) return
      gw.request<CompletionResponse | SkillSuggestionsWire>(request.method, request.params)
        .then(raw => {
          if (st.input !== input) return
          if (isSkill) {
            const prefix = (request.params as { prefix: string }).prefix.toLowerCase()
            const items = (asRpcResult<SkillSuggestionsWire>(raw)?.suggestions ?? [])
              .filter(row => row.skill_name && row.skill_name.toLowerCase().startsWith(prefix))
              .map(row => ({ display: row.skill_name!, group: 'suggested skills', meta: row.description ?? 'suggested skill', text: row.skill_name! }))
            setRows(items.length ? items : [{ display: 'no suggested skills match', meta: '', text: '' }], request.replaceFrom)
            return
          }
          const r = asRpcResult<CompletionResponse>(raw), remote = r?.items ?? []
          const next = isSlash ? (remote.length ? rankCompletionItems(mergeCompletionItems(initialLocal, remote), token) : initialRanked) : remote
          setRows(next, isSlash ? (r?.replace_from ?? 1) : request.replaceFrom)
        })
        .catch((e: unknown) => {
          if (st.input !== input) return
          if (isSkill) { clear(); return }
          if (initialRanked.length) { setRows(initialRanked, request.replaceFrom); return }
          setRows([{ text: '', display: 'completion unavailable', meta: e instanceof Error && e.message ? e.message : 'unavailable' }], request.replaceFrom)
        })
    }, 60)

    return () => clearTimeout(t)
  }, [blocked, catalog, gw, input, st])

  return useMemo(() => ({ completions, compIdx, setCompIdx, compReplace, dismissCompletions }), [completions, compIdx, compReplace, dismissCompletions])
}
