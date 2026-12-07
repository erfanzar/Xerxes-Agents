// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useCallback, useEffect, useRef, useState } from 'react'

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

/** Wire shape of the daemon's skill_suggestions RPC (daemon/server.ts). */
interface SkillSuggestionsWire {
  ok?: boolean
  suggestions?: { description?: string; skill_name?: string }[]
}

const TAB_PATH_RE = /((?:["']?(?:[A-Za-z]:[\\/]|\.{1,2}\/|~\/|\/|@|[^"'`\s]+\/))[^\s]*)$/

const commandToken = (input: string) => input.slice(1).split(/\s+/, 1)[0]?.toLowerCase() ?? ''

const bareSlashKey = (value: string) => value.trim().replace(/^\/+/, '').toLowerCase()

const completionKey = (item: CompletionItem) => bareSlashKey(item.text || item.display)

export function slashCompletionsFromCatalog(input: string, catalog: null | SlashCatalog): CompletionItem[] {
  if (!catalog || !looksLikeSlashCommand(input) || /\s/.test(input.slice(1))) {
    return []
  }

  const prefix = commandToken(input)

  // Category per command name, so the menu can rank by group. Skills are no
  // longer hoisted to the front here — `rankCompletionItems` owns ordering,
  // and a hoist would only fight it.
  const groupOf = new Map<string, string>()
  const skillPairs = catalog.categories.find(category => category.name === 'project skills')?.pairs ?? []

  for (const category of catalog.categories) {
    const group = category.name === 'project skills' ? 'skills' : category.name

    for (const [name] of category.pairs) {
      groupOf.set(bareSlashKey(name), group)
    }
  }

  const seen = new Set<string>()
  const pairs: [string, string][] = []
  for (const pair of [...catalog.pairs, ...skillPairs]) {
    const key = bareSlashKey(pair[0])
    if (!key || seen.has(key)) continue
    seen.add(key)
    pairs.push(pair)
  }

  return pairs
    .filter(([name, meta]) => {
      // Local candidates follow the same ladder as rankCompletionItems:
      // name prefix → name substring → description ("skill body") hit. The
      // ranker owns ordering; this filter only decides what reaches it.
      const bare = bareSlashKey(name)
      if (!prefix || bare.startsWith(prefix)) {
        return true
      }
      return bare.includes(prefix) || meta.toLowerCase().includes(prefix)
    })
    .map(([name, meta]) => {
      const trimmed = name.trim()
      const group = groupOf.get(bareSlashKey(trimmed))

      return {
        display: trimmed.replace(/^\/+/, ''),
        ...(group ? { group } : {}),
        meta,
        text: trimmed.startsWith('/') ? trimmed : `/${trimmed}`
      }
    })
}

export function mergeCompletionItems(primary: CompletionItem[], secondary: CompletionItem[]): CompletionItem[] {
  const seen = new Set<string>()
  const merged: CompletionItem[] = []

  for (const item of [...primary, ...secondary]) {
    const key = completionKey(item)

    if (!key || seen.has(key)) {
      continue
    }

    seen.add(key)
    merged.push(item)
  }

  return merged
}

const panelCommands = SLASH_COMMANDS.filter(command => command.group)
const panelCatalog: SlashCatalog = {
  canon: Object.fromEntries(panelCommands.map(command => [`/${command.name}`, `/${command.name}`])),
  pairs: panelCommands.map(command => [`/${command.name}`, command.help ?? '']),
  categories: [...new Set(panelCommands.map(command => command.group!))].map(name => ({
    name, pairs: panelCommands.filter(command => command.group === name).map(command => [`/${command.name}`, command.help ?? '']),
  })),
  skillCount: 0, sub: {},
}

const slashAliasCompletions = (input: string): CompletionItem[] => {
  if (!looksLikeSlashCommand(input) || /\s/.test(input.slice(1))) {
    return []
  }
  const prefix = commandToken(input)
  if (!prefix) {
    return []
  }
  const items: CompletionItem[] = []
  for (const command of SLASH_COMMANDS) {
    for (const alias of command.aliases ?? []) {
      const bare = bareSlashKey(alias)
      if (!bare || (!bare.startsWith(prefix) && !bare.includes(prefix))) {
        continue
      }
      items.push({
        display: bare,
        ...(command.group ? { group: command.group } : {}),
        meta: command.help ? `${command.help} (alias for /${command.name})` : `alias for /${command.name}`,
        text: `/${bare}`
      })
    }
  }
  return items
}

/** Panel navigation belongs to the client, even with an older or unavailable daemon catalog. */
export function tuiSlashCompletions(input: string, catalog: null | SlashCatalog): CompletionItem[] {
  if (/^\/(?:immortals|swarm)\s+/i.test(input)) {
    return swarmSubcommandCompletions(input, getActiveSwarmSlice().status)
  }
  if (/^\/acp\s+/i.test(input)) {
    return acpSubcommandCompletions(input, getUiState().acpBinding)
  }
  return mergeCompletionItems(
    mergeCompletionItems(slashCompletionsFromCatalog(input, panelCatalog), slashAliasCompletions(input)),
    slashCompletionsFromCatalog(input, catalog)
  )
}

export function completionRequestForInput(
  input: string
):
  | { method: 'complete.path'; params: { word: string; path_prefix?: string }; replaceFrom: number }
  | { method: 'complete.slash'; params: { text: string }; replaceFrom: number }
  | { method: 'skill_suggestions'; params: { prefix: string }; replaceFrom: number }
  | null {
  const isSlashCommand = looksLikeSlashCommand(input)
  const isSlashName = isSlashCommand && !/\s/.test(input.slice(1))

  // `/skill <prefix>` completes skill ARGUMENTS from the daemon's
  // context-aware suggestions (the desktop GUI already consumes this RPC).
  const skillArg = input.match(/^\/skill\s+(\S*)$/)
  if (skillArg) {
    const prefix = skillArg[1] ?? ''
    return {
      method: 'skill_suggestions',
      params: { prefix },
      replaceFrom: input.length - prefix.length
    }
  }

  // These argument candidates are owned by the daemon, including package
  // versions and preset IDs. Keep the complete command in the replacement.
  if (/^\/(?:acp|forge|presets?|config|plugins|skills|immortals|swarm|xerxes)\s+\S*$/.test(input)
    || /^\/(?:acp\s+(?:use|connect|model|mode|config|auth)|forge\s+inspect|presets?\s+(?:use|default|copy|remove)|plugins\s+(?:inspect|enable|disable)|skills\s+inspect|(?:immortals|swarm)\s+kill|xerxes\s+(?:show|approve|reject))\s+\S*(?:\s+\S*)?$/.test(input)) {
    return { method: 'complete.slash', params: { text: input }, replaceFrom: 1 }
  }
  const fileArg = input.match(/^\/file\s+(.*)$/)
  if (fileArg) return { method: 'complete.path', params: { word: fileArg[1] || './', path_prefix: fileArg[1] || './' }, replaceFrom: input.length - (fileArg[1]?.length ?? 0) }

  const pathWord = isSlashName ? null : (input.match(TAB_PATH_RE)?.[1] ?? null)

  if (!isSlashName && !pathWord) {
    return null
  }

  // Match Grok's file picker: a mention starts searching after the first
  // query character, so a lone `@` never opens an unranked project dump.
  if (pathWord === '@') {
    return null
  }

  // `/model` uses the two-step ModelPicker (real curated IDs).
  // Slash completion here only showed short aliases + vendor/family meta.
  if (isSlashCommand && /^\/model(?:\s|$)/.test(input)) {
    return null
  }

  if (isSlashName) {
    return { method: 'complete.slash', params: { text: input }, replaceFrom: 1 }
  }

  return {
    method: 'complete.path',
    params: { word: pathWord! },
    replaceFrom: input.length - pathWord!.length
  }
}

export function useCompletion(input: string, blocked: boolean, gw: GatewayClient, catalog: null | SlashCatalog = null) {
  const [completions, setCompletions] = useState<CompletionItem[]>([])
  const [compIdx, setCompIdx] = useState(0)
  const [compReplace, setCompReplace] = useState(0)
  const ref = useRef('')
  const catalogRef = useRef<SlashCatalog | null>(null)
  const dismissedInputRef = useRef<null | string>(null)

  const dismissCompletions = useCallback(() => {
    dismissedInputRef.current = input
    setCompletions([])
    setCompIdx(0)
    setCompReplace(0)
  }, [input])

  useEffect(() => {
    const clear = () => {
      setCompletions(prev => (prev.length ? [] : prev))
      setCompIdx(prev => (prev ? 0 : prev))
      setCompReplace(prev => (prev ? 0 : prev))
    }

    if (blocked) {
      ref.current = ''
      clear()

      return
    }

    const catalogChanged = catalog !== catalogRef.current

    if (input === ref.current && !catalogChanged) {
      return
    }

    ref.current = input
    catalogRef.current = catalog

    if (dismissedInputRef.current !== null && dismissedInputRef.current !== input) {
      dismissedInputRef.current = null
    }

    if (dismissedInputRef.current === input) {
      clear()

      return
    }

    const request = completionRequestForInput(input)
    if (!request) {
      clear()

      return
    }

    const initialLocal = request.method === 'complete.slash' ? tuiSlashCompletions(input, catalog) : []
    const isSkillSuggest = request.method === 'skill_suggestions'

    if (initialLocal.length) {
      setCompletions(rankCompletionItems(initialLocal, commandToken(input)))
      setCompIdx(0)
      setCompReplace(request.replaceFrom)
    } else {
      // A request for a different path/slash token must not leave the prior
      // token's rows actionable during the debounce/network window. Without
      // this clear, a quick Tab or Enter could apply a stale completion to the
      // new draft before the matching daemon response arrived.
      clear()
    }

    const t = setTimeout(() => {
      if (ref.current !== input) {
        return
      }

      gw.request<CompletionResponse | SkillSuggestionsWire>(request.method, request.params)
        .then(raw => {
          if (ref.current !== input) {
            return
          }

          if (isSkillSuggest) {
            const r = asRpcResult<SkillSuggestionsWire>(raw)
            const prefix = (request.params as { prefix: string }).prefix.toLowerCase()
            const items = (r?.suggestions ?? [])
              .filter(row => row.skill_name && row.skill_name.toLowerCase().startsWith(prefix))
              .map(row => ({
                display: row.skill_name!,
                group: 'suggested skills',
                meta: row.description ?? 'suggested skill',
                text: row.skill_name!
              }))

            setCompletions(
              items.length
                ? items
                : [{ display: 'no suggested skills match', meta: '', text: '' }]
            )
            setCompIdx(0)
            setCompReplace(request.replaceFrom)
            return
          }

          const r = asRpcResult<CompletionResponse>(raw)

          const remote = r?.items ?? []
          const local = request.method === 'complete.slash' ? tuiSlashCompletions(input, catalog) : []

          setCompletions(
            request.method === 'complete.slash'
              ? rankCompletionItems(mergeCompletionItems(local, remote), commandToken(input))
              : remote
          )
          setCompIdx(0)
          setCompReplace(request.method === 'complete.slash' ? (r?.replace_from ?? 1) : request.replaceFrom)
        })
        .catch((e: unknown) => {
          if (ref.current !== input) {
            return
          }

          if (isSkillSuggest) {
            clear()
            return
          }

          const local = request.method === 'complete.slash' ? tuiSlashCompletions(input, catalog) : []

          if (local.length) {
            setCompletions(rankCompletionItems(local, commandToken(input)))
            setCompIdx(0)
            setCompReplace(request.replaceFrom)
            return
          }

          setCompletions([
            {
              text: '',
              display: 'completion unavailable',
              meta: e instanceof Error && e.message ? e.message : 'unavailable'
            }
          ])
          setCompIdx(0)
          setCompReplace(request.replaceFrom)
        })
    }, 60)

    return () => clearTimeout(t)
  }, [blocked, catalog, gw, input])

  return { completions, compIdx, setCompIdx, compReplace, dismissCompletions }
}
