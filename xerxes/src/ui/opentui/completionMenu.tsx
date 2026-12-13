// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
// Bounded in-flow slash/path completion menu rendered directly above the composer.
import { useStore } from '@nanostores/react'
import { createTextAttributes } from '@opentui/core'
import { useTerminalDimensions } from '@opentui/react'

import type { CompletionItem } from '../app/interfaces.js'
import { $uiTheme } from '../app/uiStore.js'
import { GLYPH } from '../domain/nocturne.js'
import { COMPLETION_MENU_MAX_ROWS, completionColumns, completionMenuRows, completionMeta, isCompletionMenuVisible } from '../lib/completion.js'
import { stringWidth } from '../lib/terminalRuntime.opentui.js'
import { compactPreview } from '../lib/text.js'
import { windowItems } from './overlayLayout.js'

const BOLD = createTextAttributes({ bold: true })

export interface CompletionMenuProps { compIdx: number; completions: CompletionItem[]; query?: string; width: number }

function matchParts(display: string, query: string): [string, string, string] {
  const needle = query.replace(/^[/@]+/, '')
  const at = needle ? display.toLowerCase().indexOf(needle.toLowerCase()) : -1
  return at < 0 ? [display, '', ''] : [display.slice(0, at), display.slice(at, at + needle.length), display.slice(at + needle.length)]
}

/** Completion menu over the current composer draft. */
export function CompletionMenu({ compIdx, completions, query = '', width }: CompletionMenuProps) {
  const t = useStore($uiTheme)
  const { height } = useTerminalDimensions()
  const visible = completionMenuRows(COMPLETION_MENU_MAX_ROWS, height)
  if (!completions.length || !isCompletionMenuVisible(height)) return null

  let budget = Math.min(visible, completions.length)
  if (budget > 1 && budget < completions.length && budget + 1 > visible) budget--
  const { items, offset } = windowItems(completions, compIdx, budget)
  const { metaWidth, nameWidth } = completionColumns(completions, width)
  const hidden = completions.length - items.length
  const token = query.replace(/^[/@]+/, ''), sigil = query.startsWith('@') ? '@' : '/'

  return (
    <box flexDirection="column" flexShrink={0} width="100%">
      {items.map((item, i) => {
        const active = offset + i === compIdx
        const meta = metaWidth > 0 ? completionMeta(item.meta, metaWidth) : ''
        const name = compactPreview(item.display.replace(/^[/@]/, ''), nameWidth)
        const [before, hit, after] = matchParts(name, token)
        const pad = ' '.repeat(Math.max(0, nameWidth - stringWidth(name)))
        const attr = active ? BOLD : undefined, fg = active ? t.color.accent : t.ds.secondary
        return (
          <box flexDirection="row" flexShrink={0} height={1} key={`${item.text}:${item.display}`} paddingLeft={1} paddingRight={1} width="100%">
            <text flexShrink={0} truncate width="100%" wrapMode="none">
              <span attributes={attr} fg={active ? t.color.accent : t.ds.separator}>{`${sigil} `}</span>
              <span attributes={attr} fg={fg}>{before}</span>
              <span attributes={hit || active ? BOLD : undefined} fg={t.color.accent}>{hit}</span>
              <span attributes={attr} fg={fg}>{after + pad}</span>
              {meta ? <span fg={t.ds.meta}>{`  ${meta}`}</span> : null}
            </text>
          </box>
        )
      })}
      {hidden > 0 && items.length < visible ? (
        <box flexDirection="row" flexShrink={0} height={1} paddingLeft={1} paddingRight={1} width="100%">
          <text flexShrink={0} truncate width="100%" wrapMode="none">
            <span fg={t.ds.caption}>{`+${hidden} more`}</span>
            <span fg={t.ds.separator}>{`  ${GLYPH.separator} `}</span>
            <span fg={t.ds.caption}>{`${compIdx + 1}/${completions.length}`}</span>
          </text>
        </box>
      ) : null}
    </box>
  )
}
