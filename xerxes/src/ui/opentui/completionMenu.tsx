// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** @jsxImportSource @opentui/react */
//
// The slash/path completion menu, rendered in-flow directly above the
// composer.
//
// It stays in-flow rather than becoming an overlay on purpose: the menu must
// read as attached to the input, and an absolutely-positioned overlay
// resolves against the layout root, so anchoring it would need a measured
// ref and would lag by a frame every time the textarea grows.
//
// What went wrong before was never the in-flow placement — it was that the
// menu had no bounded height. A row cap of 10 over variable-height rows let
// word-wrapped skill descriptions grow it past the terminal, and because
// every ancestor up to the footer is flexShrink={0}, Yoga had nothing to give
// and pushed the composer and footer off-screen. Fixed height, fixed rows,
// nothing to shrink.
//
// Raw <box>/<text>/<span> rather than the Box/Text primitives: `Text` accepts
// no width and hardcodes flexShrink={0}, which is exactly what stopped the
// name column from yielding and let descriptions wrap with a hanging indent
// that shifted per command name. Every picker drops to raw elements for the
// same reason.
import { useStore } from '@nanostores/react'
import { createTextAttributes } from '@opentui/core'
import { useTerminalDimensions } from '@opentui/react'

import type { CompletionItem } from '../app/interfaces.js'
import { $uiTheme } from '../app/uiStore.js'
import { GLYPH } from '../domain/nocturne.js'
import { completionColumns, completionMenuRows, completionMeta, COMPLETION_MENU_MAX_ROWS, isCompletionMenuVisible } from '../lib/completion.js'
import { stringWidth } from '../lib/terminalRuntime.opentui.js'
import { compactPreview } from '../lib/text.js'

import { windowItems } from './overlayLayout.js'

const BOLD = createTextAttributes({ bold: true })

export interface CompletionMenuProps {
  compIdx: number
  completions: CompletionItem[]
  /**
   * The token being completed. Used to highlight the matched substring IN
   * PLACE — the canvas is explicit that the list must not re-order under your
   * fingers while you type, so the match is marked where it sits rather than
   * being floated to the top.
   */
  query?: string
  width: number
}

/** Split `display` around the first case-insensitive hit of `query`. */
function matchParts(display: string, query: string): [string, string, string] {
  const needle = query.replace(/^[/@]+/, '')

  if (!needle) {
    return [display, '', '']
  }

  const at = display.toLowerCase().indexOf(needle.toLowerCase())

  return at < 0 ? [display, '', ''] : [display.slice(0, at), display.slice(at, at + needle.length), display.slice(at + needle.length)]
}

/**
 * The completion menu — a view over your draft, never its owner.
 *
 * ⎋ closes the list and leaves what you typed sitting in the composer exactly
 * as typed, which is why the header says so out loud: the one thing people
 * fear about an autocomplete popup is that dismissing it eats the sentence.
 */
export function CompletionMenu({ compIdx, completions, query = '', width }: CompletionMenuProps) {
  const t = useStore($uiTheme)
  const { height } = useTerminalDimensions()
  const visible = completionMenuRows(COMPLETION_MENU_MAX_ROWS, height)

  if (!completions.length || !isCompletionMenuVisible(height)) {
    return null
  }

  // Window around the selection, reserving one row for overflow count when
  // items extend past the viewport.
  let budget = Math.min(visible, completions.length)
  if (budget > 1 && budget < completions.length && budget + 1 > visible) {
    budget--
  }
  const windowed = windowItems(completions, compIdx, budget)

  const { items, offset } = windowed
  const { metaWidth, nameWidth } = completionColumns(completions, width)
  const above = offset
  const below = completions.length - offset - items.length
  const hidden = above + below
  const showMore = hidden > 0 && items.length < visible
  const token = query.replace(/^[/@]+/, '')
  const sigil = query.startsWith('@') ? '@' : '/'

  return (
    <box
      flexDirection="column"
      flexShrink={0}
      width="100%"
    >
      {items.map((item, i) => {
        const active = offset + i === compIdx
        const meta = metaWidth > 0 ? completionMeta(item.meta, metaWidth) : ''
        const name = compactPreview(item.display.replace(/^[/@]/, ''), nameWidth)
        const [before, hit, after] = matchParts(name, token)
        const pad = ' '.repeat(Math.max(0, nameWidth - stringWidth(name)))

        return (
          <box
            flexDirection="row"
            flexShrink={0}
            height={1}
            key={`${item.text}:${item.display}`}
            paddingLeft={1}
            paddingRight={1}
            width="100%"
          >
            <text flexShrink={0} truncate width="100%" wrapMode="none">
              <span attributes={active ? BOLD : undefined} fg={active ? t.color.accent : t.ds.separator}>
                {`${sigil} `}
              </span>
              <span attributes={active ? BOLD : undefined} fg={active ? t.color.accent : t.ds.secondary}>
                {before}
              </span>
              <span attributes={hit || active ? BOLD : undefined} fg={t.color.accent}>
                {hit}
              </span>
              <span attributes={active ? BOLD : undefined} fg={active ? t.color.accent : t.ds.secondary}>
                {after + pad}
              </span>
              {meta ? <span fg={t.ds.meta}>{`  ${meta}`}</span> : null}
            </text>
          </box>
        )
      })}
      {showMore ? (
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
