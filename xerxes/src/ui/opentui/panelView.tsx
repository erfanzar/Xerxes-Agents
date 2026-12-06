// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { GLYPH } from '../domain/nocturne.js'
import { ctxBarColor, ctxMeterBar } from '../domain/statusFormat.js'
import { PANEL_INDENT, panelMeterLayout, panelSectionGap, panelWidth } from '../lib/panelLayout.js'
import { stringWidth } from '../lib/terminalRuntime.opentui.js'
import type { Theme } from '../theme.js'
import type { PanelData } from '../types.js'

import { LeaderRow } from './nocturne.js'
import { Box, Span, Text } from './primitives.js'

function PanelRuleHeader({
  count,
  label,
  primary = false,
  t,
  width
}: {
  count?: number | string
  label: string
  primary?: boolean
  t: Theme
  width: number
}) {
  const head = count === undefined ? label : `${label} ${GLYPH.separator} ${count}`
  const rule = Math.max(0, Math.floor(width) - stringWidth(head) - 2)

  return (
    <Box flexShrink={0} height={1} width="100%">
      <Text wrap="truncate-end">
        <Span bold={primary} color={primary ? t.ds.strong : t.ds.secondary}>
          {label}
        </Span>
        {count === undefined ? null : (
          <>
            <Span color={t.ds.separator}>{` ${GLYPH.separator} `}</Span>
            <Span color={t.ds.caption}>{String(count)}</Span>
          </>
        )}
        {rule > 0 ? <Span color={t.ds.hairline}>{` ${'─'.repeat(rule)}`}</Span> : null}
      </Text>
    </Box>
  )
}

/**
 * A slash command's structured answer (`/usage`, `/status`, setup): quiet
 * spacing, subtle hairlines, and aligned key/value & meter rows.
 * Line arithmetic lives in `panelLayout.ts`, which the virtual-height estimate shares.
 */
export function PanelMessage({ cols = 100, panel, t, width: fixedWidth, titled = true }: {
  cols?: number
  panel: PanelData
  t: Theme
  /** Exact columns, for a panel inside a dialog rather than the transcript. */
  width?: number
  /** Dialogs carry their own title; the transcript needs the caption. */
  titled?: boolean
}) {
  // A report reads down a column; past ~76 cells the leaders stop guiding the eye.
  const width = fixedWidth ?? panelWidth(cols)
  const inner = width - PANEL_INDENT
  return (
    <Box flexDirection="column" flexShrink={0} marginTop={titled ? 1 : 0} marginBottom={titled ? 1 : 0}>
      {titled ? <PanelRuleHeader label={panel.title} primary t={t} width={width} /> : null}
      {panel.sections.map((section, index) => {
        const { pad, notePad, cells, meters } = panelMeterLayout(section, inner)
        return (
          <Box flexDirection="column" flexShrink={0} key={index} marginTop={panelSectionGap(section, index)}>
            {section.title ? <PanelRuleHeader count={section.count} label={section.title} t={t} width={width} /> : null}
            {section.heading ? (
              <LeaderRow
                glyph={section.heading.state === 'active' || section.heading.state === 'failed' ? '●' : '○'}
                glyphColor={section.heading.state === 'failed' ? t.color.error : section.heading.state === 'active' ? t.color.ok : t.ds.caption}
                notes={(section.heading.notes ?? []).map(note => ({ text: note }))}
                right={section.heading.right}
                rightColor={section.heading.state === 'failed' ? t.ds.failedText : t.ds.numeric}
                t={t}
                target={section.heading.label}
                targetColor={t.ds.strong}
                width={width}
              />
            ) : null}
            <Box flexDirection="column" flexShrink={0} paddingLeft={PANEL_INDENT}>
              {(section.rows ?? []).map(([label, value]) => (
                <LeaderRow glyph="" key={label} label={label.padEnd(pad)} labelColor={t.ds.secondary} quiet right={value} t={t} width={inner} />
              ))}
              {meters.map(({ meter, percent, lines }) => {
                if (lines) {
                  return (
                    <Box key={meter.label} flexDirection="column" flexShrink={0}>
                      {lines.map((line, i) => (
                        <Text key={i} color={i ? t.ds.secondary : t.ds.numeric} wrap="truncate-end">{line}</Text>
                      ))}
                    </Box>
                  )
                }
                return (
                  <Box flexShrink={0} height={1} key={meter.label} width="100%">
                    <Text wrap="truncate-end">
                      <Span color={t.ds.secondary}>{`${meter.label.padEnd(pad)}  `}</Span>
                      <Span color={ctxBarColor(percent, t)}>{ctxMeterBar(percent, cells)}</Span>
                      <Span color={t.ds.numeric}>{` ${String(Math.round(percent)).padStart(3)}%`}</Span>
                      {notePad ? <Span color={t.ds.meta}>{`  ${(meter.note ?? '').padEnd(notePad)}`}</Span> : null}
                      {meter.right ? <Span color={t.ds.caption}>{`  ${meter.right}`}</Span> : null}
                    </Text>
                  </Box>
                )
              })}
              {(section.items ?? []).map((item, itemIndex) => (
                <Text color={t.ds.prose} key={itemIndex} wrap="truncate-end">
                  <Span color={t.ds.caption}>{`${GLYPH.separator} `}</Span>
                  {item}
                </Text>
              ))}
              {section.text ? <Text color={t.ds.meta} wrap="wrap">{section.text}</Text> : null}
            </Box>
          </Box>
        )
      })}
    </Box>
  )
}
