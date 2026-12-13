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

function PanelRuleHeader({ count, label, primary = false, t, width }: { count?: number | string; label: string; primary?: boolean; t: Theme; width: number }) {
  const rule = Math.max(0, Math.floor(width) - stringWidth(count === undefined ? label : `${label} ${GLYPH.separator} ${count}`) - 2)
  return (
    <Box flexShrink={0} height={1} width="100%">
      <Text wrap="truncate-end">
        <Span bold={primary} color={primary ? t.ds.strong : t.ds.secondary}>{label}</Span>
        {count === undefined ? null : <><Span color={t.ds.separator}>{` ${GLYPH.separator} `}</Span><Span color={t.ds.caption}>{String(count)}</Span></>}
        {rule > 0 ? <Span color={t.ds.hairline}>{` ${'─'.repeat(rule)}`}</Span> : null}
      </Text>
    </Box>
  )
}

/** Structured slash-command answer (`/usage`, `/status`, setup) with aligned key/value and meter rows. */
export function PanelMessage({ cols = 100, panel, t, width: fixedWidth, titled = true }: {
  cols?: number; panel: PanelData; t: Theme; width?: number; titled?: boolean
}) {
  const width = fixedWidth ?? panelWidth(cols), inner = width - PANEL_INDENT, margin = titled ? 1 : 0
  return (
    <Box flexDirection="column" flexShrink={0} marginBottom={margin} marginTop={margin}>
      {titled ? <PanelRuleHeader label={panel.title} primary t={t} width={width} /> : null}
      {panel.sections.map((section, index) => {
        const { pad, notePad, cells, meters } = panelMeterLayout(section, inner), h = section.heading
        return (
          <Box flexDirection="column" flexShrink={0} key={index} marginTop={panelSectionGap(section, index)}>
            {section.title ? <PanelRuleHeader count={section.count} label={section.title} t={t} width={width} /> : null}
            {h ? (
              <LeaderRow glyph={h.state === 'active' || h.state === 'failed' ? '●' : '○'} glyphColor={h.state === 'failed' ? t.color.error : h.state === 'active' ? t.color.ok : t.ds.caption} notes={(h.notes ?? []).map(text => ({ text }))} right={h.right} rightColor={h.state === 'failed' ? t.ds.failedText : t.ds.numeric} t={t} target={h.label} targetColor={t.ds.strong} width={width} />
            ) : null}
            <Box flexDirection="column" flexShrink={0} paddingLeft={PANEL_INDENT}>
              {(section.rows ?? []).map(([label, value]) => <LeaderRow glyph="" key={label} label={label.padEnd(pad)} labelColor={t.ds.secondary} quiet right={value} t={t} width={inner} />)}
              {meters.map(({ meter, percent, lines }) => lines ? (
                <Box flexDirection="column" flexShrink={0} key={meter.label}>
                  {lines.map((line, i) => <Text color={i ? t.ds.secondary : t.ds.numeric} key={i} wrap="truncate-end">{line}</Text>)}
                </Box>
              ) : (
                <Box flexShrink={0} height={1} key={meter.label} width="100%">
                  <Text wrap="truncate-end">
                    <Span color={t.ds.secondary}>{`${meter.label.padEnd(pad)}  `}</Span>
                    <Span color={ctxBarColor(percent, t)}>{ctxMeterBar(percent, cells)}</Span>
                    <Span color={t.ds.numeric}>{` ${String(Math.round(percent)).padStart(3)}%`}</Span>
                    {notePad ? <Span color={t.ds.meta}>{`  ${(meter.note ?? '').padEnd(notePad)}`}</Span> : null}
                    {meter.right ? <Span color={t.ds.caption}>{`  ${meter.right}`}</Span> : null}
                  </Text>
                </Box>
              ))}
              {(section.items ?? []).map((item, i) => <Text color={t.ds.prose} key={i} wrap="truncate-end"><Span color={t.ds.caption}>{`${GLYPH.separator} `}</Span>{item}</Text>)}
              {section.text ? <Text color={t.ds.meta} wrap="wrap">{section.text}</Text> : null}
            </Box>
          </Box>
        )
      })}
    </Box>
  )
}
