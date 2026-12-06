// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { testRender } from '@opentui/react/test-utils'
import { act } from 'react'
import { describe, expect, it } from 'vitest'

import {
  ImmortalCrestSprite,
  ImmortalRosterStrip,
  ImmortalSprite,
  MiniProgressBar,
  SectionRuleHeader,
  compileQuadrantGrid,
  memberAccentColor,
  type ImmortalRosterItem
} from '../opentui/immortalSprites.js'
import { DARK_THEME, LIGHT_THEME, themeForAppearance } from '../theme.js'

const renderFrame = async (node: JSX.Element, width = 80, height = 10): Promise<string> => {
  const setup = await testRender(node, { height, width })
  try {
    await setup.flush()
    return setup.captureCharFrame()
  } finally {
    act(() => setup.renderer.destroy())
  }
}

describe('memberAccentColor', () => {
  it('assigns royal gold to coordinators and deterministic jewel accents to workers', () => {
    expect(memberAccentColor('coordinator', DARK_THEME, true)).toBe(DARK_THEME.color.warn)
    expect(memberAccentColor('coordinator', LIGHT_THEME, true)).toBe(LIGHT_THEME.color.warn)

    const a1 = memberAccentColor('palette-theme', DARK_THEME)
    const a2 = memberAccentColor('palette-theme', DARK_THEME)
    expect(a1).toBe(a2)
    expect(a1).toMatch(/^#[0-9a-f]{6}$/i)

    const names = ['daemon-fix', 'layout-chrome', 'monitor', 'overlays-pickers', 'palette-theme', 'transcript-tools', 'verifier']
    const colors = new Set(names.map(name => memberAccentColor(name, DARK_THEME)))
    expect(colors.size).toBeGreaterThanOrEqual(4)
  })

  it('passes WCAG AA (>= 4.5:1) contrast on dark and light Nocturne surfaces', () => {
    const channel = (v: number) => {
      const n = v / 255
      return n <= 0.03928 ? n / 12.92 : ((n + 0.055) / 1.055) ** 2.4
    }
    const luminance = (hex: string) => {
      const n = Number.parseInt(hex.slice(1), 16)
      return 0.2126 * channel((n >> 16) & 0xff) + 0.7152 * channel((n >> 8) & 0xff) + 0.0722 * channel(n & 0xff)
    }
    const contrast = (a: string, b: string) => {
      const la = luminance(a)
      const lb = luminance(b)
      return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05)
    }

    const samples = Array.from({ length: 40 }, (_, index) => `worker-${index}`)
    for (const theme of [DARK_THEME, LIGHT_THEME]) {
      const surfaces = [theme.ds.screen, theme.ds.card, theme.ds.selected]
      for (const name of samples) {
        const accent = memberAccentColor(name, theme)
        for (const bg of surfaces) {
          expect(contrast(accent, bg)).toBeGreaterThanOrEqual(4.5)
        }
      }
      for (const bg of surfaces) {
        expect(contrast(memberAccentColor('coordinator', theme, true), bg)).toBeGreaterThanOrEqual(4.5)
      }
    }
  })
})

describe('compileQuadrantGrid', () => {
  it('maps 2x2 subpixel blocks to exact Unicode Quadrant Blocks while keeping empty subpixels transparent', () => {
    const rows = compileQuadrantGrid([
      ['#ff0000', null, '#00ff00', '#0000ff', null, null],
      [null, '#ff0000', '#0000ff', '#00ff00', null, '#ffff00']
    ])

    expect(rows).toHaveLength(1)
    expect(rows[0]).toEqual([
      { fg: '#ff0000', text: '▚' },
      { bg: '#0000ff', fg: '#00ff00', text: '▚' },
      { fg: '#ffff00', text: '▗' }
    ])
  })

  it('quantizes 3-color filled 2x2 cells smoothly to the lowest-error 2-color quadrant pair', () => {
    const rows = compileQuadrantGrid([
      ['#ffffff', '#f8f8f8'],
      ['#000000', '#000000']
    ])

    expect(rows[0]).toEqual([{ bg: '#000000', fg: '#ffffff', text: '▀' }])
  })
})

describe('ImmortalCrestSprite & ImmortalSprite', () => {
  it('renders a 6-row × 18-col (36x12 subpixel) Option 1 Majestic Persian Simurgh crest that animates when active and shows calm z when idle', async () => {
    const active0 = await renderFrame(<ImmortalCrestSprite active frame={0} t={DARK_THEME} />, 20, 8)
    const active1 = await renderFrame(<ImmortalCrestSprite active frame={1} t={DARK_THEME} />, 20, 8)
    const idle = await renderFrame(<ImmortalCrestSprite active={false} frame={0} t={DARK_THEME} />, 20, 8)

    expect(active0).toMatch(/[▀▄█▌▐▘▝▖▗▞▚▛▜▙▟]/)
    expect(active0).toMatch(/[▌▐▘▝▖▗▞▚▛▜▙▟]/)
    expect(active1).toMatch(/[▀▄█▌▐▘▝▖▗▞▚▛▜▙▟]/)
    expect(active0).not.toBe(active1)
    expect(active0).not.toContain('z')
    expect(idle).toContain('z')
    expect(idle).toMatch(/[▀▄█▌▐▘▝▖▗▞▚▛▜▙▟]/)
  })

  it('renders 3-row × 12-col (24x6 subpixel) Option 1 airborne Simurgh sprites across working, waiting, done, and failed states', async () => {
    const work0 = await renderFrame(<ImmortalSprite frame={0} state="working" t={DARK_THEME} />, 14, 5)
    const work1 = await renderFrame(<ImmortalSprite frame={1} state="working" t={DARK_THEME} />, 14, 5)
    const wait = await renderFrame(<ImmortalSprite coordinator state="waiting" t={DARK_THEME} />, 14, 5)
    const done = await renderFrame(<ImmortalSprite state="done" t={DARK_THEME} />, 14, 5)
    const failed = await renderFrame(<ImmortalSprite state="failed" t={DARK_THEME} />, 14, 5)

    expect(work0).toMatch(/[▀▄█▌▐▘▝▖▗▞▚▛▜▙▟]/)
    expect(work0).toMatch(/[▌▐▘▝▖▗▞▚▛▜▙▟]/)
    expect(work1).toMatch(/[▀▄█▌▐▘▝▖▗▞▚▛▜▙▟]/)
    expect(work0).not.toBe(work1)
    expect(wait).toContain('z')
    expect(done).toMatch(/[▀▄█▌▐▘▝▖▗▞▚▛▜▙▟]/)
    expect(failed).toMatch(/[▀▄█▌▐▘▝▖▗▞▚▛▜▙▟]/)
  })

  it('keeps transparent appearance light/dark detection and leaves empty sprite cells transparent', async () => {
    const lightTransparent = themeForAppearance(LIGHT_THEME, 'transparent')
    expect(memberAccentColor('worker-alpha', lightTransparent)).toBe(memberAccentColor('worker-alpha', LIGHT_THEME))

    const setup = await testRender(<ImmortalCrestSprite active={false} frame={0} t={lightTransparent} />, {
      height: 8,
      width: 20
    })
    try {
      await setup.flush()
      const captured = (
        setup as unknown as {
          captureSpans: () => { lines: { spans: { bg?: { buffer: Record<string, number> }; text: string }[] }[] }
        }
      ).captureSpans()
      const emptyLeadingSpans = captured.lines[0]?.spans.filter(span => span.text.trim() === '') ?? []
      expect(emptyLeadingSpans.length).toBeGreaterThan(0)
      for (const span of emptyLeadingSpans) {
        // Alpha byte (index 3) is 0 for transparent cells.
        expect(span.bg?.buffer['3'] ?? 0).toBe(0)
      }
    } finally {
      act(() => setup.renderer.destroy())
    }
  })
})

describe('ImmortalRosterStrip, SectionRuleHeader & MiniProgressBar', () => {
  const items: ImmortalRosterItem[] = [
    { id: 'coord', isCoordinator: true, name: 'coordinator', state: 'waiting', subtitle: 'posted 2m ago' },
    { id: 'worker-1', name: 'palette-theme', state: 'working', subtitle: '14s · 3 tools' },
    { id: 'worker-2', name: 'verifier', state: 'done', subtitle: 'verified' },
    { id: 'worker-3', name: 'flaky', state: 'failed', subtitle: 'timed out' }
  ]

  it('renders roster items with sprites, coordinator crown, states, subtitles, and selection prompt', async () => {
    const frame = await renderFrame(
      <ImmortalRosterStrip frame={0} items={items} selectedId="worker-1" t={DARK_THEME} />,
      120,
      8
    )

    expect(frame).toContain('coordinator')
    expect(frame).toContain('♛')
    expect(frame).toContain('○ waiting')
    expect(frame).toContain('posted 2m ago')
    expect(frame).toContain('> palette-theme')
    expect(frame).toContain('● working')
    expect(frame).toContain('✓ done')
    expect(frame).toContain('✗ failed')
    expect(frame).toMatch(/[▀▄█]/)
  })

  it('omits pixel sprites cleanly in compact mode', async () => {
    const frame = await renderFrame(<ImmortalRosterStrip compact items={items} t={DARK_THEME} />, 100, 6)

    expect(frame).toContain('coordinator')
    expect(frame).toContain('palette-theme')
    expect(frame).not.toMatch(/[▀▄█]/)
  })

  it('renders SectionRuleHeader with label, metadata, and hairline rule', async () => {
    const frame = await renderFrame(
      <SectionRuleHeader label="Overview" meta="2 of 6 tasks done" t={DARK_THEME} width={60} />,
      60,
      2
    )

    expect(frame).toContain('Overview')
    expect(frame).toContain('2 of 6 tasks done')
    expect(frame).toContain('─')
  })

  it('renders MiniProgressBar with filled and empty cells', async () => {
    const empty = await renderFrame(<MiniProgressBar done={0} t={DARK_THEME} total={4} width={5} />, 10, 2)
    const partial = await renderFrame(<MiniProgressBar done={1} t={DARK_THEME} total={4} width={5} />, 10, 2)
    const full = await renderFrame(<MiniProgressBar done={4} t={DARK_THEME} total={4} width={5} />, 10, 2)

    expect(empty.trim()).toBe('░░░░░')
    expect(partial.trim()).toBe('▓░░░░')
    expect(full.trim()).toBe('▓▓▓▓▓')
  })
})
