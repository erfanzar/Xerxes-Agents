// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'
import { FactoryModePicker } from '../src/desktop/renderer/FactoryModePicker.js'

for (const selected of [false, true]) {
  const label = selected ? 'Darius Immortals' : 'Harness'
  test(`${label} trigger names the full mode, with only a chevron and no closed menu`, () => {
    const html = renderToStaticMarkup(<FactoryModePicker selected={selected} onChange={() => {}} />)
    expect(html).toContain(`aria-label="Composer mode: ${label}"`)
    expect(html).toContain(`>${label}</span>`)
    if (selected) expect(html).toContain('class="factory-mode-trigger__short">Darius</span>')
    expect(html).toContain('aria-haspopup="menu"')
    expect(html).toContain('aria-expanded="false"')
    expect(html.match(/<svg /g)).toHaveLength(1)
    expect(html).not.toContain('role="menu"')
  })

  test(`${label} menu checks only the selected radio and describes both workflows`, () => {
    const html = renderToStaticMarkup(<FactoryModePicker selected={selected} onChange={() => {}} defaultOpen />)
    expect(html).toContain('aria-expanded="true"')
    expect(html).toContain('role="menu" aria-label="Composer mode"')
    const rows = html.split('role="menuitemradio"').slice(1)
    expect(rows).toHaveLength(2)
    expect(rows[0]).toContain('Work directly in this thread')
    expect(rows[1]).toContain('Review a brief, then build and test in isolation')
    for (const [index, row] of rows.entries()) {
      const checked = selected === (index === 1)
      expect(row).toContain(`aria-checked="${checked}"`)
      expect(row).toContain(`aria-label="${index ? 'Darius Immortals' : 'Harness'}"`)
      expect(row.includes('<svg ')).toBe(checked)
    }
  })
}
