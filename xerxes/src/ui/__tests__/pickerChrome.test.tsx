// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */

import { testRender } from '@opentui/react/test-utils'
import { act } from 'react'
import { describe, expect, it } from 'vitest'

import { InlineSearchRow, KeyboardFooter, searchTail, truncateEnd } from '../opentui/pickerChrome.js'
import { DEFAULT_THEME } from '../theme.js'

describe('compact drawer chrome', () => {
  it('keeps whole characters at both truncation boundaries', () => {
    expect(searchTail('projects/café', 5)).toBe('…café')
    expect(searchTail('projects/cafe\u0301', 5)).toBe('…cafe\u0301')
    expect(searchTail('projects/工程', 5)).toBe('…工程')
    expect(searchTail('abc', 0)).toBe('')
    expect(truncateEnd('e\u0301clair', 2)).toBe('e\u0301…')
  })

  it('shows the search cursor and the way out in an 18-column terminal', async () => {
    const screen = await testRender(
      <box flexDirection="column" width="100%">
        <InlineSearchRow placeholder="Search" value="project-directory/readme" width={18} t={DEFAULT_THEME} />
        <KeyboardFooter hints={[{ key: 'Enter', label: 'select' }, { key: 'Esc', label: 'close' }]} width={18} t={DEFAULT_THEME} />
      </box>,
      { width: 18, height: 4 }
    )
    try {
      await screen.flush()
      const frame = screen.captureCharFrame()
      expect(frame).toContain('readme▎')
      expect(frame).toContain('Esc close')
    } finally {
      act(() => screen.renderer.destroy())
    }
  })
})
