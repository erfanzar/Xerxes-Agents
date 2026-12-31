// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ITerminalAddon, Terminal } from '@xterm/xterm'

/** Room between lines. Only safe with the drawn renderer: font-drawn block shapes would show it as gaps. */
export const DRAWN_LINE_HEIGHT = 1.15

interface DrawnRenderer extends ITerminalAddon { onContextLoss(listener: () => void): unknown }

/**
 * Draw a visible terminal on the GPU. Block letters, boxes and progress bars are then drawn to fill their cells instead of
 * coming from the font, and output no longer rebuilds the page row by row. A page may hold only a few GPU contexts, so a
 * hidden terminal gives its own back. When the GPU is unavailable or lost, xterm's page renderer takes over.
 */
export function drawOnGpu(xterm: Pick<Terminal, 'loadAddon' | 'options'>, create: () => DrawnRenderer): (() => void) | null {
  let addon: DrawnRenderer | null = null
  const release = (): void => {
    const current = addon
    addon = null
    if (!current) return
    xterm.options.lineHeight = 1
    current.dispose()
  }
  try {
    addon = create()
    addon.onContextLoss(release)
    xterm.loadAddon(addon)
    xterm.options.lineHeight = DRAWN_LINE_HEIGHT
    return release
  } catch {
    // No WebGL2 here (a virtual machine, a blocked driver): the page renderer is still attached and correct.
    try { release() } catch { /* The addon failed before it had anything to release. */ }
    return null
  }
}
