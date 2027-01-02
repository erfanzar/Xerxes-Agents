// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ToolDefinition } from '../../types/toolCalls.js'

/** Compact model-agnostic schema for privileged desktop control. */
export const COMPUTER_USE_SCHEMA = {
  name: 'computer_use',
  description: 'See and control desktop apps through CuaDriver. This is the only way to control the screen; do not script the UI with osascript, cliclick or similar from a shell. Use silent tools first: never open or focus a window just to inspect a file (use ViewImage for images), and ask before taking over the screen unless the user requested visible desktop control. Start with action="capture", an explicit app and mode="som" or "ax". Xerxes prefers background input and can bring the target to the foreground when needed. If the window is missing or needs focus, use focus_app once, capture the app again and verify the intended window before continuing. The user can keep working in a different app. Yield if they take over your target. Each input uses up the capture: capture again or set capture_after=true on the previous input. Prefer a 1-based element index over pixels. ok means the input was sent, not that it worked. Check unknown outcomes with a fresh capture; never blindly repeat input. If scrolling shows the same content repeatedly, switch to a text page or Find. If CuaDriver is not ready or lacks macOS permissions, tell the user what the error says.',
  parameters: {
    type: 'object',
    additionalProperties: false,
    properties: {
      action: { type: 'string', enum: ['capture', 'click', 'double_click', 'triple_click', 'right_click', 'middle_click', 'mouse_move', 'cursor_position', 'drag', 'scroll', 'type', 'key', 'set_value', 'wait', 'list_apps', 'focus_app'] },
      mode: { type: 'string', enum: ['som', 'vision', 'ax'], default: 'som', description: 'Capture mode: screenshot plus numbered elements, screenshot only, or accessibility tree only.' },
      app: { type: 'string', description: 'App name or bundle identifier. A named capture does not raise the app. Use focus_app to open or raise the intended app when background control cannot reach it, then make a fresh named capture.' },
      window: { type: 'string', description: 'For capture and focus_app with app: the ID or title of one window when the app has several. An ambiguous or unmatched window returns an error that lists the open windows. Capturing does not raise the window.' },
      max_elements: { type: 'integer', minimum: 1, maximum: 1000, default: 100, description: 'Maximum accessibility elements included in a capture response.' },
      element: { type: 'integer', minimum: 1, description: '1-based element index for click, type, set_value, or scroll. Capture again after an action before reusing an index. On capture, pair with text_offset to read the element in the fresh snapshot.' },
      text_offset: { type: 'integer', minimum: 0, maximum: Number.MAX_SAFE_INTEGER, description: 'Named ax/som capture only, with element. Read up to 4096 UTF-16 units of unprotected AXStaticText starting at 0 or the suggested offset. A long label gets a first page automatically. The driver may truncate text.' },
      x: { type: 'integer', minimum: 0, description: 'X coordinate in pixels of the last captured image (window-local for CuaDriver window captures).' },
      y: { type: 'integer', minimum: 0, description: 'Y coordinate in pixels of the last captured image.' },
      start_element: { type: 'integer', minimum: 1, description: '1-based drag start element index.' },
      start_x: { type: 'integer', minimum: 0, description: 'Captured-image pixel drag start X coordinate.' },
      start_y: { type: 'integer', minimum: 0, description: 'Captured-image pixel drag start Y coordinate.' },
      end_element: { type: 'integer', minimum: 1, description: '1-based drag end element index.' },
      end_x: { type: 'integer', minimum: 0, description: 'Captured-image pixel drag end X coordinate.' },
      end_y: { type: 'integer', minimum: 0, description: 'Captured-image pixel drag end Y coordinate.' },
      dx: { type: 'integer', default: 0, description: 'Horizontal scroll delta; positive moves right.' },
      dy: { type: 'integer', default: 0, description: 'Vertical scroll delta; positive moves down. Prefer an element or window-local x/y and a single axis. Untargeted background scrolling needs one eligible window.' },
      text: { type: 'string', description: 'Text to type for action="type".' },
      key: { type: 'string', description: 'Keyboard key or chord for action="key", for example Enter, command+a, or shift+tab.' },
      value: { type: 'string', description: 'Value to set for action="set_value".' },
      ms: { type: 'integer', minimum: 0, maximum: 300000, default: 1000, description: 'Wait duration in milliseconds, up to five minutes.' },
      capture_after: { type: 'boolean', default: false, description: 'Return a fresh capture after the input. It also serves as the capture for the next input.' },
    },
    required: ['action'],
  },
} as const

export const COMPUTER_USE_DEFINITION: ToolDefinition = { type: 'function', function: COMPUTER_USE_SCHEMA }
