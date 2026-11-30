// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Runs first in the Xerxes webview: installs `window.xerxes` over the webview
 * channel, then the desktop renderer (loaded next) starts exactly as it does
 * in the app.
 */

import { createBridge } from '../desktop/bridgeApi.js'
import { webviewTransport, type WebviewApi } from './webviewTransport.js'

declare function acquireVsCodeApi(): WebviewApi

// Apply UI scale zoom to the root element (vscode.css uses 100% sizing instead
// of 100vw/100vh so CSS zoom scales edge-to-edge without gaps or clipping).
const transport = webviewTransport(acquireVsCodeApi(), window, factor => {
  document.documentElement.style.zoom = factor === 1 ? '' : String(factor)
})
;(window as unknown as { xerxes: ReturnType<typeof createBridge> }).xerxes = createBridge(transport)
// "Send selection to Xerxes": text from the editor lands in the composer the
// same way the welcome screen's prompts do.
transport.on('desktop:compose', text => {
  if (typeof text === 'string' && text) window.dispatchEvent(new CustomEvent('xerxes:add-context', { detail: text }))
})
