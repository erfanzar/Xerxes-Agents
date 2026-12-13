// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createBridge } from '../desktop/bridgeApi.js'
import { webviewTransport, type WebviewApi } from './webviewTransport.js'

declare function acquireVsCodeApi(): WebviewApi

const transport = webviewTransport(acquireVsCodeApi(), window, factor => {
  document.documentElement.style.zoom = factor === 1 ? '' : String(factor)
})
;(window as unknown as { xerxes: ReturnType<typeof createBridge> }).xerxes = createBridge(transport)
transport.on('desktop:compose', text => {
  if (typeof text === 'string' && text) window.dispatchEvent(new CustomEvent('xerxes:add-context', { detail: text }))
})
