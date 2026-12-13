// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
export const AGENT_SIDEBAR_BREAKPOINT = 120

export const shouldShowAgentSidebar = (terminalWidth: number, agentCount = 0): boolean =>
  agentCount > 0 && terminalWidth >= AGENT_SIDEBAR_BREAKPOINT

export const shouldMountAgentSidebar = (terminalWidth: number, agentCount: number, overlayOpen: boolean): boolean =>
  !overlayOpen && shouldShowAgentSidebar(terminalWidth, agentCount)

export const agentSidebarWidth = (terminalWidth: number, delta = 0): number =>
  Math.max(28, Math.min(terminalWidth - 84, Math.min(36, Math.floor(terminalWidth * 0.25)) + delta))

export const agentContentWidth = (terminalWidth: number, agentCount = 0, railVisible = true, delta = 0): number =>
  railVisible && shouldShowAgentSidebar(terminalWidth, agentCount)
    ? Math.max(1, terminalWidth - agentSidebarWidth(terminalWidth, delta))
    : terminalWidth
