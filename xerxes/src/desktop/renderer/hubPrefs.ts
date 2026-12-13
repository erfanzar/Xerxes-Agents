// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { displayOrigin } from '../hubShared.js'

const LEGACY_HUB_URL_KEY = 'xerxes.desktop.hub-url.v1'
export function clearLegacyHubUrl(): void { try { localStorage.removeItem(LEGACY_HUB_URL_KEY) } catch { /* ignore */ } }
export const hubLabelFor = (origin: string): string => displayOrigin(origin)
