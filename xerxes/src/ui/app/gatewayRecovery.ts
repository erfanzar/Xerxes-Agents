// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
export const GATEWAY_RECOVERY_LIMIT = 3
export const GATEWAY_RECOVERY_WINDOW_MS = 60_000

export interface RecoveryPlan { attempts: number[]; recover: boolean; sid: null | string }

export function planGatewayRecovery(
  liveSid: null | string, recoverSid: null | string, attempts: number[], now: number, restoringSid: null | string = null
): RecoveryPlan {
  const sid = liveSid ?? recoverSid ?? restoringSid
  const recent = attempts.filter(t => now - t < GATEWAY_RECOVERY_WINDOW_MS)
  const recover = Boolean(sid) && recent.length < GATEWAY_RECOVERY_LIMIT
  return { attempts: recover ? [...recent, now] : recent, recover, sid }
}
