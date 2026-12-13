// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { expect, it } from 'vitest'
import { DeliveryPanel } from '../opentui/deliveryPanel.js'
import { DARK_THEME } from '../theme.js'
import { expectFrame, pressKey, waitForCond, waitForFrame, withGateway } from './support/overlayRenderHarness.js'

const delivery = { id: 'attempt', platform: 'slack', recipient: 'builds', state: 'uncertain', attempts: 2, content: 'Build completed' }

it.each([[150, 40], [40, 18]])('requires an explicit reconciliation decision at %ix%i', (width, height) =>
  withGateway(<DeliveryPanel t={DARK_THEME} scheduleId="job" onClose={() => {}} />, async ({ screen, rpc }) => {
    await waitForFrame(screen, 'Build completed')
    await pressKey(screen, 's'); expect(rpc).not.toHaveBeenCalledWith('schedule.delivery.send', expect.anything())
    await pressKey(screen, 't'); expectFrame(screen, ['duplicate message']); expect(rpc).not.toHaveBeenCalledWith('schedule.delivery.resolve', expect.anything())
    await pressKey(screen, 'RETURN')
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('schedule.delivery.resolve', { schedule_id: 'job', delivery_id: 'attempt', attempts: 2, decision: 'retry' }))
    expect(rpc).not.toHaveBeenCalledWith('schedule.delivery.send', expect.anything())
  }, { width, height, rpc: async m => m === 'schedule.deliveries' ? { ok: true, deliveries: [delivery] } : { ok: true, delivery } }))

it('keeps send failures visible after refresh', () => {
  const row = { ...delivery, state: 'pending' }
  return withGateway(<DeliveryPanel t={DARK_THEME} scheduleId="job" onClose={() => {}} />, async ({ screen }) => {
    await waitForFrame(screen, 'Build completed'); await pressKey(screen, 's'); await waitForFrame(screen, 'Channel unavailable')
  }, { width: 110, height: 35, rpc: async m => m === 'schedule.deliveries' ? { ok: true, deliveries: [row] } : m === 'schedule.delivery.send' ? { ok: false, error: 'Channel unavailable' } : { ok: true, delivery: row } })
})
