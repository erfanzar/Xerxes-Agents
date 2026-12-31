// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** One Darius job followed from the request to the applied patch. Preview data only: nothing here runs. */

import type { FactoryBrief, FactoryRun } from '../../../src/client/factory.js'
import type { FactoryBoardRow } from '../../../src/client/factoryBoard.js'
import type { FactoryRound, FactoryWorkflow } from '../../../src/client/factoryEvidence.js'
import type { FactoryProgress, FactoryRole, FactoryTool, FactoryWorkerProgress } from '../../../src/client/factoryProgress.js'

/** Looks like a digest. The preview never checks one. */
const hash = (seed: string): string => Array.from({ length: 64 }, (_, i) => ((seed.charCodeAt(0) * 7 + seed.length * 3 + i * i * 5 + i * 11) % 16).toString(16)).join('')
const SESSION = 'session-0', START = Date.now() - 41 * 60_000
const worker = (state: FactoryWorkerProgress['state'], event: FactoryWorkerProgress['event'], actions: number, tool?: FactoryTool): FactoryWorkerProgress =>
  ({ state, event, actions, at: Date.now() - 2000, ...(tool === undefined ? {} : { tool }) })
const team = (workers: Partial<Record<FactoryRole, FactoryWorkerProgress>>): FactoryProgress => workers

const brief: FactoryBrief = {
  outcome: 'A discount code can be used once per order. Reloading checkout or pressing Pay twice never applies it a second time.',
  scope: '1) `src/checkout/discounts.ts`: refuse a code the order already has, and say why.\n2) Payment: `payOrder()` keeps one payment per order, so a second press on Pay does nothing.\n3) Checkout page: show the reason next to the code field, and keep the cart as it was.\nOut of scope: new discount types, refunds and the admin page.',
  constraints: 'Keep the public cart API unchanged. No new dependencies. Existing orders stay as they are.',
  checks: [
    { description: 'Discount rules, including a second use of the same code', command: 'bun test test/checkout/discounts.test.ts' },
    { description: 'Paying twice charges once', command: 'bun test test/checkout/payOrder.test.ts' },
    { description: 'The whole checkout suite still passes', command: 'bun test test/checkout' },
    { description: 'Types are correct', command: 'bun run check' },
  ],
}
const diff = `diff --git a/src/checkout/discounts.ts b/src/checkout/discounts.ts
--- a/src/checkout/discounts.ts
+++ b/src/checkout/discounts.ts
@@ -18,10 +18,19 @@ export async function applyDiscount(order: Order, code: string): Promise<Order>
   const discount = await findDiscount(code)
   if (!discount) return refuse(order, 'This code does not exist')
-  if (discount.expiresAt < Date.now()) return refuse(order, 'This code has expired')
-  order.total -= discount.amount
-  order.discounts.push(discount.code)
-  return save(order)
+  if (discount.expiresAt < Date.now()) return refuse(order, 'This code has expired')
+  return withOrderLock(order.id, async () => {
+    const current = await loadOrder(order.id)
+    if (current.discounts.includes(discount.code)) {
+      return refuse(current, 'This code is already on your order')
+    }
+    return save({
+      ...current,
+      total: Math.max(0, current.total - discount.amount),
+      discounts: [...current.discounts, discount.code],
+    })
+  })
 }
diff --git a/src/checkout/payOrder.ts b/src/checkout/payOrder.ts
--- a/src/checkout/payOrder.ts
+++ b/src/checkout/payOrder.ts
@@ -31,7 +31,10 @@ export async function payOrder(orderId: string, card: CardToken) {
   const order = await loadOrder(orderId)
-  const charge = await payments.charge(card, order.total)
+  if (order.paidAt) return order.receipt
+  const charge = await payments.charge(card, order.total, {
+    idempotencyKey: \`order-\${order.id}\`,
+  })
   return markPaid(order, charge)
 }
diff --git a/src/checkout/CheckoutPage.tsx b/src/checkout/CheckoutPage.tsx
--- a/src/checkout/CheckoutPage.tsx
+++ b/src/checkout/CheckoutPage.tsx
@@ -74,6 +74,7 @@ export function DiscountField({ order }: Props) {
       <button disabled={busy}>Apply</button>
+      {order.refusal && <p role="alert">{order.refusal}</p>}
     </form>
diff --git a/test/checkout/discounts.test.ts b/test/checkout/discounts.test.ts
--- a/test/checkout/discounts.test.ts
+++ b/test/checkout/discounts.test.ts
@@ -40,3 +40,17 @@ describe('discounts', () => {
+  test('the same code is refused the second time', async () => {
+    const first = await applyDiscount(order(), 'SPRING')
+    const second = await applyDiscount(first, 'SPRING')
+    expect(second.total).toBe(first.total)
+    expect(second.refusal).toBe('This code is already on your order')
+  })
+
+  test('two requests at once apply it once', async () => {
+    const placed = order()
+    await Promise.all([applyDiscount(placed, 'SPRING'), applyDiscount(placed, 'SPRING')])
+    expect((await loadOrder(placed.id)).discounts).toEqual(['SPRING'])
+  })
 })
`
// A patch the size of a real new feature: many folders, a lockfile, a line far too long, a deleted file and binary data.
const added = (path: string, rows: readonly string[]) => `diff --git a/${path} b/${path}\nnew file mode 100644\nindex 0000000..2173257\n--- /dev/null\n+++ b/${path}\n@@ -0,0 +1,${rows.length} @@\n${rows.map(row => '+' + row + '\n').join('')}`
const rust = (name: string) => ['use std::path::PathBuf;', '', `/// Holds what the ${name} view needs between frames.`, '#[derive(Debug, Default)]', 'pub struct State {', '    pub models: Vec<PathBuf>,', '    pub selected: Option<usize>,', '}', '', 'impl State {', '    pub fn select(&mut self, index: usize) -> bool {', '        // Refuse a row that has gone since the list was drawn.', '        if index >= self.models.len() { return false }', '        self.selected = Some(index);', '        true', '    }', '}']
export const largeDiff = [
  `diff --git a/README.md b/README.md\nindex 1d6f5d9..2173257 100644\n--- a/README.md\n+++ b/README.md\n@@ -219,6 +219,10 @@ Serve a model from the terminal\n   <img src="docs/hud-dark.gif" alt="Live terminal telemetry" width="820">\n </p>\n \n+## macOS app\n+\n+[\`app/\`](app/README.md) is a native macOS app that loads models, sets their \`serve\` arguments, and shows live usage charts in a window.\n+\n ## Supported architectures\n \n-| Architecture | Path |\n+| Architecture | Execution path |\n`,
  added('app/Cargo.lock', ['# This file is automatically @generated by Cargo.', 'version = 4', ...Array.from({ length: 700 }, (_, i) => ['', '[[package]]', `name = "crate-${i}"`, `version = "1.${i}.0"`]).flat()]),
  added('app/Cargo.toml', ['[package]', 'name = "inferrax-app"', 'edition = "2024"']),
  ...['charts', 'main', 'models', 'notch', 'serve', 'settings', 'store', 'window'].map(name => added(`app/src/${name}.rs`, rust(name))),
  ...['library', 'model_row', 'sidebar', 'usage_panel_with_a_much_longer_name_than_the_rest'].map(name => added(`app/src/views/${name}.rs`, rust(name))),
  added('app/assets/icon-paths.json', [`{"paths":["${'M12 4 L20 12 '.repeat(90)}end-of-line"]}`]),
  'diff --git a/app/assets/icon.icns b/app/assets/icon.icns\nnew file mode 100644\nindex 0000000..0c1fcd8\nGIT binary patch\nliteral 24\nzcmZ?wbhEHbRAkU(VEE6(&;SBpU;qF8@&Oq@\n\n',
  ...['library', 'serve_arguments', 'relaunch'].map(name => added(`app/tests/${name}.rs`, rust(name))),
  diff,
  'diff --git a/scripts/old-app.sh b/scripts/old-app.sh\ndeleted file mode 100755\nindex 2173257..0000000\n--- a/scripts/old-app.sh\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-#!/bin/sh\n-open app\n',
  'diff --git a/scripts/run.sh b/scripts/run.sh\nold mode 100644\nnew mode 100755\n',
].join('')
const passed = (count: number) => brief.checks.slice(0, count).map((check, i) => ({ ...check, exitCode: 0, output: [' 14 pass\n 0 fail\nRan 14 tests across 1 file. [212.00ms]', ' 9 pass\n 0 fail\nRan 9 tests across 1 file. [164.00ms]', ' 86 pass\n 0 fail\nRan 86 tests across 11 files. [1.92s]', '$ tsc --noEmit\nDone in 3.1s'][i]! }))
const failed = { ...brief.checks[1]!, exitCode: 1, output: `test/checkout/payOrder.test.ts:
31 |   await Promise.all([payOrder(id, card), payOrder(id, card)])
32 |   expect(payments.charges).toHaveLength(1)
                                 ^
error: expect(received).toHaveLength(expected)

Expected length: 1
Received length: 2

(fail) paying twice charges once [8.21ms]
 8 pass
 1 fail` }
const workflow: FactoryWorkflow = { version: 'darius.2.0', window: 'open', model: 'fixture-model', binding: hash('b7'), fullReview: true, earlyPreflight: true, render: false, required: ['code', 'security', 'ui', 'ux'] }
const cases = [
  { kind: 'success' as const, description: 'Steps:\n1. Add two items to the cart and apply `SPRING`.\n2. Reload the checkout page, then apply `SPRING` again.\n3. Pay, and open the receipt.\n\nThe second attempt says the code is already used, and the receipt shows the discount once.\n\nDependency: `payOrder()` does not store the code today, so the order needs one new field.' },
  { kind: 'negative' as const, description: 'Failure case: the shopper presses Pay twice on a slow connection.\n\nSteps:\n1. Slow the network to 3G.\n2. Press Pay twice within a second.\n\nExpected behavior: The second press is ignored while the first payment is running, and the card is charged once.\n\nExpected recovery: If the payment fails, Pay works again and the cart is unchanged.' },
]
const gate = hash('c3')
const roundOf = (number: number, decision: FactoryRound['decision'], verdicts: FactoryRound['verdicts'], checks = passed(4), final?: FactoryRound['final']): FactoryRound => ({
  number, reviewId: hash(String(number)), parts: 1, required: workflow.required, workflowVersion: workflow.version, gate, decision, verdicts,
  checks: checks.map(({ description, command, exitCode, output }) => ({ description, command, exitCode, excerpt: output.slice(0, 500) })), ...(final ? { final } : {}),
})
const firstRound = roundOf(1, 'repair', [], [passed(1)[0]!, failed])
const verdicts: FactoryRound['verdicts'] = [
  { specialist: 'code', decision: 'pass', parts: 1, summary: 'The lock covers both the read and the write, so two requests cannot pass the check together. Tests cover a repeated code and two requests at once.' },
  { specialist: 'security', decision: 'pass', parts: 1, summary: 'The charge now carries an idempotency key taken from the order id. A client cannot choose or reuse it.' },
  { specialist: 'ui', decision: 'pass', parts: 1, summary: 'The refusal uses the page’s existing error style and keeps the field where it was.' },
  { specialist: 'ux', decision: 'pass', parts: 1, summary: 'The message says what happened in plain words and is announced to screen readers.' },
]
const finalVerdict = { specialist: 'final' as const, decision: 'pass' as const, parts: 1, summary: 'All four checks pass and both cases from the brief are covered. The patch stays inside the agreed files.' }
const lines = ['Request received', 'scout · GrepTool', 'scout · ReadFile', 'Both cases ready', 'planner · ReadFile', 'Brief ready', 'Brief approved', 'Isolated checkout ready', 'builder · ReadFile', 'builder · FileEditTool', 'builder · exec_command', 'Patch saved',
  'Check 1 passed', 'Check 2 failed', 'Repair 1 started', 'builder · ApplyPatchTool', 'Patch saved', 'All checks passed', 'Code review started', 'Security review started', 'Code review passed', 'Security review passed', 'Final review passed', 'Ready for your review']

const base = {
  id: 'darius-checkout', sessionId: SESSION, title: 'Stop discount codes being used twice',
  request: 'Customers can use the same discount code twice by reloading checkout, and a double click on Pay sometimes charges them twice. Fix both and tell them why a code was refused.',
  model: 'fixture-model', startedAt: START, window: 'open', cases, conversation: [], base: 'a41c09e27bd35f8816c2f0a9e4d7b6135c8f2e90',
}
const spent = (minutes: number, calls: number, workers: number, checks: number) => ({ elapsedMs: minutes * 60_000, waitMs: 95_000, calls, inputTokens: calls * 21_400, outputTokens: calls * 1_150, complete: true, estimatedUsd: calls * 0.031, interventions: 1, checks, workers })
const at = (revision: number, seen: number, rest: Omit<FactoryRun, keyof typeof base | 'revision' | 'updatedAt' | 'activity' | 'evidence' | 'repairs'> & Partial<Pick<FactoryRun, 'evidence' | 'repairs'>>): FactoryRun =>
  ({ ...base, window: 'open', evidence: [], repairs: 0, ...rest, revision, updatedAt: Date.now(), activity: lines.slice(0, seen) })

// Real briefs run long. This one shows what that does to the page.
const longSteps = ['Scenario: load an order with a saved card, watch it change, then cancel it.', '', 'Steps:', ...Array.from({ length: 9 }, (_, i) => `${i + 1}. Open order ${i + 1} from the list, run \`order show --id ${i + 1}\` and compare its total with the receipt.`)].join('\n')
const longBrief: FactoryBrief = {
  ...brief,
  scope: [...Array.from({ length: 8 }, (_, i) => `${i + 1}) Part ${'ABCDEFGH'[i]}: change \`src/checkout/part${i + 1}.ts\` so the order keeps one discount, one payment and one receipt, and shows the reason when it refuses.`), 'Out of scope: refunds, new discount types and the admin page.'].join('\n'),
  checks: Array.from({ length: 9 }, (_, i) => ({ description: `Part ${i + 1} keeps the order total right after a reload, a second press on Pay and a refused code`, command: `cargo test --locked --test checkout part_${i + 1}` })),
}
export const FACTORY_STEPS = ['drafting', 'critic', 'failed', 'brief', 'questions', 'long', 'started', 'building', 'files', 'ports', 'verifying', 'repairing', 'reviewing', 'decision', 'stale', 'ready', 'applied'] as const
export type FactoryStep = typeof FACTORY_STEPS[number]
const baseline = brief.checks.map(({ command }, i) => ({ command, exitCode: i < 2 ? 1 : 0, excerpt: i < 2 ? ' 0 pass\n 1 fail' : ' 86 pass\n 0 fail' }))
const summary = 'A discount code can now be used once per order. `applyDiscount()` takes the order lock, reads the order again and refuses a code it already has. `payOrder()` returns the saved receipt when the order is paid, and sends an idempotency key with the charge.\n\nI ran all four checks and they pass. I did not test against the live payment service.'
export const factoryJob: Readonly<Record<FactoryStep, FactoryRun>> = {
  critic: at(2, 6, { stage: 'brief', status: 'running', message: 'Checking the brief for gaps and contradictions', brief, progress: team({ scout: worker('done', 'finished', 11), planner: worker('done', 'finished', 14), critic: worker('active', 'tool', 4, 'GrepTool') }) }),
  questions: at(3, 6, { stage: 'brief', status: 'ready', message: 'Review the brief and its open questions before starting the build', brief: { ...brief, edits: ['package.json', 'test/checkout/payOrder.test.ts'] }, concerns: ['Should a code become usable again after the order is refunded? The request does not say, and `refundOrder()` currently leaves it on the order.', 'Staff can apply codes from the admin page. Should the same limit hold there?'] }),
  files: at(4, 12, { stage: 'build', status: 'blocked', continuation: 'build', message: 'The builder needs to change package.json and test/checkout/payOrder.test.ts, which are locked. Allow it and the build continues from here.', ask: { kind: 'files', files: ['package.json', 'test/checkout/payOrder.test.ts'] }, brief, workflow, workspaceId: 'w1', baseline, summary, diff, stats: spent(12, 40, 3, 0) }),
  ports: at(3, 9, { stage: 'build', status: 'blocked', continuation: 'build', message: 'A check needs a port on this computer or the GPU, which checks cannot use yet. Allow it and the build continues from here.', ask: { kind: 'localAccess' }, brief, workflow, workspaceId: 'w1' }),
  decision: at(7, 22, { stage: 'review', status: 'blocked', continuation: 'repair', message: 'The brief says existing orders stay as they are, but 14 saved orders already carry the same code twice. The owner has to choose between leaving their totals wrong and correcting them.', ask: { kind: 'decision' }, brief, workflow, workspaceId: 'w1', baseline, summary, diff, repairs: 1, evidence: passed(4), stats: spent(33, 88, 9, 6), rounds: [firstRound, roundOf(2, 'escalate', verdicts)] }),
  stale: at(7, 24, { stage: 'handoff', status: 'blocked', stale: true, message: 'The destination changed after this review. Nothing was changed. Rebuild to fit your current files.', brief, workflow, workspaceId: 'w1', baseline, summary, diff, repairs: 1, evidence: passed(4), stats: spent(36, 92, 11, 6), rounds: [firstRound, roundOf(2, 'pass', verdicts, passed(4), finalVerdict)] }),
  drafting: at(1, 5, { stage: 'brief', status: 'running', message: 'Drafting brief', progress: team({ scout: worker('done', 'finished', 11), planner: worker('active', 'tool', 6, 'ReadFile') }) }),
  failed: at(2, 1, { stage: 'brief', status: 'blocked', message: 'Your Claude Code sign-in is not working. Run "claude auth login" in a terminal, then retry.' }),
  brief: at(2, 6, { stage: 'brief', status: 'ready', message: 'Review the brief before starting the build', brief }),
  long: { ...at(3, 9, { stage: 'build', status: 'running', message: 'Building', workflow, workspaceId: 'w1', brief: longBrief }), cases: cases.map(item => ({ ...item, description: `${item.description}\n\n${longSteps}` })) },
  started: at(3, 9, { stage: 'build', status: 'running', message: 'Building', brief, workflow, workspaceId: 'w1' }),
  building: at(3, 11, { stage: 'build', status: 'running', message: 'Building', brief, workflow, workspaceId: 'w1', diff: diff.slice(0, diff.indexOf('diff --git a/src/checkout/CheckoutPage')), stats: spent(9, 31, 3, 0), progress: team({ builder: worker('active', 'tool', 23, 'FileEditTool') }) }),
  verifying: at(4, 13, { stage: 'verify', status: 'running', message: 'Running checks', brief, workflow, workspaceId: 'w1', diff, evidence: passed(1), stats: spent(14, 46, 3, 1), rounds: [roundOf(1, 'checking', [], passed(1))], progress: team({ builder: worker('done', 'finished', 37), verifier: worker('active', 'tool', 2, 'exec_command') }) }),
  repairing: at(5, 16, { stage: 'build', status: 'running', message: 'Repairing', brief, workflow, workspaceId: 'w1', diff, repairs: 1, evidence: [passed(1)[0]!, failed], review: 'Paying twice still charges twice. The second request reads the order before the first one is marked as paid.', stats: spent(19, 58, 3, 2), rounds: [firstRound], progress: team({ builder: worker('active', 'tool', 44, 'ApplyPatchTool') }) }),
  reviewing: at(6, 21, { stage: 'review', status: 'running', message: 'Reviewing changes', brief, workflow, workspaceId: 'w1', diff, repairs: 1, evidence: passed(4), stats: spent(31, 84, 7, 6), rounds: [firstRound, roundOf(2, 'reviewing', verdicts.slice(0, 2))], progress: team({ code: worker('done', 'finished', 14), security: worker('done', 'finished', 12), ui: worker('active', 'tool', 7, 'ReadFile'), ux: worker('active', 'responding', 5) }) }),
  ready: at(7, 24, { stage: 'handoff', status: 'ready', message: 'Ready for your review', settled: ['Should a refused code stay in the field so the shopper can correct it, or be cleared? The request does not say.'], brief, baseline, summary, review: finalVerdict.summary, workflow, workspaceId: 'w1', diff, repairs: 1, evidence: passed(4), handoffAt: Date.now(), reviewId: hash('2'), destinationState: hash('e5'), stats: spent(38, 97, 8, 6), rounds: [firstRound, roundOf(2, 'pass', verdicts, passed(4), finalVerdict)] }),
  applied: at(8, 24, { stage: 'handoff', status: 'applied', message: 'Applied', brief, baseline, summary, review: finalVerdict.summary, workflow, workspaceId: 'w1', diff, repairs: 1, evidence: passed(4), handoffAt: Date.now(), reviewId: hash('2'), destinationState: hash('e5'), stats: spent(38, 97, 8, 6), rounds: [firstRound, roundOf(2, 'pass', verdicts, passed(4), finalVerdict)] }),
}

const row = (id: string, title: string, stage: FactoryBoardRow['stage'], status: FactoryBoardRow['status'], minutes: number, extra: Partial<FactoryBoardRow> = {}): FactoryBoardRow =>
  ({ id, sessionId: `peer-${id}`, title, stage, status, revision: 3, updatedAt: Date.now() - minutes * 60_000, startedAt: Date.now() - (minutes + 24) * 60_000, message: '', repairs: 0, passed: 0, total: 4, reviewsDone: 0, reviewsTotal: 0, ...extra })
export const factoryRows: readonly FactoryBoardRow[] = [
  { ...row(base.id, base.title, 'review', 'running', 0, { passed: 4, reviewsDone: 2, reviewsTotal: 4, repairs: 1, startedAt: START }), sessionId: SESSION, revision: 6 },
  row('search', 'Make product search ignore accents', 'handoff', 'ready', 6, { passed: 3, total: 3, reviewsDone: 4, reviewsTotal: 4 }),
  row('emails', 'Send order emails in the shopper’s language', 'brief', 'ready', 12, { total: 5 }),
  row('images', 'Load product photos at the right size', 'build', 'running', 1, { total: 3 }),
  row('stock', 'Show low stock before checkout', 'build', 'queued', 2, { total: 4, waitingFor: 'darius-checkout' }),
  row('returns', 'Let shoppers print a return label', 'verify', 'blocked', 33, { passed: 2, repairs: 3, total: 4 }),
  row('sitemap', 'Rebuild the sitemap every night', 'handoff', 'applied', 60 * 20, { passed: 2, total: 2, reviewsDone: 4, reviewsTotal: 4 }),
]
