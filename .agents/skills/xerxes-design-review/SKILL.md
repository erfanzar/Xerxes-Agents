---
name: xerxes-design-review
description: Critique, redesign, and visually verify Xerxes Desktop, VS Code, Mobile PWA, or OpenTUI surfaces against docs/design.md (Paseo-aligned guidelines), hover/focus invariants, and headless Electron screenshots.
---

# Xerxes Design Review & Visual Verification

Procedural workflow for auditing, redesigning, and verifying UI changes across Xerxes surfaces. Combines Paseo's quiet-product design contract (`docs/design.md`), OpenCode's focus-state rigor, and Superset's component redesign + visual screenshot verification loop.

## When to Use

- Redesigning or polishing any view in `xerxes/src/desktop/renderer/`, `xerxes/src/vscode/ui/`, `xerxes/src/mobile/`, or `xerxes/src/ui/`.
- Adding a new panel, modal, settings section, menu, popover, or palette.
- Fixing visual clutter, spacing drift, contrast issues, hover flicker, or focus-ring regressions.

## Step 1: Read the Real Code & Surface Contracts First

1. Read `docs/design.md` and `.agents/rules/design-system.md`.
2. Inspect the exact component(s) and owning CSS (`vibes.css`, `neo.css`, `vscode.css`, `atelier.css`, `layout.css`) before proposing edits. Reuse existing tokens and primitives — never invent parallel styles.
3. Verify stylesheet cascade order (`theme -> xterm -> app -> atelier -> layout -> vibes -> neo -> vscode`) and specificity gates (`:not(#vibes)`, `:not(#neo)`, `:root[data-host='vscode']:not(#vscode-host):not(#vscode-layer)`).

## Step 2: Structured Critique (Before Editing)

Identify concrete defects grounded in the rendered surface across:
1. **Surface & contrast**: Flat `#000000` voids, missing tonal separation between sidebar/canvas/cards, or text/muted tokens below WCAG AA `4.5:1`.
2. **Typography & weight**: Bold (`500`/`600`) leaking onto list rows or settings row titles, missing `tabular-nums`, inconsistent prose vs. chrome scale, or title-case/trailing-period copy drift.
3. **Controls & borders**: Double-bordered segmented controls, >1 filled accent CTA per surface, resting destructive red buttons, inset borders on list rows, or glowing status dots.
4. **Hover & layout stability**: Outer geometry shifting on hover, unmounted menu triggers when hover leaves, or state transitions causing vertical/horizontal reflow.
5. **Focus & accessibility**: Blue rings on click/text inputs/scrollers, missing keyboard `:focus-visible` indicator, broken High Contrast outlines, or dropped focus on close.

## Step 3: Implement Cleanly

- Fix token definitions first (`vibes.css`, `palettes.ts`, `vscodeAppearanceShared.ts`, `vscode.css`), then structural layout and component rules.
- Keep `PALETTES` (`palettes.ts`), `VSCODE_PALETTE_NAMES` (`vscodeAppearanceShared.ts`), and `xerxes.colorTheme` (`scripts/buildVscode.ts`) in lockstep.
- Update affected SSR and CSS contract tests (`desktopPalettes.test.ts`, `desktopCssDesignFixes.test.ts`, `desktopNeoStyle.test.ts`, `desktopT3Parity.test.tsx`, `vscodeChatView.test.tsx`, `vscodePanelHost.test.ts`).

## Step 4: Verify in One Batched Visual + Automated Pass

1. **Typecheck & tests**:
   ```bash
   bun run --cwd xerxes check:desktop && bun run --cwd xerxes check:vscode
   bun test xerxes/test/desktop*.test.* xerxes/test/vscode*.test.*
   ```
2. **Visual screenshot check (headless Electron)**:
   - Render Desktop (`xerxes/test/fixtures/desktop/preview.tsx`) at desktop width (`1360×860`) in dark and light modes (main workspace + Settings + active panel).
   - Render packaged VS Code webview at `390×700` and narrow `300×700` (Chat, Artifacts, `More ▾` menu, Settings).
   - Inspect every screenshot directly for alignment, clipping, horizontal overflow (`scrollWidth <= innerWidth`), contrast, and calm hierarchy.
3. Fix any visual defects in one batch, confirm with one follow-up capture, and stop.
