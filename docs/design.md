# Xerxes Design System

Canonical visual, interaction, and structural guidelines for **Xerxes Desktop** (`xerxes/src/desktop/`), **Xerxes for VS Code** (`xerxes/src/vscode/`), **Mobile PWA** (`xerxes/src/mobile/`), and **OpenTUI** (`xerxes/src/ui/`). Adapted from the calm, minimal product-UI craft pioneered by Paseo, paired with strict accessibility, hover, and focus-state invariants.

Tokens live in `xerxes/src/ui/theme.ts`, `xerxes/src/desktop/tokens.ts`, `xerxes/src/desktop/renderer/vibes.css`, `xerxes/src/desktop/renderer/neo.css`, `xerxes/src/desktop/renderer/palettes.ts`, and `xerxes/src/vscode/ui/vscode.css`.

---

## 1. Character

Xerxes is **minimal, spacious, quiet, and confident**. Whitespace is deliberate. Nothing crowds, nothing decorates, nothing apologizes. A row, a label, a control — that is the bar.

The interface stays calm so the user's work can move fast. Every visual decision serves either **act on this** or **understand this** — never **look at this**.

Consistency comes from shared tokens and primitives, never from hand-matching styles across surfaces. When two surfaces do the same semantic thing in two different ways, one of them is wrong.

---

## 2. Surface Ladder & Color Calibration

Avoid flat pitch-black voids (`#000000` on every pane). The default `Xerxes` theme has a pure-black canvas, so its planes separate with quiet, 1-step tonal shifts (`#0b0b0b` sidebar, `#111111` cards and popovers, `#141414` fills, `#242424` hairlines) instead of heavy borders or muddy shadows. The built-in stylesheet ladder below is the `Obsidian` theme (the default until 2026-12, when the two traded names):

| Surface Role | Token | Obsidian Dark (built-in) | Paseo Dark | Obsidian Light (built-in) |
| --- | --- | --- | --- | --- |
| Sidebar / navigation rail | `--x-chrome` | `#0d1016` | `#141716` | `#f3f1ec` |
| Main workspace canvas | `--x-screen` | `#11141b` | `#181b1a` | `#fcfbf8` |
| Raised cards & composer | `--x-card`, `--sh-composer` | `#171b24` | `#1e2120` | `#f8f6f2` |
| Popovers & menus | `--x-popover` | `#1a1f2a` | `#242827` | `#ffffff` |
| Active / selected surface | `--x-selected` | `#1f2532` | `#272a29` | `#e9e6df` |
| Sunken inputs & code | `--x-sunken` | `#0b0d13` | `#131615` | `#f2f0eb` |
| Translucent hover / press | `--mac-control` | `rgb(255 255 255 / 7%)` | `rgb(255 255 255 / 8%)` | `rgb(22 25 34 / 5%)` |
| Structural hairline | `--x-hairline` | `#232936` | `#252b2a` | `#e3e0d8` |
| Accent / popover border | `--x-separator` | `#2e3545` | `#2f3534` | `#d5d1c8` |

The default theme is `Xerxes`: the pure-black palette in `palettes.ts` (`#000000` canvas, `#f5f5f5` text, cobalt `#346bf1` accent; crisp paper `#fcfcfc` with `#1b4ed8` in light), applied as inline tokens over the stylesheet. The built-in stylesheet colours are the `Obsidian` theme: a lapis-ink ladder under limestone text in dark, limestone paper under ink text in light. Its voices are a lapis accent (`#4a63e8` dark, `#2c46c8` light), gold for anything waiting on the user (`--x-needs`), turquoise for done (`--x-done`) and coral for failure. Code syntax (`--syn-*`) uses the same four voices.

Every foreground/surface pair and every muted text token against `--x-screen`, `--x-card`, `--x-selected`, and `--x-user-bubble` must pass **WCAG AA (`>= 4.5:1`)** in both dark and light modes (`desktopCssDesignFixes.test.ts` and `desktopNeoStyle.test.ts`).

---

## 3. Hierarchy & Typography

Hierarchy is conveyed through **weight and color, not oversized fonts**.

- **Three weight tiers only:**
  1. **Screen & pane titles** (`.t3-breadcrumb__thread`, `.xv-title`, `.t3-wordmark`): `font-weight: 400` (quiet, never loud bold).
  2. **Structural labels** (section headers above cards, modal/sheet titles, segmented/action button labels, dense metadata emphasis): `font-weight: 500`.
  3. **Content & rows** (sidebar thread titles, settings card row titles, body prose, badges): `font-weight: 400` in `--x-title` (`foreground`), paired with descriptions and metadata in `--x-secondary` / `--x-meta` (`foregroundMuted`).
- **Separate prose scale from chrome scale:** Message bodies, composer input, and Markdown prose use `--t-prose` (`calc(var(--ui-font) + 2px) / 1.62`) so long reading feels effortless while chrome, navigation, and metadata stay compact on `--ui-font` / `--ui-small`.
- **Tabular numerals:** Every timer, age, diff count (`+12 −3`), token count, and cost figure uses `font-variant-numeric: tabular-nums`.
- **Accent restraint:** Filled `--x-accent` is reserved for **at most one primary CTA per surface**, active selection indicators, and live working states. Most pages (Settings, Workspace, Artifacts) need zero filled accent buttons.
- **Destructive restraint:** Red never appears on a resting page action. Page-level delete/reset/remove buttons use quiet outline styling; filled destructive red appears **only inside the confirmation dialog** after the user expresses intent.

---

## 4. Controls, Buttons & Segmented Pickers

- **Unified control geometry:** Standard pointer controls are `32px` tall; compact toolbar/inline `sm` controls are `28px` tall. Never shrink a button's font or padding ad-hoc to squeeze into a bar.
- **Pill action buttons (`vibes`):** Primary, secondary, and outline action buttons use `border-radius: 999px` with `font-weight: 500` labels; icon-only toolbar actions are circular or cleanly rounded `28×28` hit targets using translucent `--mac-control` (`interactionHighlight`) on hover/press (never dimming the button's opacity on hover).
- **Segmented controls (`.seg`, `.t3-scope-pop__seg`):** One quiet outer container (`--x-sunken`, `1px solid var(--x-hairline)`); the selected segment uses a clean tonal fill (`--x-selected`) with `--x-title` text and **zero inner border** — never draw a bordered box inside a bordered box, and never drop a bright inverted white slab inside thin chrome.
- **Disabled controls:** Reduce opacity (`opacity: 0.5`) on the control itself. Never invent a separate grey color scheme for disabled buttons.
- **Composer geometry:** Single unified card (`border-radius: 18px` on Desktop, `16px` in VS Code) on `--sh-composer` with a quiet `1px` border and concentric circular trailing Send/Stop disc (`30×30`, equidistant from right and bottom edges). The trailing disc occupies a permanent slot so switching between Send and Stop never shifts sibling controls.

---

## 5. Borders, Cards & Rhythm

- **Card grouping:** Logical blocks of related settings/rows live inside one bordered card (`1px solid var(--x-hairline)`, `border-radius: 12px`). Interior rows after the first carry a single `1px solid var(--x-divider)` top border; the first row never has one.
- **Lists-as-pages:** Sidebar thread lists, task history lists, and file lists use **spacing and tonal hover/selection surfaces, never borders or inset box-shadows** around individual items.
- **Pane chrome:** Workspace headers, VS Code navigation bars, terminal bars, and sheet headers use a **single bottom hairline (`1px solid var(--x-divider)`)** and zero drop shadow.
- **Reading measure:** Settings detail pages, Agents, Artifacts, and list+detail forms center inside a `max-width: 720px` column (`max-width: 820px` for dense multi-column catalogs). Conversation and code workspaces fill available width with `--conversation-width` keeping prose lines comfortable (`<= 752px`).
- **Generous row rhythm:** Settings rows keep `14–16px` vertical padding so switches, segmented controls, and text rows align cleanly. Sidebar rows keep fixed `min-height` (`30px` nested, `48px` inbox) so hover swaps never shift vertical geometry.

---

## 6. Hover, Menus & Focus States

### Hover Safety (Zero Flicker, Zero Layout Shift)
- Never change a hover target's outer `width`, `height`, `padding`, or `border-width` on hover.
- Hover-revealed actions (Pin, Snooze, Settle, kebab menus) swap in inside a fixed-height slot using `opacity` + `pointer-events`, never conditional DOM mounting that reflows the row.
- When a hover-revealed trigger opens a menu or popover, keep the trigger visible (`.has-menu`) until the menu closes so moving the cursor onto the menu never unmounts its own owner.
- Touch and narrow panes always expose a non-hover path (`@media (hover: none)` or direct row controls).

### Menus & Popovers
- One shared visual grammar across dropdowns, history popovers, model pickers, and workspace menus: `--x-popover` fill, `1px solid var(--x-separator)`, `border-radius: 12px`, `min-height: 32px` rows with `--mac-control` hover fill.
- Menu separators run **full-bleed edge-to-edge** (`margin: 4px -5px`) in `var(--x-separator)` (`borderAccent`) so hover fills never swallow the divider.
- Clamp every popover to the viewport and flip upward when below-anchor space runs short (`clampSidebarPopoverPosition`).

### Focus States
- Show keyboard focus rings on `:focus-visible` **only** — never on pointer click (`:focus`).
- Text fields (`input`, `textarea`, `.composer__input`), scroll containers (`.stream`), and dialog roots (`tabIndex="-1"`) **never draw an outer blue focus ring**; text fields indicate focus via caret and quiet border-color shift.
- In VS Code (`data-host="vscode"`), suppress VS Code's loud blue default outlines on non-High-Contrast themes in favor of a subtle neutral 1px inset hairline on keyboard `:focus-visible`, while preserving full native outlines under `[data-high-contrast]` and `@media (forced-colors: active)`.
- Always restore focus to the opener or next logical row when closing a dialog, popover, or deleting an item; never drop focus to `<body>`.

---

## 7. Normalized Status Colors & Status Dots

Separate **text/icon status colors** from **6px status dots** so dense lists stay quiet while dots remain unmistakably legible at a glance:

- **Status text, icons & diff stats** (calm perceptual equal-chroma band — L≈0.70 dark / L≈0.50 light):
  - Dark: `--x-done: #6cb17b`, `--x-failed-text: #d8847b`, `--x-needs-text: #c09664`
  - Light: `--x-done: #3e704a`, `--x-failed-text: #9d433b`, `--x-needs-text: #7b5d39`
- **Status dots** (dedicated high-chroma 90% gamut band, solid crisp 6px circles with **zero glowing `box-shadow` halos**):
  - Dark: `--x-dot-done: #35c264`, `--x-dot-failed: #f7796d`, `--x-dot-needs: #db932e`, `--x-dot-working: #5caaf6`
  - Light: `--x-dot-done: #299f51`, `--x-dot-failed: #f12e2f`, `--x-dot-needs: #b37824`, `--x-dot-working: #268ae0`
- **Words only for what needs the user:** dense rows such as sidebar threads spell out `Needs input` and `Failed`; a working row is a dot plus a muted timer, never a repeated status word. Every row reserves the dot slot so titles stay aligned.

---

## 8. Copy, States & Empty States

- **Sentence case everywhere** (`"New task"`, `"Export session transcript"`, `"Scheduled jobs"`, `"No artifacts yet"`). Reserve title case for proper nouns (`Xerxes`, `Paseo`, `Obsidian`, `VS Code`, `Immortals Board`).
- **No trailing periods** on row titles, labels, buttons, or single-clause hints. Use periods only in multi-sentence descriptions.
- **Imperative buttons** (`Save`, `Cancel`, `Restart`, `Remove`, `Open folder`); in-flight labels use present participle (`Saving…`, `Restarting…`).
- **Direct error copy:** State what failed and how to recover (`"Unable to connect to runtime. Restart the daemon to retry."`) — never apologize or editorialize.
- **Quiet empty states:** Centered icon badge (optional, muted), short noun phrase (`"No artifacts yet"`), concise single-sentence explanation, and at most one secondary/ghost action. Never ship decorative illustrations or fake placeholder metrics.
- **Zero layout shift on loading:** Reserve fixed heights/slots so skeletons, spinners, and loaded badges occupy the exact same box.
- **Quiet page alerts:** `1px` tinted border, transparent or whisper-tinted fill, small icon, crisp title, muted description, outline recovery button.

---

## 9. Forbidden Patterns

- Flat `#000000` on every pane: the default `Xerxes` theme keeps pure black to the canvas only. The sidebar sits one step up (`#0b0b0b`) so it reads as its own plane, with cards, fills and hairlines above it.
- `font-weight: 500` or `600` on ordinary sidebar thread rows or Settings card row titles (`400` in `--x-title` carries the row; `500` belongs to section headers, titles, and buttons).
- Double-bordered segmented controls (a bordered active item inside a bordered segmented rail).
- Neon bloom `box-shadow` halos around 6px status dots.
- Hardcoded hex colors outside token blocks / `palettes.ts`.
- Crowding >2–3 icon buttons into VS Code's native `view/title` bar (pin only `New Task` and `Settings`; put views in `.xv-nav` and secondary actions in `…` overflow).
- Decorative eyebrow kickers, non-interactive badge clutter, nested cards inside cards, or loud `:focus` rings on text inputs and mouse clicks.
- Destructive red styling on resting page buttons outside a confirmation dialog.
- Color-swapping disabled buttons instead of reducing opacity.

---

## 10. Canonical Surfaces & Files

| Pattern | Desktop Reference | VS Code Reference |
| --- | --- | --- |
| Surface tokens & Vibes layout | `xerxes/src/desktop/renderer/vibes.css` | `xerxes/src/vscode/ui/vscode.css` |
| Colour themes (default `xerxes`, built-in `obsidian`, plus `paseo`, `zinc`, …) | `xerxes/src/desktop/renderer/palettes.ts` | `xerxes/src/desktop/vscodeAppearanceShared.ts` |
| Sidebar & thread lists | `xerxes/src/desktop/renderer/T3Sidebar.tsx` | `VscodeApp.tsx` (`History`) |
| Workspace chrome & navigation | `xerxes/src/desktop/renderer/App.tsx` | `xerxes/src/vscode/ui/VscodeApp.tsx` (`.xv-head`, `.xv-nav`) |
| Settings & Appearance | `xerxes/src/desktop/renderer/Overlays.tsx` | `Overlays.tsx` (`modal--single`) + `vscode.css` |
| Workspace sheets (Artifacts, Activity, Subagents, Usage…) | `xerxes/src/desktop/renderer/DesktopPanels.tsx`, `RailSections.tsx` | `VscodeApp.tsx` (`.xv-sheet-host`) |
| Focus management | `xerxes/src/desktop/renderer/dialogFocus.ts` | `dialogFocus.ts` + `vscode.css` |
| Contrast & CSS contract tests | `xerxes/test/desktopCssDesignFixes.test.ts`, `desktopPalettes.test.ts` | `xerxes/test/vscodeChatView.test.tsx`, `vscodePanelHost.test.ts` |
