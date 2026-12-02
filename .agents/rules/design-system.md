# Design System Rules (Paseo-Aligned UI Craft)

Applies to `xerxes/src/{desktop,vscode,mobile,ui}/` and `xerxes/scripts/buildVscode.ts`. Full spec: `docs/design.md`.

## 1. Character & Surface Ladder

- Keep every interface **minimal, spacious, quiet, and confident**. Every visual element serves *act on this* or *understand this*, never *look at this*.
- Separate structural planes with subtle 1-step tonal shifts instead of flat `#000000` voids (`--x-chrome` sidebar < `--x-screen` canvas < `--x-card`/`--sh-composer` raised < `--x-popover` floating). Pure `#000000` belongs only to the explicit `Obsidian` palette.
- Never hardcode hex values in component JSX or ad-hoc CSS outside token blocks and `palettes.ts`. Every foreground and muted text token against `--x-screen`, `--x-card`, `--x-selected`, and `--x-user-bubble` must pass **WCAG AA >= 4.5:1** (`desktopCssDesignFixes.test.ts`, `desktopNeoStyle.test.ts`).

## 2. Three-Tier Typography & Copy

- **Screen/pane titles** (`.t3-breadcrumb__thread`, `.xv-title`): `font-weight: 400`.
- **Structural labels** (section headers above cards, modal/sheet titles, button/segment labels): `font-weight: 500`.
- **Content & list rows** (sidebar thread titles, settings card row titles, prose, badges): `font-weight: 400` in `--x-title`, paired with `--x-secondary` / `--x-meta` descriptions. Never bold ordinary list or settings row titles.
- Use `font-variant-numeric: tabular-nums` on timers, ages, diff counts, tokens, and costs.
- Copy is **sentence case** (proper nouns keep casing), **no trailing periods** on titles, labels, buttons, or single-clause hints, imperative button verbs (`Save`, `Restart`, `Remove`), and direct recovery-focused error messages.

## 3. Controls, Borders & Rhythm

- **Buttons & controls**: Standard pointer height `32px`, compact `sm` toolbar height `28px`. In Vibes, primary/secondary/outline action buttons use pill radius (`999px`); icon toolbar actions use translucent `--mac-control` (`interactionHighlight`) on hover/press (never fade button opacity). Disabled state is opacity-only (`0.5`), never a separate color swap.
- **Accent & destructive restraint**: At most **one filled `--x-accent` CTA per surface**. Destructive red never appears on a resting page action — page buttons stay quiet outline; destructive fill appears only inside the confirmation dialog.
- **Segmented controls**: Single bordered shell (`--x-sunken`) with a borderless `--x-selected` fill on the active segment (`--x-title` text). Never nest a bordered active box inside a bordered segmented track.
- **Cards vs. lists**: Logical form/settings groups live in one `1px` bordered card with `1px` interior top dividers (`row + row`). Sidebar/history lists use spacing and tonal fill only — zero borders or inset shadows on rows.
- **Pane chrome**: Headers and nav strips use a single `1px solid var(--x-divider)` bottom border and zero shadow.
- **Composer**: Concentric rounded card (`18px` Desktop, `16px` VS Code) with a permanent circular `30px` trailing Send/Stop disc tucked evenly from the right and bottom edges.
- **VS Code chrome**: Keep `view/title` `navigation` limited to `New Task` (`+`) and `Settings` (`⚙️`); place secondary session actions in `1_actions` overflow and workspace views in the left-aligned `.xv-nav` bar.

## 4. Status Colors, Hover, Menus & Focus

- **Normalized status vs. status dots**: Use calm equal-chroma status colors (`--x-done`, `--x-failed-text`, `--x-needs-text`) for text, icons, and diff stats; use dedicated high-chroma `--x-dot-*` tokens for crisp solid `6px` status dots with **zero glowing `box-shadow` halos**.
- **Hover hygiene**: Never change outer `width`, `height`, `padding`, or `border-width` on hover. Reveal row actions via `opacity` + `pointer-events` inside fixed-height slots; keep menu-owning triggers rendered (`.has-menu`) while their menu is open.
- **Menus & popovers**: Edge-to-edge separators in `var(--x-separator)` (`margin: 4px -5px`), uniform `>= 30px` rows, viewport clamping (`clampSidebarPopoverPosition`).
- **Focus states**: Rings appear on `:focus-visible` only (never mouse `:focus`). Text inputs, scroll areas, and dialog roots (`tabIndex="-1"`) never draw outer blue rings. Preserve `[data-high-contrast]` and `@media (forced-colors: active)` outlines.
