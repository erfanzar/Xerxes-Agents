---
name: Xerxes Desktop
description: Review desk. The conversation and the work it produces, side by side.
colors:
  # Review desk (current). Source: the 'xerxes' palette in xerxes/src/desktop/renderer/palettes.ts
  desk-ground-light: "#fcfcfc"
  desk-sheet-light: "#ffffff"
  desk-well-light: "#ffffff"
  desk-line-light: "#e4e4e7"
  desk-ink-light: "#18181b"
  desk-meta-light: "#66666f"
  desk-accent-light: "#1b4ed8"
  desk-working-light: "#1b4ed8"
  desk-failed-light: "#c4262c"
  desk-ground: "#000000"
  desk-sheet: "#111111"
  desk-well: "#111111"
  desk-line: "#242424"
  desk-ink: "#f5f5f5"
  desk-meta: "#8d8d8d"
  desk-accent: "#346bf1"
  desk-accent-text: "#6b93f5"
  desk-working: "#6b93f5"
  desk-failed: "#fc6a71"
  # Base tokens (the Obsidian option)
  x-screen: "#11131a"
  x-chrome: "#171a24"
  x-selected: "#2a2f40"
  x-title: "#f0f0f3"
  x-prose: "#dedee3"
  x-secondary: "#c2c3ca"
  x-meta: "#a1a3ae"
  x-accent: "#b4bdff"
  x-focus: "#b4bdff"
  x-hairline: "#ffffff12"
  mac-toolbar: "#141620f5"
  glass-navigation: "#141620f5"
  glass-overlay: "#1c202cf5"
  glass-edge: "#ffffff20"
  glass-highlight: "#ffffff26"
  x-screen-light: "#fafafa"
  x-chrome-light: "#eeeff1"
  x-selected-light: "#e0e2e6"
  x-title-light: "#242529"
  x-prose-light: "#38393e"
  x-secondary-light: "#555862"
  x-meta-light: "#686b75"
  x-accent-light: "#0068d7"
  x-focus-light: "#007aff"
  x-hairline-light: "#00000014"
  mac-toolbar-light: "#ffffff1f"
  glass-navigation-light: "#ffffff1f"
  glass-overlay-light: "#fafafac7"
  glass-edge-light: "#ffffffb3"
  glass-highlight-light: "#ffffffd9"
typography:
  display:
    fontFamily: "Didot, 'Bodoni MT', 'Times New Roman', serif"
    fontSize: "clamp(48px,21cqi,160px)"
    fontWeight: 400
    lineHeight: 1.05
    letterSpacing: "-.04em"
  body:
    fontFamily: "-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Helvetica Neue', sans-serif"
    fontSize: "14px"
    lineHeight: 1.85
  mono:
    fontFamily: "'SF Mono', Menlo, monospace"
rounded:
  r-sm: "4px"
  r-md: "6px"
  r-lg: "8px"
  desk-sheet: "12px"
  overlay: "16px"
  composer: "14px"
spacing:
  space-1: "4px"
  space-2: "8px"
  space-3: "12px"
  space-4: "16px"
  space-6: "24px"
components:
  button-primary:
    backgroundColor: "{colors.x-title}"
    textColor: "{colors.x-screen}"
    rounded: "{rounded.r-md}"
    padding: "7px 10px"
  input:
    backgroundColor: "{colors.x-screen}"
    textColor: "{colors.x-title}"
    rounded: "{rounded.r-md}"
    padding: "10px"
  navigation:
    height: "30px"
    rounded: "{rounded.r-sm}"
    padding: "6px 8px"
  overlay:
    backgroundColor: "{colors.glass-overlay}"
    rounded: "{rounded.overlay}"
  composer:
    rounded: "{rounded.composer}"
    padding: "12px"
---

# Design System: Xerxes Desktop

## Review desk (current)

Approved December 2026. Where this section and the older notes below disagree, this section wins.

**Idea.** People come here to steer agents and check what they did. The conversation and the evidence share the window, so checking work never costs a trip.

**Layout**
- Top bar, 52px: serif XERXES wordmark, All threads, thread tabs, destinations, search, settings, New. Destinations collapse into one menu below 1280px.
- Conversation on the ground, 48.5% of the window by default (never under 448px until dragged, minimum 360px). One work sheet fills the rest (minimum 600px, the width its six tabs need). When both cannot fit, one shows at a time.
- Anything above the message field (to-dos, goal, attachments) joins it: one box, one outline, one focus colour. Only the outer corners are round.
- Darius shows the job's state as its heading, one row of controls and five stages. The sheet beside it carries cost and the event list.
- Six fixed views in the sheet: Changes, Files, Terminal, Browser, Agents, Activity. Everything else opens from More as a closable tab.
- Destination pages are one full-width sheet with a single title.

**Surfaces.** Ground, sheet, well: three levels and no more. Lists are ruled rows. A bordered card is reserved for something that needs an answer or stands alone inside the conversation.

**Colour carries state.** The theme's accent (cobalt in Xerxes) is the primary action and the current place. Working uses the theme's working colour. Amber is waiting for you. Red is failed. Status is always written in words as well.

**Speed.** Never let a `:has()` watch the conversation, a page body or every child of a region: each streamed word then restyles all of it. Set a data attribute in React. `desktopStyleCost.test.ts` guards this. The visible terminal draws on the GPU, so block letters and boxes fill their cells.

**Type.** System sans, 13px for controls, 16px semibold for the thread title, 19px semibold for page titles. The serif appears only in the wordmark. Mono is for code.

**Shape.** 12px sheets and request cards, small radius for controls. No pills, gradients, glows, drawn borders or side stripes.

**Where it lives.** Shell rules are in `desk.css` (after `vibes.css`, before `neo.css`); colours are palette tokens only, so every theme and the Neo style work. `paletteTokens` moves a theme's muted text toward its foreground until it reads at 4.5:1 on that theme's own surfaces, and code on tinted diff rows leans toward the text colour. The sheet header holds one Git action at a time; the message form shows its own button only when the sheet is too narrow for the header one. Shared parts: `DeskBar`, `ActionMenu`, `WorkViewLinks`. Split and tab order rules: `deskTabs.ts`.

## Overview (earlier direction)

**Creative North Star: "The task-centered Xerxes workspace"**

Preserve charcoal surfaces, periwinkle actions, restrained separators, and the expressive serif XERXES identity. The current scoped presentation follows Claude desktop Code view: readable conversation, expandable evidence, and persistent task context.

**Key Characteristics:**
- Compact controls and continuous reading surfaces.
- Visible task context with expandable tools and agent history.
- Keyboard access and responsive space for the conversation.

### Approved direction — September 14

The user approved the coded preview at ../xerxes-future-preview/index.html. This supersedes the earlier strongly translucent macOS material treatment: dark charcoal and cool ink surfaces, pale periwinkle selection and focus, restrained separators, and the serif XERXES identity.

Implementation uses existing runtime components and shared tokens in atelier.css. The sidebar includes a small serif wordmark while the large welcome wordmark remains. Conversation and composer share an 870px maximum width; prose retains a narrower reading measure. Goal, current task, and queued messages occupy the top of the composer dock with separators, outside the scrolling transcript. File and diff workspaces retain their wider dedicated layout. User-resized sidebar and inspector widths persist.

The toolbar is 48px high. The conversation header uses the same 48px height. Reading text is 14px with 1.85 line height. The composer dock has a 14px radius, bounded multiline input, and a compact control row. Menus retain viewport clamping and keyboard navigation. Light mode, reduced transparency, increased contrast, and reduced motion retain their existing fallbacks.

Motion shows where the selection went, what just opened and what is still running. One highlight slides between tabs, panels enter from their own edge, and a small ring turns on each running thread. Both styles share these cues in `desk.css`; Neo is quicker and never springs. Exits are immediate, except that the threads panel slides out when it closes by itself. Entrances and that exit take 350ms or less, and reduced motion makes every change instant.

The CSS token definitions are authoritative; frontmatter records the main design tokens. Native inspection and current validation are recorded in ../xerxes-desktop-verification/approved/.

### Visual refinement

The follow-up polish uses softer charcoal surfaces, brighter secondary text, 15px conversation text at 1.75 line height, underlined sidebar tabs, flat to-do rows, and a 16px composer dock with a subtly separated task header. Existing font-size preferences still control navigation. Sidebar rows use a 36px minimum; completed task rows retain explicit status without nested pills. Native and fixture evidence: ../xerxes-desktop-verification/approved/polished-*.png.

### Desktop task presentation — September 2026

The current reference is Claude desktop Code view's task-oriented hierarchy, interpreted within Xerxes's existing palette and serif identity. Tool rows have explicit keyboard-operable disclosure controls and retain full results, failure details, and raw data. Active and failed delegated work stays visible; completed agents live in expandable history. Welcome starters cover research, planning, and building to reflect equal priority for coding and general agent work. This is a scoped presentation update, not a claim of feature parity or a daemon migration.

## Layout

The activity inspector opens by default when a workspace is available and the window can fit the visible navigation width, configured inspector width, and at least 320px of conversation. Below 850px, navigation starts hidden and has a separate toggle; opening it does not rewrite the saved wide-window sidebar preference. An explicit inspector open or close choice survives resizing and session changes. When the inspector cannot fit beside the conversation, opening it gives task context the available width.

Session statistics stay above agents. Their disclosure starts open, with compact two-column values (10px by 16px gaps), and can be collapsed. Goals, current work, and queued instructions remain above input, outside the scrolling transcript.

## Components

### Expandable activity

**The Evidence Access Rule.** Concise tool rows retain keyboard-operable disclosure and full underlying results. Failed execution exposes its error in the summary; expanded content retains command, output, standard error, and raw input/result. Output has a bounded scroll region (320px), an expanded view (70vh), and text wrapping controls where applicable.

### Agents and history

Failed and attention-needed agents precede working agents. Stopped and unknown states remain in the current roster. Only successful completion moves an agent into the initially collapsed Completed agents history; opening history reveals individually expandable records. Short previews use two lines, while expanded records retain the available summary, progress, files, usage, and tool details.

### Task context and continuation

The composer goal row opens activity. When activity already shows the objective, the row reads View goal details to avoid repeating a long objective; when it is hidden, the objective returns to the shortcut. Current work and queued instructions remain separately readable.

**The Truthful Continuation Rule.** Saved work without a displayed conversation receives Continue this task, with Review activity and a plan/todos action when those exist. The copy does not claim that saved work is still running. New-task starters include research, planning, and building.

## Do's and Don'ts

- Do preserve the established palette and serif identity while improving task hierarchy.
- Do keep full evidence reachable from concise activity summaries.
- Do retain failed, stopped, and unknown agent states outside completed history.
- Don't describe this scoped presentation update as full GUI/TUI parity or a global-daemon migration.

<!-- Scoped documentation note: existing frontmatter and historical material descriptions were preserved. Earlier palette, body-size, radius, and sidecar material drift were not reconciled in this hierarchy-only pass. The current renderer CSS remains the implementation evidence. -->
