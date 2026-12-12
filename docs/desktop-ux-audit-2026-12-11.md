# Xerxes interface review, 11 December 2026

The live Desktop conversation showed two problems at once. A six-step plan repeated the current task and pushed messages up, while the scroll control covered a line of text. Long plans now show the current step and count by default. On wide conversations, the scroll control sits beside the reading column. The plan stays expandable, and the full plan is still available.

## Changes by area

| Area | Finding and change |
| --- | --- |
| Threads and projects | A title filter could leave the Projects view blank. Both sidebar layouts now explain an empty result. After two characters, Search all messages carries the query into transcript search. Command+Enter or Ctrl+Enter does the same. |
| Search and commands | An old result could remain selectable during the next search delay. Editing or closing the query now invalidates outstanding results immediately. Errors include a retry action. Both palettes have a visible close control. |
| Settings and setup | Filtering now recognizes terms such as “API key”, “font size” and “QR”. Enter opens the first matching section. Setup uses the same focus handling as the other modal dialogs. |
| Shortcuts | The reference is searchable by key or action. Windows and Linux show their own modifier names. One close control replaces the duplicate footer button. |
| Agents, schedules, skills and tools | Longer specialist and schedule lists have filters and match counts. Filtering the catalog hides unrelated details and lets people recover from zero matches. The trust action names the total scope when filtered. |
| Workspace views | The view picker marks the current panel. Keyboard users can move through menus, select tabs and close tabs with Delete. Thread details drop repeated “Open” labels and reserve status text for useful information. |
| Files and Browser | Revert asks before discarding an edit. A delayed format result leaves newer edits intact. Browser has a fallback when its desktop bridge is unavailable. |
| Import, runtime and model selection | Changing folder scope invalidates pending import results. Runtime tabs support keyboard selection and individual Import buttons identify the conversation. Arrows in a focused settings group no longer move the model cursor. |
| VS Code | History search has a clear action for empty results. Workspace panels focus the current choice on opening. Short windows can scroll the Settings navigation. |
| Mobile | Task controls fit short screens, wrap long model names and return focus after a sheet closes. Sheets use larger close buttons and no longer suggest an unsupported drag gesture. |
| Terminal | Narrow pickers keep the typed end of a search and the Esc hint visible. Truncation preserves grapheme clusters. |

## Coverage and limits

The source inventory included Desktop, VS Code, Mobile and OpenTUI. The live inspection covered an open Desktop conversation. The other checks used source inspection, offline React renders and terminal input fixtures. A rendered markup check can catch missing labels or empty panels, but cannot establish visual spacing, contrast, native window layering or pointer behavior.

The Desktop regression suite in `xerxes/test/desktopSurfaceReview.test.tsx` covers the five workspace destinations, all twelve rail views, the workspace and snapshot sheets, eleven Settings sections, and representative confirmation, import, search, model, runtime and supervisor dialogs. The store tests exercise late search replies. The terminal tests include an 18-column screen.

For a live follow-up, check these interactions first.

- Switch between a narrow sidebar and a wide conversation with an expanded plan. Verify that the last message and composer remain reachable at increased zoom.
- Open a nested confirmation, use Shift+Tab and Esc, and check that focus returns to its trigger without interrupting the task.
- Switch the import folder filter while its list is loading. Confirm that only results for the current scope can be selected.
- Check keyboard navigation in a VS Code sidebar, and the task menu and long sheets on a phone in landscape with the keyboard open.
- Check the signed-in provider, remote workspace, live voice and native Browser states on their respective hosts. No external actions were required for the offline review.
