# Computer control status — 2026-12-22

Offline verification on `release/v0.10.5`, including the existing uncommitted changes. This is not a live macOS certification. Source references below are relative to `xerxes/`.

## Why Discord failed

The old Superagent check at `src/daemon/superagentComputerUse.ts:211` required the optional `capture.app` to equal the requested display name, ignoring case. Screen control and autonomy authorize a request; neither supplies missing identity. In the starting tree, the native AX fallback returned an empty observation without an app, and Cua derived the display name from `get_window_state.app_name` alone. Thus even a successfully resolved Discord process could produce `undefined` or a bundle ID rather than `Discord`. Bringing the app forward does not repair that contract. The incident did not record the backend or raw value, so it is not possible to distinguish those cases from a genuinely different app on December 21.

Before the fix, `bun test xerxes/test/superagentComputerUse.test.ts -t 'Discord|wrong app'` reproduced the rejection instead of acceptance and the generic error instead of a diagnostic. The regression at `test/superagentComputerUse.test.ts:82` uses a background Discord process and synthetic window state. Missing names and the verified bundle now succeed with matching PID **and** window ID. Helper names, different apps, absent proof, wrong windows, duplicate processes and a renamed app fail closed. `test/computerUseMacTarget.test.ts:38` also runs the real static script against an in-memory ObjC bridge, not the owner's desktop.

## What changed

- Cua resolves the process and usable window, rejects contradictions, and recovers a missing name or bundle only from verified identity. It rechecks the window fingerprint before input (`src/tools/computerUse/cuaBackend.ts:85,191,250,344`).
- The macOS fallback now reads bounded control labels from a single matching running app and window without activation or screenshots. It returns the localized name, not the user's string. Ambiguous, missing and timed-out targets get separate errors (`src/tools/computerUse/macosScripts.ts:28`, `src/tools/computerUse/macosPort.ts:118,223`). Named AX here is **read-only**. Named pixel capture remains refused.
- Both routes use `ComputerUseSession` and shared identity, activity and element checks (`src/tools/computerUse/backend.ts:113`, `src/tools/computerUse/inputSafety.ts:39`). Wrong-target errors name the request and finding, not the captured contents. Superagent also requires the actual display name (`src/daemon/superagentComputerUse.ts:211`); modular aliases do not bypass its app restrictions.
- Native tools now consult the same default-off consent file as Superagent (`src/cli/daemon.ts:285`, `src/daemon/server.ts:4220`). Backend availability alone is not consent. The native gate binds one approval to the effective argument object, session, and consent epoch; accept-all and remembered decisions do not substitute for Confirm (`src/streaming/permissions.ts:40,131`). Production host options require an owner gate. Revocation is checked around native activity sampling and before releasing results (`src/tools/computerUse/host.ts:81,95`, `src/tools/computerUse/tool.ts:76,95`).
- A local confirmation click can otherwise look like user takeover. Only an element-bound click, type or scroll can use the existing single-click timing check, with fresh target verification. Extra clicks, keys, unrelated activity and autonomous actions have no such exemption. Global or coordinate actions can still be refused after physical movement. Do not retry an uncertain input automatically.

## Support matrix

| Path | Status and limits | Evidence |
| --- | --- | --- |
| Private Superagent, `propose_risky_action` → `computer.use` | Working offline. Observe eligible named apps including Discord. Only verified Notes/TextEdit controls for click/type/scroll. Global keys refused; Discord input not authorized. Autonomy limited to eligible live owner requests, not generic autopilot. | `src/hub/supervisor/actions.ts:97`, `src/daemon/superagentComputerUse.ts:96,151,166,197` |
| Native default, creator, plugin-creator, objective, coder, tester | Presets include `computer_use`. Eligible direct local human turns can capture, click, type, send key chords, scroll and target apps subject to backend and policy. Confirm per call unless explicitly autonomous; manual and stricter prompts still apply. Shared, resumed child and composed turns do not get direct authority. | `test/computerUseAgents.test.ts:25` (broker cases), `src/daemon/runtime.ts:1132`, `src/daemon/turnRunner.ts:692`, `src/tools/computerUse/tool.ts:101` |
| Delegated native children | Working with an active eligible parent and effective tool access. Fresh parent confirmation even under autonomy. Child history ID owns the grant. Detached/unbound requests fail closed. Custom agents cannot expand the parent ceiling. | `src/cli/daemon.ts:378`, `src/daemon/subagentHost.ts:1031`, `src/daemon/interactions.ts:58`, `src/agents/subagentManager.ts:858` |
| Researcher, reviewer, planner, knowledge-curator, xerxes-supervisor | No direct native tool by preset. Supervisor uses the typed route above, not arbitrary native calls. | `test/computerUseAgents.test.ts`, `src/agents/definitions.ts:363` |
| Swarm | Coordinator subject to normal native checks. Standard workers lack the native host; board wakes do not grant owner authority. | `src/daemon/swarmHost.ts:333,477`, `src/tools/index.ts:123` |
| ACP, headless, protected runs | External runtimes own their tools, with no Xerxes desktop injection. ACP approval and headless tool registration alone cannot authorize production host access. Protected runs exclude the tool. | `src/daemon/acpBridgeHost.ts:1220`, `src/acp/runner.ts:105`, `src/cli/headless.ts:246`, `src/runtime/protectedRun.ts:12`, `src/tools/computerUse/host.ts:95` |
| Modular API | Production host requires the broker; explicitly injected raw sessions/ports are a trusted embedding interface, not a permission boundary. The receiver benchmark uses only its fake session. | `src/tools/computerUse/tool.ts:76`, `bench/desktop/cli.ts:99` |

## Verification

Bun 1.4.5, repository root. Baseline: **111 existing** tests across five files. Final: **168 passed, 0 failed** across eight files, **57 added** net, 765 assertions. Includes target resolution, action dispatch, takeover/drift, cancellation, timeouts, consent changes, streaming and registry execution, preset ceilings, delegation and ACP denial. Existing receiver benchmark cases are counted in Desktop, not added to this figure.

```sh
bun test xerxes/test/computerUse.test.ts xerxes/test/computerUseCua.test.ts xerxes/test/computerUseImageBounds.test.ts xerxes/test/macosComputerUsePort.test.ts xerxes/test/superagentComputerUse.test.ts
# Starting tree: 111 pass, 0 fail
bun test --only-failures xerxes/test/computerUse xerxes/test/macosComputerUse xerxes/test/superagentComputerUse
# 168 pass, 0 fail
bun test --only-failures xerxes/test/daemon xerxes/test/hubSupervisor xerxes/test/desktop xerxes/test/localSuperagent
# 2462 pass, 0 fail, 228 files
bun test --only-failures xerxes/test/nativeSubagentHost.test.ts xerxes/test/permissions.test.ts xerxes/test/agentTurnRunner.test.ts xerxes/test/nativeSwarm xerxes/test/acpBridge
# 209 pass, 0 fail
bun test --only-failures xerxes/test/desktopActionBench.test.ts xerxes/test/acpRunner.test.ts
# 19 pass, 0 fail; overlaps Desktop
bun run check
# repo:check and typecheck passed
```

## Live check for 0.10.7

The offline fakes above returned plain objects where macOS returns opaque CoreFoundation references. As a result, 0.10.6 shipped with a built-in backend that refused every `som` and `vision` capture and found no window for named `ax` reads. 0.10.7 casts those references, and the fakes now return them the way macOS does.

Checked on one Mac without CuaDriver, using the built-in backend: the window check, real `som` and `vision` screenshots, and a named `ax` read of Calculator (22 named controls). No input was sent. An app with no open window, or one that is still launching, is refused with "no accessible AX window".

## Remaining live checks

On an owner-controlled Mac, verify the installed CuaDriver's actual Discord fields, foreground/background and multiple windows, localized names, Electron AX availability, native JXA bridging and OS permission failures. Verify Confirm timing, cancellation and takeover with disposable local controls, including keyboard focus and scroll delivery. Offline tests do not establish that an OS input reached its intended recipient. No real apps were driven, no messages sent, no settings changed and no running app or daemon replaced. Unsupported paths above are not silently upgraded to global input.
