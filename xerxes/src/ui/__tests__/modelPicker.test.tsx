// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */

import { testRender } from "@opentui/react/test-utils";
import { act } from "react";
import { describe, expect, it, vi } from "vitest";

import { GatewayProvider } from "../app/gatewayContext.js";
import type { GatewayServices } from "../app/interfaces.js";
import { getUiState, resetUiState } from "../app/uiStore.js";
import type { GatewayClient } from "../gatewayClient.js";
import type {
  AcpAgentsResponse,
  AcpCatalogResponse,
  AcpConnectResponse,
  AcpLoginResponse,
  AcpSessionBinding,
  ModelModelsResponse,
  ModelOptionsResponse,
} from "../gatewayTypes.js";
import { ModelPicker } from "../opentui/modelPicker.js";
import { DEFAULT_THEME } from "../theme.js";

interface Deferred<T> {
  promise: Promise<T>;
  reject: (reason: unknown) => void;
  resolve: (value: T) => void;
}

const deferred = <T,>(): Deferred<T> => {
  let reject!: (reason: unknown) => void;
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((res, rej) => {
    reject = rej;
    resolve = res;
  });

  return { promise, reject, resolve };
};

const options: ModelOptionsResponse = {
  model: "k3",
  provider: "kimi-local",
  providers: [
    {
      configured_model: "gpt-4.1",
      is_current: false,
      name: "OpenAI work",
      provider_type: "openai",
      slug: "openai-work",
    },
    {
      configured_model: "kimi-for-coding",
      is_current: true,
      name: "Kimi work",
      provider_type: "kimi-code",
      slug: "kimi-local",
    },
  ],
};

const renderPicker = async (
  request: (
    method: string,
    params?: Record<string, unknown>,
  ) => Promise<unknown>,
  onSelect = vi.fn(),
  pickerProps: { allowPersistGlobal?: boolean; width?: number } = {},
) => {
  const services = {
    gw: { request: vi.fn(request) } as unknown as GatewayClient,
    rpc: vi.fn(),
  } as unknown as GatewayServices;
  const setup = await testRender(
    <GatewayProvider value={services}>
      <ModelPicker
        allowPersistGlobal={pickerProps.allowPersistGlobal}
        onSelect={onSelect}
        sessionId="live-session"
        t={DEFAULT_THEME}
      />
    </GatewayProvider>,
    { height: 24, width: pickerProps.width ?? 76 },
  );

  await act(async () => {
    await Bun.sleep(0);
  });
  await setup.flush();

  return {
    onSelect,
    request: services.gw.request as ReturnType<typeof vi.fn>,
    setup,
  };
};

const flushPromises = async (
  setup: Awaited<ReturnType<typeof testRender>>,
  delayMs = 0,
) => {
  await act(async () => {
    await Bun.sleep(delayMs);
  });
  await setup.flush();
};

describe("OpenTUI dynamic model picker", () => {
  it.each([76, 140])("keeps local relay limits on the local workstation at width %s", async width => {
    const request = vi.fn((method: string) => {
      if (method === "model.options") return Promise.resolve({
        ...options,
        providers: [ { ...options.providers[1]!, provider_type: "local relay" } ],
      });
      if (method === "model.models") return Promise.resolve({ models: ["k3"], source: "approved_local_setup" });
      return Promise.reject(new Error(`unexpected request: ${method}`));
    });
    const { setup } = await renderPicker(request, vi.fn(), { width, allowPersistGlobal: false });
    try {
      act(() => setup.mockInput.pressEnter());
      await flushPromises(setup);
      expect(setup.captureCharFrame()).toContain("limits set locally");
      expect(setup.captureCharFrame()).not.toContain("Ctrl+E edit limits");
      act(() => setup.mockInput.pressKey("e", { ctrl: true }));
      await setup.flush();
      expect(setup.captureCharFrame()).not.toContain("Edit model limits");
      expect(request.mock.calls.some(([method]) => method === "provider_model_override")).toBe(false);
    } finally {
      act(() => setup.renderer.destroy());
    }
  });

  it("discovers only the selected profile, caches the result, and reports a real count", async () => {
    const models = deferred<ModelModelsResponse>();
    const request = vi.fn(
      (method: string, params?: Record<string, unknown>) => {
        if (method === "model.options") {
          expect(params).toEqual({ session_id: "live-session" });
          return Promise.resolve(options);
        }
        if (method === "model.models") {
          expect(params).toEqual({ profile_name: "kimi-local" });
          return models.promise;
        }
        return Promise.reject(new Error(`unexpected request: ${method}`));
      },
    );
    const { setup } = await renderPicker(request);

    try {
      const providersFrame = setup.captureCharFrame();
      expect(providersFrame).toContain("Current: k3");
      expect(providersFrame).toContain("discover models");
      expect(providersFrame).not.toContain("1 models");
      expect(
        request.mock.calls.filter(([method]) => method === "model.options"),
      ).toHaveLength(1);
      expect(
        request.mock.calls.filter(([method]) => method === "model.models"),
      ).toHaveLength(0);

      act(() => setup.mockInput.pressEnter());
      await setup.flush();
      expect(setup.captureCharFrame()).toContain(
        "discovering models from this profile",
      );
      expect(
        request.mock.calls.filter(([method]) => method === "model.models"),
      ).toHaveLength(1);

      await act(async () => {
        models.resolve({ models: ["k3", "kimi-k2.5"], source: "remote" });
        await Bun.sleep(0);
      });
      await setup.flush();
      expect(setup.captureCharFrame()).toContain("k3");
      expect(setup.captureCharFrame()).toContain("kimi-k2.5");
      expect(setup.captureCharFrame()).toContain("source: remote");

      act(() => setup.mockInput.pressEscape());
      await flushPromises(setup, 50);
      expect(setup.captureCharFrame()).toContain("2 available");

      act(() => setup.mockInput.pressEnter());
      await setup.flush();
      expect(
        request.mock.calls.filter(([method]) => method === "model.models"),
      ).toHaveLength(1);
    } finally {
      act(() => setup.renderer.destroy());
    }
  });

  it("edits cached input and output limits without inventing defaults", async () => {
    const request = vi.fn((method: string, params?: Record<string, unknown>) => {
      if (method === "model.options") return Promise.resolve(options);
      if (method === "model.models") {
        return Promise.resolve({
          models: ["k3"],
          catalog: [{
            id: "k3",
            context_limit: 1_000_000,
            context_source: "catalog",
            max_output_tokens: 131_072,
            output_source: "catalog",
          }],
        } satisfies ModelModelsResponse);
      }
      if (method === "provider_model_override") return Promise.resolve({ ok: true });
      return Promise.reject(new Error(`unexpected request: ${method}`));
    });
    const { setup } = await renderPicker(request);

    try {
      act(() => setup.mockInput.pressEnter());
      await flushPromises(setup);
      act(() => setup.mockInput.pressKey("e", { ctrl: true }));
      await setup.flush();
      const editor = setup.captureCharFrame();
      expect(editor).toContain("Edit model limits");
      expect(editor).toContain("inherit: 1,000,000");
      expect(editor).toContain("inherit: 131,072");

      await act(async () => setup.mockInput.typeText("262144"));
      act(() => setup.mockInput.pressKey("TAB"));
      await act(async () => setup.mockInput.typeText("65536"));
      act(() => setup.mockInput.pressEnter());
      await flushPromises(setup);

      expect(request).toHaveBeenCalledWith("provider_model_override", {
        profile_name: "kimi-local",
        model: "k3",
        context_limit: 262_144,
        max_output_tokens: 65_536,
      });
    } finally {
      act(() => setup.renderer.destroy());
    }
  });

  it("keeps warning-backed fallbacks retryable when the profile is entered again", async () => {
    let attempts = 0;
    const request = vi.fn((method: string) => {
      if (method === "model.options") return Promise.resolve(options);
      if (method === "model.models") {
        attempts += 1;
        return Promise.resolve(
          attempts === 1
            ? ({
                models: ["kimi-for-coding"],
                source: "profile",
                warning: "provider catalogue unavailable",
              } satisfies ModelModelsResponse)
            : ({
                models: ["fresh-dynamic-model"],
                source: "remote",
              } satisfies ModelModelsResponse),
        );
      }
      return Promise.reject(new Error(`unexpected request: ${method}`));
    });
    const { setup } = await renderPicker(request);

    try {
      act(() => setup.mockInput.pressEnter());
      await flushPromises(setup);
      expect(setup.captureCharFrame()).toContain(
        "warning: provider catalogue unavailable",
      );
      expect(setup.captureCharFrame()).toContain("fallback available");

      act(() => setup.mockInput.pressEscape());
      await flushPromises(setup, 50);
      expect(setup.captureCharFrame()).toContain(
        "incomplete · provider catalogue unavailable",
      );

      act(() => setup.mockInput.pressEnter());
      await flushPromises(setup);
      expect(setup.captureCharFrame()).toContain("fresh-dynamic-model");
      expect(
        request.mock.calls.filter(([method]) => method === "model.options"),
      ).toHaveLength(1);
      expect(
        request.mock.calls.filter(([method]) => method === "model.models"),
      ).toHaveLength(2);
    } finally {
      act(() => setup.renderer.destroy());
    }
  });

  it("keeps live and typed fallbacks usable while discovery is still pending", async () => {
    const models = deferred<ModelModelsResponse>();
    const onSelect = vi.fn();
    const request = vi.fn((method: string) => {
      if (method === "model.options") return Promise.resolve(options);
      if (method === "model.models") return models.promise;
      return Promise.reject(new Error(`unexpected request: ${method}`));
    });
    const { setup } = await renderPicker(request, onSelect);

    try {
      act(() => setup.mockInput.pressEnter());
      await setup.flush();
      expect(setup.captureCharFrame()).toContain("Enter fallback");

      await act(async () => {
        await setup.mockInput.typeText("runtime/preview-model");
      });
      await setup.flush();
      expect(setup.captureCharFrame()).toContain('Use "runtime/preview-model"');

      act(() => setup.mockInput.pressEnter());
      await setup.flush();
      expect(onSelect).toHaveBeenCalledWith(
        "runtime/preview-model --provider kimi-local --tui-session",
      );
    } finally {
      act(() => setup.renderer.destroy());
      models.resolve({ models: ["late-model"], source: "remote" });
      await Bun.sleep(0);
    }
  });

  it("keeps discovery errors local and accepts a typed full model ID", async () => {
    const onSelect = vi.fn();
    const request = vi.fn((method: string) => {
      if (method === "model.options") {
        return Promise.resolve({
          model: "saved-default",
          providers: [
            {
              configured_model: "saved-default",
              is_current: true,
              name: "Custom profile",
              provider_type: "custom",
              slug: "custom-profile",
            },
          ],
        } satisfies ModelOptionsResponse);
      }
      if (method === "model.models") {
        return Promise.reject(new Error("catalogue unavailable"));
      }
      return Promise.reject(new Error(`unexpected request: ${method}`));
    });
    const { setup } = await renderPicker(request, onSelect);

    try {
      act(() => setup.mockInput.pressEnter());
      await flushPromises(setup);

      const errorFrame = setup.captureCharFrame();
      expect(errorFrame).toContain("discovery failed: catalogue unavailable");
      expect(errorFrame).toContain("saved-default");
      expect(errorFrame).toContain("type full ID");

      await act(async () => {
        await setup.mockInput.typeText("vendor/new-model");
      });
      await setup.flush();
      expect(setup.captureCharFrame()).toContain('Use "vendor/new-model"');

      act(() => setup.mockInput.pressEnter());
      await setup.flush();
      expect(onSelect).toHaveBeenCalledWith(
        "vendor/new-model --provider custom-profile --tui-session",
      );
    } finally {
      act(() => setup.renderer.destroy());
    }
  });

  it("treats q as filter input and lets Escape leave an in-flight discovery", async () => {
    const first = deferred<ModelModelsResponse>();
    const second = deferred<ModelModelsResponse>();
    const request = vi.fn(
      (method: string, params?: Record<string, unknown>) => {
        if (method === "model.options") {
          return Promise.resolve({
            model: "a-current",
            providers: [
              {
                configured_model: "a-current",
                is_current: true,
                name: "Alpha",
                slug: "alpha",
              },
              {
                configured_model: "qwen-default",
                is_current: false,
                name: "Qwen",
                slug: "qwen",
              },
            ],
          } satisfies ModelOptionsResponse);
        }
        if (method === "model.models") {
          return params?.profile_name === "alpha"
            ? first.promise
            : second.promise;
        }
        return Promise.reject(new Error(`unexpected request: ${method}`));
      },
    );
    const { setup } = await renderPicker(request);

    try {
      act(() => setup.mockInput.pressKey("q"));
      await setup.flush();
      expect(setup.captureCharFrame()).toContain("filter: q");
      expect(setup.captureCharFrame()).toContain("Qwen");

      act(() => setup.mockInput.pressEscape());
      await flushPromises(setup, 50);
      act(() => setup.mockInput.pressEnter());
      await setup.flush();
      expect(setup.captureCharFrame()).toContain("discovering models");

      act(() => setup.mockInput.pressEscape());
      await flushPromises(setup, 50);
      expect(setup.captureCharFrame()).toContain("Model");

      act(() => setup.mockInput.pressArrow("down"));
      act(() => setup.mockInput.pressEnter());
      await setup.flush();
      await act(async () => {
        second.resolve({ models: ["qwen-dynamic"], source: "remote" });
        await Bun.sleep(0);
      });
      await setup.flush();
      expect(setup.captureCharFrame()).toContain("qwen-dynamic");

      await act(async () => {
        first.resolve({ models: ["stale-alpha"], source: "remote" });
        await Bun.sleep(0);
      });
      await setup.flush();
      expect(setup.captureCharFrame()).toContain("qwen-dynamic");
      expect(setup.captureCharFrame()).not.toContain("stale-alpha");
    } finally {
      act(() => setup.renderer.destroy());
    }
  });

  it("keeps a failed options load inline and retryable without taking over the picker", async () => {
    let attempts = 0;
    const request = vi.fn((method: string) => {
      if (method === "model.options") {
        attempts += 1;
        return attempts === 1
          ? Promise.reject(new Error("catalog unreachable"))
          : Promise.resolve(options);
      }
      return Promise.reject(new Error(`unexpected request: ${method}`));
    });
    const { setup } = await renderPicker(request);

    try {
      // The failure renders inline inside the normal provider stage — no
      // full-screen error takeover.
      const errorFrame = setup.captureCharFrame();
      expect(errorFrame).toContain("Model");
      expect(errorFrame).toContain("error: catalog unreachable");
      expect(errorFrame).toContain("no providers available");

      // Browsing keys keep their normal meaning: filter input is accepted.
      await act(async () => {
        await setup.mockInput.typeText("kimi");
      });
      await setup.flush();
      expect(setup.captureCharFrame()).toContain("filter: kimi");
      expect(setup.captureCharFrame()).toContain("no providers match");

      act(() => setup.mockInput.pressKey("u", { ctrl: true }));
      await setup.flush();

      // Ctrl+R retries the load and restores full browsing.
      act(() => setup.mockInput.pressKey("r", { ctrl: true }));
      await flushPromises(setup);

      const retried = setup.captureCharFrame();
      expect(retried).toContain("Kimi work");
      expect(retried).not.toContain("error: catalog unreachable");
      expect(
        request.mock.calls.filter(([method]) => method === "model.options"),
      ).toHaveLength(2);
    } finally {
      act(() => setup.renderer.destroy());
    }
  });

  it("retries one failed profile without reloading every provider", async () => {
    let attempts = 0;
    const request = vi.fn((method: string) => {
      if (method === "model.options") return Promise.resolve(options);
      if (method === "model.models") {
        attempts += 1;
        return attempts === 1
          ? Promise.reject(new Error("temporary failure"))
          : Promise.resolve({
              models: ["retry-model"],
              source: "remote",
            } satisfies ModelModelsResponse);
      }
      return Promise.reject(new Error(`unexpected request: ${method}`));
    });
    const { setup } = await renderPicker(request);

    try {
      act(() => setup.mockInput.pressEnter());
      await flushPromises(setup);
      expect(setup.captureCharFrame()).toContain("temporary failure");

      act(() => setup.mockInput.pressKey("r", { ctrl: true }));
      await flushPromises(setup);
      expect(setup.captureCharFrame()).toContain("retry-model");
      expect(
        request.mock.calls.filter(([method]) => method === "model.options"),
      ).toHaveLength(1);
      expect(
        request.mock.calls.filter(([method]) => method === "model.models"),
      ).toHaveLength(2);
    } finally {
      act(() => setup.renderer.destroy());
    }
  });
});

describe("OpenTUI model picker — model pane scrolling", () => {
  it("follows the selection instead of showing the first rows forever", async () => {
    // Fourteen models on a tall terminal. The pane used to `.slice(0, N)`, so
    // arrowing down moved the selection while the list stood still — you saw
    // the same three or four models however far you scrolled.
    const many = Array.from({ length: 14 }, (_, i) => `vendor/model-${String(i).padStart(2, "0")}`);
    const request = vi.fn(async (method: string) =>
      method === "model.options" ? options : { models: many, source: "remote" },
    );
    const services = {
      gw: { request } as unknown as GatewayClient,
      rpc: vi.fn(),
    } as unknown as GatewayServices;
    const setup = await testRender(
      <GatewayProvider value={services}>
        <ModelPicker onSelect={vi.fn()} sessionId="live-session" t={DEFAULT_THEME} />
      </GatewayProvider>,
      { height: 26, width: 120 },
    );

    try {
      await flushPromises(setup);
      await flushPromises(setup, 10);

      // Step into the model pane, then walk to the bottom of the list.
      act(() => setup.mockInput.pressArrow("right"));
      await flushPromises(setup, 2);
      for (let i = 0; i < 13; i += 1) {
        act(() => setup.mockInput.pressArrow("down"));
      }
      await flushPromises(setup, 2);

      const frame = setup.captureCharFrame();

      expect(frame).toContain("model-13");
      expect(frame).not.toContain("model-00");
    } finally {
      act(() => setup.renderer.destroy());
    }
  });
});

describe("OpenTUI model picker — mockup 09 two-pane layout", () => {
  it('never applies a model from an empty filtered provider rail', async () => {
    const { setup, onSelect } = await renderPicker(async method => method === 'model.options' ? options : { models: ['k3'] }, vi.fn(), { width: 120, allowPersistGlobal: true });
    try {
      act(() => setup.mockInput.pressKey('g', { ctrl: true }));
      await act(async () => setup.mockInput.typeText('zzzzzz'));
      await setup.flush();
      act(() => setup.mockInput.pressEnter());
      expect(onSelect).not.toHaveBeenCalled();
      expect(setup.captureCharFrame()).toContain('STEP 2 model  · 0');
    } finally { act(() => setup.renderer.destroy()); }
  });

  it.each(['right', 'enter', 'click'])('enters the filtered provider by slug with %s', async via => {
    const { setup, onSelect } = await renderPicker(async method => method === 'model.options' ? options : { models: ['k3'] }, vi.fn(), { width: 120 });
    try {
      await act(async () => setup.mockInput.typeText('kimi-local'));
      await setup.flush();
      const rail = setup.captureCharFrame();
      expect(rail).not.toContain('Ctrl+E edit limits');
      expect(rail).not.toContain('Enter use');
      if (via === 'click') {
        const lines = rail.split('\n');
        const y = lines.findIndex(line => line.includes('kimi-for-coding'));
        expect(y).toBeGreaterThan(-1);
        await act(async () => setup.mockMouse.click(lines[y]!.indexOf('kimi-for-coding') + 1, y));
      } else act(() => via === 'right' ? setup.mockInput.pressArrow('right') : setup.mockInput.pressEnter());
      await flushPromises(setup);
      const pane = setup.captureCharFrame();
      expect(pane).toContain('models · type to filter');
      expect(pane).toMatch(/> ● Kimi work/);
      expect(pane).toContain('Ctrl+E edit limits');
      act(() => setup.mockInput.pressEnter());
      expect(onSelect.mock.calls[0]?.[0]).toContain('--provider kimi-local');
    } finally { act(() => setup.renderer.destroy()); }
  });
  it("shows the provider rail and the focused profile's models side by side", async () => {
    const models: ModelModelsResponse = {
      models: ["kimi-for-coding", "k3", "k3-256k"],
      source: "remote",
    };
    const onSelect = vi.fn();
    const request = vi.fn(async (method: string) =>
      method === "model.options"
        ? options
        : { models: models.models, source: "remote" },
    );
    const services = {
      gw: { request } as unknown as GatewayClient,
      rpc: vi.fn(),
    } as unknown as GatewayServices;
    const setup = await testRender(
      <GatewayProvider value={services}>
        <ModelPicker onSelect={onSelect} sessionId="live-session" t={DEFAULT_THEME} />
      </GatewayProvider>,
      { height: 24, width: 100 },
    );

    try {
      await flushPromises(setup);
      await flushPromises(setup, 10);
      const frame = setup.captureCharFrame();

      // Both stages visible at once: the rail caption (2 native + 3 ACP) and a family caption.
      expect(frame).toContain("STEP 1 provider  · 5");
      expect(frame).toContain("Kimi work");
      // `k3` and `k3-256k` are one family and earn a caption…
      expect(frame).toContain("k3 · 2");
      // …while `kimi-for-coding` is a family of one and must NOT get a
      // caption naming the single row beneath it. That cost a row per model
      // and is why a four-model provider only showed two.
      expect(frame).toContain("kimi-for-coding");
      expect(frame).not.toContain("kimi-for-coding ·");

      // Right arrow dives into the model pane; Enter there selects.
      setup.mockInput.pressArrow("right");
      await flushPromises(setup);
      setup.mockInput.pressArrow("down");
      await flushPromises(setup);
      setup.mockInput.pressEnter();
      await flushPromises(setup);

      expect(onSelect).toHaveBeenCalledTimes(1);
      const value = String(onSelect.mock.calls[0]?.[0]);

      expect(value).toContain("--provider kimi-local");
    } finally {
      act(() => setup.renderer.destroy());
    }
  });

  it("uses compact shared overlay chrome instead of stretching through tall terminals", async () => {
    const request = vi.fn(async (method: string) =>
      method === "model.options"
        ? options
        : { models: ["kimi-for-coding", "k3", "k3-256k"], source: "remote" },
    );
    const services = {
      gw: { request } as unknown as GatewayClient,
      rpc: vi.fn(),
    } as unknown as GatewayServices;
    const setup = await testRender(
      <GatewayProvider value={services}>
        <ModelPicker onSelect={vi.fn()} sessionId="live-session" t={DEFAULT_THEME} />
      </GatewayProvider>,
      { height: 48, width: 120 },
    );

    try {
      await flushPromises(setup);
      await flushPromises(setup, 10);
      const frame = setup.captureCharFrame();
      const nonEmptyLines = frame.split("\n").filter((line) => line.trim().length > 0);

      expect(frame).toContain("Model  ›  Kimi work");
      expect(frame).toContain("profiles · type to filter");
      expect(frame).toContain("STEP 2 model  · 3");
      expect(frame).toContain("active");
      expect(frame).toContain("Keyboard:");
      expect(frame).toContain("current k3 (session)");
      expect(frame).toContain("Esc close");
      // Borderless inline drawer: zero floating rounded box corners and compact height.
      expect(frame).not.toContain("╭");
      expect(frame).not.toContain("╰");
      expect(nonEmptyLines.length).toBeLessThanOrEqual(12);
    } finally {
      act(() => setup.renderer.destroy());
    }
  });

  it("keeps the sequential wizard below the wide threshold", async () => {
    const request = vi.fn(async (method: string) =>
      method === "model.options" ? options : { models: ["k3"], source: "remote" },
    );
    const services = {
      gw: { request } as unknown as GatewayClient,
      rpc: vi.fn(),
    } as unknown as GatewayServices;
    const setup = await testRender(
      <GatewayProvider value={services}>
        <ModelPicker onSelect={vi.fn()} sessionId="live-session" t={DEFAULT_THEME} />
      </GatewayProvider>,
      { height: 24, width: 76 },
    );

    try {
      await flushPromises(setup);
      const frame = setup.captureCharFrame();

      expect(frame).toContain("Model");
      expect(frame).not.toContain("PROFILES ·");
    } finally {
      act(() => setup.renderer.destroy());
    }
  });
});


describe("OpenTUI model picker — mockup 09 persistence alias", () => {
  it("filters with 'a' and reserves persistence for Ctrl+G", async () => {
    const request = vi.fn(async (method: string) =>
      method === "model.options"
        ? options
        : { models: ["k3"], source: "remote" },
    );
    const { setup } = await renderPicker(request, vi.fn(), {
      allowPersistGlobal: true,
    });

    try {
      await flushPromises(setup);
      let frame = setup.captureCharFrame();
      expect(frame).toContain("persist: live runtime");
      expect(frame).toContain("Ctrl+G set as default");

      act(() => setup.mockInput.pressKey("a"));
      await setup.flush();
      frame = setup.captureCharFrame();
      expect(frame).toContain("persist: live runtime");
      expect(frame).toContain("filter: a");

      act(() => setup.mockInput.pressKey("g", { ctrl: true }));
      await setup.flush();
      expect(setup.captureCharFrame()).toContain("persist: global");
    } finally {
      act(() => setup.renderer.destroy());
    }
  });

  it("shows the Ctrl+G persistence hint in the two-pane footer", async () => {
    const request = vi.fn(async (method: string) =>
      method === "model.options"
        ? options
        : { models: ["k3"], source: "remote" },
    );
    const { setup } = await renderPicker(request, vi.fn(), {
      allowPersistGlobal: true,
      width: 100,
    });

    try {
      await flushPromises(setup);
      expect(setup.captureCharFrame()).toContain("Ctrl+G set as default");
    } finally {
      act(() => setup.renderer.destroy());
    }
  });
});

describe("OpenTUI model picker — mockup 09 profile health", () => {
  it("marks a profile whose discovery failed offline before you select it", async () => {
    const request = vi.fn(
      async (method: string, params?: Record<string, unknown>) => {
        if (method === "model.options") return options;
        if (method === "model.models") {
          return params?.profile_name === "openai-work"
            ? Promise.reject(new Error("connection refused"))
            : Promise.resolve({
                models: ["kimi-for-coding"],
                source: "remote",
              });
        }
        return Promise.reject(new Error(`unexpected request: ${method}`));
      },
    );
    const { setup } = await renderPicker(request, vi.fn(), { width: 100 });

    try {
      await flushPromises(setup);
      await flushPromises(setup, 10);

      // Focus starts on the current profile; moving up lands on openai-work,
      // whose discovery fails. Only what discovery already knew is surfaced.
      // Cursor movement debounces discovery (DISCOVERY_DEBOUNCE_MS), so the
      // wait has to outlast the settle time the real picker uses.
      act(() => setup.mockInput.pressArrow("up"));
      await flushPromises(setup);
      await flushPromises(setup, 250);

      const frame = setup.captureCharFrame();
      // Red ✗ + right-side offline tag on the failed row, grayed name;
      // healthy rows keep their existing marks.
      // One dot shape, three colours: the glyph no longer changes with the
      // state, only its voice does — same rule as every other list.
      expect(frame).toContain("● OpenAI work");
      expect(frame).toContain("offline");
      expect(frame).toContain("● Kimi work");
      expect(
        request.mock.calls.some(
          ([method, params]) =>
            method === "model.models" &&
            params?.profile_name === "openai-work",
        ),
      ).toBe(true);
    } finally {
      act(() => setup.renderer.destroy());
    }
  });
});

describe("OpenTUI model picker — unified ACP integration", () => {
  const sampleAcpAgents: AcpAgentsResponse = {
    ok: true,
    active: null,
    agents: [
      {
        id: "xerxes",
        name: "Xerxes",
        provider: "xerxes",
        transport: "native",
        available: true,
        description: "Native Xerxes runtime",
      },
      {
        id: "claude-code",
        name: "Claude Code",
        provider: "claude-code",
        transport: "claude-stream-json",
        available: true,
        binaryPath: "/usr/local/bin/claude",
        description: "Claude Code CLI",
      },
      {
        id: "antigravity",
        name: "Antigravity",
        provider: "antigravity",
        transport: "acp",
        available: true,
        binaryPath: "/usr/local/bin/agy",
        description: "Google Antigravity CLI",
      },
      {
        id: "codex",
        name: "Codex",
        provider: "codex",
        transport: "codex-exec-json",
        available: false,
        installHint: "npm i -g @openai/codex",
        description: "OpenAI Codex CLI",
      },
    ],
  };

  const activeAgyBinding: AcpSessionBinding = {
    session_id: "live-session",
    agent_id: "antigravity",
    name: "Antigravity",
    provider: "antigravity",
    transport: "acp",
    cwd: "/repo",
    connected: true,
    current_model: "gemini-3-pro",
    current_model_name: "Gemini 3 Pro",
    models: [
      { id: "gemini-3-pro", name: "Gemini 3 Pro", description: "Reasoning" },
      { id: "gemini-3-flash", name: "Gemini 3 Flash", description: "Fast" },
    ],
  };

  it("always shows Claude-ACP, AGY-ACP, and Codex-ACP in STEP 1 with disabled/install/active states", async () => {
    resetUiState();
    const request = vi.fn(async (method: string) => {
      if (method === "model.options") return options;
      if (method === "model.models") return { models: ["k3"], source: "remote" };
      if (method === "acp.agents") return sampleAcpAgents;
      return Promise.reject(new Error(`unexpected request: ${method}`));
    });
    const { setup } = await renderPicker(request, vi.fn(), { width: 110 });

    try {
      await flushPromises(setup, 20);
      const frame = setup.captureCharFrame();
      expect(frame).toContain("Claude-ACP");
      expect(frame).toContain("AGY-ACP");
      expect(frame).toContain("Codex-ACP");
      expect(frame).toContain("○ Claude-ACP");
      expect(frame).toContain("acp · disabled");
      expect(frame).toContain("○ Codex-ACP");
      expect(frame).toContain("acp · install");
    } finally {
      act(() => setup.renderer.destroy());
    }

    // When AGY-ACP is already active, STEP 1 highlights it with ● and active.
    const activeReq = vi.fn(async (method: string) => {
      if (method === "model.options") return options;
      if (method === "acp.agents") {
        return { ...sampleAcpAgents, active: activeAgyBinding } satisfies AcpAgentsResponse;
      }
      if (method === "acp.catalog") {
        return {
          ok: true,
          connected: true,
          binding: activeAgyBinding,
          commands: [],
          skills: [],
          config_options: [],
        } satisfies AcpCatalogResponse;
      }
      return Promise.reject(new Error(`unexpected request: ${method}`));
    });
    const { setup: activeSetup } = await renderPicker(activeReq, vi.fn(), { width: 110 });
    try {
      await flushPromises(activeSetup, 20);
      const frame = activeSetup.captureCharFrame();
      expect(frame).toContain("> ● AGY-ACP");
      expect(frame).toContain("active");
      expect(frame).toContain("Gemini 3 Pro");
      expect(frame).toContain("Gemini 3 Flash");
      expect(frame).toContain("Disconnect ACP (return to native Xerxes)");
    } finally {
      act(() => activeSetup.renderer.destroy());
      resetUiState();
    }
  });

  it("connects a ready unactivated ACP on Enter, loads acp.catalog, and selects a model via acp.set_model", async () => {
    resetUiState();
    const onSelect = vi.fn();
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "model.options") return options;
      if (method === "model.models") return { models: ["k3"], source: "remote" };
      if (method === "acp.agents") return sampleAcpAgents;
      if (method === "acp.connect") {
        expect(params).toEqual({ session_id: "live-session", agent_id: "antigravity" });
        return { ok: true, binding: activeAgyBinding } satisfies AcpConnectResponse;
      }
      if (method === "acp.catalog") {
        return {
          ok: true,
          connected: true,
          binding: activeAgyBinding,
          commands: [],
          skills: [],
          config_options: [],
        } satisfies AcpCatalogResponse;
      }
      if (method === "acp.set_model") {
        expect(params).toEqual({ session_id: "live-session", model_id: "gemini-3-flash" });
        return {
          ok: true,
          binding: {
            ...activeAgyBinding,
            current_model: "gemini-3-flash",
            current_model_name: "Gemini 3 Flash",
          },
        };
      }
      return Promise.reject(new Error(`unexpected request: ${method}`));
    });
    const { setup } = await renderPicker(request, onSelect, { width: 110 });

    try {
      await flushPromises(setup, 20);
      // Initial focus is on Kimi work (index 1); down -> Claude-ACP (2), down -> AGY-ACP (3).
      act(() => setup.mockInput.pressArrow("down"));
      act(() => setup.mockInput.pressArrow("down"));
      await flushPromises(setup);
      expect(setup.captureCharFrame()).toContain("Connect AGY-ACP & load models");

      // Enter connects and loads catalog models directly in STEP 2.
      act(() => setup.mockInput.pressEnter());
      await flushPromises(setup, 20);
      const connectedFrame = setup.captureCharFrame();
      expect(connectedFrame).toContain("Gemini 3 Pro");
      expect(connectedFrame).toContain("Gemini 3 Flash");

      // Select Gemini 3 Flash (index 1) -> calls acp.set_model, updates store, does not call native onSelect.
      act(() => setup.mockInput.pressArrow("down"));
      await flushPromises(setup);
      act(() => setup.mockInput.pressEnter());
      await flushPromises(setup, 20);

      expect(request).toHaveBeenCalledWith("acp.set_model", {
        session_id: "live-session",
        model_id: "gemini-3-flash",
      });
      expect(onSelect).not.toHaveBeenCalled();
      expect(getUiState().acpBinding?.current_model).toBe("gemini-3-flash");
    } finally {
      act(() => setup.renderer.destroy());
      resetUiState();
    }
  });

  it("renders interactive sign-in using acp.login when ACP connect requires auth and auto-connects on completion", async () => {
    resetUiState();
    let connectAttempts = 0;
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "model.options") return options;
      if (method === "model.models") return { models: ["k3"], source: "remote" };
      if (method === "acp.agents") return sampleAcpAgents;
      if (method === "acp.connect") {
        connectAttempts += 1;
        if (connectAttempts === 1) {
          return {
            ok: false,
            auth_required: true,
            error: "Sign in to Antigravity to continue",
            auth_methods: [
              {
                id: "oauth-personal",
                name: "Google OAuth",
                description: "Browser login",
                type: "terminal",
                args: ["acp", "--login"],
              },
            ],
          } satisfies AcpConnectResponse;
        }
        return { ok: true, binding: activeAgyBinding } satisfies AcpConnectResponse;
      }
      if (method === "acp.login") {
        if (params?.action === "start") {
          return {
            ok: true,
            login_id: "login-42",
            phase: "awaiting_code",
            needs_code: true,
            authorization_url: "https://accounts.google.com/o/oauth2/auth?state=xyz",
          } satisfies AcpLoginResponse;
        }
        if (params?.action === "submit") {
          expect(params.login_id).toBe("login-42");
          expect(params.code).toBe("AUTH-CODE-99");
          return {
            ok: true,
            login_id: "login-42",
            phase: "done",
            needs_code: false,
          } satisfies AcpLoginResponse;
        }
        return {
          ok: true,
          login_id: "login-42",
          phase: "awaiting_code",
          needs_code: true,
        } satisfies AcpLoginResponse;
      }
      if (method === "acp.catalog") {
        return {
          ok: true,
          connected: true,
          binding: activeAgyBinding,
          commands: [],
          skills: [],
          config_options: [],
        } satisfies AcpCatalogResponse;
      }
      return Promise.reject(new Error(`unexpected request: ${method}`));
    });
    const { setup } = await renderPicker(request, vi.fn(), { width: 110 });

    try {
      await flushPromises(setup, 20);
      // Move to AGY-ACP (index 3) and press Enter to attempt connect.
      act(() => setup.mockInput.pressArrow("down"));
      act(() => setup.mockInput.pressArrow("down"));
      act(() => setup.mockInput.pressEnter());
      await flushPromises(setup, 20);

      const authFrame = setup.captureCharFrame();
      expect(authFrame).toContain("acp · sign in");
      expect(authFrame).toContain("AGY-ACP requires sign-in");
      expect(authFrame).toContain("Sign in: Google OAuth");

      // Enter on Google OAuth starts interactive acp.login.
      act(() => setup.mockInput.pressEnter());
      await flushPromises(setup, 20);

      const loginFrame = setup.captureCharFrame();
      expect(loginFrame).toContain("https://accounts.google.com/o/oauth2/auth?state=xyz");
      expect(loginFrame).toContain("> Code:");

      // Type authorization code and submit -> completes login, auto-connects, and loads models!
      await act(async () => {
        await setup.mockInput.typeText("AUTH-CODE-99");
      });
      await setup.flush();
      act(() => setup.mockInput.pressEnter());
      await flushPromises(setup, 30);

      const readyFrame = setup.captureCharFrame();
      expect(readyFrame).toContain("Gemini 3 Pro");
      expect(readyFrame).toContain("Gemini 3 Flash");
      expect(connectAttempts).toBe(2);
    } finally {
      act(() => setup.renderer.destroy());
      resetUiState();
    }
  });

  it("shows clear disabled reason, install hint, and R re-check for unavailable ACP runtimes", async () => {
    resetUiState();
    let agentChecks = 0;
    const request = vi.fn(async (method: string) => {
      if (method === "model.options") return options;
      if (method === "model.models") return { models: ["k3"], source: "remote" };
      if (method === "acp.agents") {
        agentChecks += 1;
        if (agentChecks === 1) return sampleAcpAgents;
        return {
          ...sampleAcpAgents,
          agents: sampleAcpAgents.agents.map((agent) =>
            agent.id === "codex" ? { ...agent, available: true, binaryPath: "/usr/local/bin/codex" } : agent,
          ),
        } satisfies AcpAgentsResponse;
      }
      return Promise.reject(new Error(`unexpected request: ${method}`));
    });
    const { setup } = await renderPicker(request, vi.fn(), { width: 110 });

    try {
      await flushPromises(setup, 20);
      // Move to Codex-ACP (index 4: Kimi is 1 -> Claude 2 -> AGY 3 -> Codex 4) and enter STEP 2.
      act(() => setup.mockInput.pressArrow("down"));
      act(() => setup.mockInput.pressArrow("down"));
      act(() => setup.mockInput.pressArrow("down"));
      act(() => setup.mockInput.pressEnter());
      await flushPromises(setup, 20);

      const disabledFrame = setup.captureCharFrame();
      expect(disabledFrame).toContain("Codex-ACP is disabled because its CLI binary (codex)");
      expect(disabledFrame).toContain("installed or not on PATH.");
      expect(disabledFrame).toContain("npm i -g @openai/codex");
      expect(disabledFrame).toContain("Re-check availability (R)");

      // Pressing R re-checks acp.agents and reveals Connect Codex-ACP once installed.
      act(() => setup.mockInput.pressKey("r"));
      await flushPromises(setup, 20);

      expect(agentChecks).toBe(2);
      expect(setup.captureCharFrame()).toContain("Connect Codex-ACP & load models");
    } finally {
      act(() => setup.renderer.destroy());
      resetUiState();
    }
  });

  it("calls acp.disconnect first when switching back to a native provider model while ACP is active", async () => {
    resetUiState();
    const callOrder: string[] = [];
    const onSelect = vi.fn((value: string) => {
      callOrder.push(`onSelect:${value}`);
    });
    const request = vi.fn(async (method: string) => {
      callOrder.push(method);
      if (method === "model.options") return options;
      if (method === "model.models") return { models: ["k3"], source: "remote" };
      if (method === "acp.agents") {
        return { ...sampleAcpAgents, active: activeAgyBinding } satisfies AcpAgentsResponse;
      }
      if (method === "acp.catalog") {
        return {
          ok: true,
          connected: true,
          binding: activeAgyBinding,
          commands: [],
          skills: [],
          config_options: [],
        } satisfies AcpCatalogResponse;
      }
      if (method === "acp.disconnect") {
        return { ok: true, disconnected: true, binding: null };
      }
      return Promise.reject(new Error(`unexpected request: ${method}`));
    });
    const { setup } = await renderPicker(request, onSelect, { width: 110 });

    try {
      await flushPromises(setup, 20);
      // Initial focus is on active AGY-ACP (index 3); move up twice to Kimi work (index 1).
      act(() => setup.mockInput.pressArrow("up"));
      act(() => setup.mockInput.pressArrow("up"));
      await flushPromises(setup, 20);

      // Enter Kimi work's models, wait for discovery, then select k3.
      act(() => setup.mockInput.pressEnter());
      await flushPromises(setup, 20);
      act(() => setup.mockInput.pressEnter());
      await flushPromises(setup, 20);

      const disconnectIdx = callOrder.indexOf("acp.disconnect");
      const selectIdx = callOrder.findIndex((entry) => entry.startsWith("onSelect:"));
      expect(disconnectIdx).toBeGreaterThan(-1);
      expect(selectIdx).toBeGreaterThan(disconnectIdx);
      expect(onSelect).toHaveBeenCalledWith("k3 --provider kimi-local --tui-session");
      expect(getUiState().acpBinding).toBeNull();
    } finally {
      act(() => setup.renderer.destroy());
      resetUiState();
    }
  });

  it("authenticates via acp.authenticate (agent mode) and supports Disconnect ACP row in STEP 2", async () => {
    resetUiState();
    let connectAttempts = 0;
    const claudeBinding: AcpSessionBinding = {
      session_id: "live-session",
      agent_id: "claude-code",
      name: "Claude Code",
      provider: "claude-code",
      transport: "claude-stream-json",
      cwd: "/repo",
      connected: true,
      current_model: "claude-sonnet-4-6",
      current_model_name: "Claude Sonnet 4.6",
      models: [
        { id: "claude-sonnet-4-6", name: "Claude Sonnet 4.6" },
        { id: "claude-opus-4-6", name: "Claude Opus 4.6" },
      ],
    };
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "model.options") return options;
      if (method === "model.models") return { models: ["k3"], source: "remote" };
      if (method === "acp.agents") return sampleAcpAgents;
      if (method === "acp.connect") {
        connectAttempts += 1;
        if (connectAttempts === 1) {
          return {
            ok: false,
            auth_required: true,
            error: "Claude Code authentication required",
            auth_methods: [{ id: "anthropic-oauth", name: "Anthropic OAuth", type: "agent" }],
          } satisfies AcpConnectResponse;
        }
        return { ok: true, binding: claudeBinding } satisfies AcpConnectResponse;
      }
      if (method === "acp.authenticate") {
        expect(params).toEqual({
          session_id: "live-session",
          agent_id: "claude-code",
          method_id: "anthropic-oauth",
        });
        return { ok: true, mode: "agent" };
      }
      if (method === "acp.catalog") {
        return {
          ok: true,
          connected: true,
          binding: claudeBinding,
          commands: [],
          skills: [],
          config_options: [],
        } satisfies AcpCatalogResponse;
      }
      if (method === "acp.disconnect") {
        return { ok: true, disconnected: true, binding: null };
      }
      return Promise.reject(new Error(`unexpected request: ${method}`));
    });
    const { setup } = await renderPicker(request, vi.fn(), { width: 110 });

    try {
      await flushPromises(setup, 20);
      // Move down once from Kimi work (index 1) -> Claude-ACP (index 2) and connect.
      act(() => setup.mockInput.pressArrow("down"));
      act(() => setup.mockInput.pressEnter());
      await flushPromises(setup, 20);

      expect(setup.captureCharFrame()).toContain("Sign in: Anthropic OAuth");

      // Enter runs acp.authenticate(agent mode) -> auto-connects & loads models!
      act(() => setup.mockInput.pressEnter());
      await flushPromises(setup, 30);
      expect(setup.captureCharFrame()).toContain("Claude Sonnet 4.6");
      expect(setup.captureCharFrame()).toContain("Disconnect ACP (return to native Xerxes)");

      // Arrow down past 2 models to Disconnect ACP and press Enter.
      act(() => setup.mockInput.pressArrow("down"));
      act(() => setup.mockInput.pressArrow("down"));
      await flushPromises(setup);
      act(() => setup.mockInput.pressEnter());
      await flushPromises(setup, 20);

      expect(request).toHaveBeenCalledWith("acp.disconnect", { session_id: "live-session" });
      expect(getUiState().acpBinding).toBeNull();
      expect(setup.captureCharFrame()).toContain("acp · disabled");
    } finally {
      act(() => setup.renderer.destroy());
      resetUiState();
    }
  });
});
