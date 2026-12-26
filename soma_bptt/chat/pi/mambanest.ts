// MambaNest for pi (https://github.com/earendil-works/pi). Loaded by `./mambanest pi` with `pi -e <this file>`.
//
// What it does, and nothing else:
//   1. registers the local MambaNest server as the provider "mambanest" (so nothing is written to your pi configuration);
//   2. shows the nest's status in pi's footer after every answer: the bodies in use with their weights, tokens per second,
//      where the router was last asked, the re-route cadence;
//   3. adds interactive commands that change the running server: /k, /reroute, /reroute_every, /route, /weights, /temp,
//      /minp, /topk, /rep, /max, /tools, /tape, /first, /nest (/status).
// It reads MAMBANEST_URL (default http://127.0.0.1:8080).

const BASE = (process.env.MAMBANEST_URL || "http://127.0.0.1:8080").replace(/\/+$/, "");
const CADENCES = ["once", "turn", "8192", "4096", "2048", "1024", "512", "256"];
const SEED_SIZES = ["80k", "400k", "800k", "4m", "8m", "40m", "80m", "400m", "800m", "4b"];
const SEED_ALIASES: Record<string, string> = { "default": "800m", "72k": "80k", "373k": "400k", "780k": "800k", "3.9m": "4m", "8.5m": "8m", "41m": "40m", "81m": "80m", "448m": "400m", "812m": "800m", "4.1b": "4b", "4.08b": "4b" };
const WEIGHTS = ["combiner", "router", "equal"];
const ONOFF = ["on", "off"];

async function call(path: string, body?: unknown): Promise<any> {
  const res = await fetch(BASE + path, body === undefined ? undefined : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data: any = await res.json();
  if (!res.ok) throw new Error(data?.error?.message || `HTTP ${res.status}`);
  return data;
}

export default function (pi: any) {
  pi.registerProvider("mambanest", {
    name: "MambaNest (local)",
    baseUrl: BASE + "/v1",
    apiKey: "local", // the server asks for none; pi wants one to list the model
    api: "openai-completions",
    models: [
      {
        type: "chat",
        id: "mambanest",
        name: "MambaNest (local)",
        reasoning: false,
        input: ["text"],
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        // MambaNest supports 1,048,576+ tokens (1M+ context) via O(1) recurrent SSM working state + MemGPT archival tape.
        // Using 2,097,152 (2M) gives full headroom above pi's 15% safety reserve so 1M-token sessions never clamp max_tokens.
        contextWindow: 2097152,
        maxTokens: 2048,
      },
    ],
  });

  const show = async (ctx: any, say = false) => {
    if (!ctx?.hasUI) return;
    try {
      const s = await call("/status");
      ctx.ui.setStatus("mambanest", s.line);
      if (say) ctx.ui.notify(s.line, "info");
    } catch (e: any) {
      ctx.ui.setStatus("mambanest", `MambaNest: the server at ${BASE} does not answer`);
      if (say) ctx.ui.notify(`MambaNest: ${e?.message || e}`, "error");
    }
  };
  const set = async (ctx: any, body: Record<string, unknown>) => {
    try {
      const s = await call("/control", body);
      if (ctx?.hasUI) {
        ctx.ui.setStatus("mambanest", s.line);
        ctx.ui.notify(s.line, "info");
      }
    } catch (e: any) {
      if (ctx?.hasUI) ctx.ui.notify(`MambaNest: ${e?.message || e}`, "error");
    }
  };

  pi.on("session_start", async (_event: any, ctx: any) => show(ctx));
  pi.on("agent_settled", async (_event: any, ctx: any) => show(ctx));
  // Cancel automatic client-side threshold/overflow compaction so MemGPT archival tape retains 100% verbatim 1M+ history.
  pi.on("session_before_compact", async (event: any) => {
    if (event?.reason === "overflow" || event?.reason === "threshold") {
      return { cancel: true };
    }
    return undefined;
  });

  pi.registerCommand("seed_size", {
    description: "MambaNest v2: live seed size across all 10 tiers (default 800m: 80k, 400k, 800k, 4m, 8m, 40m, 80m, 400m, 800m, 4b)",
    getArgumentCompletions: (prefix: string) => {
      const items = SEED_SIZES.filter((c) => c.startsWith(prefix.toLowerCase())).map((c) => ({ value: c, label: c }));
      return items.length ? items : null;
    },
    handler: async (args: string, ctx: any) => {
      const raw = (args || "").trim().toLowerCase();
      const sz = SEED_ALIASES[raw] || raw;
      if (!sz) {
        const s = await call("/status");
        return ctx?.ui?.notify(`seed_size = ${s.seed_size ?? "800m"} (${s.line})`, "info");
      }
      if (!SEED_SIZES.includes(sz)) return ctx?.ui?.notify(`/seed_size X, with X one of ${SEED_SIZES.join(", ")}`, "error");
      await set(ctx, { seed_size: sz });
    },
  });
  pi.registerCommand("k", {
    description: "MambaNest: bodies in the mixture (1 = the seed alone, 4 = the default, up to 16)",
    handler: async (args: string, ctx: any) => {
      const raw = (args || "").trim();
      if (!raw) {
        const s = await call("/status");
        return ctx?.ui?.notify(`k = ${s.k} (${s.line})`, "info");
      }
      const k = Number(raw);
      if (!Number.isInteger(k) || k < 1 || k > 16) return ctx?.ui?.notify("/k N, with N from 1 to 16", "error");
      await set(ctx, { k });
    },
  });
  pi.registerCommand("reroute", {
    description: "MambaNest: how often the router is asked again (once, turn, 8192, 4096, 2048, 1024, 512, 256 tokens)",
    getArgumentCompletions: (prefix: string) => {
      const items = CADENCES.filter((c) => c.startsWith(prefix)).map((c) => ({ value: c, label: c }));
      return items.length ? items : null;
    },
    handler: async (args: string, ctx: any) => {
      const r = (args || "").trim();
      if (!r) {
        const s = await call("/status");
        return ctx?.ui?.notify(`re-route = ${s.reroute} (reroute_every = ${s.reroute_every ?? 0})`, "info");
      }
      if (!CADENCES.includes(r)) return ctx?.ui?.notify(`/reroute X, with X one of ${CADENCES.join(", ")}`, "error");
      await set(ctx, { reroute: r });
    },
  });
  pi.registerCommand("reroute_every", {
    description: "MambaNest: periodic intra-turn rerouting interval in tokens (0 = off, or e.g. 2048)",
    handler: async (args: string, ctx: any) => {
      const raw = (args || "").trim();
      if (!raw) {
        const s = await call("/status");
        return ctx?.ui?.notify(`reroute_every = ${s.reroute_every ?? 0}`, "info");
      }
      const n = Number(raw);
      if (!Number.isInteger(n) || n < 0) return ctx?.ui?.notify("/reroute_every N (integer >= 0, 0 disables)", "error");
      await set(ctx, { reroute_every: n });
    },
  });
  pi.registerCommand("route", {
    description: "MambaNest: force the router to re-pick active experts immediately",
    handler: async (_args: string, ctx: any) => {
      await set(ctx, { route_now: true });
    },
  });
  pi.registerCommand("weights", {
    description: "MambaNest: mixture weighting mode (combiner, router, equal)",
    getArgumentCompletions: (prefix: string) => {
      const items = WEIGHTS.filter((w) => w.startsWith(prefix)).map((w) => ({ value: w, label: w }));
      return items.length ? items : null;
    },
    handler: async (args: string, ctx: any) => {
      const w = (args || "").trim();
      if (!w) {
        const s = await call("/status");
        return ctx?.ui?.notify(`weights = ${s.weights ?? "combiner"}`, "info");
      }
      if (!WEIGHTS.includes(w)) return ctx?.ui?.notify(`/weights X, with X one of ${WEIGHTS.join(", ")}`, "error");
      await set(ctx, { weights: w });
    },
  });
  pi.registerCommand("temp", {
    description: "MambaNest: sampling temperature (0 = greedy)",
    handler: async (args: string, ctx: any) => {
      const raw = (args || "").trim();
      if (!raw) {
        const s = await call("/status");
        return ctx?.ui?.notify(s.line || "status ok", "info");
      }
      const v = Number(raw);
      if (!Number.isFinite(v) || v < 0) return ctx?.ui?.notify("/temp X (number >= 0)", "error");
      await set(ctx, { temperature: v });
    },
  });
  pi.registerCommand("minp", {
    description: "MambaNest: min-p sampling threshold (0 to 1)",
    handler: async (args: string, ctx: any) => {
      const raw = (args || "").trim();
      if (!raw) {
        const s = await call("/status");
        return ctx?.ui?.notify(s.line || "status ok", "info");
      }
      const v = Number(raw);
      if (!Number.isFinite(v) || v < 0 || v > 1) return ctx?.ui?.notify("/minp X (0 to 1)", "error");
      await set(ctx, { min_p: v });
    },
  });
  pi.registerCommand("topk", {
    description: "MambaNest: top-k sampling filter (0 = off)",
    handler: async (args: string, ctx: any) => {
      const raw = (args || "").trim();
      if (!raw) {
        const s = await call("/status");
        return ctx?.ui?.notify(s.line || "status ok", "info");
      }
      const v = Number(raw);
      if (!Number.isInteger(v) || v < 0) return ctx?.ui?.notify("/topk N (integer >= 0)", "error");
      await set(ctx, { top_k: v });
    },
  });
  pi.registerCommand("rep", {
    description: "MambaNest: repetition penalty (1.0 = off, e.g. 1.15)",
    handler: async (args: string, ctx: any) => {
      const raw = (args || "").trim();
      if (!raw) {
        const s = await call("/status");
        return ctx?.ui?.notify(s.line || "status ok", "info");
      }
      const v = Number(raw);
      if (!Number.isFinite(v) || v < 1.0) return ctx?.ui?.notify("/rep X (number >= 1.0)", "error");
      await set(ctx, { repetition_penalty: v });
    },
  });
  pi.registerCommand("max", {
    description: "MambaNest: max generated tokens per turn",
    handler: async (args: string, ctx: any) => {
      const raw = (args || "").trim();
      if (!raw) {
        const s = await call("/status");
        return ctx?.ui?.notify(s.line || "status ok", "info");
      }
      const v = Number(raw);
      if (!Number.isInteger(v) || v < 1) return ctx?.ui?.notify("/max N (integer >= 1)", "error");
      await set(ctx, { max_tokens: v });
    },
  });
  pi.registerCommand("tools", {
    description: "MambaNest: toggle model tool calls on or off (/tools on | /tools off)",
    getArgumentCompletions: (prefix: string) => {
      const items = ONOFF.filter((o) => o.startsWith(prefix)).map((o) => ({ value: o, label: o }));
      return items.length ? items : null;
    },
    handler: async (args: string, ctx: any) => {
      const v = (args || "").trim().toLowerCase();
      if (v !== "on" && v !== "off") return ctx?.ui?.notify("/tools on or /tools off", "error");
      await set(ctx, { tools: v });
    },
  });
  pi.registerCommand("tape", {
    description: "MambaNest: toggle invisible self-grep tape on or off (/tape on | /tape off)",
    getArgumentCompletions: (prefix: string) => {
      const items = ONOFF.filter((o) => o.startsWith(prefix)).map((o) => ({ value: o, label: o }));
      return items.length ? items : null;
    },
    handler: async (args: string, ctx: any) => {
      const v = (args || "").trim().toLowerCase();
      if (v !== "on" && v !== "off") return ctx?.ui?.notify("/tape on or /tape off", "error");
      await set(ctx, { tape: v });
    },
  });
  pi.registerCommand("first", {
    description: "MambaNest: when the experts are first chosen (256 = once 256 tokens exist, prompt = on the first message)",
    handler: async (args: string, ctx: any) => {
      const f = (args || "").trim();
      if (f !== "256" && f !== "prompt") return ctx?.ui?.notify("/first 256 or /first prompt", "error");
      await set(ctx, { first_route: f });
    },
  });
  const nestHandler = async (_args: string, ctx: any) => {
    try {
      const s = await call("/status");
      const routes = (s.last?.routes || []).map((r: any) => `at token ${r.pos} (read ${r.read}): ${r.members.map((m: string, i: number) => `${m} ${Number(r.weights[i]).toFixed(2)}`).join(", ")}`);
      const lines = [
        s.line,
        ...(s.bodies_line ? [`active bodies: ${s.bodies_line}`] : []),
        `last answer: ${s.last.tokens} tokens at ${s.last.tok_s} tok/s, first token ${s.last.ttft_s} s, ended by ${s.last.finish ?? "nothing yet"}`,
        `this chat: ${s.tokens_in_chat} tokens, window from token ${s.window_start}, ${s.router_calls} router calls, ${s.window_restarts} window restarts`,
        `settings: seed_size ${s.seed_size ?? "800m"}, k ${s.k}, re-route ${s.reroute} (every ${s.reroute_every ?? 0}), first ${s.first_route}, weights ${s.weights}, temp ${s.sampler.temperature}, min-p ${s.sampler.min_p}, rep ${s.sampler.repetition_penalty}, max ${s.max_tokens}`,
        ...(routes.length ? [`router in the last answer: ${routes.join("; ")}`] : []),
      ];
      ctx.ui.setStatus("mambanest", s.line);
      ctx.ui.notify(lines.join("\n"), "info");
    } catch (e: any) {
      ctx.ui.notify(`MambaNest: ${e?.message || e}`, "error");
    }
  };
  pi.registerCommand("nest", {
    description: "MambaNest: the bodies in use, the router's calls and the speed of the last answer",
    handler: nestHandler,
  });
  pi.registerCommand("status", {
    description: "MambaNest: alias for /nest (bodies, router, speed, tools, tape, memory)",
    handler: nestHandler,
  });
  const clearHandler = async (_args: string, ctx: any) => {
    try {
      await call("/control", { clear: true });
    } catch { /* ignore if server is restarting */ }
    if (typeof ctx?.newSession === "function") {
      await ctx.newSession();
    }
    await show(ctx, true);
  };
  pi.registerCommand("clear", {
    description: "MambaNest: clear chat history and reset recurrent SSM state + archival tape",
    handler: clearHandler,
  });
  pi.registerCommand("reset", {
    description: "MambaNest: alias for /clear (reset chat history, SSM state, and archival tape)",
    handler: clearHandler,
  });
}
