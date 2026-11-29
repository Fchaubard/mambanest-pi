// MambaNest for pi (https://github.com/earendil-works/pi). Loaded by `./mambanest` with `pi -e <this file>`.
//
// What it does, and nothing else:
//   1. registers the local MambaNest server as the provider "mambanest" (so nothing is written to your pi configuration);
//   2. shows the status in pi's footer after every answer: the bodies in use with their weights, tokens per second,
//      where the router was last asked, the tools;
//   3. adds four commands that change the running server: /k, /reroute, /first, /nest.
// It reads MAMBANEST_URL (default http://127.0.0.1:8080). It registers no tools and reads no files.

const BASE = (process.env.MAMBANEST_URL || "http://127.0.0.1:8080").replace(/\/+$/, "");
const CADENCES = ["once", "turn", "8192", "4096", "2048", "1024"];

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
        // pi keeps a reserve of this window free for the answer, so the number must be well above the answer length.
        // The runtime reads a conversation of any length and carries its state over all of it.
        contextWindow: 32768,
        maxTokens: 1024,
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

  pi.registerCommand("k", {
    description: "MambaNest: bodies in the mixture (1 = the seed alone and faster, 4 = the default)",
    handler: async (args: string, ctx: any) => {
      const k = Number((args || "").trim());
      if (!Number.isInteger(k) || k < 1 || k > 4) return ctx.ui.notify("/k N, with N from 1 to 4", "error");
      await set(ctx, { k });
    },
  });
  pi.registerCommand("reroute", {
    description: "MambaNest: how often the router is asked again (once, turn, 8192, 4096, 2048, 1024 tokens)",
    getArgumentCompletions: (prefix: string) => {
      const items = CADENCES.filter((c) => c.startsWith(prefix)).map((c) => ({ value: c, label: c }));
      return items.length ? items : null;
    },
    handler: async (args: string, ctx: any) => {
      const r = (args || "").trim();
      if (!CADENCES.includes(r)) return ctx.ui.notify(`/reroute X, with X one of ${CADENCES.join(", ")}`, "error");
      await set(ctx, { reroute: r });
    },
  });
  pi.registerCommand("first", {
    description: "MambaNest: when the experts are first chosen (256 = once 256 tokens exist, prompt = on the first message)",
    handler: async (args: string, ctx: any) => {
      const f = (args || "").trim();
      if (f !== "256" && f !== "prompt") return ctx.ui.notify("/first 256 or /first prompt", "error");
      await set(ctx, { first_route: f });
    },
  });
  pi.registerCommand("nest", {
    description: "MambaNest: the bodies in use, the router's calls and the speed of the last answer",
    handler: async (_args: string, ctx: any) => {
      try {
        const s = await call("/status");
        const routes = (s.last?.routes || []).map((r: any) => `at token ${r.pos} (read ${r.read}): ${r.members.map((m: string, i: number) => `${m} ${Number(r.weights[i]).toFixed(2)}`).join(", ")}`);
        const lines = [
          s.line,
          `last answer: ${s.last.tokens} tokens at ${s.last.tok_s} tok/s, first token ${s.last.ttft_s} s, ended by ${s.last.finish ?? "nothing yet"}`,
          `this chat: ${s.tokens_in_chat} tokens, ${s.router_calls} router calls, tape: ${s.tape.lookups} lookups (${s.tape.hits} found), repeated calls stopped: ${s.repeats_stopped}`,
          `settings: k ${s.k}, re-route ${s.reroute}, first choice ${s.first_route}, weights ${s.weights}, temperature ${s.sampler.temperature}, min-p ${s.sampler.min_p}`,
          ...(routes.length ? [`router in the last answer: ${routes.join("; ")}`] : []),
        ];
        ctx.ui.setStatus("mambanest", s.line);
        ctx.ui.notify(lines.join("\n"), "info");
      } catch (e: any) {
        ctx.ui.notify(`MambaNest: ${e?.message || e}`, "error");
      }
    },
  });
}
