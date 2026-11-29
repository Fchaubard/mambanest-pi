// Two web tools for pi: web_search and web_fetch. Loaded with `pi -e <this file>` when the web tools are on.
//
//   web_search(query)        up to 6 results: title, link, snippet. DuckDuckGo's HTML page, no key and no account; when that fails
//                            (it blocks some networks), Wikipedia's search. PI_WEB_SEARCH=wikipedia uses Wikipedia only.
//   web_fetch(url, start?)   the page as plain text, 6,000 characters from `start` (default 0), with its title.
//
// What they need: outbound HTTPS. What they send: the query or the URL the model wrote, to DuckDuckGo, Wikipedia or the page's host.
// Nothing else leaves the machine. Addresses of this machine and of private networks are refused. PI_WEB_ALLOW (a comma list of
// host suffixes) limits web_fetch to those hosts.
import { Type } from "typebox";

const UA = "Mozilla/5.0 (compatible; pi-web-tool/1.0)";
const PAGE = 6000;
const ALLOW = (process.env.PI_WEB_ALLOW || "").split(",").map((s) => s.trim().toLowerCase()).filter(Boolean);

function text(html: string): { title: string; body: string } {
  const title = (html.match(/<title[^>]*>([\s\S]*?)<\/title>/i)?.[1] || "").replace(/\s+/g, " ").trim();
  let b = html.replace(/<(script|style|noscript|svg|head|nav|footer|form)[\s\S]*?<\/\1>/gi, " ");
  b = b.replace(/<(br|\/p|\/div|\/li|\/h[1-6]|\/tr)[^>]*>/gi, "\n").replace(/<li[^>]*>/gi, "- ").replace(/<[^>]+>/g, " ");
  b = b.replace(/&nbsp;/g, " ").replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&#(\d+);/g, (_m, d) => String.fromCharCode(Number(d))).replace(/&#x([0-9a-f]+);/gi, (_m, h) => String.fromCharCode(parseInt(h, 16)));
  b = b.replace(/[ \t\r]+/g, " ").replace(/ ?\n ?/g, "\n").replace(/\n{3,}/g, "\n\n").trim();
  return { title: decode(title), body: b };
}
const decode = (s: string) => s.replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&#x27;|&#39;/g, "'").replace(/&lt;/g, "<").replace(/&gt;/g, ">");

function refuse(u: URL): string | null {
  const h = u.hostname.toLowerCase();
  if (u.protocol !== "http:" && u.protocol !== "https:") return "only http and https addresses can be fetched";
  if (h === "localhost" || h.endsWith(".local") || h.endsWith(".internal") || /^(127\.|10\.|192\.168\.|169\.254\.|0\.|172\.(1[6-9]|2\d|3[01])\.)/.test(h) || h === "[::1]" || h.startsWith("[f")) return "addresses of this machine or a private network are not fetched";
  if (ALLOW.length && !ALLOW.some((a) => h === a || h.endsWith("." + a))) return `the host ${h} is not allowed in this session`;
  return null;
}

async function get(url: string, signal?: AbortSignal): Promise<Response> {
  const t = AbortSignal.timeout(15000);
  return fetch(url, { headers: { "User-Agent": UA, Accept: "text/html,application/json,text/plain;q=0.9,*/*;q=0.5", "Accept-Language": "en" }, redirect: "follow", signal: signal ? AbortSignal.any([signal, t]) : t });
}

async function wikipedia(q: string, signal?: AbortSignal): Promise<string[]> {
  const r = await get("https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=6&srsearch=" + encodeURIComponent(q), signal);
  const d: any = await r.json();
  return (d?.query?.search || []).map((x: any, i: number) => `${i + 1}. ${x.title}\n   https://en.wikipedia.org/wiki/${encodeURIComponent(String(x.title).replace(/ /g, "_"))}\n   ${decode(String(x.snippet || "").replace(/<[^>]+>/g, ""))}`);
}

async function duckduckgo(q: string, signal?: AbortSignal): Promise<string[]> {
  const r = await get("https://html.duckduckgo.com/html/?q=" + encodeURIComponent(q), signal);
  const html = await r.text();
  return ddgParse(html);
}

// One result = the text from its title link to the next one: the title, the link (DuckDuckGo's redirect unwrapped) and the snippet
// inside that stretch.
export function ddgParse(html: string, max = 6): string[] {
  const out: string[] = [];
  const heads = [...html.matchAll(/<a[^>]*class="result__a"[^>]*>/g)];
  for (let i = 0; i < heads.length && out.length < max; i++) {
    const tag = heads[i][0];
    const from = (heads[i].index ?? 0) + tag.length;
    const seg = html.slice(from, i + 1 < heads.length ? heads[i + 1].index : html.length);
    let href = decode(tag.match(/href="([^"]+)"/)?.[1] || "");
    const u = href.match(/[?&]uddg=([^&]+)/);
    if (u) href = decodeURIComponent(u[1]);
    if (href.startsWith("//")) href = "https:" + href;
    if (!href || /duckduckgo\.com\/y\.js/.test(href)) continue;          // an advert
    const title = decode(seg.slice(0, Math.max(0, seg.indexOf("</a>"))).replace(/<[^>]+>/g, "")).replace(/\s+/g, " ").trim();
    const snip = decode((seg.match(/class="result__snippet"[^>]*>([\s\S]*?)<\/(?:a|td|div|span)>/)?.[1] || "").replace(/<[^>]+>/g, "")).replace(/\s+/g, " ").trim();
    out.push(`${out.length + 1}. ${title}\n   ${href}\n   ${snip}`);
  }
  return out;
}

export default function (pi: any) {
  pi.registerTool({
    name: "web_search",
    label: "Web search",
    description: "Search the web. Returns up to 6 results: title, link and a snippet. Use web_fetch to read a result.",
    parameters: Type.Object({ query: Type.String({ description: "What to search for" }) }),
    async execute(_id: string, params: { query: string }, signal?: AbortSignal) {
      const q = String(params.query || "").trim();
      if (!q) throw new Error("empty query");
      let res: string[] = [];
      if ((process.env.PI_WEB_SEARCH || "") !== "wikipedia") {
        try { res = await duckduckgo(q, signal); } catch { res = []; }
      }
      if (!res.length) res = await wikipedia(q, signal);
      return { content: [{ type: "text", text: res.length ? `Results for: ${q}\n\n${res.join("\n")}` : `No results for: ${q}` }], details: {} };
    },
  });
  pi.registerTool({
    name: "web_fetch",
    label: "Web fetch",
    description: "Fetch a web page and return its text (6,000 characters from start). Use start to read further into a long page.",
    parameters: Type.Object({ url: Type.String({ description: "The page's address (http or https)" }), start: Type.Optional(Type.Number({ description: "Character to start from (default 0)" })) }),
    async execute(_id: string, params: { url: string; start?: number }, signal?: AbortSignal) {
      let u: URL;
      try { u = new URL(String(params.url)); } catch { throw new Error(`not a web address: ${params.url}`); }
      const no = refuse(u);
      if (no) throw new Error(no);
      const r = await get(u.toString(), signal);
      if (!r.ok) throw new Error(`HTTP ${r.status} from ${u.hostname}`);
      const type = r.headers.get("content-type") || "";
      if (!/text|json|xml/.test(type)) throw new Error(`not a text page (${type || "unknown type"})`);
      if (Number(r.headers.get("content-length") || 0) > 5_000_000) throw new Error("the page is larger than 5 MB: not fetched");
      const reader = r.body?.getReader();                    // at most 3 MB is read, whatever the page's size
      const chunks: Uint8Array[] = [];
      let got = 0;
      while (reader && got < 3_000_000) {
        const { done, value } = await reader.read();
        if (done || !value) break;
        chunks.push(value);
        got += value.length;
      }
      try { await reader?.cancel(); } catch { /* the rest is not wanted */ }
      const raw = new TextDecoder("utf-8").decode(Buffer.concat(chunks)).slice(0, 3_000_000);
      const { title, body } = /html/.test(type) || /^\s*</.test(raw) ? text(raw) : { title: "", body: raw };
      const start = Math.max(0, Math.floor(Number(params.start) || 0));
      const piece = body.slice(start, start + PAGE);
      const more = body.length - (start + piece.length);
      return { content: [{ type: "text", text: `${title ? "Title: " + title + "\n" : ""}URL: ${r.url || u.toString()}\n\n${piece}${more > 0 ? `\n\n[${more} more characters: call web_fetch again with start=${start + piece.length}]` : ""}` }], details: {} };
    },
  });
}
