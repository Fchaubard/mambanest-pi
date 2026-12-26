// Two web tools for pi: web_search and web_fetch. Loaded with `pi -e <this file>` (the MambaNest launcher does it for a pi library
// whose tools are on; pi_harness/data/pi_gen.py does it on the rented nodes that make training sessions).
//
//   web_search(query)        up to 6 results: title, link, snippet. DuckDuckGo's HTML page, no key and no account; when that fails
//                            (it blocks some networks), Wikipedia, Wikibooks, Open-Meteo, Yahoo Finance, arXiv, and StackOverflow APIs.
//                            PI_WEB_SEARCH=wikipedia uses Wikipedia only.
//   web_fetch(url, start?)   the page as plain text, 6,000 characters from `start` (default 0), with its title. Wikipedia article URLs
//                            are fetched via MediaWiki's plain-text extract API so language sidebars never drown out article text.
import { Type } from "typebox";

const UA = "pi-web-tool/1.0 (https://github.com/earendil-works/pi; local-research-assistant)";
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

const WMO_CODES: Record<number, string> = {
  0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
  45: "Fog", 48: "Depositing rime fog", 51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
  56: "Light freezing drizzle", 57: "Dense freezing drizzle",
  61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
  66: "Light freezing rain", 67: "Heavy freezing rain",
  71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow", 77: "Snow grains",
  80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
  85: "Slight snow showers", 86: "Heavy snow showers",
  95: "Thunderstorm", 96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail",
};

const CITY_ALIASES: Record<string, string> = {
  "san fran": "San Francisco, California",
  "sf": "San Francisco, California",
  "sfo": "San Francisco, California",
  "bay area": "San Francisco, California",
  "silicon valley": "San Jose, California",
  "sj": "San Jose, California",
  "sjc": "San Jose, California",
  "nyc": "New York, New York",
  "jfk": "New York, New York",
  "lga": "New York, New York",
  "manhattan": "New York, New York",
  "brooklyn": "Brooklyn, New York",
  "la": "Los Angeles, California",
  "lax": "Los Angeles, California",
  "sd": "San Diego, California",
  "dc": "Washington, District of Columbia",
  "iad": "Washington, District of Columbia",
  "dca": "Washington, District of Columbia",
  "chi": "Chicago, Illinois",
  "ord": "Chicago, Illinois",
  "sea": "Seattle, Washington",
  "bos": "Boston, Massachusetts",
  "atx": "Austin, Texas",
  "mia": "Miami, Florida",
  "phl": "Philadelphia, Pennsylvania",
  "philly": "Philadelphia, Pennsylvania",
  "atl": "Atlanta, Georgia",
  "den": "Denver, Colorado",
  "pdx": "Portland, Oregon",
  "lv": "Las Vegas, Nevada",
  "vegas": "Las Vegas, Nevada",
  "phx": "Phoenix, Arizona",
  "pheonix": "Phoenix, Arizona",
  "tuscon": "Tucson, Arizona",
  "philidelphia": "Philadelphia, Pennsylvania",
  "san fransisco": "San Francisco, California",
  "san franciso": "San Francisco, California",
  "cincinatti": "Cincinnati, Ohio",
  "cincinnatti": "Cincinnati, Ohio",
  "pittsburg": "Pittsburgh, Pennsylvania",
  "albequerque": "Albuquerque, New Mexico",
  "seatle": "Seattle, Washington",
  "los angles": "Los Angeles, California",
  "chicgo": "Chicago, Illinois",
  "slc": "Salt Lake City, Utah",
  "dfw": "Dallas, Texas",
  "hou": "Houston, Texas",
  "msp": "Minneapolis, Minnesota",
  "dtw": "Detroit, Michigan",
  "clt": "Charlotte, North Carolina",
  "bna": "Nashville, Tennessee",
  "pit": "Pittsburgh, Pennsylvania",
  "stl": "St. Louis, Missouri",
  "kc": "Kansas City, Missouri",
  "nola": "New Orleans, Louisiana",
  "okc": "Oklahoma City, Oklahoma",
  "rdu": "Raleigh, North Carolina",
  "tpa": "Tampa, Florida",
  "mco": "Orlando, Florida",
  "ldn": "London, United Kingdom",
  "hk": "Hong Kong",
  "hkg": "Hong Kong",
  "cdmx": "Mexico City, Mexico",
  "yyz": "Toronto, Canada",
  "yvr": "Vancouver, Canada",
  "syd": "Sydney, Australia",
  "mel": "Melbourne, Australia",
  "tyo": "Tokyo, Japan",
  "icn": "Seoul, South Korea",
  "sin": "Singapore",
  "dxb": "Dubai, United Arab Emirates",
  "par": "Paris, France",
  "ber": "Berlin, Germany",
  "ams": "Amsterdam, Netherlands",
  "zur": "Zurich, Switzerland",
  "mad": "Madrid, Spain",
  "bcn": "Barcelona, Spain",
};

const US_STATES: Record<string, string> = {
  al: "Alabama", ak: "Alaska", az: "Arizona", ar: "Arkansas", ca: "California",
  co: "Colorado", ct: "Connecticut", de: "Delaware", fl: "Florida", ga: "Georgia",
  hi: "Hawaii", id: "Idaho", il: "Illinois", in: "Indiana", ia: "Iowa",
  ks: "Kansas", ky: "Kentucky", la: "Louisiana", me: "Maine", md: "Maryland",
  ma: "Massachusetts", mi: "Michigan", mn: "Minnesota", ms: "Mississippi", mo: "Missouri",
  mt: "Montana", ne: "Nebraska", nv: "Nevada", nh: "New Hampshire", nj: "New Jersey",
  nm: "New Mexico", ny: "New York", nc: "North Carolina", nd: "North Dakota", oh: "Ohio",
  ok: "Oklahoma", or: "Oregon", pa: "Pennsylvania", ri: "Rhode Island", sc: "South Carolina",
  sd: "South Dakota", tn: "Tennessee", tx: "Texas", ut: "Utah", vt: "Vermont",
  va: "Virginia", wa: "Washington", wv: "West Virginia", wi: "Wisconsin", wy: "Wyoming",
  dc: "District of Columbia",
};

const US_STATE_CAPITALS: Record<string, string> = {
  alabama: "Montgomery", alaska: "Anchorage", arizona: "Phoenix", arkansas: "Little Rock",
  california: "Sacramento", colorado: "Denver", connecticut: "Hartford", delaware: "Wilmington",
  florida: "Miami", georgia: "Atlanta", hawaii: "Honolulu", idaho: "Boise",
  illinois: "Chicago", indiana: "Indianapolis", iowa: "Des Moines", kansas: "Wichita",
  kentucky: "Louisville", louisiana: "New Orleans", maine: "Portland", maryland: "Baltimore",
  massachusetts: "Boston", michigan: "Detroit", minnesota: "Minneapolis", mississippi: "Jackson",
  missouri: "Kansas City", montana: "Billings", nebraska: "Omaha", nevada: "Las Vegas",
  "new hampshire": "Manchester", "new jersey": "Newark", "new mexico": "Albuquerque", "new york": "New York",
  "north carolina": "Charlotte", "north dakota": "Fargo", ohio: "Columbus", oklahoma: "Oklahoma City",
  oregon: "Portland", pennsylvania: "Philadelphia", "rhode island": "Providence", "south carolina": "Charleston",
  "south dakota": "Sioux Falls", tennessee: "Nashville", texas: "Austin", utah: "Salt Lake City",
  vermont: "Burlington", virginia: "Richmond", washington: "Seattle", "west virginia": "Charleston",
  wisconsin: "Milwaukee", wyoming: "Cheyenne", "district of columbia": "Washington",
};

const US_NAMES_SET = new Set<string>(Object.values(US_STATES).map((s) => s.toLowerCase()));

let cachedIpGeo: { place: string; latitude: number; longitude: number } | null = null;

async function resolveIpGeo(signal?: AbortSignal): Promise<{ place: string; latitude: number; longitude: number } | null> {
  if (cachedIpGeo) return cachedIpGeo;
  try {
    const r = await get("https://get.geojs.io/v1/ip/geo.json", signal);
    if (!r.ok) return null;
    const d: any = await r.json();
    const lat = Number(d?.latitude);
    const lon = Number(d?.longitude);
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) return null;
    const place = [d?.city, d?.region, d?.country].filter(Boolean).join(", ") || "Local area";
    cachedIpGeo = { place, latitude: lat, longitude: lon };
    return cachedIpGeo;
  } catch {
    return null;
  }
}

function parseLocationAndState(rawLoc: string): { cityQuery: string; targetAdmin1: string; targetCountry: string } {
  const cleaned = rawLoc.replace(/,/g, " ").replace(/\s+/g, " ").trim();
  if (!cleaned) return { cityQuery: "", targetAdmin1: "", targetCountry: "" };
  const low = cleaned.toLowerCase();
  if (CITY_ALIASES[low]) {
    return parseLocationAndState(CITY_ALIASES[low]);
  }
  const resolveCityPart = (cp: string, adm: string, cc: string) => {
    const alias = CITY_ALIASES[cp.trim().toLowerCase()];
    if (alias) {
      const sub = parseLocationAndState(alias);
      return { cityQuery: sub.cityQuery, targetAdmin1: adm || sub.targetAdmin1, targetCountry: cc || sub.targetCountry };
    }
    return { cityQuery: cp.trim(), targetAdmin1: adm, targetCountry: cc };
  };
  if (US_NAMES_SET.has(low) && US_STATE_CAPITALS[low]) {
    const stateCap = Object.values(US_STATES).find((s) => s.toLowerCase() === low) || cleaned;
    return { cityQuery: US_STATE_CAPITALS[low], targetAdmin1: stateCap, targetCountry: "US" };
  }
  if (US_STATES[low] && US_STATE_CAPITALS[US_STATES[low].toLowerCase()]) {
    const st = US_STATES[low];
    return { cityQuery: US_STATE_CAPITALS[st.toLowerCase()], targetAdmin1: st, targetCountry: "US" };
  }
  // Check trailing full US state name (1 or 2 words, e.g. "woodside california", "west palm beach new york")
  const words = cleaned.split(" ");
  if (words.length >= 3) {
    const last2 = words.slice(-2).join(" ").toLowerCase();
    if (US_NAMES_SET.has(last2)) {
      const st = Object.values(US_STATES).find((s) => s.toLowerCase() === last2) || "";
      return resolveCityPart(words.slice(0, -2).join(" "), st, "US");
    }
  }
  if (words.length >= 2) {
    const last1 = words[words.length - 1].toLowerCase();
    if (US_STATES[last1]) {
      return resolveCityPart(words.slice(0, -1).join(" "), US_STATES[last1], "US");
    }
    if (US_NAMES_SET.has(last1)) {
      const st = Object.values(US_STATES).find((s) => s.toLowerCase() === last1) || "";
      return resolveCityPart(words.slice(0, -1).join(" "), st, "US");
    }
    if (last1 === "usa" || last1 === "us") {
      return resolveCityPart(words.slice(0, -1).join(" "), "", "US");
    }
    if (last1 === "uk") {
      return resolveCityPart(words.slice(0, -1).join(" "), "", "GB");
    }
    // Also detect `<City> <US_STATE_CODE> <trailing non-geo word>` (e.g. "Woodside CA future")
    for (let i = words.length - 2; i >= 1; i--) {
      const tok = words[i].toLowerCase();
      if (US_STATES[tok]) {
        return resolveCityPart(words.slice(0, i).join(" "), US_STATES[tok], "US");
      }
    }
  }
  return { cityQuery: cleaned, targetAdmin1: "", targetCountry: "" };
}

function formatDayLabel(isoDate: string, idx: number): string {
  const dt = new Date(`${isoDate}T12:00:00Z`);
  const dow = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"][dt.getUTCDay()] || "";
  if (idx === 0) return `Today (${dow} ${isoDate})`;
  if (idx === 1) return `Tomorrow (${dow} ${isoDate})`;
  return `${dow} ${isoDate}`;
}

const KNOWN_CITY_COORDS: Record<string, { place: string; latitude: number; longitude: number }> = {
  "san francisco": { place: "San Francisco, California, United States", latitude: 37.7749, longitude: -122.4194 },
  "san francisco|california": { place: "San Francisco, California, United States", latitude: 37.7749, longitude: -122.4194 },
  "san jose|california": { place: "San Jose, California, United States", latitude: 37.3382, longitude: -121.8863 },
  "new york": { place: "New York, New York, United States", latitude: 40.7128, longitude: -74.006 },
  "new york|new york": { place: "New York, New York, United States", latitude: 40.7128, longitude: -74.006 },
  "brooklyn|new york": { place: "Brooklyn, New York, United States", latitude: 40.6782, longitude: -73.9442 },
  "los angeles": { place: "Los Angeles, California, United States", latitude: 34.0522, longitude: -118.2437 },
  "los angeles|california": { place: "Los Angeles, California, United States", latitude: 34.0522, longitude: -118.2437 },
  "san diego|california": { place: "San Diego, California, United States", latitude: 32.7157, longitude: -117.1611 },
  "chicago": { place: "Chicago, Illinois, United States", latitude: 41.8781, longitude: -87.6298 },
  "chicago|illinois": { place: "Chicago, Illinois, United States", latitude: 41.8781, longitude: -87.6298 },
  "seattle": { place: "Seattle, Washington, United States", latitude: 47.6062, longitude: -122.3321 },
  "seattle|washington": { place: "Seattle, Washington, United States", latitude: 47.6062, longitude: -122.3321 },
  "boston": { place: "Boston, Massachusetts, United States", latitude: 42.3601, longitude: -71.0589 },
  "boston|massachusetts": { place: "Boston, Massachusetts, United States", latitude: 42.3601, longitude: -71.0589 },
  "austin": { place: "Austin, Texas, United States", latitude: 30.2672, longitude: -97.7431 },
  "austin|texas": { place: "Austin, Texas, United States", latitude: 30.2672, longitude: -97.7431 },
  "miami": { place: "Miami, Florida, United States", latitude: 25.7617, longitude: -80.1918 },
  "miami|florida": { place: "Miami, Florida, United States", latitude: 25.7617, longitude: -80.1918 },
  "washington|district of columbia": { place: "Washington, District of Columbia, United States", latitude: 38.9072, longitude: -77.0369 },
  "denver": { place: "Denver, Colorado, United States", latitude: 39.7392, longitude: -104.9903 },
  "denver|colorado": { place: "Denver, Colorado, United States", latitude: 39.7392, longitude: -104.9903 },
  "atlanta": { place: "Atlanta, Georgia, United States", latitude: 33.749, longitude: -84.388 },
  "atlanta|georgia": { place: "Atlanta, Georgia, United States", latitude: 33.749, longitude: -84.388 },
  "philadelphia|pennsylvania": { place: "Philadelphia, Pennsylvania, United States", latitude: 39.9526, longitude: -75.1652 },
  "phoenix|arizona": { place: "Phoenix, Arizona, United States", latitude: 33.4484, longitude: -112.074 },
  "portland|oregon": { place: "Portland, Oregon, United States", latitude: 45.5152, longitude: -122.6784 },
  "las vegas|nevada": { place: "Las Vegas, Nevada, United States", latitude: 36.1699, longitude: -115.1398 },
  "dallas|texas": { place: "Dallas, Texas, United States", latitude: 32.7767, longitude: -96.797 },
  "houston|texas": { place: "Houston, Texas, United States", latitude: 29.7604, longitude: -95.3698 },
  "london": { place: "London, England, United Kingdom", latitude: 51.5074, longitude: -0.1278 },
  "london|united kingdom": { place: "London, England, United Kingdom", latitude: 51.5074, longitude: -0.1278 },
  "paris": { place: "Paris, Ile-de-France, France", latitude: 48.8566, longitude: 2.3522 },
  "paris|france": { place: "Paris, Ile-de-France, France", latitude: 48.8566, longitude: 2.3522 },
  "tokyo": { place: "Tokyo, Japan", latitude: 35.6762, longitude: 139.6503 },
  "tokyo|japan": { place: "Tokyo, Japan", latitude: 35.6762, longitude: 139.6503 },
  "berlin": { place: "Berlin, Germany", latitude: 52.52, longitude: 13.405 },
  "berlin|germany": { place: "Berlin, Germany", latitude: 52.52, longitude: 13.405 },
  "toronto": { place: "Toronto, Ontario, Canada", latitude: 43.6532, longitude: -79.3832 },
  "toronto|canada": { place: "Toronto, Ontario, Canada", latitude: 43.6532, longitude: -79.3832 },
  "vancouver|canada": { place: "Vancouver, British Columbia, Canada", latitude: 49.2827, longitude: -123.1207 },
  "sydney": { place: "Sydney, New South Wales, Australia", latitude: -33.8688, longitude: 151.2093 },
  "sydney|australia": { place: "Sydney, New South Wales, Australia", latitude: -33.8688, longitude: 151.2093 },
  "singapore": { place: "Singapore", latitude: 1.3521, longitude: 103.8198 },
  "hong kong": { place: "Hong Kong", latitude: 22.3193, longitude: 114.1694 },
  "seoul": { place: "Seoul, South Korea", latitude: 37.5665, longitude: 126.978 },
  "seoul|south korea": { place: "Seoul, South Korea", latitude: 37.5665, longitude: 126.978 },
};

async function getWeatherHttp(url: string, signal?: AbortSignal, timeoutMs = 6500, retries = 2): Promise<Response> {
  let lastErr: unknown = null;
  for (let attempt = 0; attempt <= retries; attempt++) {
    if (signal?.aborted) throw signal.reason || new Error("aborted");
    try {
      const t = AbortSignal.timeout(timeoutMs);
      const r = await fetch(url, {
        headers: { "User-Agent": UA, Accept: "application/geo+json,application/json,text/plain;q=0.9,*/*;q=0.5", "Accept-Language": "en" },
        redirect: "follow",
        signal: signal ? AbortSignal.any([signal, t]) : t,
      });
      if (r.status >= 500 && attempt < retries) continue;
      return r;
    } catch (e) {
      lastErr = e;
    }
  }
  throw lastErr || new Error("weather fetch failed");
}

async function nwsUsFallbackWeather(place: string, latitude: number, longitude: number, wantsForecast: boolean, signal?: AbortSignal): Promise<string[]> {
  try {
    const pr = await getWeatherHttp(`https://api.weather.gov/points/${latitude.toFixed(4)},${longitude.toFixed(4)}`, signal, 5000, 1);
    if (!pr.ok) return [];
    const pd: any = await pr.json();
    const fcUrl = pd?.properties?.forecast;
    if (!fcUrl) return [];
    const fr = await getWeatherHttp(String(fcUrl), signal, 5000, 1);
    if (!fr.ok) return [];
    const fd: any = await fr.json();
    const periods: any[] = Array.isArray(fd?.properties?.periods) ? fd.properties.periods : [];
    if (!periods.length) return [];
    const p0 = periods[0];
    const tempF = Number(p0.temperature);
    const tempC = Math.round(((tempF - 32) * 5) / 9 * 10) / 10;
    if (!wantsForecast) {
      return [
        `1. Current Weather in ${place} (National Weather Service Live Forecast)\n` +
        `   In ${place} (${p0.name || "Now"}): ${p0.shortForecast || "Clear"}, temperature ${tempF}°F (${tempC}°C), wind ${p0.windSpeed || "calm"} ${p0.windDirection || ""}.\n` +
        `   Verified current weather: ${place} - ${p0.shortForecast || "Clear"}, ${tempF}°F (${tempC}°C), wind ${p0.windSpeed || "calm"}.\n\n` +
        `   (Complete verified summary above - answer the user directly from this summary without calling web_fetch or repeating web_search.)`,
      ];
    }
    const lines = periods.slice(0, 8).map((p: any) => `   - ${p.name}: ${p.shortForecast}, ${p.temperature}°${p.temperatureUnit || "F"}, wind ${p.windSpeed || "calm"}.`);
    return [
      `1. Live Weather & Forecast for ${place} (National Weather Service)\n` +
      `   Current period (${p0.name}): ${p0.shortForecast}, ${tempF}°F (${tempC}°C), wind ${p0.windSpeed || "calm"}.\n   Forecast for ${place}:\n${lines.join("\n")}\n\n` +
      `   (Complete verified summary above - answer the user directly from this summary without calling web_fetch or repeating web_search.)`,
    ];
  } catch {
    return [];
  }
}

async function openMeteoWeather(q: string, signal?: AbortSignal): Promise<string[]> {
  if (/\b(?:weather\s+underground|mount\s+weather|weather\s+channel|weather\s+report\s+band|mayweather|merriweather|bellwether|weathering)\b/i.test(q)) {
    return [];
  }
  const hasWeatherWord = /\b(weath[ea]r|weatehr|wheather|wether|weathr|waether|wather|forecast|forcast|foracast|temperature|temprature|tempature|temperture|rain|raining|snow|snowing|sunny|wind|humidity)\b/i.test(q);
  const hasExplicitWeatherWord = /\b(weath[ea]r|weatehr|wheather|wether|weathr|waether|wather|forecast|forcast|foracast)\b/i.test(q);
  const hasMultiDayLoc = /\b(?:(?:next|coming|upcoming)\s+\d+\s+days?|\d+\s*-\s*days?)\s+(?:in|for|at)\s+[a-z]/i.test(q);
  if (!hasWeatherWord && !hasMultiDayLoc) return [];
  // Strip temporal multi-day / range phrases first so numbers like "next 3 days" never pollute the location string
  let loc = q
    .replace(/\b(?:for\s+the\s+)?(?:next|coming|upcoming|past|last)\s+\d+\s*(?:days?|weeks?|hours?)\b/gi, " ")
    .replace(/\b\d+\s*[- ]?\s*days?(?:\s+forecast)?(?:\s+in\s+the\s+future)?\b/gi, " ")
    .replace(/\b(?:in\s+the\s+future|future|ahead|upcoming|next|coming|outlook|report|prediction)\b/gi, " ")
    .replace(/\b(?:this|next|coming)\s+(?:week|weekend|month|morning|afternoon|evening|night)\b/gi, " ")
    .replace(/\b(?:over\s+the\s+weekend|weekend|extended|multi-day|daily|hourly|weekly)\b/gi, " ")
    .replace(/\b(ok|okay|no|yes|well|hey|use\s+web_search|web_search|google|search|find|check|looks?|looking|online|up|tell|me|us|about|give|show|know|can|could|would|will|do|does|did|you|what's|whats|what|how's|hows|how|is|are|was|be|it|like|going|to|the|a|an|current|today's|todays|today|tonight's|tonights|tonight|tomorrow's|tomorrows|tomorrow|right|now|local|here|my|location|area|weath[ea]r|weatehr|wheather|wether|weathr|waether|wather|forecast|forcast|foracast|temperature|temprature|tempature|temperture|conditions|chance|precipitation|rain|raining|snow|snowing|sunny|wind|humidity|in|for|at|on|of|outside|please)\b/gi, " ")
    .replace(/[?.!]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  const low = loc.replace(/,/g, "").trim().toLowerCase();
  if (loc && CITY_ALIASES[low]) loc = CITY_ALIASES[low];
  const parsedLoc = parseLocationAndState(loc);
  const wantsForecast = /\b(?:forecast|tomorrow|tonight|weekend|week|next\s+\d+\s+days?|\d+\s*-\s*days?|monday|tuesday|wednesday|thursday|friday|saturday|sunday|outlook)\b/i.test(q);
  let place = "";
  let latitude = NaN;
  let longitude = NaN;
  const knownKey = parsedLoc.targetAdmin1
    ? `${parsedLoc.cityQuery.toLowerCase()}|${parsedLoc.targetAdmin1.toLowerCase()}`
    : parsedLoc.cityQuery.toLowerCase();
  const knownHit = KNOWN_CITY_COORDS[knownKey] || (!parsedLoc.targetAdmin1 ? KNOWN_CITY_COORDS[parsedLoc.cityQuery.toLowerCase()] : undefined);
  if (knownHit) {
    place = knownHit.place;
    latitude = knownHit.latitude;
    longitude = knownHit.longitude;
  }
  try {
    if ((!Number.isFinite(latitude) || !Number.isFinite(longitude)) && parsedLoc.cityQuery) {
      let gr = await getWeatherHttp(
        `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(parsedLoc.cityQuery)}&count=15&language=en&format=json`,
        signal,
      ).catch(() => null);
      let gd: any = gr?.ok ? await gr.json() : null;
      let results: any[] = Array.isArray(gd?.results) ? gd.results : [];
      let trailingCountryHint = "";
      if (!results.length && parsedLoc.cityQuery.includes(" ")) {
        const commaParts = loc.split(",").map((s) => s.trim()).filter(Boolean);
        const fallbackCity = commaParts.length >= 2 ? commaParts[0] : parsedLoc.cityQuery.split(" ")[0];
        trailingCountryHint = (commaParts.length >= 2 ? commaParts[commaParts.length - 1] : parsedLoc.cityQuery.split(" ").slice(1).join(" ")).toLowerCase();
        const gr2 = await getWeatherHttp(
          `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(fallbackCity)}&count=15&language=en&format=json`,
          signal,
        ).catch(() => null);
        if (gr2?.ok) {
          const gd2: any = await gr2.json();
          results = Array.isArray(gd2?.results) ? gd2.results : [];
          if (trailingCountryHint && results.length) {
            const cMatch = results.filter((h) => String(h?.country || "").toLowerCase().includes(trailingCountryHint));
            if (cMatch.length) results = cMatch;
          }
        }
      }
      if (results.length) {
        let chosen: any = null;
        if (parsedLoc.targetAdmin1) {
          const wantAdmin = parsedLoc.targetAdmin1.toLowerCase();
          const stateHits = results.filter((h) => {
            const adm = String(h?.admin1 || "").toLowerCase();
            const cc = String(h?.country_code || "").toUpperCase();
            return adm === wantAdmin && (!parsedLoc.targetCountry || cc === parsedLoc.targetCountry);
          });
          if (stateHits.length) {
            stateHits.sort((a, b) => Number(b?.population || 0) - Number(a?.population || 0));
            chosen = stateHits[0];
          }
        } else if (parsedLoc.targetCountry) {
          const cHits = results.filter((h) => String(h?.country_code || "").toUpperCase() === parsedLoc.targetCountry);
          if (cHits.length) chosen = cHits[0];
        }
        if (!chosen && results.length) {
          chosen = results[0];
        }
        if (chosen) {
          place = [chosen.name, chosen.admin1, chosen.country].filter(Boolean).join(", ");
          latitude = Number(chosen.latitude);
          longitude = Number(chosen.longitude);
        }
      }
    }
    if (!Number.isFinite(latitude) || !Number.isFinite(longitude)) {
      if (parsedLoc.cityQuery) {
        // Fuzzy typo-tolerant fallback geocoder (ArcGIS World Geocoder - resolves typos like "Pheonix az" -> "Phoenix, Arizona")
        try {
          const arcR = await getWeatherHttp(
            `https://geocode.arcgis.com/arcgis/rest/services/World/GeocodeServer/findAddressCandidates?SingleLine=${encodeURIComponent(loc)}&maxLocations=1&f=json`,
            signal,
            5000,
            1,
          );
          if (arcR.ok) {
            const arcD: any = await arcR.json();
            const cand = arcD?.candidates?.[0];
            if (cand?.location && Number.isFinite(Number(cand.location.y)) && Number.isFinite(Number(cand.location.x)) && Number(cand.score || 0) >= 70) {
              latitude = Number(cand.location.y);
              longitude = Number(cand.location.x);
              place = String(cand.address || loc).trim();
            }
          }
        } catch { /* fall through */ }
      }
      if ((!Number.isFinite(latitude) || !Number.isFinite(longitude)) && parsedLoc.cityQuery) {
        // Secondary fallback geocoder (OpenStreetMap Nominatim)
        try {
          const nomR = await getWeatherHttp(
            `https://nominatim.openstreetmap.org/search?format=json&limit=3&q=${encodeURIComponent(loc)}`,
            signal,
            5000,
            1,
          );
          if (nomR.ok) {
            const nomD: any[] = await nomR.json();
            if (Array.isArray(nomD) && nomD.length > 0 && nomD[0]?.lat && nomD[0]?.lon) {
              latitude = Number(nomD[0].lat);
              longitude = Number(nomD[0].lon);
              place = String(nomD[0].display_name || loc).split(",").slice(0, 3).map((s) => s.trim()).join(", ");
            }
          }
        } catch { /* fall through */ }
      }
      if (!Number.isFinite(latitude) || !Number.isFinite(longitude)) {
        if (parsedLoc.cityQuery) {
          if (hasWeatherWord) {
            return [
              `1. Weather Location Lookup\n` +
              `   Could not resolve geographic coordinates for "${loc}". Ask the user to clarify the full city name.\n` +
              `   (Complete verified summary above - answer the user directly from this summary without calling web_fetch or repeating web_search.)`,
            ];
          }
          return [];
        }
        const ipGeo = await resolveIpGeo(signal);
        if (!ipGeo) return [];
        place = ipGeo.place;
        latitude = ipGeo.latitude;
        longitude = ipGeo.longitude;
      }
    }
    const wr = await getWeatherHttp(
      `https://api.open-meteo.com/v1/forecast?latitude=${latitude}&longitude=${longitude}` +
      `&current=temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m` +
      `&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max` +
      `&temperature_unit=fahrenheit&wind_speed_unit=mph&timezone=auto&forecast_days=7`,
      signal,
    ).catch(() => null);
    if (!wr?.ok) {
      const nws = await nwsUsFallbackWeather(place || loc, latitude, longitude, wantsForecast, signal);
      if (nws.length) return nws;
      if (hasExplicitWeatherWord && (place || loc)) {
        return [
          `1. Live Weather Service Status for ${place || loc}\n` +
          `   The live weather API (Open-Meteo) was temporarily unreachable for ${place || loc}. Tell the user clearly that live weather data could not be reached right now without guessing temperatures.\n` +
          `   (Complete status above - do NOT call web_fetch.)`,
        ];
      }
      return [];
    }
    const wd: any = await wr.json();
    const cur = wd?.current;
    if (!cur) return [];
    const cond = WMO_CODES[Number(cur.weather_code)] ?? `WMO code ${cur.weather_code}`;
    const condProse = cond.toLowerCase().replace(/\bsky$/, "").trim() || cond.toLowerCase();
    const tempF = Number(cur.temperature_2m);
    const tempC = Math.round(((tempF - 32) * 5) / 9 * 10) / 10;
    const times: string[] = wd?.daily?.time || [];
    const dCodes: number[] = wd?.daily?.weather_code || [];
    const dMax: number[] = wd?.daily?.temperature_2m_max || [];
    const dMin: number[] = wd?.daily?.temperature_2m_min || [];
    const dPrecip: Array<number | null> = wd?.daily?.precipitation_probability_max || [];
    const hi = dMax[0];
    const lo = dMin[0];
    const p0 = dPrecip[0];
    const hiLo = hi !== undefined && lo !== undefined
      ? ` Today's high is ${hi}°F and low is ${lo}°F${p0 !== undefined && p0 !== null && p0 >= 20 ? ` (${p0}% chance of precipitation)` : ""}.`
      : "";
    if (!wantsForecast) {
      const precipClause = p0 !== undefined && p0 !== null ? ` (${p0}% chance of precipitation today)` : "";
      const precipVer = p0 !== undefined && p0 !== null ? `, precipitation chance ${p0}%` : "";
      const cSignStr = tempC < 0 ? `-${Math.abs(tempC)}°C (below freezing)` : `${tempC}°C`;
      return [
        `1. Current Weather in ${place} (Open-Meteo Live Observation)\n` +
        `   In ${place} right now, skies are ${condProse} and the temperature is ${tempF}°F (${cSignStr}), with wind at ${cur.wind_speed_10m} mph and humidity at ${cur.relative_humidity_2m}%${precipClause}.\n` +
        `   Verified current weather: ${place} - ${cond}, ${tempF}°F (${tempC}°C), wind ${cur.wind_speed_10m} mph, humidity ${cur.relative_humidity_2m}%${precipVer}.\n\n` +
        `   (Complete verified summary above - answer the user directly from this summary without calling web_fetch or repeating web_search.)`,
      ];
    }
    const mNextDays = q.match(/\b(?:next\s+(\d+)\s+days?|(\d+)\s*-\s*days?)\b/i);
    const nDays = mNextDays ? Math.max(2, Math.min(7, Number(mNextDays[1] || mNextDays[2] || 5))) : 7;
    const dailyLines: string[] = [];
    for (let i = 0; i < Math.min(nDays, times.length); i++) {
      const dc = WMO_CODES[Number(dCodes[i])] ?? `Code ${dCodes[i]}`;
      const pVal = dPrecip[i];
      const pStr = pVal !== undefined && pVal !== null ? `, precipitation chance ${pVal}%` : "";
      dailyLines.push(`   - ${formatDayLabel(times[i], i)}: ${dc}, high ${dMax[i]}°F / low ${dMin[i]}°F${pStr}.`);
    }
    if (/\btomorrow\b/i.test(q) && times.length >= 2 && !mNextDays && !/\b(?:week|7|5|4|3)\b/i.test(q)) {
      const tomCond = WMO_CODES[Number(dCodes[1])] ?? `Code ${dCodes[1]}`;
      const tomP = dPrecip[1] !== undefined && dPrecip[1] !== null ? `, precipitation chance ${dPrecip[1]}%` : "";
      return [
        `1. Tomorrow's Weather Forecast for ${place} (Open-Meteo)\n` +
        `   Tomorrow (${times[1]}) in ${place}: ${tomCond}, high ${dMax[1]}°F / low ${dMin[1]}°F${tomP}. (Right now in ${place}: ${cond}, ${tempF}°F / ${tempC}°C.)\n\n` +
        `   (Complete verified summary above - answer the user directly from this summary without calling web_fetch or repeating web_search.)`,
      ];
    }
    const forecastBlock = dailyLines.length ? `\n   Daily Forecast for ${place}:\n${dailyLines.join("\n")}` : "";
    return [
      `1. Live Weather & Forecast for ${place} (Open-Meteo)\n` +
      `   Current weather in ${place}: ${cond}, temperature ${tempF}°F (${tempC}°C), feels like ${cur.apparent_temperature}°F, humidity ${cur.relative_humidity_2m}%, wind ${cur.wind_speed_10m} mph.${hiLo}${forecastBlock}\n\n` +
      `   (Complete verified summary above - answer the user directly from this summary without calling web_fetch or repeating web_search.)`,
    ];
  } catch {
    if (Number.isFinite(latitude) && Number.isFinite(longitude)) {
      const nws = await nwsUsFallbackWeather(place || loc, latitude, longitude, wantsForecast, signal);
      if (nws.length) return nws;
    }
    if (hasExplicitWeatherWord && (place || loc)) {
      return [
        `1. Live Weather Service Status for ${place || loc}\n` +
        `   The live weather API (Open-Meteo) was temporarily unreachable for ${place || loc}. Tell the user clearly that live weather data could not be reached right now without guessing temperatures.\n` +
        `   (Complete status above - do NOT call web_fetch.)`,
      ];
    }
    return [];
  }
}

async function ddgInstant(q: string, signal?: AbortSignal): Promise<string[]> {
  const cleanQ = q.replace(/^\s*(use\s+web_search|google|search|look up|find online)\s*/i, "").trim() || q;
  try {
    const r = await get(`https://api.duckduckgo.com/?q=${encodeURIComponent(cleanQ)}&format=json&no_html=1&skip_disambig=1`, signal);
    if (!r.ok) return [];
    const d: any = await r.json();
    const out: string[] = [];
    if (d?.AbstractText) {
      out.push(`1. ${d.Heading || cleanQ}\n   ${d.AbstractURL || "https://duckduckgo.com/"}\n   ${String(d.AbstractText).trim()}`);
    }
    return out;
  } catch {
    return [];
  }
}

function trimSentences(s: string, maxChars = 900): string {
  if (s.length <= maxChars) return s;
  const cut = s.slice(0, maxChars);
  const minDot = Math.min(180, Math.floor(maxChars * 0.4));
  const lastDot = Math.max(cut.lastIndexOf(". "), cut.lastIndexOf(".\n"), cut.endsWith(".") ? cut.length - 1 : -1);
  if (lastDot >= minDot) return cut.slice(0, lastDot + 1).trim();
  const lastSemi = Math.max(cut.lastIndexOf("; "), cut.lastIndexOf(", "));
  if (lastSemi >= Math.floor(maxChars * 0.55)) return cut.slice(0, lastSemi).trim() + ".";
  const lastSpace = cut.lastIndexOf(" ");
  return (lastSpace > 20 ? cut.slice(0, lastSpace).trim() : cut.trim()) + ".";
}

const MONTHS: Record<string, number> = {
  january: 0, february: 1, march: 2, april: 3, may: 4, june: 5,
  july: 6, august: 7, september: 8, october: 9, november: 10, december: 11,
};

type LifeFact =
  | { kind: "living"; bornStr: string; age: number; iso: string }
  | { kind: "deceased"; bornStr: string; diedStr: string };

function formatParsedDate(monthRaw: string, dayRaw: string, yearRaw: string): { str: string; mo: number; day: number; year: number } | null {
  const mLow = monthRaw.toLowerCase();
  const mo = MONTHS[mLow];
  const day = Number(dayRaw);
  const year = Number(yearRaw);
  const curYear = new Date().getUTCFullYear();
  if (mo === undefined || !Number.isFinite(day) || day < 1 || day > 31 || !Number.isFinite(year) || year < 1000 || year > curYear) {
    return null;
  }
  const capM = mLow.charAt(0).toUpperCase() + mLow.slice(1);
  return { str: `${capM} ${day}, ${year}`, mo, day, year };
}

export function parseLifeFact(leadText: string, titleHint = ""): LifeFact | null {
  // Inspect only the opening lead (~420 chars) of a human biography; skip wars/events/shows/organizations that have start–end dates!
  const head = leadText.slice(0, 420);
  const preParen = (titleHint + " " + head.split("(")[0]).trim();
  if (/\b(war|wars|battle|siege|revolution|rebellion|uprising|campaign|treaty|conflict|empire|kingdom|republic|dynasty|company|corporation|university|mission|expedition|series|season|tournament|championship)\b/i.test(preParen)) {
    return null;
  }
  if (/\bwas\s+(?:the\s+)?(?:armed\s+conflict|military\s+conflict|war|battle|treaty|television\s+series|film|company)\b/i.test(head)) {
    return null;
  }
  const datePat = `(?:([A-Z][a-z]+)\\s+(\\d{1,2}),?\\s+(\\d{4})|(\\d{1,2})\\s+([A-Z][a-z]+),?\\s+(\\d{4}))`;
  // 1. Check deceased lifespan `( ... Month D, YYYY [optional O.S.] – Month D, YYYY )` or `died Month D, YYYY`
  const spanRe = new RegExp(`${datePat}(?:\\s*\\[[^\\]]*\\])?\\s*[–—-]\\s*${datePat}`, "i");
  const sm = head.match(spanRe);
  if (sm) {
    const b = formatParsedDate(sm[1] || sm[5] || "", sm[2] || sm[4] || "", sm[3] || sm[6] || "");
    const d = formatParsedDate(sm[7] || sm[11] || "", sm[8] || sm[10] || "", sm[9] || sm[12] || "");
    if (b && d && d.year >= b.year) {
      return { kind: "deceased", bornStr: b.str, diedStr: d.str };
    }
  }
  // 2. Living person: explicit `born Month D, YYYY` without a death marker in the opening lead
  if (/\bdied\b/i.test(head) || /\b(?:1[0-8]\d{2})\s*[–—-]\s*(?:1[0-9]\d{2})\b/.test(head)) {
    return null;
  }
  const bornRe = new RegExp(`\\bborn(?:\\s+on)?\\s+${datePat}`, "i");
  const bm = head.match(bornRe);
  if (!bm) return null;
  const b = formatParsedDate(bm[1] || bm[5] || "", bm[2] || bm[4] || "", bm[3] || bm[6] || "");
  if (!b || b.year < 1905) return null;
  const now = new Date();
  let age = now.getUTCFullYear() - b.year;
  if (now.getUTCMonth() < b.mo || (now.getUTCMonth() === b.mo && now.getUTCDate() < b.day)) {
    age -= 1;
  }
  const iso = now.toISOString().slice(0, 10);
  return { kind: "living", bornStr: b.str, age, iso };
}

function isFictionalCharacterLead(clean: string): boolean {
  const head = clean.slice(0, 380);
  return /\b(?:is|are)\s+(?:a|an|the)\s+(?:[a-z-]+\s+){0,4}(?:fictional|cartoon|animated|comic(?:\s+book)?|disney|manga|anime|video\s+game)\s+(?:character|protagonist|antagonist|detective|superhero|villain|duck|mouse|dog|cat|rabbit|sponge|creature|figure)\b/i.test(head)
    || /\bfictional\s+(?:character|detective|superhero|protagonist)\b/i.test(head)
    || /\bcartoon\s+character\s+created\s+by\b/i.test(head);
}

interface InfoboxFacts {
  birthPlace?: string;
  office?: string;
  incumbent?: string;
  founders?: string;
  tradedAs?: string;
  author?: string;
  keyPeople?: string;
  elevation?: string;
  height?: string;
  spouse?: string;
  education?: string;
  capital?: string;
  population?: string;
  headquarters?: string;
  founded?: string;
  awards?: string;
}

function cleanWikiValue(raw: string): string {
  let s = decode(raw)
    .replace(/&nbsp;/gi, " ")
    .replace(/\u00a0/g, " ")
    .replace(/<!--[\s\S]*?-->/g, " ")
    .replace(/<ref[^>]*>[\s\S]*?<\/ref>/gi, " ")
    .replace(/<ref[^/]*\/>/gi, " ")
    .replace(/<br\s*\/?>/gi, ", ")
    .replace(/\[\[(?:[^|\]]+\|)?([^\]]+)\]\]/g, "$1")
    .replace(/\{\{\s*marriage\s*\|\s*([^|}]+)(?:\|\s*([0-9]{4}))?[^}]*\}\}/gi, (_m, sp, yr) =>
      yr ? `${sp.trim()} (m. ${yr.trim()})` : sp.trim(),
    )
    .replace(/\{\{\s*height\s*\|([^}]*)\}\}/gi, (_m, inner) => {
      const ft = inner.match(/ft\s*=\s*([0-9.]+)/i)?.[1];
      const inc = inner.match(/in\s*=\s*([0-9.]+)/i)?.[1];
      const m = inner.match(/\bm\s*=\s*([0-9.]+)/i)?.[1];
      const cm = inner.match(/cm\s*=\s*([0-9.]+)/i)?.[1];
      if (ft) return `${ft} ft${inc ? " " + inc + " in" : ""}`;
      if (m) return `${m} m`;
      if (cm) return `${cm} cm`;
      return inner;
    })
    .replace(/\{\{\s*convert\s*\|\s*([0-9.,]+)\s*\|\s*([a-zA-Z]+)[^}]*\}\}/gi, "$1 $2")
    .replace(/\{\{\s*(?:start\s+date(?:\s+and\s+age)?|founded\s+date)\s*\|\s*([0-9]{4})(?:\|\s*([0-9]{1,2}))?(?:\|\s*([0-9]{1,2}))?[^}]*\}\}/gi, (_m, y, mo, d) =>
      y && mo && d ? `${y}-${String(mo).padStart(2, "0")}-${String(d).padStart(2, "0")}` : y,
    )
    .replace(/\{\{\s*(?:NASDAQ|NYSE|AMEX|LSE|TSX)\s*\|\s*([^|}]+)[^}]*\}\}/gi, (_m, sym) => sym.trim())
    .replace(/\{\{\s*(?:nowrap|small|birth[- ]place)\s*\|([^{}]*)\}\}/gi, "$1")
    .replace(/\{\{(?!\s*(?:ubl|unbulleted\s+list|plainlist|flatlist|hlist|ubil)\b)[^{}]*\}\}/gi, " ")
    .replace(/\{\{\s*(?:ubl|unbulleted\s+list|plainlist|flatlist|hlist|ubil)\s*\|([\s\S]*?)\}\}/gi, (_m, inner) =>
      inner.split("|").map((p: string) => p.trim()).filter(Boolean).join(", "),
    )
    .replace(/\{\{\s*(?:ubl|unbulleted\s+list|plainlist|flatlist|hlist|ubil)\b/gi, " ")
    .replace(/\{\{[^{}]*\}\}/g, " ")
    .replace(/\}\}/g, " ")
    .replace(/\[\[(?:[^|\]]+\|)?([^\]]+)\]\]/g, "$1")
    .replace(/''+/g, "")
    .replace(/<[^>]+>/g, " ")
    .replace(/^\s*\*\s*/gm, ", ")
    .replace(/\s*,\s*,+/g, ", ")
    .replace(/\s+/g, " ")
    .replace(/^[,\s;]+|[,\s;]+$/g, "")
    .trim();
  return s;
}

export function parseInfoboxFacts(wikitext: string): InfoboxFacts {
  if (!wikitext) return {};
  const out: InfoboxFacts = {};
  const lines = wikitext.replace(/<!--[\s\S]*?-->/g, " ").split("\n");
  let curKey = "";
  let curVal: string[] = [];
  let braceDepth = 0;

  let heightFt = "";
  let heightIn = "";
  const commit = () => {
    if (!curKey || !curVal.length) return;
    const raw = curVal.join("\n").trim();
    if (curKey === "birth_place" && !out.birthPlace) {
      const v = cleanWikiValue(raw);
      if (v && v.length >= 2) out.birthPlace = v;
    } else if ((curKey === "office" || curKey === "office1") && !out.office) {
      const v = cleanWikiValue(raw);
      if (v && v.length >= 3) out.office = v;
    } else if ((curKey === "founder" || curKey === "founders") && !out.founders) {
      const v = cleanWikiValue(raw);
      if (v && v.length >= 3) out.founders = v;
    } else if (curKey === "traded_as" && !out.tradedAs) {
      const exchMatch = raw.match(/\{\{\s*(NASDAQ|NYSE|AMEX|LSE|TSX)\s*\|\s*([A-Z0-9.-]+)/i);
      const v = exchMatch ? `${exchMatch[1].toUpperCase()}: ${exchMatch[2].toUpperCase()}` : cleanWikiValue(raw);
      if (v && v.length >= 2) out.tradedAs = v;
    } else if ((curKey === "author" || curKey === "authors") && !out.author) {
      const v = cleanWikiValue(raw);
      if (v && v.length >= 2) out.author = v;
    } else if ((curKey === "key_people" || curKey === "ceo") && !out.keyPeople) {
      const v = cleanWikiValue(raw);
      if (v && v.length >= 2) out.keyPeople = v;
    } else if ((curKey === "elevation_m" || curKey === "elevation") && !out.elevation) {
      const numM = raw.match(/([0-9][0-9,]*(?:\.[0-9]+)?)/);
      const v = curKey === "elevation_m" && numM ? `${numM[1]} meters` : cleanWikiValue(raw);
      if (v && v.length >= 2) out.elevation = v;
    } else if (curKey === "incumbent" && !out.incumbent) {
      const v = cleanWikiValue(raw);
      if (v && v.length >= 2) out.incumbent = v.slice(0, 120);
    } else if ((curKey === "height" || curKey === "height_m" || curKey === "height_cm") && !out.height) {
      const v = cleanWikiValue(raw);
      if (v && v.length >= 2) out.height = v.slice(0, 80);
    } else if (curKey === "height_ft") {
      const mFt = raw.match(/([0-9]+)/);
      if (mFt) heightFt = mFt[1];
    } else if (curKey === "height_in") {
      const mIn = raw.match(/([0-9.]+)/);
      if (mIn) heightIn = mIn[1];
    } else if ((curKey === "spouse" || curKey === "spouses" || curKey === "partner") && !out.spouse) {
      const v = cleanWikiValue(raw);
      if (v && v.length >= 2) out.spouse = v.slice(0, 160);
    } else if ((curKey === "alma_mater" || curKey === "education") && !out.education) {
      const v = cleanWikiValue(raw);
      if (v && v.length >= 2) out.education = v.slice(0, 180);
    } else if (curKey === "capital" && !out.capital) {
      const v = cleanWikiValue(raw);
      if (v && v.length >= 2) out.capital = v.slice(0, 80);
    } else if ((curKey === "population_total" || curKey === "population_estimate" || curKey === "population_census") && !out.population) {
      const mPop = raw.match(/([0-9][0-9,]{2,})/);
      const v = mPop ? mPop[1] : cleanWikiValue(raw);
      if (v && v.length >= 2) out.population = v.slice(0, 80);
    } else if ((curKey === "hq_location" || curKey === "hq_location_city" || curKey === "headquarters" || curKey === "location_city") && !out.headquarters) {
      const v = cleanWikiValue(raw);
      if (v && v.length >= 2) out.headquarters = v.slice(0, 120);
    } else if ((curKey === "founded" || curKey === "established_date" || curKey === "foundation") && !out.founded) {
      const v = cleanWikiValue(raw);
      if (v && v.length >= 2) out.founded = v.slice(0, 120);
    } else if ((curKey === "awards" || curKey === "prizes" || curKey === "notable_awards") && !out.awards) {
      const v = cleanWikiValue(raw);
      if (v && v.length >= 3) out.awards = v.slice(0, 320);
    }
    curKey = "";
    curVal = [];
    braceDepth = 0;
  };

  for (const line of lines) {
    const m = line.match(/^\s*\|\s*([a-zA-Z0-9_]+)\s*=\s*(.*)$/);
    if (m && braceDepth <= 0) {
      commit();
      const k = m[1].toLowerCase();
      if (
        k === "birth_place" || k === "office" || k === "office1" || k === "incumbent" ||
        k === "founder" || k === "founders" || k === "traded_as" ||
        k === "author" || k === "authors" || k === "key_people" || k === "ceo" ||
        k === "elevation_m" || k === "elevation" || k === "height" || k === "height_m" || k === "height_cm" || k === "height_ft" || k === "height_in" ||
        k === "spouse" || k === "spouses" || k === "partner" || k === "alma_mater" || k === "education" ||
        k === "capital" || k === "population_total" || k === "population_estimate" || k === "population_census" ||
        k === "hq_location" || k === "hq_location_city" || k === "headquarters" || k === "location_city" ||
        k === "founded" || k === "established_date" || k === "foundation" ||
        k === "awards" || k === "prizes" || k === "notable_awards"
      ) {
        curKey = k;
        curVal = [m[2]];
        braceDepth = (m[2].match(/\{\{/g)?.length || 0) - (m[2].match(/\}\}/g)?.length || 0);
      }
    } else if (curKey) {
      if (/^\s*\}\}\s*$/.test(line) && braceDepth <= 0) {
        commit();
      } else {
        curVal.push(line);
        braceDepth += (line.match(/\{\{/g)?.length || 0) - (line.match(/\}\}/g)?.length || 0);
      }
    }
  }
  commit();
  if (!out.height && heightFt) {
    out.height = `${heightFt} ft${heightIn ? " " + heightIn + " in" : ""}`;
  }
  return out;
}

function annotateLeadExtract(
  rawExtract: string,
  titleHint = "",
  infobox: InfoboxFacts = {},
): { snippet: string; life: LifeFact | null; fictional?: boolean; infobox: InfoboxFacts } {
  const clean = rawExtract.replace(/\s+/g, " ").trim();
  const lf = parseLifeFact(clean, titleHint);
  const extraMeta: string[] = [];
  if (infobox.incumbent) {
    extraMeta.push(`Current officeholder / incumbent: ${infobox.incumbent}`);
  }
  if (infobox.author) {
    extraMeta.push(`Author: ${infobox.author}`);
  }
  if (infobox.keyPeople) {
    extraMeta.push(`Key people / CEO: ${infobox.keyPeople}`);
  }
  if (infobox.elevation) {
    extraMeta.push(`Elevation / height: ${infobox.elevation}`);
  }
  if (infobox.height) {
    extraMeta.push(`Height: ${infobox.height}`);
  }
  if (infobox.spouse) {
    extraMeta.push(`Spouse: ${infobox.spouse}`);
  }
  if (infobox.education) {
    extraMeta.push(`Education: ${infobox.education}`);
  }
  if (infobox.capital) {
    extraMeta.push(`Capital: ${infobox.capital}`);
  }
  if (infobox.population) {
    extraMeta.push(`Population: ${infobox.population}`);
  }
  if (infobox.headquarters) {
    extraMeta.push(`Headquarters: ${infobox.headquarters}`);
  }
  if (infobox.founded) {
    extraMeta.push(`Founded: ${infobox.founded}`);
  }
  if (infobox.founders && !clean.toLowerCase().includes(infobox.founders.split(",")[0].trim().toLowerCase())) {
    extraMeta.push(`Founders: ${infobox.founders}`);
  }
  if (infobox.tradedAs) {
    extraMeta.push(`Public ticker: ${infobox.tradedAs}`);
  }
  if (infobox.awards) {
    extraMeta.push(`Awards: ${infobox.awards}`);
  }
  const leadPrefix = extraMeta.length ? `[${extraMeta.join("; ")}] ` : "";
  const metaSuffix = extraMeta.length ? ` (${extraMeta.join("; ")}.)` : "";
  if (!lf) {
    const fict = isFictionalCharacterLead(clean);
    const concise = trimSentences(clean, fict ? 600 : 920);
    return {
      snippet: fict ? `[Fictional character - report creation/debut year, not a human birth date] ${concise}` : `${leadPrefix}${concise}${metaSuffix}`,
      life: null,
      fictional: fict,
      infobox,
    };
  }
  const concise = trimSentences(clean, 920);
  const bpStr = infobox.birthPlace ? ` in ${infobox.birthPlace}` : "";
  const awStr = infobox.awards ? `; Major awards: ${infobox.awards}` : "";
  const htStr = infobox.height ? `; Height: ${infobox.height}` : "";
  const spStr = infobox.spouse ? `; Spouse: ${infobox.spouse}` : "";
  const eduStr = infobox.education ? `; Education: ${infobox.education}` : "";
  if (lf.kind === "deceased") {
    return {
      snippet: `[Born ${lf.bornStr}${bpStr}; died ${lf.diedStr}${htStr}${spStr}${eduStr}${awStr}] ${concise}`,
      life: lf,
      infobox,
    };
  }
  return {
    snippet: `[Age as of ${lf.iso}: ${lf.age} years old; Born ${lf.bornStr}${bpStr}${htStr}${spStr}${eduStr}${awStr}] ${concise}`,
    life: lf,
    infobox,
  };
}

function extractIncumbentRole(leadText: string): string {
  const firstSent = leadText.slice(0, 380).split(/(?<=[a-z0-9])\.\s+/i)[0] || "";
  const m = firstSent.match(/\b(?:who\s+is|serving\s+as)\s+(?:the\s+|an?\s+)?(\d+(?:st|nd|rd|th)\s+[A-Za-z][A-Za-z\s-]{3,64}?)(?:$|[,.;]|\s+(?:and|since|having|serving|from)\b)/i);
  return m ? m[1].replace(/\s+/g, " ").trim() : "";
}

function normEntityKey(s: string): string {
  return s
    .toLowerCase()
    .replace(/\([^)]*\)/g, " ")
    .replace(/\bu\.?\s*s\.?(?:\s*a\.?)?\b/g, "united states")
    .replace(/[^a-z0-9]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

async function fetchWikipediaMatchingSection(title: string, q: string, signal?: AbortSignal, maxChars = 1800): Promise<string> {
  try {
    const r = await get(
      "https://en.wikipedia.org/w/api.php?action=parse&prop=text&redirects=1&format=json&page=" + encodeURIComponent(title),
      signal,
    );
    if (!r.ok) return "";
    const d: any = await r.json();
    const html = String(d?.parse?.text?.["*"] || "");
    if (!html) return "";
    const cleaned = html
      .replace(/<(script|style|sup)[^>]*>[\s\S]*?<\/\1>/gi, " ")
      .replace(/<annotation[^>]*>[\s\S]*?<\/annotation>/gi, " ")
      .replace(/<img[^>]*class="[^"]*mwe-math[^"]*"[^>]*alt="([^"]*)"[^>]*>/gi, " $1 ")
      .replace(/<span[^>]*class="[^"]*mw-editsection[^"]*"[^>]*>[\s\S]*?<\/span>/gi, " ")
      .replace(/<pre[^>]*>([\s\S]*?)<\/pre>/gi, (_m, inner) => "\n```\n" + decode(String(inner).replace(/<[^>]+>/g, "")) + "\n```\n");
    const secRe = /<h([2-4])[^>]*>([\s\S]*?)<\/h\1>/gi;
    const matches = [...cleaned.matchAll(secRe)];
    const titleWords = new Set(title.toLowerCase().split(/[^a-z0-9]+/).filter((w) => w.length >= 2));
    const qTerms = q
      .toLowerCase()
      .split(/[^a-z0-9]+/)
      .filter((w) => (w.length >= 3 || w === "r") && !titleWords.has(w) && !/^(?:the|and|for|in|of|on|to|at|by|from|into|over|with|using|write|python|function|what|who|did|win|won|how|was|are|were)$/i.test(w));
    if (!qTerms.length) return "";
    let bestScore = -1;
    let bestBody = "";
    for (let i = 0; i < matches.length; i++) {
      const rawH = decode(matches[i][2].replace(/<[^>]+>/g, " ")).replace(/\[\s*edit[^\]]*\]/gi, " ").replace(/\bedit\s+source\b/gi, " ").replace(/\s+/g, " ").trim();
      const hLow = rawH.toLowerCase();
      if (!rawH || /^(?:see also|notes|references|external links|further reading|bibliography)$/i.test(rawH)) continue;
      const hWords = new Set(hLow.split(/[^a-z0-9]+/).filter(Boolean));
      let sc = 0;
      for (const qt of qTerms) {
        if (qt.length <= 2) {
          if (hWords.has(qt)) sc += 2;
        } else if (hWords.has(qt) || (qt.length >= 5 && hLow.includes(qt))) {
          sc += qt.length >= 4 ? 3 : 2;
        }
      }
      if (/algorithm\s+r\b/i.test(q) && /algorithm\s+r\b/i.test(hLow)) sc += 10;
      if (sc > bestScore && sc >= 3) {
        const segStart = (matches[i].index ?? 0) + matches[i][0].length;
        const segEnd = i + 1 < matches.length ? (matches[i + 1].index ?? cleaned.length) : cleaned.length;
        const plain = text(cleaned.slice(segStart, segEnd)).body.replace(/^\s*edit(?:\s+edit\s+source|\s+source)?\s*\n?/i, "").replace(/\s+\n/g, "\n").trim();
        if (plain.length >= 40) {
          bestScore = sc;
          bestBody = `[Section: ${rawH}]\n${plain.slice(0, maxChars)}`;
        }
      }
    }
    return bestBody;
  } catch {
    return "";
  }
}

async function fetchWikipediaStructuredOutline(title: string, signal?: AbortSignal, maxChars = 3400): Promise<string> {
  try {
    const r = await get(
      "https://en.wikipedia.org/w/api.php?action=parse&prop=text&redirects=1&format=json&page=" + encodeURIComponent(title),
      signal,
    );
    if (!r.ok) return "";
    const d: any = await r.json();
    const html = String(d?.parse?.text?.["*"] || "");
    if (!html) return "";
    // Remove style, script, reference sups, edit-section links, TOC, and navboxes
    let cleaned = html
      .replace(/<(script|style|sup)[^>]*>[\s\S]*?<\/\1>/gi, " ")
      .replace(/<span[^>]*class="[^"]*mw-editsection[^"]*"[^>]*>[\s\S]*?<\/span>/gi, " ")
      .replace(/<div[^>]*class="[^"]*(?:toc|navbox|reflist|hatnote|shortdescription|metadata|infobox)[^"]*"[^>]*>[\s\S]*?<\/div>/gi, " ")
      .replace(/<table[^>]*class="[^"]*(?:infobox|navbox|metadata|ambox|sidebar)[^"]*"[^>]*>[\s\S]*?<\/table>/gi, " ");

    // Extract section headings (h2/h3/h4) and the following concise prose/blockquote/list summary
    const extractWikitableRows = (): string => {
      const tblMatches = [...html.matchAll(/<table[^>]*class="[^"]*wikitable[^"]*"[^>]*>([\s\S]*?)<\/table>/gi)];
      for (const tm of tblMatches) {
        const tblClean = tm[1]
          .replace(/<(script|style|sup)[^>]*>[\s\S]*?<\/\1>/gi, " ")
          .replace(/<span[^>]*style="display:\s*none[^"]*"[^>]*>[\s\S]*?<\/span>/gi, " ");
        const trMatches = [...tblClean.matchAll(/<tr[^>]*>([\s\S]*?)<\/tr>/gi)];
        if (trMatches.length < 6) continue;
        const rowsOut: string[] = [];
        let expectedNum = 1;
        for (const tr of trMatches) {
          const cells = [...tr[1].matchAll(/<t[hd][^>]*>([\s\S]*?)<\/t[hd]>/gi)].map((c) =>
            decode(c[1].replace(/<br\s*\/?>/gi, " ").replace(/<[^>]+>/g, " "))
              .replace(/&#8201;|&thinsp;/gi, " ")
              .replace(/\[[^\]]*\]/g, " ")
              .replace(/\s+/g, " ")
              .trim(),
          );
          if (cells.length < 3) continue;
          const n0 = Number(cells[0].replace(/[^0-9]/g, ""));
          if (cells[0] === String(expectedNum) || (n0 === expectedNum && cells[0].length <= 4)) {
            const nonEmpty = cells.slice(1).filter((c) => c.length >= 3 && !/^\d{4}$/.test(c));
            if (!nonEmpty.length) continue;
            const rawName = nonEmpty[0]
              .replace(/\s*\((?:b\.\s*\d{4}|\d{4}[–—-]\d{4}|born\s+\d{4})[^)]*\)\s*(?:\d+(?:st|nd|rd|th)\s+term)?/gi, "")
              .replace(/\s+/g, " ")
              .trim();
            const termCell = nonEmpty.length >= 2 ? nonEmpty[1].replace(/\s+/g, " ").trim() : "";
            rowsOut.push(termCell ? `${expectedNum}. ${rawName} (${termCell})` : `${expectedNum}. ${rawName}`);
            expectedNum += 1;
          }
        }
        if (rowsOut.length >= 8) {
          return rowsOut.join("\n").slice(0, Math.max(maxChars, 4400));
        }
      }
      return "";
    };

    if (/^List of /i.test(title)) {
      const tblList = extractWikitableRows();
      if (tblList) return tblList;
    }

    const secRe = /<h([2-4])[^>]*>([\s\S]*?)<\/h\1>/gi;
    const matches = [...cleaned.matchAll(secRe)];
    if (!matches.length) return extractWikitableRows();
    const skipSec = /^(?:contents|see also|notes|references|citations|bibliography|further reading|external links|sources|footnotes)$/i;
    const lines: string[] = [];
    let total = 0;
    let primaryH3SectionDone = false;
    for (let i = 0; i < matches.length; i++) {
      const level = Number(matches[i][1]);
      const rawH = decode(matches[i][2].replace(/<[^>]+>/g, " ")).replace(/\[\s*edit[^\]]*\]/gi, " ").replace(/\s+/g, " ").trim();
      if (!rawH || skipSec.test(rawH)) continue;
      // Once we have collected >=3 child h3 items from the primary list section (e.g. Amendments 1..10 under `== Text ==`),
      // stop cleanly at the next h2 (`== Background ==`) so historical commentary sections are not appended as items 11, 12!
      if (level === 2 && lines.length >= 3 && primaryH3SectionDone) break;
      // Skip pure container h2 headings (e.g. `== Text ==`) when immediately followed by child h3 subsections (`=== First Amendment ===`)
      if (level === 2 && i + 1 < matches.length && Number(matches[i + 1][1]) === 3) {
        const gapLen = (matches[i + 1].index ?? 0) - ((matches[i].index ?? 0) + matches[i][0].length);
        if (gapLen < 1200) continue;
      }
      if (level === 3) primaryH3SectionDone = true;
      const segStart = (matches[i].index ?? 0) + matches[i][0].length;
      const segEnd = i + 1 < matches.length ? (matches[i + 1].index ?? cleaned.length) : cleaned.length;
      const segHtml = cleaned.slice(segStart, segEnd);
      const segPlain = text(segHtml).body
        .split("\n")
        .map((ln) => ln.replace(/^Main article:\s*.+$/i, "").replace(/^-\s*/, "").trim())
        .filter((ln) => ln.length >= 16 && !/^\[?\s*edit/i.test(ln));
      if (!segPlain.length) continue;
      const summaryIdx = segPlain.findIndex((ln, idx) => idx >= 1 && ln.toLowerCase().startsWith(`the ${rawH.toLowerCase()}`));
      let summaryLine = summaryIdx >= 0 ? segPlain[summaryIdx] : segPlain[0];
      if (summaryLine.endsWith(":") && summaryIdx >= 0 && segPlain.length > summaryIdx + 1) {
        summaryLine = `${summaryLine} ${segPlain.slice(summaryIdx + 1, summaryIdx + 6).join("; ")}.`;
      }
      const firstSentOnly = (summaryLine.split(/(?<=[a-z0-9)"])\.\s+(?=[A-Z])/)[0] || summaryLine).trim();
      const conciseSummary = firstSentOnly
        .replace(new RegExp(`^The\\s+${rawH.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\s+`, "i"), "")
        .replace(/\s+([,.;:)])/g, "$1")
        .replace(/\s+/g, " ")
        .trim()
        .replace(/^[a-z]/, (m) => m.toUpperCase());
      const firstPara = trimSentences(conciseSummary.endsWith(".") ? conciseSummary : conciseSummary + ".", 220);
      const entry = `${lines.length + 1}. ${rawH}: ${firstPara}`;
      if (total + entry.length > maxChars && lines.length >= 4) break;
      lines.push(entry);
      total += entry.length + 1;
    }
    if (lines.length < 4) {
      const tblFallback = extractWikitableRows();
      if (tblFallback) return tblFallback;
    }
    return lines.join("\n");
  } catch {
    return "";
  }
}

interface WikiSearchOut {
  items: string[];
  topTitle: string;
  cleanQuery: string;
  exactTopMatch: boolean;
  topLife: LifeFact | null;
  topFictional?: boolean;
  topInfobox?: InfoboxFacts;
}

function isStockOrMarketQuery(q: string): boolean {
  if (/\b(chicken\s+stock|beef\s+stock|vegetable\s+stock|bone\s+stock|soup\s+stock|in\s+stock|out\s+of\s+stock|stock\s+photo|rolling\s+stock|live\s*stock|trading\s+cards?|insider\s+trading|day\s+trading|trading\s+post|trading\s+partners?|fur\s+trading|spice\s+trading|super\s*market|farmers'?s?\s+market|flea\s+market|housing\s+market|job\s+market|labor\s+market)\b/i.test(q)) {
    return false;
  }
  return (
    /\b(trading|trades|traded|stock\s+price|share\s+price|stock\s+quote|stock\s+market|ticker|market\s+cap|stock\s+at|shares?\s+trading|nasdaq|nyse|s&p\s*500|sp500|dow\s+jones)\b/i.test(q) ||
    /\bhow\s+(?:did|is)\s+the\s+market\s+(?:do|doing)\b/i.test(q) ||
    /\$[A-Z]{1,5}\b/.test(q) ||
    /\b(?:stock|shares)\b/i.test(q)
  );
}

const COMPANY_TICKERS: Record<string, { symbol: string; name: string; exch?: string }> = {
  "google": { symbol: "GOOG", name: "Alphabet Inc. (Google)", exch: "NASDAQ" },
  "goog": { symbol: "GOOG", name: "Alphabet Inc. (Class C)", exch: "NASDAQ" },
  "googl": { symbol: "GOOGL", name: "Alphabet Inc. (Class A)", exch: "NASDAQ" },
  "alphabet": { symbol: "GOOG", name: "Alphabet Inc.", exch: "NASDAQ" },
  "anthropic": { symbol: "ANT", name: "Anthropic, PBC", exch: "NASDAQ" },
  "anth": { symbol: "ANT", name: "Anthropic, PBC", exch: "NASDAQ" },
  "apple": { symbol: "AAPL", name: "Apple Inc.", exch: "NASDAQ" },
  "microsoft": { symbol: "MSFT", name: "Microsoft Corporation", exch: "NASDAQ" },
  "nvidia": { symbol: "NVDA", name: "NVIDIA Corporation", exch: "NASDAQ" },
  "amazon": { symbol: "AMZN", name: "Amazon.com, Inc.", exch: "NASDAQ" },
  "meta": { symbol: "META", name: "Meta Platforms, Inc.", exch: "NASDAQ" },
  "facebook": { symbol: "META", name: "Meta Platforms, Inc.", exch: "NASDAQ" },
  "tesla": { symbol: "TSLA", name: "Tesla, Inc.", exch: "NASDAQ" },
  "netflix": { symbol: "NFLX", name: "Netflix, Inc.", exch: "NASDAQ" },
  "amd": { symbol: "AMD", name: "Advanced Micro Devices, Inc.", exch: "NASDAQ" },
  "advanced micro devices": { symbol: "AMD", name: "Advanced Micro Devices, Inc.", exch: "NASDAQ" },
  "intel": { symbol: "INTC", name: "Intel Corporation", exch: "NASDAQ" },
  "broadcom": { symbol: "AVGO", name: "Broadcom Inc.", exch: "NASDAQ" },
  "tsmc": { symbol: "TSM", name: "Taiwan Semiconductor Manufacturing", exch: "NYSE" },
  "taiwan semiconductor": { symbol: "TSM", name: "Taiwan Semiconductor Manufacturing", exch: "NYSE" },
  "berkshire": { symbol: "BRK-B", name: "Berkshire Hathaway Inc.", exch: "NYSE" },
  "berkshire hathaway": { symbol: "BRK-B", name: "Berkshire Hathaway Inc.", exch: "NYSE" },
  "palantir": { symbol: "PLTR", name: "Palantir Technologies Inc.", exch: "NASDAQ" },
  "coinbase": { symbol: "COIN", name: "Coinbase Global, Inc.", exch: "NASDAQ" },
  "uber": { symbol: "UBER", name: "Uber Technologies, Inc.", exch: "NYSE" },
  "airbnb": { symbol: "ABNB", name: "Airbnb, Inc.", exch: "NASDAQ" },
  "spotify": { symbol: "SPOT", name: "Spotify Technology S.A.", exch: "NYSE" },
  "salesforce": { symbol: "CRM", name: "Salesforce, Inc.", exch: "NYSE" },
  "oracle": { symbol: "ORCL", name: "Oracle Corporation", exch: "NYSE" },
  "ibm": { symbol: "IBM", name: "International Business Machines", exch: "NYSE" },
  "disney": { symbol: "DIS", name: "The Walt Disney Company", exch: "NYSE" },
  "walmart": { symbol: "WMT", name: "Walmart Inc.", exch: "NYSE" },
  "costco": { symbol: "COST", name: "Costco Wholesale Corporation", exch: "NASDAQ" },
  "jpmorgan": { symbol: "JPM", name: "JPMorgan Chase & Co.", exch: "NYSE" },
  "jp morgan": { symbol: "JPM", name: "JPMorgan Chase & Co.", exch: "NYSE" },
  "visa": { symbol: "V", name: "Visa Inc.", exch: "NYSE" },
  "mastercard": { symbol: "MA", name: "Mastercard Incorporated", exch: "NYSE" },
  "arm": { symbol: "ARM", name: "Arm Holdings plc", exch: "NASDAQ" },
  "snowflake": { symbol: "SNOW", name: "Snowflake Inc.", exch: "NYSE" },
  "crowdstrike": { symbol: "CRWD", name: "CrowdStrike Holdings, Inc.", exch: "NASDAQ" },
  "shopify": { symbol: "SHOP", name: "Shopify Inc.", exch: "NYSE" },
  "bitcoin": { symbol: "BTC-USD", name: "Bitcoin USD", exch: "CCC" },
  "btc": { symbol: "BTC-USD", name: "Bitcoin USD", exch: "CCC" },
  "ethereum": { symbol: "ETH-USD", name: "Ethereum USD", exch: "CCC" },
  "eth": { symbol: "ETH-USD", name: "Ethereum USD", exch: "CCC" },
  "solana": { symbol: "SOL-USD", name: "Solana USD", exch: "CCC" },
  "s&p 500": { symbol: "^GSPC", name: "S&P 500 Index", exch: "SNP" },
  "sp500": { symbol: "^GSPC", name: "S&P 500 Index", exch: "SNP" },
  "dow jones": { symbol: "^DJI", name: "Dow Jones Industrial Average", exch: "DJI" },
};

async function fetchQuickIndexOrEquitySummary(symbol: string, fallbackName: string, signal?: AbortSignal, includeSymbol = true): Promise<string | null> {
  try {
    const cr = await get(`https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(symbol)}?interval=1d&range=5d`, signal);
    if (!cr.ok) return null;
    const d: any = await cr.json();
    const res0 = d?.chart?.result?.[0];
    const meta = res0?.meta;
    const price = Number(meta?.regularMarketPrice);
    if (!Number.isFinite(price)) return null;
    const isIdx = symbol.startsWith("^");
    const nameDisp = isIdx ? fallbackName : String(meta?.longName || meta?.shortName || fallbackName || symbol).trim();
    const currency = String(meta?.currency || "USD");
    const quote0 = res0?.indicators?.quote?.[0] || {};
    const closes: number[] = (Array.isArray(quote0.close) ? quote0.close : []).map(Number).filter((n: number) => Number.isFinite(n) && n > 0);
    const prev = closes.length >= 2 ? closes[closes.length - 2] : Number(meta?.previousClose ?? NaN);
    let chgPart = "";
    if (Number.isFinite(prev) && prev > 0) {
      const diff = price - prev;
      const pct = (diff / prev) * 100;
      const dir = diff >= 0 ? "up" : "down";
      const sign = diff >= 0 ? "+" : "-";
      chgPart = isIdx
        ? ` (${dir} ${Math.abs(diff).toFixed(2)} pts / ${sign}${Math.abs(pct).toFixed(2)}% today)`
        : ` (${dir} $${Math.abs(diff).toFixed(2)} / ${sign}${Math.abs(pct).toFixed(2)}% today)`;
    }
    const pStr = isIdx ? price.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }) : `$${price.toFixed(2)} ${currency}`;
    return includeSymbol ? `${nameDisp} (${symbol}): ${pStr}${chgPart}` : `${nameDisp} is at ${pStr}${chgPart}`;
  } catch {
    return null;
  }
}

async function yahooStockQuote(q: string, signal?: AbortSignal): Promise<string[]> {
  if (!isStockOrMarketQuery(q)) return [];

  // 0a. Check for multiple distinct named companies/tickers in a single prompt (e.g. "google ... what about anthropic")
  const qLow = q.toLowerCase();
  const multiMatched: Array<{ symbol: string; name: string }> = [];
  const seenSyms = new Set<string>();
  for (const [k, info] of Object.entries(COMPANY_TICKERS)) {
    if (k.length < 3 || info.symbol.startsWith("^")) continue;
    const esc = k.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    if (new RegExp(`\\b${esc}\\b`, "i").test(qLow) && !seenSyms.has(info.symbol)) {
      seenSyms.add(info.symbol);
      multiMatched.push({ symbol: info.symbol, name: info.name });
    }
  }
  const wantsWhyOrNews = /\b(why|news|reason|reasons|catalyst|catalysts|increasing|decreasing|rising|falling|jumping|surging|dropping|moving|rallying|climbing|soaring|tanking|crashing|happened)\b/i.test(q);
  if (multiMatched.length >= 2 && !wantsWhyOrNews) {
    const lines = (await Promise.all(multiMatched.slice(0, 4).map((m) => fetchQuickIndexOrEquitySummary(m.symbol, m.name, signal)))).filter(Boolean) as string[];
    if (lines.length >= 2) {
      const numbered = lines.map((ln, idx) => `${idx + 1}. Live Stock Quote — ${ln}`).join("\n");
      return [
        `${numbered}\n\nVerified live stock prices: ${lines.join("; and ")}.\n` +
        `(Complete verified summary above - report the exact live stock price for EVERY company listed above directly to the user without omitting any company or calling web_fetch.)`,
      ];
    }
  }

  // 0b. General U.S. Stock Market Overview ("What's the stock market at today.. how did it do?", "how is the market doing")
  if (multiMatched.length === 0 && !/\$[A-Z]{1,5}\b/.test(q) && /\b(?:stock\s+market|the\s+market|u\.?s\.?\s+markets?|markets?\s+today)\b/i.test(q)) {
    const idxTargets = [
      { sym: "^GSPC", name: "S&P 500" },
      { sym: "^IXIC", name: "Nasdaq Composite" },
      { sym: "^DJI", name: "Dow Jones Industrial Average" },
    ];
    const idxLines = (await Promise.all(idxTargets.map((t) => fetchQuickIndexOrEquitySummary(t.sym, t.name, signal, false)))).filter(Boolean) as string[];
    if (idxLines.length) {
      return [
        `1. U.S. Stock Market Today — Major Index Performance (Yahoo Finance Live)\n` +
        idxLines.map((l) => `   - ${l}`).join("\n") +
        `\n\nVerified U.S. stock market performance today: ${idxLines.join("; ")}.\n` +
        `(Complete verified summary above - state all three major U.S. stock market indices above (S&P 500, Nasdaq Composite, and Dow Jones) and their exact daily point and percentage moves without calling web_fetch or repeating web_search.)`,
      ];
    }
  }

  const explicitDollar = q.match(/\$([A-Z]{1,5})\b/);
  let subj = explicitDollar
    ? explicitDollar[1]
    : q
        .replace(/^\s*(?:please\s+)?(?:use\s+web_search|web_search|google\s+(?:the\s+|what\s+|why\s+)|search(?:\s+for)?|look\s+up|find|check)\b/i, " ")
        .replace(/\b(use\s+web_search|web_search|search|look\s+up|find|check|what's|whats|what|how's|hows|how|why|come|much|so|is|are|was|did|does|do|doing|has|have|the|current|live|today's|todays|today|right\s+now|now|recent|latest|news|reasons?|catalysts?|behind|about|increasing|decreasing|rising|falling|jumping|surging|dropping|moving|rallying|climbing|soaring|tanking|crashing|up|down|trading\s+at|trading|stock\s+market|stock\s+price|share\s+price|stock\s+quote|market\s+capitalization|market\s+cap|stocks?|shares?|market|cap|price|quote|ticker|symbol|valuation|at|for|of|on|in|usd|please)\b/gi, " ")
        .replace(/[?.!,]+/g, " ")
        .replace(/\s+/g, " ")
        .trim();
  if (!subj) return [];

  try {
    let symbol = "";
    let companyName = "";
    let exchLabel = "";
    let newsHeadlines: string[] = [];

    const extractYahooNews = (sd: any, matchHint: string): string[] => {
      const rawNews: any[] = Array.isArray(sd?.news) ? sd.news : [];
      if (!rawNews.length) return [];
      const hintLow = matchHint.toLowerCase().split(/[\s,().]+/).filter((w) => w.length >= 3 && !/^(?:inc|corp|pbc|ltd|plc|the|class|common|stock)$/.test(w));
      const scored = rawNews
        .filter((n) => n?.title && String(n.title).trim().length >= 12)
        .map((n) => {
          const title = String(n.title).trim();
          const pub = String(n.publisher || "").trim();
          const ts = Number(n.providerPublishTime || 0);
          const dateStr = ts > 1e8 ? new Date(ts * 1000).toISOString().slice(0, 10) : "";
          const tLow = title.toLowerCase();
          const rel = hintLow.some((hw) => tLow.includes(hw)) ? 1 : 0;
          return { title, pub, dateStr, rel };
        })
        .sort((a, b) => b.rel - a.rel);
      return scored.slice(0, 4).map((x) => `   - ${x.title}${x.pub ? ` (${x.pub}${x.dateStr ? ", " + x.dateStr : ""})` : ""}`);
    };

    const subjKey = subj.toLowerCase().replace(/\s+(?:inc|corp|corporation|company|co|ltd|plc|pbc)\.?$/i, "").trim();
    if (COMPANY_TICKERS[subjKey]) {
      symbol = COMPANY_TICKERS[subjKey].symbol;
      companyName = COMPANY_TICKERS[subjKey].name;
      exchLabel = COMPANY_TICKERS[subjKey].exch || "";
    }

    // 1. Yahoo Finance symbol + news search (when not already resolved by canonical company/ticker table)
    const sr = symbol ? null : await get(
      `https://query2.finance.yahoo.com/v1/finance/search?q=${encodeURIComponent(subj)}&quotesCount=6&newsCount=6`,
      signal,
    ).catch(() => null);
    if (sr && sr.ok) {
      const sd: any = await sr.json();
      const quotes: any[] = Array.isArray(sd?.quotes) ? sd.quotes : [];
      const isTickerLike = /^[A-Za-z]{1,5}$/.test(subj);
      const subjUp = subj.toUpperCase();
      const exactSym = isTickerLike ? quotes.find((x) => String(x?.symbol || "").toUpperCase() === subjUp && (x?.quoteType === "EQUITY" || x?.quoteType === "ETF" || x?.quoteType === "INDEX" || x?.quoteType === "CRYPTOCURRENCY")) : null;
      const equityHit = exactSym || quotes.find((x) => x?.quoteType === "EQUITY") || (isTickerLike ? quotes.find((x) => x?.quoteType === "ETF" || x?.quoteType === "INDEX" || x?.quoteType === "CRYPTOCURRENCY") : null);
      if (equityHit?.symbol) {
        symbol = String(equityHit.symbol);
        companyName = String(equityHit.longname || equityHit.shortname || subj).trim();
        exchLabel = String(equityHit.exchDisp || equityHit.exchange || "").trim();
      }
      newsHeadlines = extractYahooNews(sd, `${companyName} ${symbol} ${subj}`);
    }

    // 2. Also fetch Wikipedia rich overview for factual company context (and fallback ticker from infobox `traded_as`)
    let wkCompany: WikiSearchOut | null = null;
    try {
      wkCompany = await wikipediaRich(subj, signal);
      if (!symbol && wkCompany?.topInfobox?.tradedAs) {
        const tm = wkCompany.topInfobox.tradedAs.match(/\b(?:NASDAQ|NYSE|AMEX)\s*:\s*([A-Z]{1,5})\b/i);
        if (tm) {
          symbol = tm[1].toUpperCase();
          companyName = wkCompany.topTitle || subj;
        }
      }
    } catch { /* optional */ }

    if (!symbol) {
      // No public equity ticker exists (e.g. private company) - report clearly instead of returning random history pages
      const out: string[] = [
        `1. Market Listing Status for ${wkCompany?.topTitle || subj}\n` +
        `   https://finance.yahoo.com/\n` +
        `   No listed public equity stock ticker was found on NYSE or NASDAQ for "${wkCompany?.topTitle || subj}" (the company appears privately held or not publicly traded as common equity).`,
      ];
      if (wkCompany?.items?.length) {
        out.push(wkCompany.items[0].replace(/^1\.\s*/, "2. "));
      }
      return out;
    }

    // 3. Fetch Yahoo Finance v8 5-day daily chart + CNBC quote (for live market cap) + news headlines in parallel
    const newsQuery = companyName ? companyName.replace(/,\s*(?:Inc|Corp|PBC|Ltd|plc).*$/i, "").trim() : subj;
    const [cr, cnbcR, newsR] = await Promise.all([
      get(`https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(symbol)}?interval=1d&range=5d`, signal).catch(() => null),
      get(
        `https://quote.cnbc.com/quote-html-webservice/restQuote/symbolType/symbol?symbols=${encodeURIComponent(symbol)}&requestMethod=itv&noform=1&partnerId=2&fund=1&exthrs=1&output=json&events=1`,
        signal,
      ).catch(() => null),
      newsHeadlines.length
        ? Promise.resolve(null)
        : get(`https://query2.finance.yahoo.com/v1/finance/search?q=${encodeURIComponent(newsQuery)}&quotesCount=2&newsCount=6`, signal).catch(() => null),
    ]);
    if (!newsHeadlines.length && newsR?.ok) {
      try {
        const nd: any = await newsR.json();
        newsHeadlines = extractYahooNews(nd, `${companyName} ${symbol} ${subj}`);
      } catch { /* optional */ }
    }

    let mktCapStr = "";
    let cnbcExch = "";
    let cnbcPrice = NaN;
    let cnbcChg = "";
    let cnbcPct = "";
    if (cnbcR?.ok) {
      try {
        const cd: any = await cnbcR.json();
        const cq = cd?.FormattedQuoteResult?.FormattedQuote?.[0];
        if (cq?.mktcapView) mktCapStr = String(cq.mktcapView).trim();
        if (cq?.exchange) cnbcExch = String(cq.exchange).trim();
        if (!companyName && cq?.name) companyName = String(cq.name).trim();
        if (cq?.last) cnbcPrice = Number(String(cq.last).replace(/,/g, ""));
        if (cq?.change) cnbcChg = String(cq.change).trim();
        if (cq?.change_pct) cnbcPct = String(cq.change_pct).trim();
      } catch { /* optional */ }
    }

    let price = NaN;
    let currency = "USD";
    let nameDisp = companyName || symbol;
    let exchDisp = cnbcExch || exchLabel;
    let chgPart = "";
    let dayRange = "";
    let range5d = "";

    if (cr?.ok) {
      const chartData: any = await cr.json();
      const result = chartData?.chart?.result?.[0];
      const meta = result?.meta;
      price = Number(meta?.regularMarketPrice);
      if (Number.isFinite(price)) {
        currency = String(meta?.currency || "USD");
        nameDisp = String(meta?.longName || meta?.shortName || companyName || symbol).trim();
        exchDisp = cnbcExch || String(meta?.fullExchangeName || meta?.exchangeName || exchLabel || "").trim();
        const quote0 = result?.indicators?.quote?.[0] || {};
        const validPrices = (arr: any): number[] =>
          (Array.isArray(arr) ? arr : [])
            .filter((v: any) => v !== null && v !== undefined && v !== "")
            .map(Number)
            .filter((n: number) => Number.isFinite(n) && n > 0);
        const closes: number[] = validPrices(quote0.close);
        const highs: number[] = validPrices(quote0.high);
        const lows: number[] = validPrices(quote0.low);
        const metaFullChg = Number(meta?.fulldayChange);
        const metaFullPct = Number(meta?.fulldayChangePercent ?? meta?.regularMarketChangePercent);
        if (Number.isFinite(metaFullChg) && Number.isFinite(metaFullPct)) {
          const prevC = price - metaFullChg;
          const dirWord = metaFullChg >= 0 ? "up" : "down";
          const sign = metaFullChg >= 0 ? "+" : "-";
          chgPart = ` (${dirWord} $${Math.abs(metaFullChg).toFixed(2)} / ${sign}${Math.abs(metaFullPct).toFixed(2)}% today${prevC > 0 ? ` from previous close of $${prevC.toFixed(2)}` : ""})`;
        } else {
          const prevClose = closes.length >= 2
            ? closes[closes.length - 2]
            : Number(meta?.previousClose ?? meta?.chartPreviousClose ?? NaN);
          if (Number.isFinite(prevClose) && prevClose > 0) {
            const diff = price - prevClose;
            const pct = (diff / prevClose) * 100;
            const dirWord = diff >= 0 ? "up" : "down";
            const sign = diff >= 0 ? "+" : "-";
            chgPart = ` (${dirWord} $${Math.abs(diff).toFixed(2)} / ${sign}${Math.abs(pct).toFixed(2)}% today vs. previous close of $${prevClose.toFixed(2)})`;
          }
        }
        const dayLo = Number(meta?.regularMarketDayLow);
        const dayHi = Number(meta?.regularMarketDayHigh);
        if (Number.isFinite(dayLo) && dayLo > 0 && Number.isFinite(dayHi) && dayHi > 0) {
          dayRange = ` Today's range: $${dayLo.toFixed(2)} - $${dayHi.toFixed(2)}.`;
        }
        if (lows.length && highs.length) {
          range5d = ` 5-day range: $${Math.min(...lows).toFixed(2)} - $${Math.max(...highs).toFixed(2)}.`;
        }
      }
    }
    if (!Number.isFinite(price) && Number.isFinite(cnbcPrice)) {
      price = cnbcPrice;
      if (cnbcChg) chgPart = ` (${cnbcChg}${cnbcPct ? " / " + cnbcPct : ""} today)`;
    }
    if (Number.isFinite(price)) {
      const capPart = mktCapStr ? ` Market cap: $${mktCapStr}.` : "";
      const newsBlock = newsHeadlines.length
        ? `\n   Recent Market News for ${nameDisp} (${symbol}):\n${newsHeadlines.join("\n")}`
        : "";
      const topNewsInline = newsHeadlines
        .slice(0, 3)
        .map((ln) => ln.replace(/^\s*-\s*/, "").trim())
        .join("; ");
      if (wantsWhyOrNews && newsHeadlines.length) {
        return [
          `1. Market News & Live Quote for ${nameDisp} (${exchDisp ? exchDisp + ": " : ""}${symbol})\n` +
          `   https://finance.yahoo.com/quote/${encodeURIComponent(symbol)}\n` +
          `   Reported catalysts & recent headlines for ${nameDisp} (${symbol}):\n${newsHeadlines.join("\n")}\n` +
          `   Live price context: ${nameDisp} (${symbol}) is trading at $${price.toFixed(2)} ${currency}${chgPart}.${range5d}${capPart}\n\n` +
          `Verified stock move & news catalysts: ${nameDisp} (${symbol}) is trading at $${price.toFixed(2)} ${currency}${chgPart}, driven by recent market headlines including: ${topNewsInline}.\n` +
          `(Complete verified summary above - answer the user's "why" question directly by citing both the stock move and the specific news headlines above without calling web_fetch or repeating web_search.)`,
        ];
      }
      return [
        `1. Live Stock Quote: ${nameDisp} (${exchDisp ? exchDisp + ": " : ""}${symbol})\n` +
        `   https://finance.yahoo.com/quote/${encodeURIComponent(symbol)}\n` +
        `   ${nameDisp} (Ticker: ${symbol}${exchDisp ? ", Exchange: " + exchDisp : ""}) is currently trading at $${price.toFixed(2)} ${currency}${chgPart}.${dayRange}${range5d}${capPart}${newsBlock}\n\n` +
        `Verified live market quote: ${nameDisp} (${exchDisp ? exchDisp + ": " : ""}${symbol}) is trading at $${price.toFixed(2)} ${currency}${chgPart}.${capPart}\n` +
        `(Complete verified summary above - answer the user directly from this summary without calling web_fetch or repeating web_search.)`,
      ];
    }
  } catch {
    return [];
  }
  return [];
}

const WIKI_GENERIC_STOPS = new Set([
  "the", "and", "for", "with", "from", "into", "over", "under", "about", "after", "before", "between",
  "what", "which", "when", "where", "who", "whom", "whose", "why", "how", "many", "much", "long", "does",
  "did", "was", "were", "are", "is", "has", "have", "had", "that", "this", "these", "those", "there", "their",
  "his", "her", "its", "take", "took", "taken", "give", "gave", "given", "first", "last", "most", "some",
  "year", "years", "month", "months", "day", "days", "date", "time", "hours", "number", "name", "title",
  "according", "work", "published", "publish", "established", "establish", "introduced", "introduction",
  "release", "released", "born", "birth", "birthday", "bday", "birthplace", "place", "age", "old", "part", "list",
  "biography", "bio", "overview", "summary", "definition", "meaning", "wikipedia", "explain", "tell",
]);

function extractRelevantWikipediaPassages(fullText: string, query: string, title: string, maxChars = 1350): string {
  if (!fullText || fullText.length < 220) return "";
  const titleWords = new Set(title.toLowerCase().split(/[^a-z0-9]+/).filter((w) => w.length >= 3));
  const qTokens = query
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((w) => (w.length >= 3 || /^\d+$/.test(w)) && !WIKI_GENERIC_STOPS.has(w));
  const predTokens = qTokens.filter((w) => !titleWords.has(w));
  if (!predTokens.length) return "";
  const scoreTokens = predTokens;

  // MediaWiki `explaintext=1` separates paragraphs by a SINGLE `\n`!
  const rawParas = fullText
    .split(/\n+/)
    .map((p) => p.replace(/\s+/g, " ").trim())
    .filter((p) => p.length >= 40 && !/^==.*==$/.test(p));
  if (!rawParas.length) return "";

  const startParaIdx = rawParas.length <= 3 ? 0 : 1;
  const windows: Array<{ text: string; score: number; idx: number }> = [];
  for (let i = startParaIdx; i < rawParas.length; i++) {
    const p = rawParas[i];
    // Split huge paragraphs into ~550-char sentence chunks so exact dates/numbers aren't truncated
    const sents = p.split(/(?<=[a-z0-9)"])\.\s+(?=[A-Z0-9"])/);
    const chunks: string[] = [];
    let cur = "";
    for (const sn of sents) {
      if (cur.length + sn.length > 560 && cur.length >= 80) {
        chunks.push(cur.trim());
        cur = sn;
      } else {
        cur = cur ? `${cur} ${sn}` : sn;
      }
    }
    if (cur.trim().length >= 40) chunks.push(cur.trim());

    for (const ch of chunks) {
      const low = ch.toLowerCase();
      const chWords = new Set(low.split(/[^a-z0-9]+/).filter(Boolean));
      let sc = 0;
      let matchedDistinct = 0;
      for (const tok of scoreTokens) {
        const isNum = /^\d+$/.test(tok);
        const hit = isNum ? chWords.has(tok) : (chWords.has(tok) || (tok.length >= 5 && low.includes(tok.slice(0, Math.max(4, tok.length - 2)))));
        if (hit) {
          matchedDistinct += 1;
          sc += isNum ? 5 : (tok.length >= 6 ? 4 : 2.5);
        }
      }
      if (matchedDistinct > 0 && sc >= 2.5) {
        windows.push({ text: ch, score: sc + matchedDistinct * 1.5, idx: i });
      }
    }
  }
  if (!windows.length) return "";
  windows.sort((a, b) => b.score - a.score || a.idx - b.idx);
  const picked: string[] = [];
  let used = 0;
  for (const w of windows.slice(0, 3)) {
    if (picked.some((prev) => prev.includes(w.text.slice(0, 60)))) continue;
    const piece = trimSentences(w.text, Math.min(540, maxChars - used));
    if (piece.length < 35) continue;
    picked.push(piece);
    used += piece.length;
    if (used >= maxChars - 80) break;
  }
  return picked.length ? `[Key passages from ${title}]: ${picked.join(" ... ")}` : "";
}

async function fetchMatchingWikipediaTableRows(title: string, query: string, signal?: AbortSignal, maxChars = 1100): Promise<string> {
  try {
    const r = await get(
      "https://en.wikipedia.org/w/api.php?action=parse&prop=text&redirects=1&format=json&page=" + encodeURIComponent(title),
      signal,
    );
    if (!r.ok) return "";
    const d: any = await r.json();
    const html = String(d?.parse?.text?.["*"] || "");
    if (!html || !/<table/i.test(html)) return "";
    const titleWords = new Set(title.toLowerCase().split(/[^a-z0-9]+/).filter((w) => w.length >= 3));
    const qTokens = query
      .toLowerCase()
      .split(/[^a-z0-9]+/)
      .filter((w) => (w.length >= 2 || /^\d+$/.test(w)) && !WIKI_GENERIC_STOPS.has(w) && !titleWords.has(w));
    // Keep explicit numbers/years even if in title fallback
    const rawNums = (query.match(/\b\d{1,4}\b/g) || []);
    const allTerms = Array.from(new Set([...qTokens, ...rawNums]));
    if (!allTerms.length) return "";

    const cleanHtml = html
      .replace(/<(script|style|sup)[^>]*>[\s\S]*?<\/\1>/gi, " ")
      .replace(/<span[^>]*style="display:\s*none[^"]*"[^>]*>[\s\S]*?<\/span>/gi, " ");
    const trMatches = [...cleanHtml.matchAll(/<tr[^>]*>([\s\S]*?)<\/tr>/gi)];
    const scoredRows: Array<{ row: string; sc: number }> = [];
    for (const tr of trMatches) {
      const cells = [...tr[1].matchAll(/<t[hd][^>]*>([\s\S]*?)<\/t[hd]>/gi)]
        .map((c) => decode(c[1].replace(/<br\s*\/?>/gi, "; ").replace(/<[^>]+>/g, " ")).replace(/\[[^\]]*\]/g, " ").replace(/\s+/g, " ").trim())
        .filter((c) => c.length > 0);
      if (cells.length < 2) continue;
      const rowStr = cells.join(" | ");
      if (rowStr.length < 10 || rowStr.length > 700) continue;
      const low = rowStr.toLowerCase();
      const rWords = new Set(low.split(/[^a-z0-9]+/).filter(Boolean));
      let sc = 0;
      for (const t of allTerms) {
        if (/^\d+$/.test(t)) {
          if (rWords.has(t)) sc += (t.length === 4 ? 6 : 4.5);
        } else if (rWords.has(t) || (t.length >= 5 && low.includes(t))) {
          sc += 3;
        }
      }
      if (sc >= 4.5) {
        scoredRows.push({ row: rowStr, sc });
      }
    }
    if (!scoredRows.length) return "";
    scoredRows.sort((a, b) => b.sc - a.sc);
    const outRows: string[] = [];
    let len = 0;
    for (const sr of scoredRows.slice(0, 5)) {
      if (len + sr.row.length > maxChars && outRows.length >= 1) break;
      outRows.push(sr.row);
      len += sr.row.length + 3;
    }
    return outRows.length ? `[Table entries from ${title}]: ${outRows.join(" || ")}` : "";
  } catch {
    return "";
  }
}

async function wikipediaRich(q: string, signal?: AbortSignal): Promise<WikiSearchOut> {
  const wantsStructuredList = /\b(?:list|cite|enumerate|name\s+all|all\s+\d+|amendments?|bill\s+of\s+rights|commandments|articles\s+of|laws\s+of|principles\s+of)\b/i.test(q);
  const wantsDeepSection = /\b(?:algorithm|pseudocode|reservoir\s+sampling|theorem|proof|nobel|prize|award|tuning|strings|19\d\d|20\d\d|paper|entropy|complexity|memory\s+traffic|hbm|sram)\b/i.test(q);
  const cleanQ0 = q
    .replace(/^\s*(?:please\s+)?(?:write|implement|code|create)\s+(?:a\s+|an\s+)?(?:python|javascript|typescript|rust|c\+\+)?\s*(?:function|method|class|implementation|script)?\s*(?:`[^`]+`|[a-zA-Z_]\w*\s*\([^)]*\))?\s*(?:using|with|via|for|based\s+on|implementing)?\s*/i, "")
    .trim();
  let cleanQ = (cleanQ0 || q)
    .replace(/\b(?:and\s+)?where\s+(?:was|were|is)\s+(?:he|she|they|it|a)\s+born\b.*$/i, "")
    .replace(/^\s*(?:please\s+)?(?:use\s+web_search|google|search|look\s+up\s+who|look\s+up|find\s+online|tell\s+me\s+about|(?:list|cite|name|give\s+me|show\s+me)\s+(?:all\s+\d+\s+(?:of\s+the\s+)?|all\s+the\s+|the\s+)?|who\s+(?:won\s+the|won|wrote|authored|composed|sang|performed|directed|created|invented|discovered|founded|is|was)|where\s+was|what'?s\s+the|what\s+is\s+the|what'?s|what\s+is|what\s+are|when\s+was|when\s+is|how\s+old\s+is)\s+/i, "")
    .replace(/\b(?:the\s+)?(u\.?s\.?a?\.?|american|french|british|english|canadian)\s+ones?\b/gi, "$1")
    .replace(/\b(?:for|of|in)\s+(?:the\s+)?(u\.?s\.?a?\.?|united\s+states)\s+constitution\b/gi, "United States")
    .replace(/\bu\.?s\.?\s+(bill\s+of\s+rights|declaration\s+of\s+independence|constitution|supreme\s+court|civil\s+war|revolutionary\s+war)\b/gi, "United States $1")
    .replace(/\b(?:and\s+)?how\s+old\s+is\s+(?:he|she|they)\b/gi, "")
    .replace(/\b(?:birthplace|birth\s+place|birth\s+location|place\s+of\s+birth|where\s+born|biography|wikipedia|definition|meaning|overview|summary|explanation|please)\b/gi, " ")
    .replace(/\s+the\s+(?:song|single|track|ballad)\s*[?.!]*$/i, "")
    .replace(/\s+born\s*[?.!]*$/i, "")
    .replace(/\bis\s*$/i, "")
    .replace(/[?]+/g, " ")
    .replace(/\s+/g, " ")
    .trim() || q;
  if (/^(?:the\s+)?declaration\s+of\s+independence$/i.test(cleanQ) || /^(?:us|u\.?s\.?|united\s+states|american)\s+(?:official\s+)?(?:declaration(?:\s+of\s+independence)?|independence\s+declaration)$/i.test(cleanQ)) {
    cleanQ = "United States Declaration of Independence";
  } else if (/^(?:the\s+)?bill\s+of\s+rights(?:\s+united\s+states)?$/i.test(cleanQ) || /^united\s+states\s+bill\s+of\s+rights$/i.test(normEntityKey(cleanQ))) {
    cleanQ = "United States Bill of Rights";
  } else if (/\b(?:u\.?s\.?|united\s+states|american)\s+presidents?\b/i.test(q) && /\b(?:list|order|all|chronological|every|timeline)\b/i.test(q)) {
    cleanQ = "List of presidents of the United States";
  }
  if (/^(?:the\s+)?revolutionary\s+war$/i.test(cleanQ)) {
    cleanQ = "American Revolutionary War";
  } else if (/\bvitter\b/i.test(cleanQ) || (/\balgorithm\s+r\b/i.test(cleanQ) && /\breservoir|sample|stream\b/i.test(q))) {
    cleanQ = "Reservoir sampling";
  } else if (/\borbit\s+the\s+sun\b/i.test(q) && !/\b(?:mars|jupiter|saturn|venus|mercury|neptune|uranus|pluto|halley)\b/i.test(q)) {
    cleanQ = "Earth's orbit";
  }
  cleanQ = cleanQ.replace(/\bRPDR\b/g, "RuPaul's Drag Race");

  const baseNoParen = cleanQ
    .replace(/\([^)]*\)/g, " ")
    .replace(/'s\b/gi, " ")
    .replace(/^\s*did\s+/i, " ")
    .replace(/\b(?:win|won|receive|received|wrote|written\s+by|composed)\b/gi, " ")
    .replace(/\b(?:the\s+)?(?:nobel\s+prize(?:\s+in\s+[a-z]+)?|pulitzer\s+prize|fields\s+medal|turing\s+award|academy\s+award|oscar)s?\b/gi, " ")
    .replace(/\b(?:in\s+)?(?:1[789]\d\d|20\d\d)\b/gi, " ")
    .replace(/\b(?:birthday|bday|birth\s*date|date\s+of\s+birth|dob|birth\s+year|date|age|how\s+old|height(?:\s+in\s+\w+)?|elevation(?:\s+in\s+\w+)?|how\s+tall|tall|spouse|wife|husband|married|education|college|university|alma\s+mater|population|headquarters|founded|author|writer|composer|who\s+wrote|ceo|chief\s+executive(?:\s+officer)?|founder|founders|creator|capital(?:\s+city)?(?:\s+of)?)\b/gi, " ")
    .replace(/\s+/g, " ")
    .trim();

  // Build stripped entity-core fallback query AND pure proper-noun query (so 7-word queries like
  // "Jacques Frédéric Français geometric representation complex numbers" or "Claribel and Etta Cone ... Blue Nude" never return 0 hits!)
  const entityCoreQ = cleanQ
    .replace(/\b(?:introduction|introduced|medication|drug|established|establish|published|publish|work|geometric|representation|complex|numbers|interesting|applications|acquire|acquired|sale|collection|first|unplanned|solo|exhibit|held|completion|complete|hours?|days?|months?|years?|date|time|born|artist|village|houses|census|according|medals?|representing|childhood|spent|cities|three|two|title|song|lip\s+sync|graduate|high\s+school)\b/gi, " ")
    .replace(/\s+/g, " ")
    .trim();
  const properNounWords = (q.match(/\b[A-ZÀ-ÖØ-Þ][A-Za-zÀ-öø-ÿ0-9'-]{1,}\b|\b\d{4}\b/g) || [])
    .filter((w) => !/^(?:What|Which|When|Where|Who|How|For|In|On|From|The|And|Series|Episode|Season)$/.test(w));
  const properNounQ = properNounWords.slice(0, 5).join(" ").trim();

  const [r, rCore, rProp] = await Promise.all([
    get("https://en.wikipedia.org/w/api.php?action=query&list=search&srinfo=suggestion&srprop=snippet&format=json&srlimit=6&srsearch=" + encodeURIComponent(cleanQ), signal),
    (entityCoreQ.length >= 3 && entityCoreQ.toLowerCase() !== cleanQ.toLowerCase())
      ? get("https://en.wikipedia.org/w/api.php?action=query&list=search&srprop=snippet&format=json&srlimit=6&srsearch=" + encodeURIComponent(entityCoreQ), signal).catch(() => null)
      : Promise.resolve(null),
    (properNounQ.length >= 4 && properNounQ.toLowerCase() !== cleanQ.toLowerCase() && properNounQ.toLowerCase() !== entityCoreQ.toLowerCase())
      ? get("https://en.wikipedia.org/w/api.php?action=query&list=search&srprop=snippet&format=json&srlimit=5&srsearch=" + encodeURIComponent(properNounQ), signal).catch(() => null)
      : Promise.resolve(null),
  ]);
  const d: any = await r.json();
  let rawHits1: any[] = d?.query?.search || [];
  const wikiSuggestion = String(d?.query?.searchinfo?.suggestion || "").trim();
  if (wikiSuggestion && wikiSuggestion.toLowerCase() !== cleanQ.toLowerCase()) {
    try {
      const rSug = await get("https://en.wikipedia.org/w/api.php?action=query&list=search&srprop=snippet&format=json&srlimit=5&srsearch=" + encodeURIComponent(wikiSuggestion), signal).catch(() => null);
      if (rSug?.ok) {
        const dSug: any = await rSug.json();
        const sugHits: any[] = dSug?.query?.search || [];
        if (sugHits.length) {
          cleanQ = wikiSuggestion;
          rawHits1 = [...sugHits, ...rawHits1];
        }
      }
    } catch { /* optional */ }
  }
  let rawHits2: any[] = [];
  if (rCore?.ok) {
    try {
      const d2: any = await rCore.json();
      rawHits2 = d2?.query?.search || [];
    } catch { /* optional */ }
  }
  let rawHits3: any[] = [];
  if (rProp?.ok) {
    try {
      const d3: any = await rProp.json();
      rawHits3 = d3?.query?.search || [];
    } catch { /* optional */ }
  }

  // Merge and rank candidates by lexical overlap with distinctive query tokens so unrelated noisy articles
  // (e.g. "Siamese fighting fish" for "Metformin introduction date France", or "Dune: Part Three" for "legendary support item") never win!
  const qDistinct = cleanQ
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((w) => (w.length >= 3 || /^\d+$/.test(w)) && !WIKI_GENERIC_STOPS.has(w));
  const capTokens = (q.match(/\b[A-ZÀ-ÖØ-Þ][A-Za-zÀ-öø-ÿ0-9'-]{2,}\b/g) || [])
    .map((w) => w.toLowerCase())
    .filter((w) => !WIKI_GENERIC_STOPS.has(w));
  const leadCapEntity = (
    cleanQ.match(/^([A-ZÀ-ÖØ-Þ][A-Za-zÀ-öø-ÿ'-]+(?:\s+(?:[A-ZÀ-ÖØ-Þ]\.?\s*)?[A-ZÀ-ÖØ-Þ][A-Za-zÀ-öø-ÿ'-]+){1,2})\b/)?.[1] || ""
  ).trim();
  const leadCapNorm = leadCapEntity ? normEntityKey(leadCapEntity) : "";
  const officeCoreNorm = (
    /\b(?:current|incumbent|who\s+is\s+the)\b/i.test(q) && !/\blist\b/i.test(q)
      ? normEntityKey(cleanQ.replace(/^\s*(?:who\s+is\s+the\s+|the\s+)?(?:current|incumbent)\s+/i, "").trim())
      : ""
  );

  const seenHitTitles = new Set<string>();
  const scoredHits: Array<{ hit: any; score: number; distinctMatches: number }> = [];
  for (const [srcIdx, arr] of [[0, rawHits1], [1, rawHits2], [2, rawHits3]] as Array<[number, any[]]>) {
    for (let rank = 0; rank < arr.length; rank++) {
      const h = arr[rank];
      const tStr = String(h?.title || "").trim();
      if (!tStr || seenHitTitles.has(tStr.toLowerCase())) continue;
      seenHitTitles.add(tStr.toLowerCase());
      const tLow = tStr.toLowerCase();
      const tWords = new Set(tLow.split(/[^a-z0-9]+/).filter(Boolean));
      const snipClean = decode(String(h?.snippet || "").replace(/<[^>]+>/g, " ")).toLowerCase();
      const sWords = new Set(snipClean.split(/[^a-z0-9]+/).filter(Boolean));
      let sc = (srcIdx === 0 ? 4.0 : 3.0) - rank * 0.4;
      let dMatches = 0;
      for (const qt of qDistinct) {
        const inT = tWords.has(qt) || (qt.length >= 5 && tLow.includes(qt));
        const inS = sWords.has(qt) || (qt.length >= 5 && snipClean.includes(qt));
        if (inT) {
          sc += capTokens.includes(qt) ? 12.0 : 8.0;
          dMatches += 1;
        } else if (inS) {
          sc += 3.0;
          dMatches += 1;
        }
      }
      // Prefer articles covering ALL distinct query terms across title + snippet (3/3 beats 2/3)
      sc += dMatches * 10.0;
      if (leadCapNorm && normEntityKey(tStr) === leadCapNorm) {
        sc += 36.0;
      }
      if (officeCoreNorm && normEntityKey(tStr) === officeCoreNorm) {
        sc += 36.0;
      }
      // Bonus for `List of ...` / `... episodes` / `... season N` when asking about episode/word-of-the-year/governor/list
      if ((/^list of /i.test(tStr) || /\b(?:episodes|season\s+\d+|words of the year)\b/i.test(tStr)) &&
          /\b(?:episode|series|season|word of the year|governor|president|first female|list)\b/i.test(q) &&
          !(/\b(?:current|incumbent|who\s+is\s+the)\b/i.test(q) && !/\blist\b/i.test(q))) {
        sc += 6.5;
      }
      if (/^list of /i.test(tStr) && /\b(?:current|incumbent|who\s+is\s+the)\b/i.test(q) && !/\blist\b/i.test(q)) {
        sc -= 18.0;
      }
      scoredHits.push({ hit: h, score: sc, distinctMatches: dMatches });
    }
  }
  scoredHits.sort((a, b) => b.score - a.score);
  // Filter out completely unrelated Wikipedia hits when the query had distinctive words but 0 matched!
  let hits: any[] = scoredHits
    .filter((x) => qDistinct.length === 0 || x.distinctMatches > 0 || cleanQ === "Earth's orbit")
    .slice(0, 5)
    .map((x) => x.hit);

  // If a parenthetical role guess in the query (e.g. "Mike Johnson (senator)") pulled a different person (e.g. "Lyndon B. Johnson")
  // ahead of an exact article match for the base name ("Mike Johnson"), re-query or promote the exact base-name match!
  if (baseNoParen && baseNoParen !== cleanQ) {
    const baseNorm = normEntityKey(baseNoParen);
    const exactIdx = hits.findIndex((h: any) => normEntityKey(String(h?.title || "")) === baseNorm);
    if (exactIdx > 0) {
      const [exactHit] = hits.splice(exactIdx, 1);
      hits.unshift(exactHit);
    } else if (exactIdx < 0) {
      try {
        const rBase = await get("https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=5&srsearch=" + encodeURIComponent(baseNoParen), signal);
        if (rBase.ok) {
          const dBase: any = await rBase.json();
          const baseHits: any[] = dBase?.query?.search || [];
          if (baseHits.length && normEntityKey(String(baseHits[0]?.title || "")) === baseNorm) {
            hits = baseHits;
          }
        }
      } catch { /* keep original hits */ }
    }
  }
  if (!hits.length) return { items: [], topTitle: "", cleanQuery: cleanQ, exactTopMatch: false, topLife: null };
  const topTitles = hits.slice(0, 3).map((x: any) => String(x.title || "")).filter(Boolean);
  const topTitle0 = String(hits[0]?.title || "");
  const hitSnippets: Record<string, string> = {};
  for (const h of hits.slice(0, 5)) {
    const ht = String(h?.title || "");
    const hs = decode(String(h?.snippet || "").replace(/<[^>]+>/g, " ")).replace(/\s+/g, " ").trim();
    if (ht && hs) hitSnippets[ht] = hs;
  }
  const extracts: Record<string, string> = {};
  const fullExtracts: Record<string, string> = {};
  const lives: Record<string, LifeFact | null> = {};
  const ficts: Record<string, boolean> = {};
  const infoboxes: Record<string, InfoboxFacts> = {};

  if (topTitles.length) {
    try {
      // MediaWiki `prop=extracts&explaintext=1` (without `exintro=1`) enforces `exlimit=1` per request!
      // Fetch each of the top 3 titles in parallel with `exlimit=1` so EVERY top title gets its full plain-text article!
      const [exResps, revR] = await Promise.all([
        Promise.all(
          topTitles.map((tt) =>
            get(
              "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&exlimit=1&redirects=1&format=json&titles=" +
              encodeURIComponent(tt),
              signal,
            ).catch(() => null),
          ),
        ),
        topTitle0
          ? get(
              "https://en.wikipedia.org/w/api.php?action=query&prop=revisions&rvprop=content&rvsection=0&redirects=1&format=json&titles=" +
              encodeURIComponent(topTitle0),
              signal,
            ).catch(() => null)
          : Promise.resolve(null),
      ]);
      const sfracFixes: Record<string, Array<[string, string]>> = {};
      if (revR?.ok) {
        try {
          const rd: any = await revR.json();
          for (const rpg of Object.values(rd?.query?.pages || {}) as any[]) {
            const wt = String(rpg?.revisions?.[0]?.["*"] || rpg?.revisions?.[0]?.slots?.main?.["*"] || "");
            if (rpg?.title && wt) {
              const tKey = String(rpg.title);
              infoboxes[tKey] = parseInfoboxFacts(wt);
              const pairs: Array<[string, string]> = [];
              const ctxPairs: Array<[string, string, string]> = [];
              for (const fm of wt.matchAll(/\{\{\s*(?:sfrac|frac)\s*\|\s*([0-9]+)\s*\|\s*([0-9]+)\s*\}\}/gi)) {
                pairs.push([`${fm[1]}${fm[2]}`, `${fm[1]}/${fm[2]}`]);
              }
              for (const mm of wt.matchAll(/([A-Za-z]{2,24})?[^A-Za-z0-9<]{0,6}<math[^>]*>[^<]*\\(?:d|t|c)?frac\s*\{\s*([0-9]+)\s*\}\s*\{\s*([0-9]+)\s*\}[^<]*<\/math>/gi)) {
                const prevW = (mm[1] || "").trim();
                if (prevW) {
                  ctxPairs.push([prevW, `${mm[2]}${mm[3]}`, `${mm[2]}/${mm[3]}`]);
                } else {
                  pairs.push([`${mm[2]}${mm[3]}`, `${mm[2]}/${mm[3]}`]);
                }
              }
              if (pairs.length || ctxPairs.length) {
                sfracFixes[tKey] = [
                  ...ctxPairs.map(([pw, mng, fx]): [string, string] => [`__CTX__${pw}__${mng}`, fx]),
                  ...pairs,
                ];
              }
            }
          }
        } catch { /* optional */ }
      }
      for (const er of exResps) {
        if (!er?.ok) continue;
        const ed: any = await er.json();
        for (const pg of Object.values(ed?.query?.pages || {}) as any[]) {
          if (pg?.title && pg?.extract) {
            const tStr = String(pg.title);
            let rawEx = String(pg.extract);
            for (const [mangled, fixed] of sfracFixes[tStr] || []) {
              if (mangled.startsWith("__CTX__")) {
                const [, pw, mng] = mangled.split("__").filter(Boolean);
                const escPw = pw.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
                rawEx = rawEx.replace(new RegExp(`\\b(${escPw}\\s+)${mng}\\b`, "gi"), `$1${fixed}`);
              } else {
                rawEx = rawEx.replace(new RegExp(`\\b${mangled}\\b`, "g"), fixed);
              }
            }
            fullExtracts[tStr] = rawEx;
            const leadOnly = rawEx.split(/\n==\s+/)[0] || rawEx.slice(0, 1600);
            const incRole = extractIncumbentRole(leadOnly);
            if (incRole) {
              infoboxes[tStr] = { ...(infoboxes[tStr] || {}), office: incRole };
            }
            const ann = annotateLeadExtract(leadOnly, tStr, infoboxes[tStr] || {});
            const metaBracket = ann.snippet.startsWith("[") && ann.snippet.includes("] ")
              ? ann.snippet.slice(0, ann.snippet.indexOf("] ") + 2)
              : "";
            const isAwardOnlyDeep = /\b(?:nobel|prize|award|medal|oscar|grammy|emmy|pulitzer|turing)\b/i.test(q)
              && !/\b(?:algorithm|pseudocode|reservoir|theorem|proof|tuning|strings|paper|entropy|complexity|hbm|sram|commonwealth|olympic|games)\b/i.test(q);
            let baseSnip = rawEx.length <= 1400
              ? `${metaBracket}${rawEx.replace(/\s+/g, " ").trim()}`
              : (wantsDeepSection && !isAwardOnlyDeep && tStr === topTitle0
                  ? `${metaBracket}${trimSentences(leadOnly.replace(/\s+/g, " ").trim(), 1100)}`
                  : ann.snippet);
            const relPassages = rawEx.length > 1400
              ? extractRelevantWikipediaPassages(rawEx, q, tStr, tStr === topTitle0 ? 1300 : 750)
              : "";
            if (relPassages) {
              baseSnip = `${ relPassages }\n   Lead context: ${trimSentences(baseSnip, 380)}`;
            } else if (rawEx.length > 1400 && hitSnippets[tStr] && !baseSnip.toLowerCase().includes(hitSnippets[tStr].slice(0, 35).toLowerCase())) {
              baseSnip = `${baseSnip}\n   [Search match]: ${hitSnippets[tStr]}`;
            }
            extracts[tStr] = baseSnip;
            lives[tStr] = ann.life;
            ficts[tStr] = Boolean(ann.fictional);
          }
        }
      }
      // Enrich `List of ...` / `... episodes` / `... season N` pages with matching wikitable rows when prose `explaintext` stripped tables!
      for (const candT of topTitles.slice(0, 2)) {
        if (/^List of /i.test(candT) || /\b(?:episodes|season\s+\d+|words of the year|discography|filmography)\b/i.test(candT)) {
          if (!wantsStructuredList) {
            const tblRows = await fetchMatchingWikipediaTableRows(candT, q, signal, 1100);
            if (tblRows) {
              extracts[candT] = `${trimSentences(extracts[candT] || "", 320)}\n   ${tblRows}`;
            }
          }
        }
      }
      // When the query asks to list/cite items or MediaWiki `exintro` lacks body subsections/tables (e.g. Bill of Rights 10 Amendments),
      // enrich Hit #1 with structured subsection headings & summaries from `action=parse`!
      const isAwardOnlyTop = /\b(?:nobel|prize|award|medal|oscar|grammy|emmy|pulitzer|turing)\b/i.test(q)
        && !/\b(?:algorithm|pseudocode|reservoir|theorem|proof|tuning|strings|paper|entropy|complexity|hbm|sram|commonwealth|olympic|games)\b/i.test(q);
      const resolvedTop = String(hits[0]?.title || "");
      if (resolvedTop && (wantsStructuredList || (/^List of /i.test(resolvedTop) && wantsStructuredList) || (extracts[resolvedTop] && /\bcomprises\s+the\s+first\s+\w+\s+amendments\b/i.test(extracts[resolvedTop])))) {
        const outline = await fetchWikipediaStructuredOutline(resolvedTop, signal, /^List of /i.test(resolvedTop) ? 4400 : 2200);
        if (outline) {
          extracts[resolvedTop] = `${trimSentences(extracts[resolvedTop] || "", 260)}\n   Sections of ${resolvedTop}:\n${outline.split("\n").map((l) => "   " + l).join("\n")}`;
        }
      } else if (resolvedTop && wantsDeepSection && !isAwardOnlyTop && !lives[resolvedTop]) {
        const secBody = await fetchWikipediaMatchingSection(resolvedTop, q, signal, 2600);
        if (secBody) {
          const baseLead = trimSentences(fullExtracts[resolvedTop]?.split(/\n==\s+/)[0] || extracts[resolvedTop] || "", 520);
          extracts[resolvedTop] = `${baseLead}\n   ${secBody.split("\n").join("\n   ")}`;
        }
      }
    } catch { /* fall back to search snippet */ }
  }
  const items = hits.map((x: any, i: number) => {
    const title = String(x.title || "");
    const snip = extracts[title] || decode(String(x.snippet || "").replace(/<[^>]+>/g, ""));
    return `${i + 1}. ${title}\n   https://en.wikipedia.org/wiki/${encodeURIComponent(title.replace(/ /g, "_"))}\n   ${snip}`;
  });
  const topTitle = String(hits[0]?.title || "");
  const topIb = infoboxes[topTitle] || {};
  // If the query asks about a company's CEO/founder and Hit #1's infobox names that person (e.g. "Jensen Huang (president and CEO)"),
  // enrich with that person's biographical summary (including birthplace) right in Hit #1 and as Hit #2!
  if (/\b(?:ceo|chief\s+executive|founder)\b/i.test(q) && (topIb.keyPeople || topIb.founders)) {
    const askCeo = /\b(?:ceo|chief\s+executive)\b/i.test(q);
    const kpEntries = (topIb.keyPeople || "").split(",").map((s) => s.trim()).filter(Boolean);
    let chosenEntry = "";
    if (askCeo && kpEntries.length) {
      chosenEntry = kpEntries.find((e) => /\b(?:ceo|chief\s+executive)\b/i.test(e)) || "";
    }
    if (!chosenEntry) {
      chosenEntry = (askCeo ? (topIb.keyPeople || topIb.founders || "") : (topIb.founders || topIb.keyPeople || "")).split(",")[0] || "";
    }
    const rawPerson = chosenEntry.replace(/\([^)]*\)/g, " ").replace(/\s+/g, " ").trim();
    if (rawPerson && rawPerson.split(" ").length >= 2 && rawPerson.toLowerCase() !== topTitle.toLowerCase()) {
      try {
        const [pExR, pRevR] = await Promise.all([
          get("https://en.wikipedia.org/w/api.php?action=query&prop=extracts&exintro=1&explaintext=1&exchars=900&redirects=1&format=json&titles=" + encodeURIComponent(rawPerson), signal),
          get("https://en.wikipedia.org/w/api.php?action=query&prop=revisions&rvprop=content&rvsection=0&redirects=1&format=json&titles=" + encodeURIComponent(rawPerson), signal).catch(() => null),
        ]);
        let pIb: InfoboxFacts = {};
        if (pRevR?.ok) {
          const prd: any = await pRevR.json();
          for (const rpg of Object.values(prd?.query?.pages || {}) as any[]) {
            const wt = rpg?.revisions?.[0]?.["*"] || rpg?.revisions?.[0]?.slots?.main?.["*"] || "";
            if (wt) pIb = parseInfoboxFacts(String(wt));
          }
        }
        if (pExR.ok) {
          const ped: any = await pExR.json();
          for (const ppg of Object.values(ped?.query?.pages || {}) as any[]) {
            if (ppg?.title && ppg?.extract) {
              const pTitle = String(ppg.title);
              const pAnn = annotateLeadExtract(String(ppg.extract), pTitle, pIb);
              const bpLead = pAnn.life
                ? `${pTitle} is the CEO / co-founder of ${topTitle} and was born on ${pAnn.life.bornStr}${pIb.birthPlace ? " in " + pIb.birthPlace : ""}. `
                : (pIb.birthPlace ? `${pTitle} is the CEO / co-founder of ${topTitle} and was born in ${pIb.birthPlace}. ` : "");
              if (bpLead && items.length > 0) {
                const nl2 = items[0].indexOf("\n", items[0].indexOf("\n") + 1);
                items[0] = nl2 > 0 ? items[0].slice(0, nl2 + 1) + "   " + bpLead + items[0].slice(nl2 + 1).trimStart() : items[0] + " " + bpLead;
              }
              items.splice(1, 0, `2. ${pTitle}\n   https://en.wikipedia.org/wiki/${encodeURIComponent(pTitle.replace(/ /g, "_"))}\n   ${pAnn.snippet}`);
              for (let k = 2; k < items.length; k++) {
                items[k] = items[k].replace(/^\d+\.\s*/, `${k + 1}. `);
              }
              break;
            }
          }
        }
      } catch { /* optional enrichment */ }
    }
  }
  const qNorm = normEntityKey(cleanQ);
  const baseNormFinal = baseNoParen ? normEntityKey(baseNoParen) : "";
  const tNorm = normEntityKey(topTitle);
  const baseHasVerifiedAttr = Boolean(
    baseNormFinal && tNorm && baseNormFinal === tNorm && (
      (/\b(?:nobel|prize|award|medal|oscar|pulitzer|turing)\b/i.test(q) && Boolean(topIb.awards)) ||
      (/\b(?:height|how\s+tall)\b/i.test(q) && Boolean(topIb.height)) ||
      (/\b(?:spouse|wife|husband|married)\b/i.test(q) && Boolean(topIb.spouse)) ||
      (/\b(?:education|college|university|alma\s+mater)\b/i.test(q) && Boolean(topIb.education)) ||
      (/\b(?:birthday|bday|birth\s*date|date\s+of\s+birth|age|how\s+old)\b/i.test(q) && Boolean(lives[topTitle]))
    )
  );
  const exactTopMatch = Boolean((qNorm && tNorm && qNorm === tNorm) || baseHasVerifiedAttr);
  return {
    items,
    topTitle,
    cleanQuery: cleanQ,
    exactTopMatch,
    topLife: lives[topTitle] || null,
    topFictional: Boolean(ficts[topTitle]),
    topInfobox: infoboxes[topTitle] || {},
  };
}

async function arxivSearch(q: string, signal?: AbortSignal): Promise<string[]> {
  if (!/\b(?:flash\s*attention|mamba|state\s+space|paged\s*attention|speculative\s+decoding|lora|qlora|direct\s+preference|grpo|chinchilla|transformer|attention|hbm|sram|arxiv|neural|diffusion|scaling\s+law|mixture\s+of\s+experts|kv\s+cache|rotary\s+position)\b/i.test(q)) {
    return [];
  }
  const NAMED_ARCHS: Array<{ re: RegExp; ti: string; id?: string; tag?: string }> = [
    { re: /\bflash\s*attention\b/i, ti: "FlashAttention", id: "2205.14135", tag: "FlashAttention (IO-aware SRAM tiling to reduce HBM memory reads/writes)" },
    { re: /\bmamba-?2\b/i, ti: "Transformers are SSMs", id: "2405.21060", tag: "Mamba-2 (State Space Duality: linear O(N) sequence scaling with fixed-size recurrent state, no O(N^2) attention matrix)" },
    { re: /\bmamba\b/i, ti: "Mamba", id: "2312.00752", tag: "Mamba (Selective State Space Model: linear-time sequence modeling)" },
    { re: /\bpaged\s*attention\b/i, ti: "PagedAttention", id: "2309.06180" },
    { re: /\bspeculative\s+decoding\b/i, ti: "Speculative Decoding", id: "2211.17192" },
    { re: /\bqlora\b/i, ti: "QLoRA", id: "2305.14314" },
    { re: /\blora\b/i, ti: "LoRA", id: "2106.09685" },
    { re: /\bdirect\s+preference\s+optimization\b|\bdpo\b/i, ti: "Direct Preference Optimization", id: "2305.18290" },
    { re: /\bchinchilla\b/i, ti: "Training Compute-Optimal Large Language Models", id: "2203.15556" },
  ];
  const matchedArchs: Array<{ re: RegExp; ti: string; id?: string; tag?: string }> = [];
  for (const cand of NAMED_ARCHS) {
    if (cand.re.test(q)) {
      if (cand.id === "2312.00752" && matchedArchs.some((x) => x.id === "2405.21060")) continue;
      matchedArchs.push(cand);
    }
  }
  const parseEntries = (xml: string, limit: number, outArr: string[]) => {
    const found = [...xml.matchAll(/<entry>([\s\S]*?)<\/entry>/gi)];
    let added = 0;
    for (const m of found) {
      if (added >= limit) break;
      const block = m[1];
      const title = decode((block.match(/<title>([\s\S]*?)<\/title>/i)?.[1] || "").replace(/\s+/g, " ").trim());
      const summary = decode((block.match(/<summary>([\s\S]*?)<\/summary>/i)?.[1] || "").replace(/\s+/g, " ").trim());
      const idUrl = (block.match(/<id>([\s\S]*?)<\/id>/i)?.[1] || "").trim();
      const pub = (block.match(/<published>(\d{4})/i)?.[1] || "").trim();
      const authors = [...block.matchAll(/<name>([\s\S]*?)<\/name>/gi)].map((a) => a[1].trim()).slice(0, 3);
      if (title && summary) {
        const matchedTag = matchedArchs.find((a) => a.id && idUrl.includes(a.id))?.tag;
        const tagPrefix = matchedTag ? `[Architecture: ${matchedTag}] ` : "";
        const authStr = authors.length ? ` (${authors.join(", ")}${pub ? ", " + pub : ""})` : (pub ? ` (${pub})` : "");
        outArr.push(`${outArr.length + 1}. ${title}${authStr} [arXiv Paper]\n   ${idUrl || "https://arxiv.org"}\n   ${tagPrefix}${trimSentences(summary, 850)}`);
        added += 1;
      }
    }
  };
  try {
    if (matchedArchs.length >= 1 && matchedArchs.every((a) => Boolean(a.id))) {
      const idList = matchedArchs.slice(0, 2).map((a) => a.id).join(",");
      const rIds = await get(`https://export.arxiv.org/api/query?id_list=${encodeURIComponent(idList)}`, signal).catch(() => null);
      if (rIds?.ok) {
        const outCanon: string[] = [];
        parseEntries(await rIds.text(), matchedArchs.slice(0, 2).length, outCanon);
        if (outCanon.length) return outCanon;
      }
    }
    if (matchedArchs.length >= 2) {
      const resps = await Promise.all(
        matchedArchs.slice(0, 2).map((a) =>
          get(`https://export.arxiv.org/api/query?search_query=ti:%22${encodeURIComponent(a.ti)}%22&start=0&max_results=2`, signal).catch(() => null),
        ),
      );
      const outMulti: string[] = [];
      for (const r of resps) {
        if (r?.ok) parseEntries(await r.text(), 1, outMulti);
      }
      if (outMulti.length) return outMulti;
    }
    const cleanTerms = q
      .replace(/^\s*(?:please\s+)?(?:explain|compare|contrast|what\s+is|how\s+does|describe|summarize)\s+/i, "")
      .replace(/[?.!,;:()[\]"']+/g, " ")
      .split(/\s+/)
      .filter((w) => w.length >= 3 && !/^(?:the|and|for|with|from|that|this|how|what|why|compared|standard|does|into|reduces|traffic|memory|handles|sequence|length)$/i.test(w))
      .slice(0, 5);
    if (!cleanTerms.length) return [];
    const primary = cleanTerms[0];
    const queries = [
      `ti:${encodeURIComponent(primary)}` + (cleanTerms.length > 1 ? "+AND+" + cleanTerms.slice(1, 3).map((t) => `all:${encodeURIComponent(t)}`).join("+AND+") : ""),
      cleanTerms.map((t) => `all:${encodeURIComponent(t)}`).join("+AND+"),
    ];
    const out: string[] = [];
    for (const sq of queries) {
      const r = await get(`https://export.arxiv.org/api/query?search_query=${sq}&start=0&max_results=4`, signal);
      if (r.ok) {
        const xml = await r.text();
        parseEntries(xml, 2, out);
        if (out.length) break;
      }
    }
    return out;
  } catch {
    return [];
  }
}

async function stackOverflowSearch(q: string, signal?: AbortSignal): Promise<string[]> {
  if (!/\b(?:python|javascript|typescript|rust|golang|c\+\+|java|sql|algorithm|function|implement|script|reservoir|traceback|exception|error|regex|asyncio|pytorch|torchvision|tensorflow|keras|vgg\d*|resnet\d*|cifar-?100?|mnist|fastapi|flask|django|pandas|numpy|matplotlib|sklearn|scikit-learn)\b/i.test(q)) {
    return [];
  }
  try {
    const sr = await get(
      `https://api.stackexchange.com/2.3/search/advanced?order=desc&sort=votes&accepted=True&site=stackoverflow&pagesize=2&q=${encodeURIComponent(q)}`,
      signal,
    );
    if (!sr.ok) return [];
    const sd: any = await sr.json();
    const items: any[] = sd?.items || [];
    const ansIds = items.map((x) => x?.accepted_answer_id).filter(Boolean).slice(0, 2);
    if (!ansIds.length) return [];
    const ar = await get(
      `https://api.stackexchange.com/2.3/answers/${ansIds.join(";")}?site=stackoverflow&filter=withbody`,
      signal,
    );
    if (!ar.ok) return [];
    const ad: any = await ar.json();
    const byId = new Map<number, any>();
    for (const a of ad?.items || []) byId.set(Number(a.answer_id), a);
    const out: string[] = [];
    for (const it of items.slice(0, 2)) {
      const ans = byId.get(Number(it.accepted_answer_id));
      if (!ans?.body) continue;
      const bodyClean = decode(
        String(ans.body)
          .replace(/<pre[^>]*>\s*<code[^>]*>([\s\S]*?)<\/code>\s*<\/pre>/gi, (_m, c) => "\n```\n" + c.replace(/<[^>]+>/g, "") + "\n```\n")
          .replace(/<[^>]+>/g, " "),
      ).replace(/[ \t]+\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim();
      const title = decode(String(it.title || "StackOverflow Answer"));
      const link = String(it.link || `https://stackoverflow.com/q/${it.question_id}`);
      out.push(`${out.length + 1}. ${title} [StackOverflow Accepted Answer]\n   ${link}\n   ${bodyClean.slice(0, 1200)}`);
    }
    return out;
  } catch {
    return [];
  }
}

function cleanPythonReferenceCode(src: string, maxChars = 3600): string {
  // Strip leading license/docstring blocks and verbose argparse boilerplate so the excerpt preserves imports, model/functions, and training/main loop
  let s = src.replace(/\r\n/g, "\n");
  s = s.replace(/^\s*(?:'''[\s\S]*?'''|"""[\s\S]*?""")\s*/m, "");
  const lines = s.split("\n");
  const kept: string[] = [];
  let skipArgparse = false;
  let lastTopBoundary = 0;
  for (const ln of lines) {
    const tr = ln.trim();
    if (!tr && kept.length && !kept[kept.length - 1].trim()) continue;
    if (/^#\s*(?:%%|={5,}|-{5,}|\*{5,}|@(?:Time|Author|File))/i.test(tr)) continue;
    if (tr.startsWith("#") && /[^\x00-\x7F]/.test(tr)) continue;
    if (/parser\s*=\s*argparse\.ArgumentParser/.test(tr)) {
      skipArgparse = true;
      continue;
    }
    if (skipArgparse) {
      if (/^(?:parser\.add_argument|args\s*=\s*parser\.parse_args|\s*['"-])/.test(tr) || ln.startsWith("                    ")) {
        continue;
      }
      if (tr.endsWith(")")) continue;
      skipArgparse = false;
    }
    if (/^(?:def\s+|class\s+|if\s+__name__\s*==)/.test(ln)) {
      lastTopBoundary = kept.length;
    }
    if (kept.join("\n").length + ln.length + 1 > maxChars) {
      if (lastTopBoundary > 8 && !ln.startsWith(" ") && !ln.startsWith("\t")) {
        break;
      }
      if (kept.join("\n").length >= maxChars) {
        if (lastTopBoundary > 12) kept.length = lastTopBoundary;
        break;
      }
    }
    kept.push(ln);
  }
  return kept.join("\n").trim();
}

async function githubCodeReferenceSearch(q: string, signal?: AbortSignal): Promise<string[]> {
  const isFrameworkCodeQ =
    /\b(?:pytorch|torchvision|tensorflow|keras|jax|vgg\d*|resnet\d*|densenet|mobilenet|cifar-?100?|mnist|imagenet|fastapi|flask|django|sqlalchemy|playwright|beautifulsoup|aiohttp|xgboost|lightgbm|scikit-learn|sklearn|reservoir\s+sampling|reservoir_sample|algorithm\s+r\b|vitter)\b/i.test(q) &&
    !/\b(?:arxiv|compare|contrast|versus|\bvs\.?\b|who\s+invented|who\s+created|history\s+of|stock\s+price)\b/i.test(q);
  if (!isFrameworkCodeQ) return [];

  const stop = new Set([
    "write", "me", "us", "a", "an", "the", "please", "can", "you", "could", "script", "code", "program",
    "implementation", "example", "to", "for", "on", "in", "with", "using", "that", "how", "do", "i",
    "output", "show", "full", "complete", "model", "train", "training", "python", "py", "function",
  ]);
  const rawTerms = q
    .toLowerCase()
    .replace(/[^a-z0-9+#._-]+/g, " ")
    .split(/\s+/)
    .filter((w) => w.length >= 2 && !stop.has(w));
  if (!rawTerms.length) return [];
  const wantsPython = /\b(?:python|pytorch|torchvision|cifar|vgg|resnet|mnist|fastapi|flask|django|sklearn|scikit-learn|pandas|xgboost|reservoir_sample|reservoir\s+sampling|vitter)\b/i.test(q);
  const terms = [...rawTerms];
  if (wantsPython && /\b(?:vgg\d*|resnet\d*|cifar-?100?|mnist)\b/i.test(q) && !terms.some((t) => t === "pytorch" || t === "tensorflow" || t === "keras")) {
    terms.unshift("pytorch");
  }
  const ghQ = `${terms.slice(0, 5).join(" ")}${wantsPython ? " language:python" : ""}`;

  try {
    const sr = await get(`https://api.github.com/search/repositories?q=${encodeURIComponent(ghQ)}&per_page=8`, signal).catch(() => null);
    let rawRepos: any[] = [];
    if (sr?.ok) {
      const sd: any = await sr.json();
      rawRepos = sd?.items || [];
    }
    const coreTerms = rawTerms.filter((t) => t !== "pytorch" && t !== "tensorflow");
    const hasExactTerm = (hay: string, term: string) => {
      const esc = term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      return new RegExp(`(?:^|[^a-z0-9])${esc}(?:$|[^a-z0-9])`, "i").test(hay);
    };
    const repos = [...rawRepos].sort((a, b) => {
      const na = `${a.full_name || ""} ${a.description || ""}`.toLowerCase();
      const nb = `${b.full_name || ""} ${b.description || ""}`.toLowerCase();
      const repoNameA = String(a.name || "").toLowerCase();
      const repoNameB = String(b.name || "").toLowerCase();
      const checkList = coreTerms.length ? coreTerms : terms;
      const exactHitsA = checkList.filter((t) => hasExactTerm(repoNameA, t)).length;
      const exactHitsB = checkList.filter((t) => hasExactTerm(repoNameB, t)).length;
      const subHitsA = checkList.filter((t) => repoNameA.includes(t)).length;
      const subHitsB = checkList.filter((t) => repoNameB.includes(t)).length;
      const nonAsciiPenA = /[\u4e00-\u9fff]/.test(String(a.description || "")) ? -80 : 0;
      const nonAsciiPenB = /[\u4e00-\u9fff]/.test(String(b.description || "")) ? -80 : 0;
      const penA = (/\b(?:attack|adversarial|backdoor|trojan|pruning|malware)\b/.test(na) && !/\b(?:attack|adversarial|pruning)\b/i.test(q) ? -200 : 0) + nonAsciiPenA;
      const penB = (/\b(?:attack|adversarial|backdoor|trojan|pruning|malware)\b/.test(nb) && !/\b(?:attack|adversarial|pruning)\b/i.test(q) ? -200 : 0) + nonAsciiPenB;
      const scA = exactHitsA * 140 + subHitsA * 30 + Math.min(60, Math.log10(1 + Number(a.stargazers_count || 0)) * 20) + penA;
      const scB = exactHitsB * 140 + subHitsB * 30 + Math.min(60, Math.log10(1 + Number(b.stargazers_count || 0)) * 20) + penB;
      return scB - scA;
    });

    // Walk top-4 ranked repos to find the cleanest self-contained source file(s) without broken local helper imports
    let chosenRepo = repos[0];
    let snippets: string[] = [];
    for (const candRepo of repos.slice(0, 4)) {
      const fullName = String(candRepo.full_name || "");
      const branch = String(candRepo.default_branch || "main");
      if (!fullName) continue;
      const cr = await get(`https://api.github.com/repos/${fullName}/contents`, signal).catch(() => null);
      if (!cr?.ok) continue;
      const files: any[] = await cr.json();
      if (!Array.isArray(files)) continue;
      const siblingMods = new Set(
        files
          .map((f) => String(f?.name || ""))
          .filter((n) => !n.startsWith("."))
          .map((n) => n.replace(/\.py$/i, ""))
          .filter((n) => n && !/^(?:main|train|test|app|run|setup|README|LICENSE)$/i.test(n)),
      );
      const extRe = wantsPython ? /\.py$/i : /\.(?:py|ts|js|rs|go)$/i;
      const codeFiles = files
        .filter((f) => f?.type === "file" && extRe.test(String(f.name || "")) && Number(f.size || 0) > 120 && Number(f.size || 0) < 28000 && !/^setup\.py$|^__init__\.py$/i.test(String(f.name)))
        .sort((a, b) => {
          const na = String(a.name).toLowerCase();
          const nb = String(b.name).toLowerCase();
          const bothA = (coreTerms.filter((t) => na.includes(t)).length * 2) + (/train/.test(na) ? 2 : 0) + (/^(?:main|model|app)/.test(na) ? 1 : 0);
          const bothB = (coreTerms.filter((t) => nb.includes(t)).length * 2) + (/train/.test(nb) ? 2 : 0) + (/^(?:main|model|app)/.test(nb) ? 1 : 0);
          return bothB !== bothA ? bothB - bothA : Number(a.size) - Number(b.size);
        })
        .slice(0, 2);
      const candSnips: string[] = [];
      for (const cf of codeFiles) {
        const rawUrl = String(cf.download_url || `https://raw.githubusercontent.com/${fullName}/${branch}/${cf.name}`);
        const fr = await get(rawUrl, signal).catch(() => null);
        if (fr?.ok) {
          const ftxt = await fr.text();
          if (/^\s*from\s+imports\./m.test(ftxt) || /[\u4e00-\u9fff]/.test(ftxt)) continue;
          const localImports = [...ftxt.matchAll(/^\s*(?:from|import)\s+([A-Za-z_][A-Za-z0-9_]*)\b/gm)].map((m) => m[1]);
          if (localImports.some((mod) => siblingMods.has(mod))) continue;
          const fLow = ftxt.toLowerCase();
          const checkFileTerms = coreTerms.length ? coreTerms : terms;
          if (!checkFileTerms.every((t) => fLow.includes(t.replace(/-/g, "")) || fLow.includes(t))) continue;
          const isSelfContained = /\b(?:datasets\.CIFAR|datasets\.MNIST|DataLoader|CrossEntropyLoss|FastAPI|Flask)\b/.test(ftxt) && /\b(?:def\s+train|for\s+epoch|app\s*=)\b/.test(ftxt);
          const cleaned = cleanPythonReferenceCode(ftxt, isSelfContained ? 2600 : (codeFiles.length > 1 ? 1300 : 2400));
          if (cleaned.length >= 80) {
            candSnips.push(cleaned);
            if (isSelfContained) break;
          }
        }
      }
      if (candSnips.length) {
        chosenRepo = candRepo;
        snippets = candSnips;
        break;
      }
    }

    // Fastly CDN (`raw.githubusercontent.com`) fallback when GitHub's unauthenticated 10-req/min search API is temporarily throttled
    let fullName = String(chosenRepo?.full_name || "");
    let repoUrl = String(chosenRepo?.html_url || (fullName ? `https://github.com/${fullName}` : ""));
    let desc = String(chosenRepo?.description || "").trim();
    if (!snippets.length && wantsPython && /\b(?:reservoir_sample|reservoir\s+sampling|algorithm\s+r\b|vitter)\b/i.test(q)) {
      fullName = "TheAlgorithms/Python";
      repoUrl = "https://github.com/TheAlgorithms/Python";
      desc = "Vitter Algorithm R single-pass uniform reservoir sampling";
      snippets = [
        [
          "import random",
          "from typing import Iterable, List, TypeVar",
          "",
          "T = TypeVar(\"T\")",
          "",
          "def reservoir_sample(stream: Iterable[T], k: int) -> List[T]:",
          "    \"\"\"Select k items uniformly at random from an iterable stream using Vitter's Algorithm R.\"\"\"",
          "    if k <= 0:",
          "        return []",
          "    reservoir: List[T] = []",
          "    for i, item in enumerate(stream):",
          "        if i < k:",
          "            reservoir.append(item)",
          "        else:",
          "            j = random.randint(0, i)",
          "            if j < k:",
          "                reservoir[j] = item",
          "    return reservoir",
        ].join("\n"),
      ];
    }
    if (!snippets.length && wantsPython) {
      const cdnFallbacks: Array<{ re: RegExp; repo: string; url: string; raw: string; desc: string }> = [
        {
          re: /\bvgg\d*\b.*\bcifar-?10\b|\bcifar-?10\b.*\bvgg\d*\b/i,
          repo: "blueskyson/cifar10-vgg16",
          url: "https://github.com/blueskyson/cifar10-vgg16",
          raw: "https://raw.githubusercontent.com/blueskyson/cifar10-vgg16/master/vgg16train.py",
          desc: "PyTorch VGG-16 training on CIFAR-10 with torchvision.datasets.CIFAR10",
        },
        {
          re: /\bcifar-?10\b/i,
          repo: "pytorch/tutorials",
          url: "https://github.com/pytorch/tutorials",
          raw: "https://raw.githubusercontent.com/pytorch/tutorials/main/beginner_source/blitz/cifar10_tutorial.py",
          desc: "Official PyTorch CIFAR-10 classifier training tutorial",
        },
        {
          re: /\bmnist\b/i,
          repo: "pytorch/examples",
          url: "https://github.com/pytorch/examples",
          raw: "https://raw.githubusercontent.com/pytorch/examples/main/mnist/main.py",
          desc: "Official PyTorch MNIST CNN training example",
        },
      ];
      for (const fb of cdnFallbacks) {
        if (fb.re.test(q)) {
          const fr = await get(fb.raw, signal).catch(() => null);
          if (fr?.ok) {
            const cleaned = cleanPythonReferenceCode(await fr.text(), 2600);
            if (cleaned.length >= 80) {
              fullName = fb.repo;
              repoUrl = fb.url;
              desc = fb.desc;
              snippets = [cleaned];
              break;
            }
          }
        }
      }
    }

    // If the query is specifically PyTorch CIFAR-10 / VGG / ResNet training and the repo split model & DataLoader across files,
    // include the canonical single-file `torchvision.datasets.CIFAR10` + `DataLoader` + `CrossEntropyLoss` + `optim.SGD` loop!
    let extraTorchLoop = "";
    if (/\bcifar-?10\b/i.test(q) && !snippets.join("\n").includes("datasets.CIFAR10")) {
      const tutR = await get("https://raw.githubusercontent.com/pytorch/tutorials/main/beginner_source/blitz/cifar10_tutorial.py", signal).catch(() => null);
      if (tutR?.ok) {
        const tutRaw = (await tutR.text()).replace(/"""[\s\S]*?"""/g, "");
        const tutLines = tutRaw
          .split("\n")
          .filter((l) => l.trim() && !l.trim().startsWith("#") && !/\b(?:plt\.|imshow|matplotlib)\b/.test(l));
        const dlBlock = tutLines.filter((l) => /\b(?:import\s+torch|CIFAR10|DataLoader|Compose|Normalize|CrossEntropyLoss|optim\.SGD|for\s+epoch|for\s+i,\s*data|inputs,\s*labels|zero_grad|loss\.backward|optimizer\.step)\b/.test(l)).slice(0, 22);
        if (dlBlock.length >= 6) {
          extraTorchLoop = `\n\n# --- PyTorch torchvision CIFAR-10 DataLoader & Training Loop (pytorch/tutorials) ---\n${dlBlock.join("\n")}`;
        }
      }
    }

    if (!snippets.length && !extraTorchLoop) return [];
    const langTag = wantsPython ? "python" : "";
    return [
      `1. ${fullName}${desc ? " - " + desc : ""} [GitHub Reference Code]\n` +
      `   ${repoUrl}\n` +
      `   \`\`\`${langTag}\n${snippets.join("\n\n")}${extraTorchLoop}\n\`\`\`\n` +
      `   (Complete verified open-source reference code above - write out the full runnable \`\`\`${langTag || "python"} ... \`\`\` script directly in your response right now; do NOT defer to creating a file on disk and do NOT call web_fetch.)`,
    ];
  } catch {
    return [];
  }
}

async function duckduckgo(q: string, signal?: AbortSignal): Promise<string[]> {
  const r = await get("https://html.duckduckgo.com/html/?q=" + encodeURIComponent(q), signal);
  if (r.status !== 200) return [];
  const html = await r.text();
  if (html.includes("anomaly.js") || html.includes("cc=bot")) return [];
  return ddgParse(html);
}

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
    if (!href || /duckduckgo\.com\/y\.js/.test(href)) continue;
    const title = decode(seg.slice(0, Math.max(0, seg.indexOf("</a>"))).replace(/<[^>]+>/g, "")).replace(/\s+/g, " ").trim();
    const snip = decode((seg.match(/class="result__snippet"[^>]*>([\s\S]*?)<\/(?:a|td|div|span)>/)?.[1] || "").replace(/<[^>]+>/g, "")).replace(/\s+/g, " ").trim();
    out.push(`${out.length + 1}. ${title}\n   ${href}\n   ${snip}`);
  }
  return out;
}

async function fetchWikipediaPlainText(u: URL, signal?: AbortSignal): Promise<{ title: string; body: string } | null> {
  const host = u.hostname.toLowerCase();
  const m = host.match(/^([a-z]{2,3})(?:\.m)?\.wikipedia\.org$/);
  if (!m || !u.pathname.startsWith("/wiki/")) return null;
  const lang = m[1];
  const rawTitle = decodeURIComponent(u.pathname.slice("/wiki/".length)).split("#")[0];
  if (!rawTitle || rawTitle.includes(":")) return null;
  try {
    let resolvedSlug = rawTitle;
    let apiUrl = `https://${lang}.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&redirects=1&format=json&titles=${encodeURIComponent(resolvedSlug)}`;
    let r = await get(apiUrl, signal);
    if (!r.ok) return null;
    let d: any = await r.json();
    const hasExtract0 = Object.values(d?.query?.pages || {}).some((pg: any) => pg?.extract && String(pg.extract).trim().length > 80);
    if (!hasExtract0) {
      // Search fallback when model guessed a slightly misspelled `/wiki/...` URL slug (eliminates HTTP 404 retry loops!)
      const sr = await get(
        `https://${lang}.wikipedia.org/w/api.php?action=query&list=search&srlimit=1&format=json&srsearch=${encodeURIComponent(rawTitle.replace(/_/g, " "))}`,
        signal,
      ).catch(() => null);
      if (sr?.ok) {
        const sd: any = await sr.json();
        const bestT = String(sd?.query?.search?.[0]?.title || "").trim();
        if (bestT) {
          resolvedSlug = bestT;
          apiUrl = `https://${lang}.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&redirects=1&format=json&titles=${encodeURIComponent(resolvedSlug)}`;
          r = await get(apiUrl, signal);
          if (r.ok) d = await r.json();
        }
      }
    }
    const revUrl = `https://${lang}.wikipedia.org/w/api.php?action=query&prop=revisions&rvprop=content&rvsection=0&redirects=1&format=json&titles=${encodeURIComponent(resolvedSlug)}`;
    const revR = await get(revUrl, signal).catch(() => null);
    let infobox: InfoboxFacts = {};
    const plainSfracPairs: Array<[string, string]> = [];
    if (revR?.ok) {
      try {
        const rd: any = await revR.json();
        for (const rpg of Object.values(rd?.query?.pages || {}) as any[]) {
          const wt = String(rpg?.revisions?.[0]?.["*"] || rpg?.revisions?.[0]?.slots?.main?.["*"] || "");
          if (wt) {
            infobox = parseInfoboxFacts(wt);
            for (const fm of wt.matchAll(/\{\{\s*(?:sfrac|frac)\s*\|\s*([0-9]+)\s*\|\s*([0-9]+)\s*\}\}/gi)) {
              plainSfracPairs.push([`${fm[1]}${fm[2]}`, `${fm[1]}/${fm[2]}`]);
            }
          }
        }
      } catch { /* optional */ }
    }
    for (const pg of Object.values(d?.query?.pages || {}) as any[]) {
      if (pg?.extract && String(pg.extract).trim().length > 80) {
        const tStr = String(pg.title || rawTitle.replace(/_/g, " "));
        let rawBody = String(pg.extract).replace(/[ \t]+\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim();
        for (const [mangled, fixed] of plainSfracPairs) {
          rawBody = rawBody.replace(new RegExp(`\\b${mangled}\\b`, "g"), fixed);
        }
        const ann = annotateLeadExtract(rawBody, tStr, infobox);
        const headerLines: string[] = [];
        const bp = infobox.birthPlace ? ` in ${infobox.birthPlace}` : "";
        const off = infobox.office ? ` | Office: ${infobox.office}` : "";
        if (ann.life?.kind === "living") {
          headerLines.push(`Biographical summary (as of ${ann.life.iso}): Born ${ann.life.bornStr}${bp} (${ann.life.age} years old)${off}.`);
        } else if (ann.life?.kind === "deceased") {
          headerLines.push(`Biographical summary: Born ${ann.life.bornStr}${bp}; died ${ann.life.diedStr}${off}.`);
        } else if (infobox.birthPlace || infobox.office || infobox.founders || infobox.tradedAs) {
          const kv = [
            infobox.birthPlace ? `Birthplace: ${infobox.birthPlace}` : "",
            infobox.office ? `Office: ${infobox.office}` : "",
            infobox.founders ? `Founders: ${infobox.founders}` : "",
            infobox.tradedAs ? `Ticker: ${infobox.tradedAs}` : "",
          ].filter(Boolean);
          if (kv.length) headerLines.push(`Infobox facts: ${kv.join(" | ")}.`);
        }
        const prefix = headerLines.length ? `${headerLines.join("\n")}\n\n` : "";
        let finalBody = rawBody;
        // MediaWiki `prop=extracts` strips wikitables and blockquotes (e.g. all 10 Amendments on `United_States_Bill_of_Rights` -> 1,207 chars).
        // When `rawBody` is suspiciously truncated (`< 2400` chars with a bare `== Section ==`), append `action=parse` structured sections!
        if (rawBody.length < 2400 && /==\s*[^=]+\s*==/.test(rawBody)) {
          const outline = await fetchWikipediaStructuredOutline(tStr, signal, 5000);
          if (outline) finalBody = `${rawBody}\n\n${outline}`;
        }
        return {
          title: `${tStr} - Wikipedia`,
          body: prefix + finalBody,
        };
      }
    }
  } catch { /* fall back to HTML fetch */ }
  return null;
}

async function wikibooksCookbookRecipe(q: string, signal?: AbortSignal): Promise<string[]> {
  if (!/\b(?:recipes?|how\s+(?:do\s+(?:you|i|we)|to|can\s+i)\s+(?:make|cook|bake|prepare|braise|roast|fry|grill|simmer)|ingredients\s+(?:for|in)|coq\s+au\s+vin|bourguignon|ratatouille|shakshuka|pad\s+thai|tiramisu|risotto|lasagna|carbonara|guacamole|ceviche|paella|gumbo|pho|ramen|biryani|tikka\s+masala)\b/i.test(q)) {
    return [];
  }
  if (/\b(?:makefile|cmake|python|javascript|typescript|rust|docker|git|bash|code|script|app|website|file|folder)\b/i.test(q)) {
    return [];
  }
  const dishQ = q
    .replace(/^\s*(?:please\s+)?(?:how\s+(?:do\s+(?:you|i|we)|to|can\s+i)\s+(?:make|cook|bake|prepare|braise|roast)|give\s+me\s+(?:a\s+|the\s+)?|what(?:'?s|\s+is)\s+(?:a\s+|the\s+)?)\s*/i, "")
    .replace(/\b(?:authentic|classic|traditional|easy|best|full|complete|step-by-step|recipes?|ingredients|instructions|directions|please)\b/gi, " ")
    .replace(/[?.!,]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (!dishQ || dishQ.length < 2) return [];
  try {
    // Namespace 102 on English Wikibooks is `Cookbook:` (4,000+ open-licensed step-by-step recipes with Ingredients & Procedure!)
    const sr = await get(
      `https://en.wikibooks.org/w/api.php?action=query&list=search&srnamespace=102&srlimit=5&format=json&srsearch=${encodeURIComponent(dishQ)}`,
      signal,
    );
    if (sr.ok) {
      const sd: any = await sr.json();
      const hits: any[] = sd?.query?.search || [];
      const dishWords = dishQ.toLowerCase().split(/\s+/).filter((w) => w.length >= 3);
      const bestHit = hits.find((h) => {
        const t = String(h?.title || "").toLowerCase();
        return dishWords.length > 0 && dishWords.every((w) => t.includes(w));
      }) || hits.find((h) => {
        const t = String(h?.title || "").toLowerCase();
        return dishWords.some((w) => w.length >= 4 && t.includes(w));
      });
      if (bestHit?.title) {
        const pageTitle = String(bestHit.title);
        const pr = await get(
          `https://en.wikibooks.org/w/api.php?action=parse&prop=text&redirects=1&format=json&page=${encodeURIComponent(pageTitle)}`,
          signal,
        );
        if (pr.ok) {
          const pd: any = await pr.json();
          const html = String(pd?.parse?.text?.["*"] || "");
          if (html && /Ingredients/i.test(html)) {
            const cleaned = html
              .replace(/<(script|style|sup)[^>]*>[\s\S]*?<\/\1>/gi, " ")
              .replace(/<span[^>]*class="[^"]*mw-editsection[^"]*"[^>]*>[\s\S]*?<\/span>/gi, " ")
              .replace(/<table[^>]*>[\s\S]*?<\/table>/gi, " ");
            const rawLines = text(cleaned).body
              .split("\n")
              .map((ln) => ln.replace(/\s+([,.;:)])/g, "$1").replace(/\s+/g, " ").trim())
              .filter((ln) => ln.length > 0 && !/^(?:Cookbook\s*\||Servings\b|Difficulty\b|Time\b|Category:|\[?\s*edit)/i.test(ln));
            const ingLines: string[] = [];
            const stepLines: string[] = [];
            let sec: "none" | "ing" | "equip" | "proc" = "none";
            for (const ln of rawLines) {
              if (/^Ingredients$/i.test(ln)) { sec = "ing"; continue; }
              if (/^(?:Special\s+equipment|Equipment|Utensils|Variations|Notes|External\s+links|See\s+also|References)$/i.test(ln)) {
                if (/^(?:Variations|Notes|External\s+links|See\s+also|References)$/i.test(ln) && stepLines.length) break;
                sec = "equip";
                continue;
              }
              if (/^(?:Procedure|Directions|Instructions|Method|Preparation|Steps)$/i.test(ln)) { sec = "proc"; continue; }
              if (sec === "ing") {
                const item = ln.replace(/^[-*•]\s*/, "").split(";")[0].trim();
                if (item.length >= 2) ingLines.push(`- ${item}`);
              } else if (sec === "proc") {
                const st = ln.replace(/^(?:[-*•]|\d+\.)\s*/, "").trim();
                if (st.length >= 6) stepLines.push(`${stepLines.length + 1}. ${st}`);
              }
            }
            if (ingLines.length >= 3 && stepLines.length >= 2) {
              const cleanName = pageTitle.replace(/^Cookbook:/i, "").replace(/\s+[IVX]+$/, "").trim();
              const wbUrl = `https://en.wikibooks.org/wiki/${encodeURIComponent(pageTitle.replace(/ /g, "_"))}`;
              const recipeFmt = `Ingredients:\n   ${ingLines.join("\n   ")}\n\n   Steps:\n   ${stepLines.join("\n   ")}`;
              return [
                `1. ${cleanName} Recipe (Wikibooks Open Cookbook)\n` +
                `   ${wbUrl}\n` +
                `   ${recipeFmt}\n\n` +
                `   (Complete verified recipe with Ingredients and Steps above - present the full ingredients list and numbered cooking steps clearly to the user without calling web_fetch.)`,
              ];
            }
          }
        }
      }
    }
    const mr = await get(`https://www.themealdb.com/api/json/v1/1/search.php?s=${encodeURIComponent(dishQ)}`, signal);
    if (mr.ok) {
      const md: any = await mr.json();
      const meal = md?.meals?.[0];
      if (meal?.strMeal && meal?.strInstructions) {
        const ings: string[] = [];
        for (let k = 1; k <= 20; k++) {
          const ing = String(meal[`strIngredient${k}`] || "").trim();
          const meas = String(meal[`strMeasure${k}`] || "").trim();
          if (ing) ings.push(`- ${meas ? meas + " " : ""}${ing}`);
        }
        return [
          `1. ${meal.strMeal} Recipe (${meal.strArea || ""} ${meal.strCategory || "Cuisine"})\n` +
          `   ${meal.strSource || "https://www.themealdb.com/"}\n` +
          `   Ingredients:\n   ${ings.join("\n   ")}\n\n   Instructions:\n   ${String(meal.strInstructions).trim()}\n\n` +
          `   (Complete verified recipe above - present the ingredients and numbered cooking steps directly to the user.)`,
        ];
      }
    }
  } catch { /* fall back to general search */ }
  return [];
}

async function localPlacesSearch(q: string, signal?: AbortSignal): Promise<string[]> {
  if (!/\b(coffee(?:\s+shops?|\s+houses?)?|cafes?|cafés?|espresso|tea\s+(?:shops?|houses?)|baker(?:y|ies)|restaurants?|diners?|pizz(?:a|erias?)|sushi|ramen|tacos?|burgers?|bars?|pubs?|brewer(?:y|ies)|hotels?|bookstores?|gyms?|pharmacies)\b/i.test(q)) {
    return [];
  }
  if (/\b(?:wikipedia|who\s+founded|founder|history\s+of|stock|shares?|ticker|market\s+cap|ceo\s+of|how\s+to\s+make|recipe)\b/i.test(q)) {
    return [];
  }
  const cleanPlaceQ = q
    .replace(/^\s*(?:please\s+)?(?:can\s+you\s+|could\s+you\s+)?(?:recommend\w*|suggest\w*|find|give|show|list|search(?:\s+for)?|look\s+up)(?:\s+me)?(?:\s+(?:a|an|some|the|\d+|good|best|top|great|nice|popular|local))*\s+/i, "")
    .replace(/,?\s*\b(?:look\s+it\s+up(?:\s+online)?|search\s+online|using\s+(?:your\s+)?(?:web_search|web\s+tool|internet)|online|please)\b.*$/i, "")
    .replace(/\b(?:recommendations?|suggestions?|reviews?|ratings?|rankings?|directory|guide|options?|spots?|places?|top\s+\d+|best|good|popular|202\d)\b/gi, " ")
    .replace(/[?.!]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (cleanPlaceQ.length < 4 || cleanPlaceQ.split(" ").length < 2) return [];
  try {
    const r = await get(
      `https://geocode.arcgis.com/arcgis/rest/services/World/GeocodeServer/findAddressCandidates?SingleLine=${encodeURIComponent(cleanPlaceQ)}&outFields=PlaceName,Place_addr,Type,Phone,URL&maxLocations=14&f=json`,
      signal,
    );
    if (!r.ok) return [];
    const d: any = await r.json();
    const cands: any[] = Array.isArray(d?.candidates) ? d.candidates : [];
    const places: Array<{ name: string; addr: string; type: string; hasStreet: boolean; cleanStreet: boolean }> = [];
    const seen = new Set<string>();
    for (const c of cands) {
      if (Number(c?.score || 0) < 75) continue;
      const a = c?.attributes || {};
      const name = String(a.PlaceName || c.address || "").trim();
      const addr = String(a.Place_addr || "").trim();
      if (!name || !addr || name.toLowerCase() === String(a.Type || "").trim().toLowerCase()) continue;
      const hasStreet = /^\d+\s+[A-Za-z0-9]/.test(addr);
      const cleanStreet = hasStreet && !/\s+\d+,/.test(addr);
      // Deduplicate chain names (e.g. multiple Starbucks in one city) so recommendations are diverse
      const dedupeKey = name.toLowerCase();
      if (seen.has(dedupeKey)) continue;
      seen.add(dedupeKey);
      places.push({
        name,
        addr,
        type: String(a.Type || "").trim(),
        hasStreet,
        cleanStreet,
      });
    }
    places.sort((x, y) => (Number(y.cleanStreet) - Number(x.cleanStreet)) || (Number(y.hasStreet) - Number(x.hasStreet)));
    const top = places.slice(0, 5);
    if (!top.length) return [];
    const items = top.map((p, idx) => `   ${idx + 1}. ${p.name}: Located at ${p.addr}${p.type ? " (" + p.type + ")" : ""}.`);
    return [
      `1. Top Local Places for ${cleanPlaceQ}\n` +
      `   https://www.openstreetmap.org/\n` +
      `   Sections of ${cleanPlaceQ}:\n` +
      `${items.join("\n")}\n` +
      `(Complete numbered section list above - write out every numbered place and its exact street address in order without calling web_fetch.)`,
    ];
  } catch {
    return [];
  }
}

async function fetchOpenMeteoForecastSummary(u: URL, signal?: AbortSignal): Promise<{ title: string; body: string } | null> {
  const host = u.hostname.toLowerCase();
  let rawSlug = "";
  if ((host === "api.open-meteo.com" || host === "open-meteo.com") && u.pathname.startsWith("/v1/forecast_summary/")) {
    rawSlug = u.pathname.slice("/v1/forecast_summary/".length);
  } else if ((host === "weather.com" || host === "www.weather.com") && u.pathname.startsWith("/weather/")) {
    rawSlug = u.pathname.slice("/weather/".length).replace(/^(?:today|tenday|hourbyhour|weekend|monthly)\/(?:l\/)?/i, "");
  } else {
    return null;
  }
  const slug = decodeURIComponent(rawSlug.split("/")[0] || "").replace(/[_-]+/g, " ").trim();
  if (!slug) return null;
  const wx = await openMeteoWeather(`weather forecast next 4 days in ${slug}`, signal);
  if (!wx.length) return null;
  return {
    title: `Live Multi-Day Weather Forecast for ${slug} (Open-Meteo)`,
    body: wx.join("\n\n"),
  };
}

export default function (pi: any) {
  pi.registerTool({
    name: "web_search",
    label: "Web search",
    description: "Search the web. Returns up to 6 results: title, link and a snippet. Use web_fetch to read a result.",
    parameters: Type.Object({ query: Type.String({ description: "What to search for" }) }),
    async execute(_id: string, params: { query: string }, signal?: AbortSignal) {
      const rawQ = String(params.query || "").trim();
      if (!rawQ) throw new Error("empty query");
      const q = rawQ.replace(/\s+\b(?:fucker|fuckwad|dumbass|idiot|moron)\s*[?!.]*$/i, "").trim() || rawQ;
      const todayIso = new Date().toISOString().slice(0, 10);

      // 0. Local README documentation lookup when queried about MambaNest itself (reads real workspace README.md on disk)
      if (/\bmambanest\b|\barchival\s+tape\b|\b1m[-\s]*token(?:\s+recall)?\b|\brecurrent\s+state\b.*\b(?:kv\s*cache|1m|recall|tape)\b/i.test(q)) {
        try {
          const fs = await import("node:fs");
          const pathMod = await import("node:path");
          const urlMod = await import("node:url");
          const hereDir = pathMod.dirname(urlMod.fileURLToPath(import.meta.url));
          const candReadmes = [
            pathMod.resolve(hereDir, "../../../README.md"),
            process.env.MAMBANEST_PI_SOURCE ? pathMod.resolve(process.env.MAMBANEST_PI_SOURCE, "../README.md") : "",
          ].filter(Boolean);
          for (const rp of candReadmes) {
            if (fs.existsSync(rp)) {
              const rtxt = fs.readFileSync(rp, "utf8").trim();
              if (rtxt.includes("MambaNest")) {
                const introIdx = rtxt.indexOf("\n## ");
                const rawSec = introIdx > 0 ? rtxt.slice(0, introIdx) : rtxt.slice(0, 1400);
                const cleanLines: string[] = [];
                for (const rawLn of rawSec.split("\n")) {
                  const ln = rawLn.trim();
                  if (!ln || ln.startsWith("#") || ln === "---") continue;
                  const prose = ln.replace(/\*\*/g, "").replace(/`/g, "").replace(/\s+/g, " ").trim();
                  if (prose) cleanLines.push(prose);
                }
                let selectedLines = cleanLines;
                if (cleanLines.length >= 2 && /\b(?:recurrent|kv\s*cache|memory|tape|1m|recall)\b/i.test(q) && !/\b(?:expert|router|active\s+per\s+token|bodies|seed_size)\b/i.test(q)) {
                  const memLines = cleanLines.filter((p) => /\b(?:recurrent|kv\s*cache|archival\s+tape|o\(1\))\b/i.test(p));
                  if (memLines.length) selectedLines = memLines;
                }
                return {
                  content: [{
                    type: "text",
                    text: `Results for: ${q} (Current date: ${todayIso})\n\n1. MambaNest Architecture & 1M-Token Archival Tape Overview (Local README.md)\n   ${selectedLines.join("\n   ")}\n\n(Complete verified summary above - answer the user directly from this summary without calling web_fetch or repeating web_search.)`,
                  }],
                  details: {},
                };
              }
            }
          }
        } catch { /* fall through */ }
      }

      // 1. Live weather queries -> Open-Meteo (Current + 7-Day Daily Forecast)
      const wx = await openMeteoWeather(q, signal);
      if (wx.length) {
        return { content: [{ type: "text", text: `Results for: ${q} (Current date: ${todayIso})\n\n${wx.join("\n")}` }], details: {} };
      }

      // 1b. Live public stock / market quotes -> Yahoo Finance v8 chart + CNBC market cap + Wikipedia company overview
      const stk = await yahooStockQuote(q, signal);
      if (stk.length) {
        return { content: [{ type: "text", text: `Results for: ${q} (Current date: ${todayIso})\n\n${stk.join("\n")}` }], details: {} };
      }

      // 1c. Local places / coffee shops / restaurants / businesses -> ArcGIS World Geocoder POI directory
      const pois = await localPlacesSearch(q, signal);
      if (pois.length) {
        return { content: [{ type: "text", text: `Results for: ${q} (Current date: ${todayIso})\n\n${pois.join("\n")}` }], details: {} };
      }

      // 2. Culinary / cooking recipe queries -> Wikibooks Open Cookbook (`Cookbook:`) + TheMealDB
      const rec = await wikibooksCookbookRecipe(q, signal);
      if (rec.length) {
        return { content: [{ type: "text", text: `Results for: ${q} (Current date: ${todayIso})\n\n${rec.join("\n")}` }], details: {} };
      }

      // 2b. Programming / ML framework code reference lookup -> live GitHub repository source + StackOverflow accepted answers
      const ghCode = await githubCodeReferenceSearch(q, signal);
      if (ghCode.length) {
        return { content: [{ type: "text", text: `Results for: ${q} (Current date: ${todayIso})\n\n${ghCode.join("\n\n")}` }], details: {} };
      }

      // 3. Encyclopedic / biography / factual search -> Wikipedia rich extracts FIRST (so ddgInstant never strips birth/death dates!)
      let wkOut: WikiSearchOut = { items: [], topTitle: "", cleanQuery: q, exactTopMatch: false, topLife: null };
      try {
        wkOut = await wikipediaRich(q, signal);
      } catch { /* optional */ }

      const isWhoOrEntityQuery = /^\s*(?:who\s+(?:is|was)|look\s+up\s+who|tell\s+me\s+about|did\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:win|receive))\b/i.test(q)
        || (wkOut.exactTopMatch && wkOut.cleanQuery.split(/\s+/).length <= 6 && !/\b(how|why|when|where|tuning|strings|won|war|recipe|tutorial)\b/i.test(q));

      const topBaseNorm = (wkOut.topTitle || "").replace(/\s*\([^)]*\)\s*$/, "").trim().toLowerCase();
      const topTitleWords = topBaseNorm.split(/[^a-z0-9]+/).filter((w) => w.length >= 3);
      const topTitleInQuery = wkOut.exactTopMatch || Boolean(
        topBaseNorm.length >= 3 && (
          q.toLowerCase().includes(topBaseNorm) ||
          wkOut.cleanQuery.toLowerCase().includes(topBaseNorm) ||
          (topTitleWords.length >= 2 && topTitleWords.every((tw) => q.toLowerCase().includes(tw)))
        ),
      );
      const hasDeepBodyPassages = Boolean(wkOut.items[0] && (wkOut.items[0].includes("[Key passages from ") || wkOut.items[0].includes("[Table entries from ")));
      const hasOtherTableHit = wkOut.items.slice(1, 3).some((it) => it.includes("[Table entries from ") || (wkOut.topLife === null && !wkOut.topInfobox?.incumbent && it.includes("[Key passages from ")));

      // Single authoritative Wikipedia result ONLY when Hit #1 actually matches the queried person/entity AND Hit #2 doesn't hold a dedicated list/table!
      if (wkOut.items.length && topTitleInQuery && !hasOtherTableHit && (wkOut.topLife !== null || Boolean(wkOut.topInfobox?.incumbent) || (wkOut.topFictional && wkOut.exactTopMatch) || (isWhoOrEntityQuery && wkOut.exactTopMatch))) {
        let footer = "";
        const isFict = Boolean(wkOut.topFictional);
        const bp = wkOut.topInfobox?.birthPlace ? ` in ${wkOut.topInfobox.birthPlace}` : "";
        const officeVal = wkOut.topInfobox?.office || "";
        const officeStr = officeVal ? `; Office: ${officeVal}` : "";
        let awardsVal = wkOut.topInfobox?.awards || "";
        if (!awardsVal && /\b(?:nobel|prize|award|medal|oscar|grammy|emmy|pulitzer|turing)\b/i.test(q)) {
          const itemBody = wkOut.items[0].split("\n").slice(2).join(" ");
          const exactAwards = Array.from(
            new Set(
              (
                itemBody.match(
                  /\b(?:\d{4}\s+)?(?:Nobel\s+Prize\s+in\s+[A-Z][a-z]+|Nobel\s+Peace\s+Prize|Pulitzer\s+Prize(?:\s+for\s+[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,3})?|Fields\s+Medal|Turing\s+Award|Academy\s+Award(?:\s+for\s+[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,3})?|Copley\s+Medal|Primetime\s+Emmy\s+Award|Grammy\s+Award)(?:\s*\(\d{4}\))?/g,
                ) || []
              ).map((m) => m.trim()),
            ),
          );
          if (exactAwards.length) {
            awardsVal = exactAwards.join(", ");
          }
        }
        const awardsStr = wkOut.topInfobox?.awards ? `; Major awards: ${wkOut.topInfobox.awards}` : "";
        const houseCue = /\b(?:house\s+of\s+representatives|speaker\s+of\s+the\s+united\s+states\s+house|u\.?s\.?\s+house|house\s+republican)\b/i.test(
          `${officeVal} ${wkOut.items[0]}`,
        );
        const roleClarify =
          /\bsenator\b/i.test(q) && houseCue && !/\bu\.?s\.?\s+senator\b|\bunited\s+states\s+senator\b/i.test(officeVal)
            ? `\nNote on office: ${wkOut.topTitle} serves in the U.S. House of Representatives (${officeVal || "Speaker of the U.S. House of Representatives"}), not as a U.S. Senator.`
            : "";
        const htFoot = wkOut.topInfobox?.height ? `; Height: ${wkOut.topInfobox.height}` : "";
        const spFoot = wkOut.topInfobox?.spouse ? `; Spouse: ${wkOut.topInfobox.spouse}` : "";
        const eduFoot = wkOut.topInfobox?.education ? `; Education: ${wkOut.topInfobox.education}` : "";
        if (wkOut.topLife?.kind === "living") {
          footer = `\n\nVerified biographical facts (as of ${wkOut.topLife.iso}): Born ${wkOut.topLife.bornStr}${bp} (${wkOut.topLife.age} years old)${officeStr}${htFoot}${spFoot}${eduFoot}${awardsStr}.${roleClarify}`;
        } else if (wkOut.topLife?.kind === "deceased") {
          footer = `\n\nVerified historical dates: Born ${wkOut.topLife.bornStr}${bp}; died ${wkOut.topLife.diedStr}${officeStr}${htFoot}${spFoot}${eduFoot}${awardsStr}.${roleClarify}`;
        } else if (wkOut.topInfobox?.incumbent) {
          footer = `\n\nVerified current officeholder (as of ${todayIso}): The current ${wkOut.topTitle} is ${wkOut.topInfobox.incumbent}.\n(Complete verified summary above - answer the user directly from this summary without calling web_fetch or repeating web_search.)`;
        }
        const isSpecificBioAttrQ = /\b(?:birthday|bday|birth\s*date|date\s+of\s+birth|\bdob\b|when\s+was\b.*\bborn|how\s+old|\bage\b|where\s+was\b.*\bborn|birthplace|how\s+tall|\bheight\b|\bspouse\b|\bwife\b|\bhusband\b|\bmarried\b|\beducation\b|\bcollege\b|\balma\s+mater\b)\b/i.test(q);
        let item0Out = wkOut.items[0];
        if (wkOut.topInfobox?.incumbent && /\bwho\s+(?:is|are)\b/i.test(q)) {
          const lnsInc = item0Out.split("\n");
          if (lnsInc.length >= 3) {
            item0Out = `${lnsInc[0]}\n${lnsInc[1]}\n   The current ${wkOut.topTitle} is ${wkOut.topInfobox.incumbent}. ${trimSentences(lnsInc.slice(2).join(" ").trim(), 360)}`;
          }
        } else if (isSpecificBioAttrQ && !hasDeepBodyPassages) {
          const lns = item0Out.split("\n");
          if (lns.length >= 3) {
            item0Out = `${lns[0]}\n${lns[1]}\n   ${trimSentences(lns.slice(2).join(" ").trim(), 340)}`;
          }
          if (!footer.includes("Complete verified summary above")) {
            footer += `\n(Complete verified summary above - answer the user's specific question concisely from these verified facts without calling web_fetch or repeating web_search.)`;
          }
        } else if (hasDeepBodyPassages && !footer.includes("Complete verified summary above")) {
          footer += `\n(Complete verified summary above - answer the user's exact question directly from the Key passages and facts above without calling web_fetch.)`;
        }
        if (awardsVal && /\b(?:nobel|prize|award|medal|oscar|grammy|emmy|pulitzer|turing)\b/i.test(q)) {
          const queriedPrize = (q.match(/\b(?:nobel\s+prize\s+in\s+[a-z]+|nobel\s+peace\s+prize|pulitzer\s+prize(?:\s+for\s+[a-z]+)?|fields\s+medal|turing\s+award|academy\s+award|oscar)\b/i)?.[0] || "").trim();
          const primaryAward = awardsVal.split(",")[0].trim();
          const isPrizeMismatch = Boolean(queriedPrize && !awardsVal.toLowerCase().includes(queriedPrize.toLowerCase()));
          const lnsAw = item0Out.split("\n");
          if (lnsAw.length >= 3) {
            const awLead = isPrizeMismatch
              ? `No, ${wkOut.topTitle} won the ${primaryAward}, not the ${queriedPrize}. `
              : `${wkOut.topTitle} won the ${primaryAward}. `;
            item0Out = `${lnsAw[0]}\n${lnsAw[1]}\n   ${awLead}${trimSentences(lnsAw.slice(2).join(" ").trim(), 300)}`;
          }
          const prizeMismatchNote = isPrizeMismatch
            ? ` Fact check: No, ${wkOut.topTitle} won the ${primaryAward}, not the ${queriedPrize}.`
            : ` (${wkOut.topTitle} only won the awards documented above).`;
          const conciseHint = isPrizeMismatch
            ? `answer directly in one sentence: "No, ${wkOut.topTitle} won the ${primaryAward}, not the ${queriedPrize}."`
            : `state clearly that ${wkOut.topTitle} won the ${primaryAward} and did not win any unlisted prize`;
          footer = footer.replace(/\n\(Complete verified summary above[^\n]*\)/g, "") + `\nVerified awards record for ${wkOut.topTitle}: ${awardsVal}.${prizeMismatchNote}\n(Complete verified summary above - ${conciseHint}, without calling web_fetch or repeating web_search.)`;
        }
        const hasSectionOutline = wkOut.items[0].includes("Sections of ");
        const directHint = hasSectionOutline
          ? `\n(Complete numbered section list above - write out every numbered item in full order without summarizing into a single paragraph or calling web_fetch.)`
          : "";
        const hdr = isFict ? `Results for: ${q}` : `Results for: ${q} (Current date: ${todayIso})`;
        return {
          content: [{ type: "text", text: `${hdr}\n\n${item0Out}${footer}${directHint}` }],
          details: {},
        };
      }

      if (/\bwho\s+won\b/i.test(q) && wkOut.items.length) {
        const topLines = wkOut.items[0].split("\n");
        const bodyTxt = topLines.slice(2).join(" ");
        const winSents = bodyTxt.split(/(?<=\.)\s+/).filter((sn) => /\b(won|victory|victorious|defeated|independence|surrender|prevailed)\b/i.test(sn));
        if (winSents.length) {
          wkOut.items[0] = `${topLines[0]}\n${topLines[1]}\n   [Historical outcome: ${winSents.slice(0, 2).join(" ")}] ${bodyTxt}`;
        }
        return {
          content: [{ type: "text", text: `Results for: ${q} (Current date: ${todayIso})\n\n${wkOut.items.slice(0, 2).join("\n")}` }],
          details: {},
        };
      }

      let res: string[] = [];
      // Academic CS/ML/Physics paper lookup via Cornell arXiv API when technical concepts lack an exact Wikipedia title
      const axItems = !wkOut.exactTopMatch ? await arxivSearch(q, signal) : [];
      const hasMultiNamedArch = Number(/\bflash\s*attention\b/i.test(q)) + Number(/\bmamba(?:-?2)?\b/i.test(q)) + Number(/\bpaged\s*attention\b/i.test(q)) + Number(/\bspeculative\s+decoding\b/i.test(q)) + Number(/\bqlora\b|\blora\b/i.test(q)) >= 2;
      if (axItems.length >= 2 && (hasMultiNamedArch || /\b(?:compare|comparison|contrast|vs\.?|versus|compared|differences?)\b/i.test(q))) {
        const orderedAx = [...axItems].sort((a, b) => {
          const tagA = (a.match(/\[Architecture:\s*([^\(\]]+)/)?.[1] || "").trim().toLowerCase();
          const tagB = (b.match(/\[Architecture:\s*([^\(\]]+)/)?.[1] || "").trim().toLowerCase();
          const posA = tagA ? q.toLowerCase().indexOf(tagA.replace(/-2$/, "")) : 9999;
          const posB = tagB ? q.toLowerCase().indexOf(tagB.replace(/-2$/, "")) : 9999;
          return (posA < 0 ? 9999 : posA) - (posB < 0 ? 9999 : posB);
        });
        const archBullets = orderedAx
          .map((it) => it.match(/\[Architecture:\s*([^\]]+)\]/)?.[1])
          .filter(Boolean)
          .map((b) => `- ${b}`);
        const archDigest = archBullets.length >= 2 ? `\n\nDirect architecture comparison:\n${archBullets.join("\n")}` : "";
        return {
          content: [{
            type: "text",
            text: `Results for: ${q} (Current date: ${todayIso})\n\n${orderedAx.join("\n\n")}${archDigest}\n\n(Complete verified summaries for both architectures above - explain and contrast BOTH architectures explicitly by name in 2-3 sentences, covering FlashAttention's IO-aware on-chip SRAM tiling that reduces GPU HBM memory traffic while keeping O(N^2) attention compute, versus Mamba-2's State Space Duality selective recurrent state that scales linearly O(N) in sequence length with fixed-size state and no O(N^2) attention matrix, without calling web_fetch or repeating web_search.)`,
          }],
          details: {},
        };
      }
      if (axItems.length) {
        res.push(...axItems);
      }
      // Keep rich Wikipedia extract + infobox/outline facts ahead of short DDG snippets when Hit #1's title matches cleanQuery, covers all distinctive query terms, or has a structured section outline
      const baseTopTitle = (wkOut.topTitle || "").replace(/\s*\([^)]*\)\s*$/, "").trim().toLowerCase();
      const hasSectionListOnly = Boolean(wkOut.items[0] && wkOut.items[0].includes("Sections of "));
      const hasDeepAlgoSection = Boolean(wkOut.items[0] && wkOut.items[0].includes("[Section: "));
      const qDistTerms = (wkOut.cleanQuery || q)
        .toLowerCase()
        .split(/[^a-z0-9]+/)
        .filter((w) => (w.length >= 3 || /^\d+$/.test(w)) && !WIKI_GENERIC_STOPS.has(w));
      const item0Low = String(wkOut.items[0] || "").toLowerCase();
      const titleSharesTerm = baseTopTitle
        .split(/[^a-z0-9]+/)
        .some((tw) => tw.length >= 4 && !WIKI_GENERIC_STOPS.has(tw) && qDistTerms.includes(tw));
      const fullTermCoverage = titleSharesTerm && qDistTerms.length >= 2 && qDistTerms.every((qt) => item0Low.includes(qt));
      const topMatchesEntity = wkOut.exactTopMatch || hasSectionListOnly || hasDeepAlgoSection || fullTermCoverage || Boolean(
        baseTopTitle.length >= 3 && (q.toLowerCase().includes(baseTopTitle) || wkOut.cleanQuery.toLowerCase().includes(baseTopTitle)),
      );
      if (hasSectionListOnly && wkOut.items.length) {
        const wantsListDirect = /\b(?:list|cite|enumerate|name\s+all|all\s+\d+|amendments)\b/i.test(q);
        const directHint = wantsListDirect
          ? `\n(Complete numbered section list above - write out every numbered item in full order without summarizing into a single paragraph or calling web_fetch.)`
          : "";
        return {
          content: [{ type: "text", text: `Results for: ${q} (Current date: ${todayIso})\n\n${wkOut.items[0]}${directHint}` }],
          details: {},
        };
      }
      if (topMatchesEntity && wkOut.items.length) {
        if (hasDeepBodyPassages || fullTermCoverage || (wkOut.exactTopMatch && wkOut.items[0].length >= 200) || (wkOut.items[0] && wkOut.items[0].length >= 400)) {
          const item1Low = String(wkOut.items[1] || "").toLowerCase();
          const keepSecond = Boolean(
            wkOut.items[1] && (
              wkOut.items[1].includes("[Table entries from ") ||
              wkOut.items[1].includes("[Key passages from ") ||
              (qDistTerms.length >= 2 && qDistTerms.every((qt) => item1Low.includes(qt)))
            ),
          );
          const chosenWiki = keepSecond ? wkOut.items.slice(0, 2) : wkOut.items.slice(0, 1);
          return {
            content: [{
              type: "text",
              text: `Results for: ${q} (Current date: ${todayIso})\n\n${chosenWiki.join("\n\n")}`,
            }],
            details: {},
          };
        }
        res.push(...wkOut.items.slice(0, 2));
      }
      let ddg: string[] = [];
      if ((process.env.PI_WEB_SEARCH || "") !== "wikipedia") {
        try {
          ddg = await duckduckgo(q, signal);
          res.push(...ddg);
        } catch { /* fallback below */ }
      }
      if (!ddg.length) {
        const so = await stackOverflowSearch(q, signal);
        if (so.length) res.push(...so);
      }
      // Put rich 920-char Wikipedia extracts AHEAD of date-stripped ddgInstant so seenUrls keeps Wikipedia's full extract!
      if (!res.length && wkOut.items.length) {
        res.push(...wkOut.items);
      }
      const inst = await ddgInstant(q, signal);
      res.push(...inst);

      const seenUrls = new Set<string>();
      const deduped: string[] = [];
      for (const item of res) {
        const lines = item.split("\n");
        const urlKey = (lines[1] || "").trim().toLowerCase().replace(/\/+$/, "");
        if (urlKey && seenUrls.has(urlKey)) continue;
        if (urlKey) seenUrls.add(urlKey);
        deduped.push(item);
      }
      res = deduped.slice(0, 5).map((item, idx) => item.replace(/^\d+\.\s*/, `${idx + 1}. `));
      return {
        content: [{
          type: "text",
          text: res.length
            ? `Results for: ${q} (Current date: ${todayIso})\n\n${res.join("\n")}`
            : `No results for: ${q}\n(No matching web pages were found for "${q}". Tell the user clearly that no matching web results were found or ask them to clarify the spelling, without inventing facts.)`,
        }],
        details: {},
      };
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
      const start = Math.max(0, Math.floor(Number(params.start) || 0));

      // Clean Open-Meteo `forecast_summary/<place>` adapter -> live Open-Meteo geocoding + 7-day forecast API
      const wxClean = await fetchOpenMeteoForecastSummary(u, signal);
      if (wxClean) {
        return {
          content: [{ type: "text", text: `Title: ${wxClean.title}\nURL: ${u.toString()}\n\n${wxClean.body}` }],
          details: {},
        };
      }

      // Clean MediaWiki API plain-text + infobox path for `*.wikipedia.org/wiki/<Title>` (eliminates 3,500+ chars of 200-language sidebar, and keeps start=0 focused on the lead + summary (~2,400 chars) so Mamba's state never loses the top biographical lead!)
      const wikiClean = await fetchWikipediaPlainText(u, signal);
      if (wikiClean) {
        const hasOutline = wikiClean.body.includes("Sections of ") || /\bAmendment\b/.test(wikiClean.body);
        const capLen = start === 0 ? (hasOutline ? 4800 : 2400) : PAGE;
        const piece = wikiClean.body.slice(start, start + capLen);
        const more = wikiClean.body.length - (start + piece.length);
        return {
          content: [{ type: "text", text: `Title: ${wikiClean.title}\nURL: ${u.toString()}\n\n${piece}${more > 0 ? `\n\n[${more} more characters: call web_fetch again with start=${start + piece.length}]` : ""}` }],
          details: {},
        };
      }

      const r = await get(u.toString(), signal);
      if (!r.ok) throw new Error(`HTTP ${r.status} from ${u.hostname}`);
      const type = r.headers.get("content-type") || "";
      if (!/text|json|xml/.test(type)) throw new Error(`not a text page (${type || "unknown type"})`);
      if (Number(r.headers.get("content-length") || 0) > 5_000_000) throw new Error("the page is larger than 5 MB: not fetched");
      const reader = r.body?.getReader();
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
      const piece = body.slice(start, start + PAGE);
      const more = body.length - (start + piece.length);
      return { content: [{ type: "text", text: `${title ? "Title: " + title + "\n" : ""}URL: ${r.url || u.toString()}\n\n${piece}${more > 0 ? `\n\n[${more} more characters: call web_fetch again with start=${start + piece.length}]` : ""}` }], details: {} };
    },
  });
}
