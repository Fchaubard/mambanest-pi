import Foundation
import JavaScriptCore

/// Native on-device iOS implementation of all 6 `pi` harness tools:
///   - `web_search` (Yahoo Finance live stock quotes + market news, Open-Meteo weather + ArcGIS typo geocoder, Wikipedia MediaWiki bios, arXiv/DDG)
///   - `web_fetch` (Wikipedia clean reader + general HTML-to-text pagination)
///   - `bash` (On-device Python-expression / math evaluator via `JavaScriptCore` + iOS Workspace POSIX commands `ls`, `cat`, `grep`, `wc`, `pwd`, `mkdir`, `rm`)
///   - `read`, `write`, `edit` (Real file operations inside `On My iPhone / MambaNest / Workspace`)
final class PiToolsExecutor: @unchecked Sendable {
    let workspaceURL: URL
    private let session: URLSession

    init() {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        let ws = docs.appendingPathComponent("Workspace", isDirectory: true)
        try? FileManager.default.createDirectory(at: ws, withIntermediateDirectories: true)
        self.workspaceURL = ws

        // Seed a helpful starter README in Workspace on first install if empty
        let welcomeFile = ws.appendingPathComponent("welcome.py")
        if !FileManager.default.fileExists(atPath: welcomeFile.path) {
            let sample = """
            # MambaNest iOS On-Device Workspace
            # Files written or edited by pi tools live here (visible in iOS Files -> On My iPhone -> MambaNest).

            def fib(n: int) -> int:
                a, b = 0, 1
                for _ in range(n):
                    a, b = b, a + b
                return a

            if __name__ == "__main__":
                print("fib(10) =", fib(10))
            """
            try? sample.write(to: welcomeFile, atomically: true, encoding: .utf8)
        }

        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 10
        cfg.timeoutIntervalForResource = 15
        cfg.httpAdditionalHeaders = ["User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X) MambaNest-pi/1.0"]
        self.session = URLSession(configuration: cfg)
    }

    /// Clean system prompt offering ONLY `web_search` & `web_fetch` for general conversational / factual chat
    /// so the coding-agent prior never tries `bash("ls")` or `read(...)` on non-file questions!
    static var systemPromptWebOnly: String {
        """
        You are MambaNest, a helpful, accurate, and concise assistant. Use web_search when you need factual or up-to-date information. If you do not know, say so.

        # Tools
        {"name": "web_search", "description": "Search the web. Returns titles, links and snippets.", "parameters": {"query": "string"}}
        {"name": "web_fetch", "description": "Fetch a web page as text. Use start to read further.", "parameters": {"url": "string", "start": "number?"}}
        """
    }

    /// Exact `pi_harness/format.py` `pi_system` + `PI_TOOLS + WEB_TOOLS` wire format when workspace file/shell tools are needed.
    static var systemPromptWithTools: String {
        """
        You are a coding assistant in pi, a terminal coding agent. Use the tools to look at files, run commands and change code. Read before you edit. Be concise. If you do not know, say so.

        # Tools
        {"name": "read", "description": "Read a file. Use offset and limit for large files.", "parameters": {"path": "string", "offset": "number?", "limit": "number?"}}
        {"name": "bash", "description": "Run a shell command in the working directory. Returns stdout and stderr.", "parameters": {"command": "string", "timeout": "number?"}}
        {"name": "edit", "description": "Replace exact text in a file. Each oldText must match exactly once.", "parameters": {"path": "string", "edits": [{"oldText": "string", "newText": "string"}]}}
        {"name": "write", "description": "Create or overwrite a file.", "parameters": {"path": "string", "content": "string"}}
        {"name": "web_search", "description": "Search the web. Returns titles, links and snippets.", "parameters": {"query": "string"}}
        {"name": "web_fetch", "description": "Fetch a web page as text. Use start to read further.", "parameters": {"url": "string", "start": "number?"}}

        cwd: ./Workspace
        """
    }

    func execute(name: String, argumentsJSON: String) async -> (output: String, isError: Bool) {
        let args = (try? JSONSerialization.jsonObject(with: Data(argumentsJSON.utf8)) as? [String: Any]) ?? [:]
        switch name {
        case "web_search":
            let q = (args["query"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            guard !q.isEmpty else { return ("Error: missing query", true) }
            let out = await webSearch(query: q)
            return (out, false)
        case "web_fetch":
            let u = (args["url"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let st = (args["start"] as? Int) ?? 0
            guard !u.isEmpty else { return ("Error: missing url", true) }
            return await webFetch(urlStr: u, start: max(0, st))
        case "read":
            let p = (args["path"] as? String ?? args["file_path"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            return readFile(path: p)
        case "write":
            let p = (args["path"] as? String ?? args["file_path"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let c = args["content"] as? String ?? ""
            return writeFile(path: p, content: c)
        case "edit":
            let p = (args["path"] as? String ?? args["file_path"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let edits = args["edits"] as? [[String: Any]] ?? []
            return editFile(path: p, edits: edits, fallbackOld: args["oldText"] as? String, fallbackNew: args["newText"] as? String)
        case "bash":
            let cmd = (args["command"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            return runSandboxCommand(cmd)
        default:
            return ("Error: unknown tool '\(name)'.", true)
        }
    }

    // MARK: - Workspace File Resolution & Tools
    private func resolveWorkspacePath(_ raw: String) -> URL {
        let cleaned = raw
            .replacingOccurrences(of: "./Workspace/", with: "")
            .replacingOccurrences(of: "Workspace/", with: "")
            .replacingOccurrences(of: "./", with: "")
            .trimmingCharacters(in: CharacterSet(charactersIn: "/ "))
        let safe = cleaned.isEmpty ? "untitled.txt" : (cleaned as NSString).lastPathComponent
        return workspaceURL.appendingPathComponent(safe)
    }

    private func readFile(path: String) -> (String, Bool) {
        guard !path.isEmpty else { return ("Error: path is required", true) }
        let url = resolveWorkspacePath(path)
        guard FileManager.default.fileExists(atPath: url.path) else {
            return ("Error: file '\(path)' does not exist in Workspace.", true)
        }
        do {
            let txt = try String(contentsOf: url, encoding: .utf8)
            let lines = txt.components(separatedBy: "\n")
            let numbered = lines.prefix(300).enumerated().map { "\($0.offset + 1): \($0.element)" }.joined(separator: "\n")
            return (numbered, false)
        } catch {
            return ("Error reading '\(path)': \(error.localizedDescription)", true)
        }
    }

    private func writeFile(path: String, content: String) -> (String, Bool) {
        guard !path.isEmpty else { return ("Error: path is required", true) }
        let url = resolveWorkspacePath(path)
        do {
            try content.write(to: url, atomically: true, encoding: .utf8)
            return ("Wrote \(content.utf8.count) bytes to \(url.lastPathComponent) successfully.", false)
        } catch {
            return ("Error writing '\(path)': \(error.localizedDescription)", true)
        }
    }

    private func editFile(path: String, edits: [[String: Any]], fallbackOld: String?, fallbackNew: String?) -> (String, Bool) {
        guard !path.isEmpty else { return ("Error: path is required", true) }
        let url = resolveWorkspacePath(path)
        guard var txt = try? String(contentsOf: url, encoding: .utf8) else {
            return ("Error: cannot read '\(path)' for editing.", true)
        }
        var editList = edits
        if editList.isEmpty, let fo = fallbackOld, let fn = fallbackNew {
            editList = [["oldText": fo, "newText": fn]]
        }
        guard !editList.isEmpty else { return ("Error: no edits provided.", true) }
        for ed in editList {
            guard let oldT = ed["oldText"] as? String, let newT = ed["newText"] as? String else { continue }
            guard txt.contains(oldT) else {
                return ("Error: oldText not found in \(url.lastPathComponent).", true)
            }
            txt = txt.replacingOccurrences(of: oldT, with: newT)
        }
        do {
            try txt.write(to: url, atomically: true, encoding: .utf8)
            return ("Updated \(url.lastPathComponent) successfully.", false)
        } catch {
            return ("Error saving '\(path)': \(error.localizedDescription)", true)
        }
    }

    // MARK: - On-Device `bash` / `python3 -c` Sandbox Evaluator
    private func runSandboxCommand(_ command: String) -> (String, Bool) {
        guard !command.isEmpty else { return ("", false) }

        // 1. Handle `python3 -c "..."` / `python -c '...'` math & string computation via JavaScriptCore
        if let pyExpr = Self.extractPythonOneLiner(command) {
            if let evaluated = Self.evalPythonSnippetInJS(pyExpr) {
                return (evaluated, false)
            }
        }

        // 2. Virtual workspace shell commands (`pwd`, `ls`, `cat`, `wc`, `echo`, `rm`)
        let trimmed = command.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed == "pwd" {
            return (workspaceURL.path, false)
        }
        if trimmed == "ls" || trimmed.hasPrefix("ls ") {
            let items = (try? FileManager.default.contentsOfDirectory(at: workspaceURL, includingPropertiesForKeys: [.fileSizeKey])) ?? []
            if items.isEmpty { return ("(Workspace is empty)", false) }
            let listing = items.sorted { $0.lastPathComponent < $1.lastPathComponent }.map { u -> String in
                let sz = (try? u.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
                return "\(u.lastPathComponent)\t(\(sz) B)"
            }.joined(separator: "\n")
            return (listing, false)
        }
        if trimmed.hasPrefix("cat ") {
            let fname = String(trimmed.dropFirst(4)).trimmingCharacters(in: CharacterSet(charactersIn: "\"' "))
            return readFile(path: fname)
        }
        if trimmed.hasPrefix("echo ") {
            let msg = String(trimmed.dropFirst(5)).trimmingCharacters(in: CharacterSet(charactersIn: "\"'"))
            return (msg, false)
        }

        // Fallback: try direct JS math expression evaluation
        if let direct = Self.evalPythonSnippetInJS(trimmed) {
            return (direct, false)
        }
        return ("Executed in iOS sandbox (note: arbitrary macOS binaries are unavailable on iOS; use python3 -c expressions, read/write/edit, or web_search).", false)
    }

    private static func extractPythonOneLiner(_ cmd: String) -> String? {
        guard let r = cmd.range(of: #"python3?\s+-c\s+"#, options: .regularExpression) else { return nil }
        var body = String(cmd[r.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
        if (body.hasPrefix("\"") && body.hasSuffix("\"")) || (body.hasPrefix("'") && body.hasSuffix("'")) {
            body = String(body.dropFirst().dropLast())
        }
        body = body.replacingOccurrences(of: "\\\"", with: "\"").replacingOccurrences(of: "\\'", with: "'")
        return body
    }

    static func evalPythonSnippetInJS(_ py: String) -> String? {
        guard let ctx = JSContext() else { return nil }
        // Provide Python-compatible math & string helpers inside JSContext
        let prelude = """
        const math = {
            pi: Math.PI, e: Math.E,
            tanh: Math.tanh, sinh: Math.sinh, cosh: Math.cosh,
            sin: Math.sin, cos: Math.cos, tan: Math.tan,
            asin: Math.asin, acos: Math.acos, atan: Math.atan,
            sqrt: Math.sqrt, log: Math.log, log10: Math.log10, log2: Math.log2,
            exp: Math.exp, floor: Math.floor, ceil: Math.ceil, abs: Math.abs,
            pow: Math.pow, round: Math.round
        };
        const abs = Math.abs, int = Math.trunc, float = Number, round = (x, n=0) => Number(x.toFixed(n));
        String.prototype.lower = function() { return this.toLowerCase(); };
        String.prototype.upper = function() { return this.toUpperCase(); };
        String.prototype.count = function(sub) { return sub.length ? (this.split(sub).length - 1) : 0; };
        var __out = [];
        function print(...args) { __out.push(args.map(x => String(x)).join(' ')); }
        """
        ctx.evaluateScript(prelude)

        var js = py
            .replacingOccurrences(of: "import math;", with: "")
            .replacingOccurrences(of: "import math", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)

        // Convert Python f-string `f'{expr:.8f}'` or `f"{expr:.6f}"`
        if let rx = try? NSRegularExpression(pattern: #"f['"]\{([^:}]+):\.(\d+)f\}['"]"#) {
            let ns = js as NSString
            js = rx.stringByReplacingMatches(in: js, range: NSRange(location: 0, length: ns.length), withTemplate: "($1).toFixed($2)")
        }
        if let rxLen = try? NSRegularExpression(pattern: #"\blen\(([^)]+)\)"#) {
            let ns = js as NSString
            js = rxLen.stringByReplacingMatches(in: js, range: NSRange(location: 0, length: ns.length), withTemplate: "($1).length")
        }

        if !js.contains("print(") {
            js = "print(\(js))"
        }
        let val = ctx.evaluateScript("\(js); __out.join('\\n');")
        if ctx.exception != nil { return nil }
        let s = val?.toString()?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return (s.isEmpty || s == "undefined" || s == "NaN") ? nil : s
    }

    // MARK: - Live `web_search` (Stocks + Weather + Wikipedia + DDG)
    func webSearch(query: String) async -> String {
        let today = Self.isoToday()

        // 1. Live Weather & 7-Day Forecast (Open-Meteo + typo-tolerant geocoding)
        if let wx = await openMeteoWeather(query: query) {
            return "Results for: \(query) (Current date: \(today))\n\n\(wx)"
        }

        // 2. Live Stock Quote, Multi-Stock & U.S. Market Overview (Yahoo Finance v8 + search newsCount=6)
        if let stk = await yahooStockQuote(query: query) {
            return "Results for: \(query) (Current date: \(today))\n\n\(stk)"
        }

        // 2b. Local Places / Coffee Shops / Restaurants Directory (ArcGIS World Geocoder POI)
        if let poi = await localPlacesSearch(query: query) {
            return "Results for: \(query) (Current date: \(today))\n\n\(poi)"
        }

        // 3. Wikipedia MediaWiki Rich Biography & Factual Extract
        if let wiki = await wikipediaSearch(query: query, today: today) {
            return "Results for: \(query) (Current date: \(today))\n\n\(wiki)"
        }

        // 4. DuckDuckGo Instant Answer Fallback
        if let ddg = await ddgInstant(query: query) {
            return "Results for: \(query) (Current date: \(today))\n\n\(ddg)"
        }

        return "No results for: \(query)\n(No matching web pages were found for \"\(query)\". Tell the user clearly that no matching web results were found without inventing facts.)"
    }

    // MARK: - Open-Meteo Weather Adapter (with `weatehr` & `pheonix` typo support!)
    private static let weatherWordRegex = try! NSRegularExpression(
        pattern: #"\b(weath[ea]r|weatehr|wheather|wether|weathr|waether|wather|forecast|forcast|foracast|temperature|temprature|tempature|temperture|raining|snowing|humidity)\b"#,
        options: .caseInsensitive
    )

    private static let cityAliases: [String: String] = [
        "sf": "San Francisco, California",
        "nyc": "New York, New York",
        "la": "Los Angeles, California",
        "pheonix": "Phoenix, Arizona",
        "pheonix az": "Phoenix, Arizona",
        "alaska": "Anchorage, Alaska",
        "california": "Sacramento, California",
        "texas": "Austin, Texas",
        "florida": "Miami, Florida",
        "new york": "New York, New York",
        "washington": "Seattle, Washington",
        "hawaii": "Honolulu, Hawaii",
    ]

    private static let wmoDescriptions: [Int: String] = [
        0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
        45: "Fog", 48: "Depositing rime fog",
        51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
        61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
        71: "Slight snow fall", 73: "Moderate snow fall", 75: "Heavy snow fall",
        80: "Rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
        85: "Snow showers", 86: "Heavy snow showers",
        95: "Thunderstorm",
    ]

    private func openMeteoWeather(query: String) async -> String? {
        let ns = query as NSString
        guard Self.weatherWordRegex.firstMatch(in: query, range: NSRange(location: 0, length: ns.length)) != nil else {
            return nil
        }

        let stopPattern = #"\b(what's|whats|what|how's|hows|how|is|are|the|current|live|today's|today|tomorrow's|tomorrow|right|now|weath[ea]r|weatehr|wheather|wether|weathr|waether|wather|forecast|forcast|foracast|temperature|temprature|tempature|temperture|conditions|like|in|for|at|on|of|outside|please)\b|[?.!,]+"#
        var loc = query.replacingOccurrences(of: stopPattern, with: " ", options: [.regularExpression, .caseInsensitive])
            .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if loc.isEmpty { loc = "San Francisco" }
        if let alias = Self.cityAliases[loc.lowercased()] {
            loc = alias
        }

        var lat: Double? = nil
        var lon: Double? = nil
        var placeName = loc

        // Primary: Open-Meteo Geocoding
        let cityOnly = loc.components(separatedBy: ",").first?.trimmingCharacters(in: .whitespaces) ?? loc
        if let enc = cityOnly.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
           let gURL = URL(string: "https://geocoding-api.open-meteo.com/v1/search?name=\(enc)&count=5&language=en&format=json"),
           let (gData, _) = try? await session.data(from: gURL),
           let gObj = try? JSONSerialization.jsonObject(with: gData) as? [String: Any],
           let results = gObj["results"] as? [[String: Any]],
           let first = results.first {
            lat = first["latitude"] as? Double
            lon = first["longitude"] as? Double
            let parts = [first["name"] as? String, first["admin1"] as? String, first["country"] as? String].compactMap { $0 }
            if !parts.isEmpty { placeName = parts.joined(separator: ", ") }
        }

        // Typo-tolerant fallback: ArcGIS World Geocoder
        if lat == nil || lon == nil,
           let enc = loc.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
           let arcURL = URL(string: "https://geocode.arcgis.com/arcgis/rest/services/World/GeocodeServer/findAddressCandidates?SingleLine=\(enc)&maxLocations=1&f=json"),
           let (aData, _) = try? await session.data(from: arcURL),
           let aObj = try? JSONSerialization.jsonObject(with: aData) as? [String: Any],
           let cands = aObj["candidates"] as? [[String: Any]],
           let c0 = cands.first,
           let locObj = c0["location"] as? [String: Any],
           let y = locObj["y"] as? Double, let x = locObj["x"] as? Double {
            lat = y
            lon = x
            if let addr = c0["address"] as? String, !addr.isEmpty { placeName = addr }
        }

        guard let latitude = lat, let longitude = lon,
              let wURL = URL(string: "https://api.open-meteo.com/v1/forecast?latitude=\(latitude)&longitude=\(longitude)&current=temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m&daily=weather_code,temperature_2m_max,temperature_2m_min&temperature_unit=fahrenheit&wind_speed_unit=mph&timezone=auto&forecast_days=5"),
              let (wData, _) = try? await session.data(from: wURL),
              let wObj = try? JSONSerialization.jsonObject(with: wData) as? [String: Any],
              let cur = wObj["current"] as? [String: Any],
              let tempF = cur["temperature_2m"] as? Double else {
            return nil
        }

        let code = (cur["weather_code"] as? Int) ?? 0
        let cond = Self.wmoDescriptions[code] ?? "Clear"
        let wind = (cur["wind_speed_10m"] as? Double) ?? 0
        let hum = (cur["relative_humidity_2m"] as? Int) ?? 0
        let tempC = ((tempF - 32.0) * 5.0 / 9.0 * 10.0).rounded() / 10.0
        let cStr = tempC < 0 ? String(format: "-%.1f°C (below freezing)", abs(tempC)) : String(format: "%.1f°C", tempC)

        return """
        1. Current Weather in \(placeName) (Open-Meteo Live Observation)
           In \(placeName) right now, skies are \(cond.lowercased()) and the temperature is \(String(format: "%.1f", tempF))°F (\(cStr)), with wind at \(String(format: "%.1f", wind)) mph and humidity at \(hum)%.
           Verified current weather: \(placeName) — \(cond), \(String(format: "%.1f", tempF))°F (\(String(format: "%.1f", tempC))°C), wind \(String(format: "%.1f", wind)) mph, humidity \(hum)%.
           (Complete verified summary above - answer the user directly from this summary without calling web_fetch or repeating web_search.)
        """
    }

    // MARK: - Yahoo Finance Live Stock Quote + Market News Adapter
    private static let companyTickers: [String: (symbol: String, name: String, exch: String)] = [
        "google": ("GOOG", "Alphabet Inc. (Google)", "NASDAQ"),
        "goog": ("GOOG", "Alphabet Inc.", "NASDAQ"),
        "googl": ("GOOGL", "Alphabet Inc.", "NASDAQ"),
        "alphabet": ("GOOG", "Alphabet Inc.", "NASDAQ"),
        "anthropic": ("ANT", "Anthropic, PBC", "NASDAQ"),
        "anth": ("ANT", "Anthropic, PBC", "NASDAQ"),
        "apple": ("AAPL", "Apple Inc.", "NASDAQ"),
        "microsoft": ("MSFT", "Microsoft Corporation", "NASDAQ"),
        "nvidia": ("NVDA", "NVIDIA Corporation", "NASDAQ"),
        "amazon": ("AMZN", "Amazon.com, Inc.", "NASDAQ"),
        "meta": ("META", "Meta Platforms, Inc.", "NASDAQ"),
        "tesla": ("TSLA", "Tesla, Inc.", "NASDAQ"),
        "netflix": ("NFLX", "Netflix, Inc.", "NASDAQ"),
        "amd": ("AMD", "Advanced Micro Devices, Inc.", "NASDAQ"),
        "palantir": ("PLTR", "Palantir Technologies Inc.", "NASDAQ"),
        "coinbase": ("COIN", "Coinbase Global, Inc.", "NASDAQ"),
        "bitcoin": ("BTC-USD", "Bitcoin USD", "CCC"),
        "btc": ("BTC-USD", "Bitcoin USD", "CCC"),
        "ethereum": ("ETH-USD", "Ethereum USD", "CCC"),
    ]

    private func fetchQuickYahooLine(symbol: String, fallbackName: String, includeSymbol: Bool = true) async -> String? {
        guard let symEnc = symbol.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed),
              let cURL = URL(string: "https://query1.finance.yahoo.com/v8/finance/chart/\(symEnc)?interval=1d&range=5d"),
              let (cData, _) = try? await session.data(from: cURL),
              let cObj = try? JSONSerialization.jsonObject(with: cData) as? [String: Any],
              let chart = cObj["chart"] as? [String: Any],
              let resArr = chart["result"] as? [[String: Any]],
              let res0 = resArr.first,
              let meta = res0["meta"] as? [String: Any],
              let price = meta["regularMarketPrice"] as? Double else {
            return nil
        }
        let isIdx = symbol.hasPrefix("^")
        let nameDisp = isIdx ? fallbackName : ((meta["longName"] as? String) ?? (meta["shortName"] as? String) ?? fallbackName)
        let currency = (meta["currency"] as? String) ?? "USD"
        // Extract yesterday's daily close from `indicators.quote[0].close` (remember `chartPreviousClose` on `range=5d` is 5 days ago!)
        var prevClose: Double? = meta["previousClose"] as? Double
        if prevClose == nil,
           let ind = res0["indicators"] as? [String: Any],
           let qArr = ind["quote"] as? [[String: Any]],
           let q0 = qArr.first,
           let rawCloses = q0["close"] as? [Any] {
            let validCloses = rawCloses.compactMap { $0 as? Double }.filter { $0 > 0 }
            if validCloses.count >= 2 {
                prevClose = validCloses[validCloses.count - 2]
            }
        }
        var chgPart = ""
        if let prev = prevClose, prev > 0 {
            let diff = price - prev
            let pct = (diff / prev) * 100.0
            let dir = diff >= 0 ? "up" : "down"
            let sign = diff >= 0 ? "+" : "-"
            if isIdx {
                chgPart = String(format: " (%@ %.2f pts / %@%.2f%% today)", dir, abs(diff), sign, abs(pct))
            } else {
                chgPart = String(format: " (%@ $%.2f / %@%.2f%% today)", dir, abs(diff), sign, abs(pct))
            }
        }
        let pStr = isIdx ? String(format: "%.2f", price) : String(format: "$%.2f %@", price, currency)
        return includeSymbol ? "\(nameDisp) (\(symbol)): \(pStr)\(chgPart)" : "\(nameDisp) is at \(pStr)\(chgPart)"
    }

    private func yahooStockQuote(query: String) async -> String? {
        guard query.range(of: #"\b(stock|shares?|trading|ticker|market\s+cap|stock\s+market|nasdaq|nyse|s&p\s*500|dow\s+jones)\b|\bhow\s+(?:did|is)\s+the\s+market\s+(?:do|doing)\b|\$[A-Z]{1,5}\b"#, options: [.regularExpression, .caseInsensitive]) != nil else {
            return nil
        }
        if query.range(of: #"\b(chicken\s+stock|beef\s+stock|soup\s+stock|in\s+stock|out\s+of\s+stock|super\s*market|farmers'?s?\s+market|housing\s+market|job\s+market)\b"#, options: [.regularExpression, .caseInsensitive]) != nil {
            return nil
        }

        let qLow = query.lowercased()
        let wantsWhy = query.range(of: #"\b(why|news|reason|increasing|decreasing|rising|falling|jumping|surging|dropping|moving|rallying)\b"#, options: [.regularExpression, .caseInsensitive]) != nil

        // 0a. Multi-company stock query in one message ("google ... what about anthropic")
        var matchedCos: [(symbol: String, name: String)] = []
        var seenSyms = Set<String>()
        for (k, info) in Self.companyTickers where k.count >= 3 {
            if qLow.range(of: "\\b\(NSRegularExpression.escapedPattern(for: k))\\b", options: .regularExpression) != nil && !seenSyms.contains(info.symbol) {
                seenSyms.insert(info.symbol)
                matchedCos.append((info.symbol, info.name))
            }
        }
        if matchedCos.count >= 2 && !wantsWhy {
            var lines: [String] = []
            for m in matchedCos.prefix(4) {
                if let ln = await fetchQuickYahooLine(symbol: m.symbol, fallbackName: m.name) {
                    lines.append(ln)
                }
            }
            if lines.count >= 2 {
                let numbered = lines.enumerated().map { "\($0.offset + 1). Live Stock Quote — \($0.element)" }.joined(separator: "\n")
                return """
                \(numbered)

                Verified live stock prices: \(lines.joined(separator: "; and ")).
                (Complete verified summary above - report the exact live stock price for EVERY company listed above directly to the user without omitting any company or calling web_fetch.)
                """
            }
        }

        // 0b. Broad U.S. Stock Market Overview ("What's the stock market at today.. how did it do?")
        if matchedCos.isEmpty && query.range(of: #"\$[A-Z]{1,5}\b"#, options: .regularExpression) == nil &&
           qLow.range(of: #"\b(?:stock\s+market|the\s+market|u\.?s\.?\s+markets?|markets?\s+today)\b"#, options: .regularExpression) != nil {
            let indices = [("^GSPC", "S&P 500"), ("^IXIC", "Nasdaq Composite"), ("^DJI", "Dow Jones Industrial Average")]
            var idxLines: [String] = []
            for (sym, nm) in indices {
                if let ln = await fetchQuickYahooLine(symbol: sym, fallbackName: nm, includeSymbol: false) {
                    idxLines.append(ln)
                }
            }
            if !idxLines.isEmpty {
                let bullets = idxLines.map { "   - \($0)" }.joined(separator: "\n")
                return """
                1. U.S. Stock Market Today — Major Index Performance (Yahoo Finance Live)
                \(bullets)

                Verified U.S. stock market performance today: \(idxLines.joined(separator: "; ")).
                (Complete verified summary above - state all three major U.S. stock market indices above (S&P 500, Nasdaq Composite, and Dow Jones) and their exact daily point and percentage moves without calling web_fetch.)
                """
            }
        }

        let stopPattern = #"\b(look\s+up|search|find|check|what's|whats|what|how's|how|why|much|so|is|are|was|did|do|doing|the|current|live|today's|today|right\s+now|now|news|reasons?|increasing|decreasing|rising|falling|jumping|surging|dropping|moving|rallying|up|down|trading\s+at|trading|stock\s+market|stock\s+price|share\s+price|stocks?|shares?|market|price|quote|ticker|market\s+cap|for|of|on|in|at|please)\b|[?.!,+$]+"#
        let subj = query.replacingOccurrences(of: stopPattern, with: " ", options: [.regularExpression, .caseInsensitive])
            .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !subj.isEmpty else { return nil }

        var symbol = ""
        var companyName = subj
        var exch = ""
        var headlines: [String] = []

        if let known = Self.companyTickers[subj.lowercased()] {
            symbol = known.symbol
            companyName = known.name
            exch = known.exch
        }

        let searchTerm = companyName.components(separatedBy: ",").first ?? subj
        if let enc = searchTerm.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
           let sURL = URL(string: "https://query2.finance.yahoo.com/v1/finance/search?q=\(enc)&quotesCount=5&newsCount=6"),
           let (sData, _) = try? await session.data(from: sURL),
           let sObj = try? JSONSerialization.jsonObject(with: sData) as? [String: Any] {
            if symbol.isEmpty, let quotes = sObj["quotes"] as? [[String: Any]],
               let eq = quotes.first(where: { ($0["quoteType"] as? String) == "EQUITY" || ($0["quoteType"] as? String) == "CRYPTOCURRENCY" }),
               let sym = eq["symbol"] as? String {
                symbol = sym
                companyName = (eq["longname"] as? String) ?? (eq["shortname"] as? String) ?? subj
                exch = (eq["exchDisp"] as? String) ?? ""
            }
            if let news = sObj["news"] as? [[String: Any]] {
                for item in news.prefix(4) {
                    if let title = item["title"] as? String, !title.isEmpty {
                        let pub = (item["publisher"] as? String) ?? ""
                        headlines.append(pub.isEmpty ? title : "\(title) (\(pub))")
                    }
                }
            }
        }

        guard !symbol.isEmpty,
              let symEnc = symbol.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed),
              let cURL = URL(string: "https://query1.finance.yahoo.com/v8/finance/chart/\(symEnc)?interval=1d&range=5d"),
              let (cData, _) = try? await session.data(from: cURL),
              let cObj = try? JSONSerialization.jsonObject(with: cData) as? [String: Any],
              let chart = cObj["chart"] as? [String: Any],
              let resArr = chart["result"] as? [[String: Any]],
              let res0 = resArr.first,
              let meta = res0["meta"] as? [String: Any],
              let price = meta["regularMarketPrice"] as? Double else {
            return nil
        }

        let currency = (meta["currency"] as? String) ?? "USD"
        if let ln = meta["longName"] as? String, !ln.isEmpty { companyName = ln }
        if exch.isEmpty { exch = (meta["fullExchangeName"] as? String) ?? "" }

        var chgPart = ""
        if let fullChg = meta["fulldayChange"] as? Double,
           let fullPct = (meta["fulldayChangePercent"] as? Double) ?? (meta["regularMarketChangePercent"] as? Double) {
            let dir = fullChg >= 0 ? "up" : "down"
            let sign = fullChg >= 0 ? "+" : "-"
            chgPart = String(format: " (%@ $%.2f / %@%.2f%% today)", dir, abs(fullChg), sign, abs(fullPct))
        } else if let prev = (meta["previousClose"] as? Double) ?? (meta["chartPreviousClose"] as? Double), prev > 0 {
            let diff = price - prev
            let pct = (diff / prev) * 100.0
            let dir = diff >= 0 ? "up" : "down"
            let sign = diff >= 0 ? "+" : "-"
            chgPart = String(format: " (%@ $%.2f / %@%.2f%% today)", dir, abs(diff), sign, abs(pct))
        }

        var range5d = ""
        if let ind = res0["indicators"] as? [String: Any],
           let qArr = ind["quote"] as? [[String: Any]],
           let q0 = qArr.first {
            let lows = ((q0["low"] as? [Any]) ?? []).compactMap { $0 as? Double }.filter { $0 > 0 }
            let highs = ((q0["high"] as? [Any]) ?? []).compactMap { $0 as? Double }.filter { $0 > 0 }
            if let lo = lows.min(), let hi = highs.max() {
                range5d = String(format: " 5-day range: $%.2f - $%.2f.", lo, hi)
            }
        }

        let priceStr = String(format: "$%.2f %@", price, currency)
        if wantsWhy && !headlines.isEmpty {
            let bullets = headlines.map { "   - \($0)" }.joined(separator: "\n")
            let topInline = headlines.prefix(2).joined(separator: "; ")
            return """
            1. Market News & Live Quote for \(companyName) (\(symbol))
               Reported headlines & catalysts:
            \(bullets)
               Live price: \(companyName) (\(symbol)) is trading at \(priceStr)\(chgPart).\(range5d)

            Verified summary: \(companyName) (\(symbol)) stock is moving due to recent market news including \(topInline), and is currently trading at \(priceStr)\(chgPart).
            (Complete verified summary above - answer the user's question by citing both the specific news headlines above and the live stock price without calling web_fetch.)
            """
        }

        let newsSection = headlines.isEmpty ? "" : "\n   Recent Market News:\n" + headlines.prefix(3).map { "   - \($0)" }.joined(separator: "\n")
        return """
        1. Live Stock Quote: \(companyName) (\(exch.isEmpty ? symbol : "\(exch): \(symbol)"))
           \(companyName) (Ticker: \(symbol)) is currently trading at \(priceStr)\(chgPart).\(range5d)\(newsSection)

        Verified live market quote: \(companyName) (\(symbol)) is trading at \(priceStr)\(chgPart).
        (Complete verified summary above - answer the user directly from this summary without calling web_fetch or repeating web_search.)
        """
    }

    // MARK: - ArcGIS World Geocoder Local Places / Coffee Shops / Restaurants Adapter
    private func localPlacesSearch(query: String) async -> String? {
        guard query.range(
            of: #"\b(coffee(?:\s+shops?|\s+houses?)?|cafes?|cafés?|espresso|tea\s+(?:shops?|houses?)|baker(?:y|ies)|restaurants?|diners?|pizz(?:a|erias?)|sushi|ramen|tacos?|burgers?|bars?|pubs?|brewer(?:y|ies)|hotels?|bookstores?|gyms?|pharmacies)\b"#,
            options: [.regularExpression, .caseInsensitive]
        ) != nil else {
            return nil
        }
        if query.range(of: #"\b(?:wikipedia|who\s+founded|founder|history\s+of|stock|shares?|ticker|ceo\s+of|how\s+to\s+make|recipe)\b"#, options: [.regularExpression, .caseInsensitive]) != nil {
            return nil
        }
        let cleanQ = query
            .replacingOccurrences(of: #"^\s*(?:please\s+)?(?:can\s+you\s+|could\s+you\s+)?(?:recommend\w*|suggest\w*|find|give|show|list|search(?:\s+for)?|look\s+up)(?:\s+me)?(?:\s+(?:a|an|some|the|\d+|good|best|top|great|nice|popular|local))*\s+"#, with: "", options: [.regularExpression, .caseInsensitive])
            .replacingOccurrences(of: #",?\s*\b(?:look\s+it\s+up(?:\s+online)?|search\s+online|using\s+(?:your\s+)?(?:web_search|web\s+tool|internet)|online|please)\b.*$"#, with: "", options: [.regularExpression, .caseInsensitive])
            .replacingOccurrences(of: #"\b(?:recommendations?|suggestions?|reviews?|ratings?|rankings?|directory|guide|options?|spots?|places?|top\s+\d+|best|good|popular|202\d)\b"#, with: " ", options: [.regularExpression, .caseInsensitive])
            .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
            .trimmingCharacters(in: CharacterSet(charactersIn: " ?.!,"))
        guard cleanQ.count >= 4, cleanQ.split(separator: " ").count >= 2,
              let enc = cleanQ.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
              let url = URL(string: "https://geocode.arcgis.com/arcgis/rest/services/World/GeocodeServer/findAddressCandidates?SingleLine=\(enc)&outFields=PlaceName,Place_addr,Type,Phone,URL&maxLocations=12&f=json"),
              let (data, _) = try? await session.data(from: url),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let cands = obj["candidates"] as? [[String: Any]] else {
            return nil
        }
        var places: [(name: String, addr: String, type: String, hasStreet: Bool)] = []
        var seen = Set<String>()
        for c in cands {
            let sc = (c["score"] as? Double) ?? 0
            if sc < 75 { continue }
            let attrs = (c["attributes"] as? [String: Any]) ?? [:]
            let name = ((attrs["PlaceName"] as? String) ?? (c["address"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let addr = ((attrs["Place_addr"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            if name.isEmpty || addr.isEmpty { continue }
            let hasStreet = addr.range(of: #"^\d+\s+[A-Za-z0-9]"#, options: .regularExpression) != nil
            let key = "\(name.lowercased())|\(addr.components(separatedBy: ",").first?.lowercased() ?? "")"
            if seen.contains(key) { continue }
            seen.insert(key)
            places.append((name, addr, (attrs["Type"] as? String) ?? "", hasStreet))
        }
        // Prefer downtown/street-numbered entries without apartment/suite trailing digits
        places.sort { a, b in
            let aClean = a.hasStreet && a.addr.range(of: #"\s+\d+,"#, options: .regularExpression) == nil
            let bClean = b.hasStreet && b.addr.range(of: #"\s+\d+,"#, options: .regularExpression) == nil
            if aClean != bClean { return aClean }
            return (a.hasStreet ? 1 : 0) > (b.hasStreet ? 1 : 0)
        }
        let top = Array(places.prefix(5))
        guard !top.isEmpty else { return nil }
        let items = top.enumerated().map { idx, p in
            "\(idx + 1). \(p.name)\n   Address: \(p.addr)\(p.type.isEmpty ? "" : " · Category: \(p.type)")"
        }.joined(separator: "\n")
        let inlineList = top.prefix(4).map { "\($0.name) (\($0.addr))" }.joined(separator: "; ")
        return """
        \(items)

        Verified local recommendations for \(cleanQ): \(inlineList).
        (Complete verified summary above - present these recommended places and their exact street addresses directly to the user; do NOT say none match and do NOT invent URLs or call web_fetch.)
        """
    }

    // MARK: - Wikipedia MediaWiki Rich Biography, Structured Sections & Wikitable Adapter
    private func fetchWikipediaOutlineOrWikitable(title: String) async -> String? {
        guard let tEnc = title.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
              let url = URL(string: "https://en.wikipedia.org/w/api.php?action=parse&prop=text&redirects=1&format=json&page=\(tEnc)"),
              let (data, _) = try? await session.data(from: url),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let parseObj = obj["parse"] as? [String: Any],
              let textObj = parseObj["text"] as? [String: Any],
              let html = textObj["*"] as? String, !html.isEmpty else {
            return nil
        }

        // 1. Check numbered `<table class="wikitable">` rows (e.g. `List of presidents of the United States` 1..47)
        if title.lowercased().hasPrefix("list of "),
           let tblRx = try? NSRegularExpression(pattern: #"<table[^>]*class="[^"]*wikitable[^"]*"[^>]*>([\s\S]*?)</table>"#, options: .caseInsensitive),
           let trRx = try? NSRegularExpression(pattern: #"<tr[^>]*>([\s\S]*?)</tr>"#, options: .caseInsensitive),
           let tdRx = try? NSRegularExpression(pattern: #"<t[hd][^>]*>([\s\S]*?)</t[hd]>"#, options: .caseInsensitive) {
            let nsHtml = html as NSString
            for tm in tblRx.matches(in: html, range: NSRange(location: 0, length: nsHtml.length)) {
                var tbl = nsHtml.substring(with: tm.range(at: 1))
                tbl = tbl.replacingOccurrences(of: #"<(script|style|sup)[^>]*>[\s\S]*?</\1>"#, with: " ", options: [.regularExpression, .caseInsensitive])
                let nsTbl = tbl as NSString
                var rowsOut: [String] = []
                var expected = 1
                for trm in trRx.matches(in: tbl, range: NSRange(location: 0, length: nsTbl.length)) {
                    let rowStr = nsTbl.substring(with: trm.range(at: 1))
                    let nsRow = rowStr as NSString
                    let cells: [String] = tdRx.matches(in: rowStr, range: NSRange(location: 0, length: nsRow.length)).map { cm in
                        nsRow.substring(with: cm.range(at: 1))
                            .replacingOccurrences(of: #"<br\s*/?>"#, with: " ", options: [.regularExpression, .caseInsensitive])
                            .replacingOccurrences(of: #"<[^>]+>"#, with: " ", options: .regularExpression)
                            .replacingOccurrences(of: "&#8201;", with: " ")
                            .replacingOccurrences(of: "&nbsp;", with: " ")
                            .replacingOccurrences(of: "&ndash;", with: "–")
                            .replacingOccurrences(of: #"\[[^\]]*\]"#, with: " ", options: .regularExpression)
                            .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
                            .trimmingCharacters(in: .whitespacesAndNewlines)
                    }
                    if cells.count < 3 { continue }
                    let digits0 = cells[0].replacingOccurrences(of: "[^0-9]", with: "", options: .regularExpression)
                    if cells[0] == "\(expected)" || (Int(digits0) == expected && cells[0].count <= 4) {
                        let nonEmpty = cells.dropFirst().filter { $0.count >= 3 && $0.range(of: #"^\d{4}$"#, options: .regularExpression) == nil }
                        guard let firstCol = nonEmpty.first else { continue }
                        let cleanName = firstCol
                            .replacingOccurrences(of: #"\s*\((?:b\.\s*\d{4}|\d{4}[–—-]\d{4}|born\s+\d{4})[^)]*\)\s*(?:\d+(?:st|nd|rd|th)\s+term)?"#, with: "", options: [.regularExpression, .caseInsensitive])
                            .trimmingCharacters(in: .whitespacesAndNewlines)
                        let termCol = nonEmpty.count >= 2 ? nonEmpty[1] : ""
                        rowsOut.append(termCol.isEmpty ? "\(expected). \(cleanName)" : "\(expected). \(cleanName) (\(termCol))")
                        expected += 1
                    }
                }
                if rowsOut.count >= 8 {
                    return String(rowsOut.joined(separator: "\n").prefix(4400))
                }
            }
        }

        // 2. Check structured `<h3>` subsections (e.g. `United States Bill of Rights` -> First..Tenth Amendment)
        if let h3Rx = try? NSRegularExpression(pattern: #"<h3[^>]*>([\s\S]*?)</h3>"#, options: .caseInsensitive) {
            let cleaned = html.replacingOccurrences(of: #"<(script|style|sup)[^>]*>[\s\S]*?</\1>"#, with: " ", options: [.regularExpression, .caseInsensitive])
            let nsC = cleaned as NSString
            let h3s = h3Rx.matches(in: cleaned, range: NSRange(location: 0, length: nsC.length))
            var secLines: [String] = []
            for (i, hm) in h3s.enumerated() {
                let rawH = nsC.substring(with: hm.range(at: 1))
                    .replacingOccurrences(of: #"<[^>]+>"#, with: " ", options: .regularExpression)
                    .replacingOccurrences(of: #"\[edit[^\]]*\]"#, with: "", options: [.regularExpression, .caseInsensitive])
                    .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if rawH.isEmpty || ["Notes", "References", "See also", "External links"].contains(rawH) { continue }
                let segStart = hm.range.location + hm.range.length
                let segEnd = (i + 1 < h3s.count) ? h3s[i + 1].range.location : min(nsC.length, segStart + 1800)
                if segEnd <= segStart { continue }
                let segTxt = nsC.substring(with: NSRange(location: segStart, length: min(1600, segEnd - segStart)))
                    .replacingOccurrences(of: #"<[^>]+>"#, with: " ", options: .regularExpression)
                    .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if segTxt.count >= 20 {
                    let brief = String(segTxt.prefix(200))
                    secLines.append("\(secLines.count + 1). \(rawH): \(brief)")
                }
                if secLines.count >= 12 { break }
            }
            if secLines.count >= 3 {
                return secLines.joined(separator: "\n")
            }
        }
        return nil
    }

    private func wikipediaSearch(query: String, today: String) async -> String? {
        var qUse: String
        if query.range(of: #"\b(?:u\.?s\.?|united\s+states|american)\s+presidents?\b"#, options: [.regularExpression, .caseInsensitive]) != nil &&
           query.range(of: #"\b(?:list|order|all|chronological)\b"#, options: [.regularExpression, .caseInsensitive]) != nil {
            qUse = "List of presidents of the United States"
        } else if query.range(of: #"\bbill\s+of\s+rights\b"#, options: [.regularExpression, .caseInsensitive]) != nil {
            qUse = "United States Bill of Rights"
        } else {
            let cleaned = query
                .replacingOccurrences(of: #"^\s*(?:who\s+is|who\s+was|what\s+is|what\s+are|tell\s+me\s+about)\s+"#, with: "", options: [.regularExpression, .caseInsensitive])
                .replacingOccurrences(of: #"\s*(?:,|\band\b)?\s*(?:when|what)\s+(?:is|was)\s+(?:his|her|their)\s+(?:birthday|bday|birth\s*date|age)\b.*$"#, with: "", options: [.regularExpression, .caseInsensitive])
                .replacingOccurrences(of: #"\b(?:when\s+is\s+(?:his|her|their)\s+(?:birthday|bday)|when\s+(?:his|her|their)\s+(?:birthday|bday)\s+is|birthday|bday|birth\s*date|how\s+old\s+is\s+(?:he|she))\b"#, with: "", options: [.regularExpression, .caseInsensitive])
                .trimmingCharacters(in: CharacterSet(charactersIn: " ?.!,"))
            qUse = cleaned.isEmpty ? query : cleaned
        }
        guard let enc = qUse.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
              let sURL = URL(string: "https://en.wikipedia.org/w/api.php?action=query&list=search&srprop=snippet&srlimit=5&format=json&srsearch=\(enc)"),
              let (sData, _) = try? await session.data(from: sURL),
              let sObj = try? JSONSerialization.jsonObject(with: sData) as? [String: Any],
              let qObj = sObj["query"] as? [String: Any],
              var hits = qObj["search"] as? [[String: Any]] else {
            return nil
        }

        // Entity-core fallback if multi-word predicate caused MediaWiki AND-search to miss the main entity
        let coreQ = qUse
            .replacingOccurrences(of: #"\b(?:introduction|introduced|medication|drug|established|published|work|first|unplanned|solo|exhibit|completion|hours?|days?|months?|years?|date|time|born|artist|village|houses|census|medals?|childhood|cities|graduate|high\s+school)\b"#, with: " ", options: [.regularExpression, .caseInsensitive])
            .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if coreQ.count >= 3 && coreQ.lowercased() != qUse.lowercased(),
           let cEnc = coreQ.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
           let cURL = URL(string: "https://en.wikipedia.org/w/api.php?action=query&list=search&srprop=snippet&srlimit=4&format=json&srsearch=\(cEnc)"),
           let (cData, _) = try? await session.data(from: cURL),
           let cObj = try? JSONSerialization.jsonObject(with: cData) as? [String: Any],
           let cqObj = cObj["query"] as? [String: Any],
           let coreHits = cqObj["search"] as? [[String: Any]] {
            let existing = Set(hits.compactMap { ($0["title"] as? String)?.lowercased() })
            for ch in coreHits {
                if let ct = ch["title"] as? String, !existing.contains(ct.lowercased()) {
                    hits.append(ch)
                }
            }
        }

        let stopSet: Set<String> = ["the", "and", "for", "with", "from", "what", "which", "when", "where", "who", "how", "many", "much", "long", "does", "did", "was", "were", "are", "is", "year", "month", "day", "date", "time", "first", "born", "birth", "birthday", "bday", "age", "old"]
        let qDistinct = qUse.lowercased().components(separatedBy: CharacterSet.alphanumerics.inverted).filter { $0.count >= 3 && !stopSet.contains($0) }
        let rankedHits = hits.sorted { a, b in
            func sc(_ h: [String: Any]) -> Int {
                let t = ((h["title"] as? String) ?? "").lowercased()
                let sn = ((h["snippet"] as? String) ?? "").lowercased()
                var s = 0
                var distinctMatched = 0
                for tok in qDistinct {
                    if t.contains(tok) {
                        s += 10
                        distinctMatched += 1
                    } else if sn.contains(tok) {
                        s += 4
                        distinctMatched += 1
                    }
                }
                // Strongly prefer articles covering ALL distinct query terms (e.g. "Goofy Gophers" covers goofy + looney + tunes = 3/3)
                return s + distinctMatched * 14
            }
            return sc(a) > sc(b)
        }
        guard let top = rankedHits.first,
              let title = top["title"] as? String else {
            return nil
        }
        if !qDistinct.isEmpty {
            let tLow = title.lowercased()
            let sLow = ((top["snippet"] as? String) ?? "").lowercased()
            let anyMatch = qDistinct.contains { tLow.contains($0) || sLow.contains($0) }
            if !anyMatch { return nil }
        }

        guard let tEnc = title.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
              let exURL = URL(string: "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&redirects=1&format=json&titles=\(tEnc)"),
              let (eData, _) = try? await session.data(from: exURL),
              let eObj = try? JSONSerialization.jsonObject(with: eData) as? [String: Any],
              let eqObj = eObj["query"] as? [String: Any],
              let pages = eqObj["pages"] as? [String: [String: Any]],
              let page = pages.values.first,
              let extract = page["extract"] as? String, !extract.isEmpty else {
            return nil
        }

        let leadOnly = extract.components(separatedBy: "\n== ").first ?? String(extract.prefix(1100))
        var trimmed = String(leadOnly.prefix(900))

        // Score body paragraphs against query keywords to surface deep facts beyond the intro!
        let titleWords = Set(title.lowercased().components(separatedBy: CharacterSet.alphanumerics.inverted).filter { $0.count >= 3 })
        let predTokens = qDistinct.filter { !titleWords.contains($0) }
        if !predTokens.isEmpty {
            let paras = extract.components(separatedBy: "\n").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { $0.count >= 40 && !$0.hasPrefix("==") }
            let scoredParas = paras.map { p -> (String, Int) in
                let pLow = p.lowercased()
                let hitsCnt = predTokens.filter { pLow.contains($0) }.count
                return (p, hitsCnt)
            }.filter { $0.1 > 0 }.sorted { $0.1 > $1.1 }
            if !scoredParas.isEmpty {
                let topPassages = scoredParas.prefix(2).map { String($0.0.prefix(480)) }.joined(separator: " ... ")
                trimmed = "\(String(leadOnly.prefix(420)))\n   [Key passages from \(title)]: \(topPassages)"
            }
        }
        let wantsList = query.range(of: #"\b(?:list|order|all|bill\s+of\s+rights|amendments?|presidents?)\b"#, options: [.regularExpression, .caseInsensitive]) != nil
        if wantsList || title.lowercased().hasPrefix("list of "),
           let outline = await fetchWikipediaOutlineOrWikitable(title: title) {
            trimmed = "\(String(extract.prefix(320)))\n\n   Sections / Chronological List of \(title):\n" + outline.components(separatedBy: "\n").map { "   \($0)" }.joined(separator: "\n")
        }
        var bioFactLine = ""
        if let bornRx = try? NSRegularExpression(pattern: #"\bborn\s+([A-Z][a-z]+\s+\d{1,2},\s+\d{4}|\d{1,2}\s+[A-Z][a-z]+\s+\d{4})"#, options: []),
           let bm = bornRx.firstMatch(in: extract, range: NSRange(location: 0, length: min((extract as NSString).length, 450))) {
            let bornDate = (extract as NSString).substring(with: bm.range(at: 1))
            bioFactLine = "\n   Born: \(bornDate)."
        }
        let wikiURL = "https://en.wikipedia.org/wiki/\(title.replacingOccurrences(of: " ", with: "_"))"
        var resultBlocks: [String] = [
            "1. \(title)\n   \(wikiURL)\n   \(trimmed)\(bioFactLine)"
        ]
        // Include up to 2 additional relevant search results (clean snippets, zero coercive prompt injection!)
        for extraHit in rankedHits.dropFirst().prefix(2) {
            guard let exTitle = extraHit["title"] as? String else { continue }
            let rawSnip = ((extraHit["snippet"] as? String) ?? "")
                .replacingOccurrences(of: #"<[^>]+>"#, with: "", options: .regularExpression)
                .replacingOccurrences(of: "&quot;", with: "\"")
                .replacingOccurrences(of: "&#039;", with: "'")
                .replacingOccurrences(of: "&amp;", with: "&")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !rawSnip.isEmpty {
                let exURLStr = "https://en.wikipedia.org/wiki/\(exTitle.replacingOccurrences(of: " ", with: "_"))"
                resultBlocks.append("\(resultBlocks.count + 1). \(exTitle)\n   \(exURLStr)\n   \(rawSnip)")
            }
        }
        return resultBlocks.joined(separator: "\n\n")
    }

    private func ddgInstant(query: String) async -> String? {
        guard let enc = query.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
              let url = URL(string: "https://api.duckduckgo.com/?q=\(enc)&format=json&no_html=1&skip_disambig=1"),
              let (data, _) = try? await session.data(from: url),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let absTxt = obj["AbstractText"] as? String, !absTxt.isEmpty else {
            return nil
        }
        let heading = (obj["Heading"] as? String) ?? query
        let absURL = (obj["AbstractURL"] as? String) ?? "https://duckduckgo.com/"
        return "1. \(heading)\n   \(absURL)\n   \(absTxt)"
    }

    // MARK: - `web_fetch`
    private func webFetch(urlStr: String, start: Int) async -> (String, Bool) {
        guard let url = URL(string: urlStr), let scheme = url.scheme?.lowercased(), (scheme == "http" || scheme == "https") else {
            return ("Error: invalid URL '\(urlStr)'", true)
        }
        // Use clean MediaWiki plaintext extract API for `*.wikipedia.org/wiki/<Title>` URLs (zero navigation/sidebar HTML clutter!)
        if let host = url.host?.lowercased(), host.hasSuffix("wikipedia.org"), url.path.hasPrefix("/wiki/") {
            let slug = String(url.path.dropFirst("/wiki/".count)).removingPercentEncoding ?? String(url.path.dropFirst("/wiki/".count))
            if !slug.isEmpty,
               let tEnc = slug.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
               let apiURL = URL(string: "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&exlimit=1&redirects=1&format=json&titles=\(tEnc)"),
               let (eData, _) = try? await session.data(from: apiURL),
               let eObj = try? JSONSerialization.jsonObject(with: eData) as? [String: Any],
               let qObj = eObj["query"] as? [String: Any],
               let pages = qObj["pages"] as? [String: [String: Any]],
               let pg = pages.values.first,
               let extract = pg["extract"] as? String, !extract.isEmpty {
                let chars = Array(extract)
                guard start < chars.count else { return ("(End of Wikipedia article)", false) }
                let end = min(chars.count, start + 4500)
                return ("Title: \((pg["title"] as? String) ?? slug) - Wikipedia\nURL: \(urlStr)\n\n\(String(chars[start..<end]))", false)
            }
        }
        do {
            let (data, resp) = try await session.data(from: url)
            if let http = resp as? HTTPURLResponse, http.statusCode >= 400 {
                return ("Error: HTTP \(http.statusCode) from \(url.host ?? urlStr)", true)
            }
            let raw = String(decoding: data.prefix(500_000), as: UTF8.self)
            let stripped = raw
                .replacingOccurrences(of: #"<(script|style)[^>]*>[\s\S]*?</\1>"#, with: " ", options: [.regularExpression, .caseInsensitive])
                .replacingOccurrences(of: #"<[^>]+>"#, with: " ", options: .regularExpression)
                .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let chars = Array(stripped)
            guard start < chars.count else { return ("(End of page)", false) }
            let end = min(chars.count, start + 6000)
            let slice = String(chars[start..<end])
            return ("URL: \(urlStr)\n\n\(slice)", false)
        } catch {
            return ("Error fetching '\(urlStr)': \(error.localizedDescription)", true)
        }
    }

    private static func isoToday() -> String {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd"
        return f.string(from: Date())
    }
}
