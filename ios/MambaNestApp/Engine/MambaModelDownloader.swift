import Foundation
import Darwin

/// Progress snapshot emitted on the main actor / callback during Over-the-Air (OTA) GitHub Release model setup.
struct ModelDownloadProgress: Equatable, Sendable {
    var currentFile: String
    var fileIndex: Int
    var totalFiles: Int
    var bytesCompleted: Int64
    var totalBytesExpected: Int64

    var completedMB: Double { Double(bytesCompleted) / 1_000_000.0 }
    var totalMB: Double { max(1.0, Double(totalBytesExpected) / 1_000_000.0) }
    var fraction: Double {
        guard totalBytesExpected > 0 else { return 0.0 }
        return min(1.0, max(0.0, Double(bytesCompleted) / Double(totalBytesExpected)))
    }
}

/// Manages 3-tier zero-copy `.mbn` Metal weight resolution & Over-the-Air (OTA) streaming download from GitHub Releases:
///   1. Pre-bundled Xcode `Bundle.main` (`Resources/Models/pack_manifest.json`) — instant offline boot.
///   2. Cached on-device `Application Support/MambaNest/Models/` (`isExcludedFromBackup = true`) — instant offline boot.
///   3. Streaming OTA download from `https://github.com/Fchaubard/mambanest-pi/releases/download/weights-v2/ios__<file>`
///      with 16 KB VM-page alignment + `MBNPACK1` magic validation and resumable per-file persistence.
final class MambaModelDownloader: NSObject, @unchecked Sendable {
    static let releaseTag = "weights-v2"
    static let releaseBaseURL = "https://github.com/Fchaubard/mambanest-pi/releases/download/\(releaseTag)"
    static let assetPrefix = "ios__"

    static func appSupportModelsDirectory() throws -> URL {
        let fm = FileManager.default
        guard let appSup = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first else {
            throw NSError(domain: "MambaModelDownloader", code: 1, userInfo: [NSLocalizedDescriptionKey: "Cannot resolve Application Support directory."])
        }
        var dir = appSup.appendingPathComponent("MambaNest/Models", isDirectory: true)
        if !fm.fileExists(atPath: dir.path) {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        var rv = URLResourceValues()
        rv.isExcludedFromBackup = true
        try? dir.setResourceValues(rv)
        return dir
    }

    /// Validate an on-disk `.mbn` or `.tiktoken` file before trusting it for `mmap` zero-copy Metal buffers.
    static func isValidModelAsset(at url: URL) -> Bool {
        let path = url.path
        let fd = Darwin.open(path, O_RDONLY)
        guard fd >= 0 else { return false }
        defer { Darwin.close(fd) }
        var st = Darwin.stat()
        guard Darwin.fstat(fd, &st) == 0 else { return false }
        let len = Int(st.st_size)
        if url.pathExtension == "mbn" {
            guard len >= MBNFile.pageSize * 2, len % MBNFile.pageSize == 0 else { return false }
            var magic = [UInt8](repeating: 0, count: 8)
            let n = Darwin.read(fd, &magic, 8)
            guard n == 8, String(bytes: magic, encoding: .utf8) == "MBNPACK1" else { return false }
            return true
        } else if url.pathExtension == "tiktoken" {
            return len > 1_000_000
        } else if url.lastPathComponent == "pack_manifest.json" {
            return len > 200
        }
        return len > 0
    }

    /// Return the core startup asset filenames required by `manifest` (`default_seed` + shared 81M head + router/combiner + all 8 routed experts).
    static func coreRequiredFiles(for manifest: PackManifest) -> [(name: String, estimatedBytes: Int64)] {
        var list: [(String, Int64)] = [
            (manifest.tokenizer_file, 3_600_000),
            (manifest.combiner_gate_file, 450_000),
            (manifest.router_aux_file, 8_800_000),
            (manifest.router_body_file, 41_500_000),
            (manifest.shared_81m_head_file, 218_000_000),
        ]
        if let defSeed = manifest.seeds[manifest.default_seed] {
            if defSeed.shares_81m_head {
                list.append((defSeed.body_file, Int64(defSeed.total_mb * 1_000_000)))
            } else {
                // Split ~51% body / 49% head estimate for progress bar display
                let totalB = Int64(defSeed.total_mb * 1_000_000)
                list.append((defSeed.body_file, Int64(Double(totalB) * 0.51)))
                list.append((defSeed.head_file, Int64(Double(totalB) * 0.49)))
            }
        }
        for exp in manifest.experts {
            list.append((exp.file, Int64(exp.mb * 1_000_000)))
        }
        var seen = Set<String>()
        return list.filter { seen.insert($0.0).inserted }
    }

    static func hasCompleteCorePack(in dir: URL) -> Bool {
        let manURL = dir.appendingPathComponent("pack_manifest.json")
        guard isValidModelAsset(at: manURL),
              let data = try? Data(contentsOf: manURL),
              let man = try? JSONDecoder().decode(PackManifest.self, from: data) else {
            return false
        }
        for (fname, _) in coreRequiredFiles(for: man) {
            if !isValidModelAsset(at: dir.appendingPathComponent(fname)) {
                return false
            }
        }
        return true
    }

    /// Resolve a ready local models directory immediately if bundled or cached; otherwise stream the core pack from GitHub Releases.
    static func resolveOrDownloadModels(
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void
    ) async throws -> URL {
        // 1. Pre-bundled inside Xcode app bundle (`Resources/Models`)
        if let bundleModels = Bundle.main.resourceURL?.appendingPathComponent("Models"),
           hasCompleteCorePack(in: bundleModels) {
            return bundleModels
        }
        if let bundleRoot = Bundle.main.resourceURL,
           hasCompleteCorePack(in: bundleRoot) {
            return bundleRoot
        }

        // 2. Cached on-device in `Application Support/MambaNest/Models`
        let appSupModels = try appSupportModelsDirectory()
        if hasCompleteCorePack(in: appSupModels) {
            return appSupModels
        }

        #if targetEnvironment(simulator)
        // 3. Simulator convenience fallback if local Mac dev folder already has exported `.mbn` files
        for candidate in [
            "/Users/francoischaubard/Downloads/MambaNest-iOS/MambaNestApp/Resources/Models",
        ] {
            let devURL = URL(fileURLWithPath: candidate)
            if hasCompleteCorePack(in: devURL) {
                return devURL
            }
        }
        #endif

        // 4. First-launch Over-the-Air streaming download from GitHub Release `weights-v2`
        let manDest = appSupModels.appendingPathComponent("pack_manifest.json")
        if !isValidModelAsset(at: manDest) {
            onProgress(ModelDownloadProgress(currentFile: "pack_manifest.json", fileIndex: 0, totalFiles: 1, bytesCompleted: 0, totalBytesExpected: 4_000))
            try await downloadSingleAsset(remoteName: "\(assetPrefix)pack_manifest.json", destination: manDest) { _, _ in }
        }
        let manData = try Data(contentsOf: manDest)
        let manifest = try JSONDecoder().decode(PackManifest.self, from: manData)
        let required = coreRequiredFiles(for: manifest)
        let totalExpected = required.reduce(Int64(0)) { $0 + $1.estimatedBytes }

        var cumulativeDone: Int64 = 0
        for (idx, item) in required.enumerated() {
            let dest = appSupModels.appendingPathComponent(item.name)
            if isValidModelAsset(at: dest) {
                let actual = (try? FileManager.default.attributesOfItem(atPath: dest.path)[.size] as? Int64) ?? item.estimatedBytes
                cumulativeDone += actual
                onProgress(ModelDownloadProgress(
                    currentFile: item.name,
                    fileIndex: idx + 1,
                    totalFiles: required.count,
                    bytesCompleted: min(cumulativeDone, totalExpected),
                    totalBytesExpected: max(totalExpected, cumulativeDone)
                ))
                continue
            }
            let baseBeforeFile = cumulativeDone
            try await downloadSingleAsset(
                remoteName: "\(assetPrefix)\(item.name)",
                destination: dest
            ) { written, fileExpected in
                let effTotal = max(totalExpected, baseBeforeFile + max(fileExpected, written))
                onProgress(ModelDownloadProgress(
                    currentFile: item.name,
                    fileIndex: idx + 1,
                    totalFiles: required.count,
                    bytesCompleted: baseBeforeFile + written,
                    totalBytesExpected: effTotal
                ))
            }
            guard isValidModelAsset(at: dest) else {
                try? FileManager.default.removeItem(at: dest)
                throw NSError(domain: "MambaModelDownloader", code: 3, userInfo: [
                    NSLocalizedDescriptionKey: "Downloaded \(item.name) failed 16 KB MBNPACK1 integrity verification."
                ])
            }
            var rv = URLResourceValues()
            rv.isExcludedFromBackup = true
            var mutDest = dest
            try? mutDest.setResourceValues(rv)
            let actual = (try? FileManager.default.attributesOfItem(atPath: dest.path)[.size] as? Int64) ?? item.estimatedBytes
            cumulativeDone += actual
        }
        return appSupModels
    }

    /// Ensure an optional T-shirt seed (`400m`, `80m`, `40m`, `8m`) exists in `modelsDir`, fetching it on demand if `modelsDir` is writable.
    static func ensureSeedPresent(
        seedSize: String,
        modelsDir: URL,
        manifest: PackManifest,
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void
    ) async throws {
        guard let entry = manifest.seeds[seedSize] else { return }
        var needed: [String] = [entry.body_file]
        if !entry.shares_81m_head {
            needed.append(entry.head_file)
        }
        let missing = needed.filter { !isValidModelAsset(at: modelsDir.appendingPathComponent($0)) }
        guard !missing.isEmpty else { return }

        guard FileManager.default.isWritableFile(atPath: modelsDir.path) else {
            throw NSError(domain: "MambaModelDownloader", code: 4, userInfo: [
                NSLocalizedDescriptionKey: "Seed '\(seedSize)' was not included in this read-only app bundle. Run ./ios/scripts/fetch_ios_models.sh --all or use OTA Application Support mode."
            ])
        }

        let estTotal = Int64(entry.total_mb * 1_000_000)
        var doneSoFar: Int64 = 0
        for (i, fname) in missing.enumerated() {
            let dest = modelsDir.appendingPathComponent(fname)
            let base = doneSoFar
            try await downloadSingleAsset(
                remoteName: "\(assetPrefix)\(fname)",
                destination: dest
            ) { written, fileExp in
                onProgress(ModelDownloadProgress(
                    currentFile: fname,
                    fileIndex: i + 1,
                    totalFiles: missing.count,
                    bytesCompleted: base + written,
                    totalBytesExpected: max(estTotal, base + max(fileExp, written))
                ))
            }
            guard isValidModelAsset(at: dest) else {
                try? FileManager.default.removeItem(at: dest)
                throw NSError(domain: "MambaModelDownloader", code: 5, userInfo: [
                    NSLocalizedDescriptionKey: "Downloaded \(fname) failed 16 KB MBNPACK1 integrity verification."
                ])
            }
            var rv = URLResourceValues()
            rv.isExcludedFromBackup = true
            var mutDest = dest
            try? mutDest.setResourceValues(rv)
            let actual = (try? FileManager.default.attributesOfItem(atPath: dest.path)[.size] as? Int64) ?? 0
            doneSoFar += actual
        }
    }

    private static func downloadSingleAsset(
        remoteName: String,
        destination: URL,
        onBytes: @escaping @Sendable (Int64, Int64) -> Void
    ) async throws {
        guard let url = URL(string: "\(releaseBaseURL)/\(remoteName)") else {
            throw NSError(domain: "MambaModelDownloader", code: 10, userInfo: [NSLocalizedDescriptionKey: "Invalid release asset URL for \(remoteName)"])
        }
        let delegate = StreamingDownloadDelegate(destination: destination, onBytes: onBytes)
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 60
        config.timeoutIntervalForResource = 3600
        let session = URLSession(configuration: config, delegate: delegate, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }
        try await delegate.start(on: session, url: url)
    }
}

private final class StreamingDownloadDelegate: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    private let destination: URL
    private let onBytes: @Sendable (Int64, Int64) -> Void
    private var continuation: CheckedContinuation<Void, Error>?
    private var lock = NSLock()
    private var finished = false

    init(destination: URL, onBytes: @escaping @Sendable (Int64, Int64) -> Void) {
        self.destination = destination
        self.onBytes = onBytes
    }

    func start(on session: URLSession, url: URL) async throws {
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            lock.lock()
            self.continuation = cont
            lock.unlock()
            var req = URLRequest(url: url)
            req.setValue("mambanest-ios/2.0", forHTTPHeaderField: "User-Agent")
            let task = session.downloadTask(with: req)
            task.resume()
        }
    }

    private func complete(with result: Result<Void, Error>) {
        lock.lock()
        guard !finished, let cont = continuation else {
            lock.unlock()
            return
        }
        finished = true
        continuation = nil
        lock.unlock()
        cont.resume(with: result)
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        let exp = totalBytesExpectedToWrite > 0 ? totalBytesExpectedToWrite : totalBytesWritten
        onBytes(totalBytesWritten, exp)
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        if let http = downloadTask.response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            complete(with: .failure(NSError(
                domain: "MambaModelDownloader",
                code: http.statusCode,
                userInfo: [NSLocalizedDescriptionKey: "HTTP \(http.statusCode) downloading \(destination.lastPathComponent) from GitHub Release \(MambaModelDownloader.releaseTag)."]
            )))
            return
        }
        do {
            let fm = FileManager.default
            try fm.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
            let tmpPart = destination.appendingPathExtension("part")
            try? fm.removeItem(at: tmpPart)
            try fm.moveItem(at: location, to: tmpPart)
            if fm.fileExists(atPath: destination.path) {
                _ = try fm.replaceItemAt(destination, withItemAt: tmpPart)
            } else {
                try fm.moveItem(at: tmpPart, to: destination)
            }
            complete(with: .success(()))
        } catch {
            complete(with: .failure(error))
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if let error {
            complete(with: .failure(error))
        }
    }
}
