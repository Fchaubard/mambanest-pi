import Foundation
import Metal
import Darwin

/// Zero-copy `mmap` + `MTLDevice.makeBuffer(bytesNoCopy:)` loader for 16,384-byte VM-page-aligned `.mbn` files.
/// Maps model weights directly from flash storage into unified Apple Silicon GPU/CPU memory with zero heap copy.
final class MBNFile {
    struct TensorDesc: Codable {
        let dtype: String
        let shape: [Int]
        let offset: Int
        let nbytes: Int
    }

    struct Header: Codable {
        let kind: String
        let payload_bytes: Int
        let tensors: [String: TensorDesc]
    }

    static let pageSize = 16384

    let url: URL
    let header: Header
    let metaDict: [String: Any]
    let metalBuffer: MTLBuffer

    private let mappedPtr: UnsafeMutableRawPointer
    private let mappedLen: Int
    private let ownsMunmapInDeinit: Bool

    init(url: URL, device: MTLDevice) throws {
        self.url = url
        let path = url.path
        let fd = Darwin.open(path, O_RDONLY)
        guard fd >= 0 else {
            throw NSError(domain: "MBNFile", code: 1, userInfo: [NSLocalizedDescriptionKey: "Cannot open \(path)"])
        }

        var st = Darwin.stat()
        guard Darwin.fstat(fd, &st) == 0 else {
            Darwin.close(fd)
            throw NSError(domain: "MBNFile", code: 2, userInfo: [NSLocalizedDescriptionKey: "Cannot stat \(path)"])
        }
        let fileLen = Int(st.st_size)
        guard fileLen >= Self.pageSize * 2, fileLen % Self.pageSize == 0 else {
            Darwin.close(fd)
            throw NSError(domain: "MBNFile", code: 3, userInfo: [NSLocalizedDescriptionKey: "Invalid .mbn page alignment (\(fileLen)) in \(path)"])
        }

        guard let ptr = Darwin.mmap(nil, fileLen, PROT_READ, MAP_PRIVATE, fd, 0), ptr != MAP_FAILED else {
            Darwin.close(fd)
            throw NSError(domain: "MBNFile", code: 4, userInfo: [NSLocalizedDescriptionKey: "mmap failed for \(path)"])
        }
        // POSIX mmap retains the file mapping independently after close(fd); close immediately to avoid holding open FDs
        Darwin.close(fd)

        // Verify magic "MBNPACK1"
        let magicData = Data(bytes: ptr, count: 8)
        guard String(data: magicData, encoding: .utf8) == "MBNPACK1" else {
            Darwin.munmap(ptr, fileLen)
            throw NSError(domain: "MBNFile", code: 5, userInfo: [NSLocalizedDescriptionKey: "Bad MBN magic in \(path)"])
        }

        let jsonLen = Int(ptr.load(fromByteOffset: 8, as: UInt64.self))
        guard jsonLen > 0, 16 + jsonLen <= Self.pageSize else {
            Darwin.munmap(ptr, fileLen)
            throw NSError(domain: "MBNFile", code: 6, userInfo: [NSLocalizedDescriptionKey: "Corrupt header length in \(path)"])
        }

        let hdrData = Data(bytes: ptr.advanced(by: 16), count: jsonLen)
        let decodedHeader = try JSONDecoder().decode(Header.self, from: hdrData)
        let rawObj = (try? JSONSerialization.jsonObject(with: hdrData) as? [String: Any]) ?? [:]
        let meta = (rawObj["meta"] as? [String: Any]) ?? [:]

        let payloadPtr = ptr.advanced(by: Self.pageSize)
        let payloadLen = fileLen - Self.pageSize

        if let zcBuf = device.makeBuffer(
            bytesNoCopy: payloadPtr,
            length: payloadLen,
            options: .storageModeShared,
            deallocator: { _, _ in
                Darwin.munmap(ptr, fileLen)
            }
        ) {
            self.metalBuffer = zcBuf
            self.ownsMunmapInDeinit = false
        } else if let copyBuf = device.makeBuffer(bytes: payloadPtr, length: payloadLen, options: .storageModeShared) {
            self.metalBuffer = copyBuf
            self.ownsMunmapInDeinit = true
        } else {
            Darwin.munmap(ptr, fileLen)
            throw NSError(domain: "MBNFile", code: 7, userInfo: [NSLocalizedDescriptionKey: "Metal buffer creation failed for \(path)"])
        }

        self.mappedPtr = ptr
        self.mappedLen = fileLen
        self.header = decodedHeader
        self.metaDict = meta
    }

    deinit {
        if ownsMunmapInDeinit {
            Darwin.munmap(mappedPtr, mappedLen)
        }
    }

    var payloadBasePtr: UnsafeRawPointer {
        UnsafeRawPointer(mappedPtr.advanced(by: Self.pageSize))
    }

    func tensor(_ name: String) throws -> TensorDesc {
        guard let t = header.tensors[name] else {
            throw NSError(domain: "MBNFile", code: 8, userInfo: [NSLocalizedDescriptionKey: "Missing tensor '\(name)' in \(url.lastPathComponent)"])
        }
        return t
    }

    func floatArray(_ name: String) throws -> [Float] {
        let t = try tensor(name)
        let count = t.nbytes / MemoryLayout<Float>.size
        let ptr = payloadBasePtr.advanced(by: t.offset).assumingMemoryBound(to: Float.self)
        return Array(UnsafeBufferPointer(start: ptr, count: count))
    }

    func float16Ptr(_ name: String) throws -> (UnsafePointer<UInt16>, [Int]) {
        let t = try tensor(name)
        let ptr = payloadBasePtr.advanced(by: t.offset).assumingMemoryBound(to: UInt16.self)
        return (ptr, t.shape)
    }
}

struct PackManifest: Codable {
    struct SeedEntry: Codable, Identifiable {
        let seed_size: String
        let label: String
        let d_model: Int
        let n_layers: Int
        let default_seed_weight: Float
        let body_file: String
        let head_file: String
        let shares_81m_head: Bool
        let total_mb: Double

        var id: String { seed_size }
    }

    struct ExpertEntry: Codable, Identifiable {
        let id: String
        let file: String
        let router_class_index: Int
        let mb: Double
    }

    struct SamplerDefaults: Codable {
        let temperature: Float
        let min_p: Float
        let top_k: Int
        let repetition_penalty: Float
        let max_tokens: Int
    }

    let format: String
    let default_seed: String
    let default_k: Int
    let vocab_size: Int
    let tokenizer_file: String
    let shared_81m_head_file: String
    let router_body_file: String
    let router_aux_file: String
    let combiner_gate_file: String
    let seeds: [String: SeedEntry]
    let experts: [ExpertEntry]
    let sampler_defaults: SamplerDefaults
}
