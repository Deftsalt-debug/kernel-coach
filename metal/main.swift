// Runs the first and last version of every kernel on the Apple GPU and prints one JSON line each.
//
//   kcoach-metal <shader-dir> [--small] [kernel ...]
//
// Time is MTLCommandBuffer.gpuEndTime - gpuStartTime: the GPU's own clock, with no CPU overhead.
import Foundation
import Metal

func die(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

// MARK: Inputs, bit-identical to kernels/common/harness.h

func mix32(_ i: UInt32, _ seed: UInt32) -> UInt32 {
    var h = i &+ seed &* 0x9E37_79B9
    h ^= h >> 16; h = h &* 0x85EB_CA6B
    h ^= h >> 13; h = h &* 0xC2B2_AE35
    h ^= h >> 16
    return h
}
func unitFloat(_ i: Int, _ seed: UInt32) -> Float { Float(mix32(UInt32(truncatingIfNeeded: i), seed) >> 8) * (1.0 / 16_777_216.0) }
let unitRoundoff = 1.0 / Double(1 << 24)

// MARK: Device

guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { die("no Metal device") }
var arguments = Array(CommandLine.arguments.dropFirst())
guard !arguments.isEmpty else { die("usage: kcoach-metal <shader-dir> [--small] [kernel ...]") }
let shaderDir = URL(fileURLWithPath: arguments.removeFirst())
let small = arguments.contains("--small")  // quick correctness pass, not for timing
arguments.removeAll { $0 == "--small" }
let selected = Set(arguments)
let supported: Set<String> = ["ceilings", "reduction", "transpose", "sgemm", "softmax", "histogram"]
let unknown = selected.subtracting(supported).sorted()
guard unknown.isEmpty else { die("Unknown kernels: \(unknown.joined(separator: ", "))") }
let warmup = small ? 1 : 5
let reps = small ? 2 : 30

func library(_ name: String) -> MTLLibrary {
    do {
        let source = try String(contentsOf: shaderDir.appendingPathComponent(name + ".metal"), encoding: .utf8)
        return try device.makeLibrary(source: source, options: nil)
    } catch { die("\(name).metal: \(error)") }
}

func pipeline(_ lib: MTLLibrary, _ name: String) -> MTLComputePipelineState {
    guard let f = lib.makeFunction(name: name) else { die("no kernel named \(name)") }
    do {
        let p = try device.makeComputePipelineState(function: f)
        // The ports assume one SIMD-group is one warp. Stop rather than compute the wrong thing.
        guard p.threadExecutionWidth == 32 else { die("\(name): SIMD width is \(p.threadExecutionWidth), expected 32") }
        return p
    } catch { die("\(name): \(error)") }
}

func buffer<T>(_ values: [T]) -> MTLBuffer {
    values.withUnsafeBytes { bytes in
        guard let source = bytes.baseAddress,
              let result = device.makeBuffer(bytes: source, length: bytes.count, options: .storageModeShared)
        else { die("Could not allocate \(bytes.count) input bytes") }
        return result
    }
}
func empty(_ bytes: Int) -> MTLBuffer {
    guard let result = device.makeBuffer(length: bytes, options: .storageModeShared)
    else { die("Could not allocate \(bytes) output bytes") }
    return result
}

struct Dispatch {
    let pipeline: MTLComputePipelineState
    var buffers: [MTLBuffer]
    var constant: UInt32?  // bound after the buffers
    var threadgroupBytes: [Int] = []
    let groups: MTLSize
    let threads: MTLSize
}

/// Encode the dispatches into one command buffer, run it, and return GPU milliseconds.
func run(_ work: [Dispatch]) -> Double {
    guard let cb = queue.makeCommandBuffer() else { die("Could not allocate a command buffer") }
    for d in work {  // one encoder each, so a later dispatch sees the earlier one's writes
        guard let e = cb.makeComputeCommandEncoder() else { die("Could not create a compute encoder") }
        e.setComputePipelineState(d.pipeline)
        for (i, b) in d.buffers.enumerated() { e.setBuffer(b, offset: 0, index: i) }
        if var c = d.constant { e.setBytes(&c, length: 4, index: d.buffers.count) }
        for (i, n) in d.threadgroupBytes.enumerated() { e.setThreadgroupMemoryLength((n + 15) / 16 * 16, index: i) }
        e.dispatchThreadgroups(d.groups, threadsPerThreadgroup: d.threads)
        e.endEncoding()
    }
    cb.commit()
    cb.waitUntilCompleted()
    if let error = cb.error { die("GPU error: \(error)") }
    let elapsed = (cb.gpuEndTime - cb.gpuStartTime) * 1e3
    guard elapsed.isFinite, elapsed > 0 else { die("GPU timestamps unavailable") }
    return elapsed
}

func median(_ v: [Double]) -> Double {
    let s = v.sorted(), n = s.count
    return n % 2 == 1 ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / 2
}

func emit(_ fields: [String: Any]) {
    do {
        let data = try JSONSerialization.data(withJSONObject: fields, options: [.sortedKeys])
        print(String(decoding: data, as: UTF8.self))
    } catch { die("Invalid Metal result: \(error)") }
    fflush(stdout)
}

/// Warm up, time, check, print. `reset` clears outputs outside the timed region.
func measure(_ kernel: String, _ version: String, size: Int, flops: Double,
             reset: () -> Void, check: () -> Double, _ work: [Dispatch]) {
    var times: [Double] = []
    for r in 0..<(warmup + reps) {
        reset()
        let ms = run(work)
        if r >= warmup { times.append(ms) }
    }
    let error = check()
    emit(["kernel": kernel, "version": version, "size": size, "flops": flops, "reps": reps, "warmup": warmup,
          "median_ms": median(times), "min_ms": times.min()!, "max_ms": times.max()!,
          "correct": error <= 1, "error_over_tolerance": error.isFinite ? error : 1e30])
    if !(error <= 1) { die("\(kernel)/\(version) is wrong: \(error)x tolerance") }
}

/// Worst error as a fraction of its tolerance. NaN counts as infinitely wrong.
func worst(_ got: Double, _ want: Double, _ tolerance: Double) -> Double {
    let e = abs(got - want)
    if e == 0 { return 0 }
    let r = e / tolerance
    return r.isNaN ? .infinity : r
}

let groups1 = { (n: Int) in MTLSize(width: n, height: 1, depth: 1) }
let groups2 = { (w: Int, h: Int) in MTLSize(width: w, height: h, depth: 1) }
func wanted(_ name: String) -> Bool { selected.isEmpty || selected.contains(name) }

// MARK: Kernels

func reduction() {
    let n = small ? 1 << 18 : 1 << 24, lib = library("reduction")
    let x = (0..<n).map { unitFloat($0, 1) }
    let want = x.reduce(0.0) { $0 + Double($1) }
    let tolerance = 4 * Double(n).squareRoot() * unitRoundoff * want  // all inputs are >= 0
    let bx = buffer(x), out = empty(4)
    let reset = { out.contents().storeBytes(of: Float(0), as: Float.self) }
    let check = { worst(Double(out.contents().load(as: Float.self)), want, tolerance) }
    measure("reduction", "v1_naive_atomic", size: n, flops: Double(n), reset: reset, check: check, [
        Dispatch(pipeline: pipeline(lib, "reduction_v1_naive_atomic"), buffers: [bx, out], constant: UInt32(n),
                 groups: groups1(n / 256), threads: groups1(256))])
    measure("reduction", "v5_multi_element", size: n, flops: Double(n), reset: reset, check: check, [
        Dispatch(pipeline: pipeline(lib, "reduction_v5_multi_element"), buffers: [bx, out], constant: UInt32(n),
                 threadgroupBytes: [32], groups: groups1(n / 4096), threads: groups1(256))])
}

func transpose() {
    let n = small ? 512 : 4096, lib = library("transpose")
    let x = (0..<n * n).map { unitFloat($0, 2) }
    let bx = buffer(x), out = empty(n * n * 4)
    let reset = { _ = memset(out.contents(), 0, n * n * 4) }
    let check = { () -> Double in
        let y = out.contents().bindMemory(to: Float.self, capacity: n * n)
        for r in 0..<n { for c in 0..<n where y[c * n + r] != x[r * n + c] { return .infinity } }
        return 0
    }
    let tiles = groups2(n / 32, n / 32), block = groups2(32, 32)
    measure("transpose", "v1_naive", size: n, flops: 0, reset: reset, check: check, [
        Dispatch(pipeline: pipeline(lib, "transpose_v1_naive"), buffers: [bx, out], constant: UInt32(n), groups: tiles, threads: block)])
    measure("transpose", "v3_padded_tile", size: n, flops: 0, reset: reset, check: check, [
        Dispatch(pipeline: pipeline(lib, "transpose_v3_padded_tile"), buffers: [bx, out], constant: UInt32(n),
                 threadgroupBytes: [32 * 33 * 4], groups: tiles, threads: block)])
}

func sgemm() {
    let n = small ? 128 : 1024, lib = library("sgemm")
    let a = (0..<n * n).map { unitFloat($0, 31) - 0.5 }, b = (0..<n * n).map { unitFloat($0, 32) - 0.5 }
    var want = [Double](repeating: 0, count: n * n), scale = want
    a.withUnsafeBufferPointer { a in b.withUnsafeBufferPointer { b in
        want.withUnsafeMutableBufferPointer { want in scale.withUnsafeMutableBufferPointer { scale in
            nonisolated(unsafe) let w = want, s = scale, pa = a, pb = b
            DispatchQueue.concurrentPerform(iterations: n) { i in
                for k in 0..<n {
                    let aik = Double(pa[i * n + k])
                    for j in 0..<n {
                        let p = aik * Double(pb[k * n + j])
                        w[i * n + j] += p
                        s[i * n + j] += abs(p)
                    }
                }
            }
        } }
    } }
    let ba = buffer(a), bb = buffer(b), bc = empty(n * n * 4)
    let reset = { _ = memset(bc.contents(), 0, n * n * 4) }
    let check = { () -> Double in
        let c = bc.contents().bindMemory(to: Float.self, capacity: n * n)
        let f = 4 * Double(n).squareRoot() * unitRoundoff
        return (0..<n * n).reduce(0.0) { max($0, worst(Double(c[$1]), want[$1], f * scale[$1])) }
    }
    let flops = 2 * Double(n) * Double(n) * Double(n)
    measure("sgemm", "v1_naive", size: n, flops: flops, reset: reset, check: check, [
        Dispatch(pipeline: pipeline(lib, "sgemm_v1_naive"), buffers: [ba, bb, bc], constant: UInt32(n),
                 groups: groups2(n / 16, n / 16), threads: groups2(16, 16))])
    measure("sgemm", "v6_float4", size: n, flops: flops, reset: reset, check: check, [
        Dispatch(pipeline: pipeline(lib, "sgemm_v6_float4"), buffers: [ba, bb, bc], constant: UInt32(n),
                 threadgroupBytes: [4096, 4096], groups: groups2(n / 64, n / 64), threads: groups2(16, 16))])
}

func softmax() {
    let rows = small ? 256 : 16384, cols = 512, lib = library("softmax")
    let x = (0..<rows * cols).map { 16 * unitFloat($0, 4) - 8 }
    let bx = buffer(x), y = empty(rows * cols * 4), maxes = empty(rows * 4), sums = empty(rows * 4)
    let reset = { _ = memset(y.contents(), 0, rows * cols * 4) }
    let check = { () -> Double in
        let got = y.contents().bindMemory(to: Float.self, capacity: rows * cols)
        var result = 0.0
        for r in 0..<rows {
            let row = x[r * cols..<(r + 1) * cols].map(Double.init)
            let m = row.max()!, low = row.min()!
            let e = row.map { exp($0 - m) }, total = e.reduce(0, +)
            let relative = 8 * unitRoundoff * ((m - low) + Double(cols).squareRoot())
            for c in 0..<cols { result = max(result, worst(Double(got[r * cols + c]), e[c] / total, relative * e[c] / total)) }
        }
        return result
    }
    let flops = 5 * Double(rows * cols), block = groups1(256)
    measure("softmax", "v1_three_pass", size: rows, flops: flops, reset: reset, check: check, [
        Dispatch(pipeline: pipeline(lib, "softmax_v1_row_max"), buffers: [bx, maxes], threadgroupBytes: [1024], groups: groups1(rows), threads: block),
        Dispatch(pipeline: pipeline(lib, "softmax_v1_row_sum"), buffers: [bx, maxes, sums], threadgroupBytes: [1024], groups: groups1(rows), threads: block),
        Dispatch(pipeline: pipeline(lib, "softmax_v1_row_scale"), buffers: [bx, maxes, sums, y], groups: groups1(rows), threads: block)])
    measure("softmax", "v3_warp_per_row", size: rows, flops: flops, reset: reset, check: check, [
        Dispatch(pipeline: pipeline(lib, "softmax_v3_warp_per_row"), buffers: [bx, y], groups: groups1(rows / 8), threads: block)])
}

func histogram() {
    let n = small ? 1 << 18 : 1 << 24, lib = library("histogram")
    let x = (0..<n).map { i -> UInt8 in
        let r = mix32(UInt32(i), 5)
        return UInt8(((r & 0xFF) + ((r >> 8) & 0xFF)) >> 1)
    }
    var want = [UInt32](repeating: 0, count: 256)
    for v in x { want[Int(v)] += 1 }
    let bx = buffer(x), hist = empty(1024)
    let reset = { _ = memset(hist.contents(), 0, 1024) }
    let check = { () -> Double in
        let h = hist.contents().bindMemory(to: UInt32.self, capacity: 256)
        return (0..<256).allSatisfy { h[$0] == want[$0] } ? 0 : .infinity
    }
    let grid = groups1(n / 4096), block = groups1(256)
    measure("histogram", "v1_global_atomics", size: n, flops: 0, reset: reset, check: check, [
        Dispatch(pipeline: pipeline(lib, "histogram_v1_global_atomics"), buffers: [bx, hist], constant: UInt32(n), groups: grid, threads: block)])
    measure("histogram", "v3_per_warp", size: n, flops: 0, reset: reset, check: check, [
        Dispatch(pipeline: pipeline(lib, "histogram_v3_per_warp"), buffers: [bx, hist], constant: UInt32(n),
                 threadgroupBytes: [8192], groups: grid, threads: block)])
}

/// Roofline ceilings, from microbenchmarks.
func ceilings() {
    let lib = library("ceilings")
    let threads = small ? 1 << 16 : 1 << 20, iterations = small ? 64 : 4096
    let out = empty(threads * 4)
    let compute = [Dispatch(pipeline: pipeline(lib, "peak_flops"), buffers: [out], constant: UInt32(iterations),
                            groups: groups1(threads / 256), threads: groups1(256))]
    let n = small ? 1 << 18 : 1 << 22  // float4s per array: 64 MiB, the footprint of the largest kernels
    let b = empty(n * 16), c = empty(n * 16), a = empty(n * 16)
    for buf in [a, b, c] { memset(buf.contents(), 0, n * 16) }
    let copy = [Dispatch(pipeline: pipeline(lib, "triad"), buffers: [b, c, a], groups: groups1(n / 256), threads: groups1(256))]
    let scan = [Dispatch(pipeline: pipeline(lib, "read_only"), buffers: [b, a], groups: groups1(4 * n / 4096), threads: groups1(256))]
    func time(_ work: [Dispatch]) -> Double {
        for _ in 0..<warmup { _ = run(work) }
        return median((0..<reps).map { _ in run(work) })
    }
    let tc = time(compute), tb = time(copy), tr = time(scan)
    let flops = Double(threads) * Double(iterations) * 16 * 2  // 4 float4 FMAs = 16 FMAs per iteration
    emit(["kernel": "ceilings", "gflops": flops / tc / 1e6, "triad_gbytes_per_s": Double(n) * 48 / tb / 1e6,
          "read_gbytes_per_s": Double(n) * 16 / tr / 1e6,
          "reps": reps, "warmup": warmup])
}

emit(["device": device.name, "unified_memory": device.hasUnifiedMemory])
if wanted("ceilings") { ceilings() }
if wanted("reduction") { reduction() }
if wanted("transpose") { transpose() }
if wanted("sgemm") { sgemm() }
if wanted("softmax") { softmax() }
if wanted("histogram") { histogram() }
