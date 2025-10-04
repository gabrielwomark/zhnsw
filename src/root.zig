//! By convention, root.zig is the root source file when making a library. If
//! you are making an executable, the convention is to delete this file and
//! start with main.zig instead.
const std = @import("std");
const simd = std.simd;
const testing = std.testing;

// const N = 4;
//
// pub fn l2squared(this: []const f32, other: []const f32) f32 {
//     var sum: f32 = 0.0;
//     for (0..this.len) |i| {
//         sum += std.math.pow(f32, this[i] - other[i], 2);
//     }
//
//     return sum;
// }
//
// pub fn l2squaredSimd(this: []const f32, other: []const f32) f32 {
//     const Vec = @Vector(N, f32);
//
//     var sum_vec: Vec = @splat(0.0);
//     var i: usize = 0;
//     while (i + N <= this.len) : (i += N) {
//         var array_a: [N]f32 = [N]f32{ 0.0, 0.0, 0.0, 0.0 };
//         @memcpy(&array_a, this[i .. i + N]);
//         const va: Vec = array_a;
//         @memcpy(&array_a, other[i .. i + N]);
//         const vb: Vec = array_a;
//         const diff = va - vb;
//         sum_vec += diff * diff;
//     }
//
//     var sum: f32 = 0.0;
//     inline for (0..N) |j| {
//         sum += sum_vec[j];
//     }
//
//     while (i < this.len) : (i += 1) {
//         const diff = this[i] - other[i];
//         sum += std.math.pow(f32, diff, 2);
//     }
//
//     return sum;
// }
//
// test "l2squared" {
//     const x = [_]f32{ 1, 2, 3 };
//     const y = [_]f32{ 1, 2, 4 };
//     try std.testing.expectEqual(@as(f32, 1.0), l2squared(&x, &y));
// }
//
// test "l2squaredSimd" {
//     const x = [_]f32{ 1, 2, 3, 4, 5 };
//     const y = [_]f32{ 1, 2, 3, 4, 6 };
//     try std.testing.expectEqual(@as(f32, 1.0), l2squaredSimd(&x, &y));
// }
//
// test "compare scalar vs SIMD l2squared" {
//     var prng = std.Random.DefaultPrng.init(12345);
//     const rand = prng.random();
//
//     var x: [17]f32 = undefined; // length not a multiple of 4, tests leftovers
//     var y: [17]f32 = undefined;
//     for (&x, &y) |*a, *b| {
//         a.* = rand.float(f32);
//         b.* = rand.float(f32);
//     }
//
//     const d1 = l2squared(&x, &y);
//     const d2 = l2squaredSimd(&x, &y);
//
//     std.debug.print("scalar: {d:.6}, simd: {d:.6}\n", .{ d1, d2 });
//     try std.testing.expectApproxEqRel(d1, d2, 1e-5);
// }
//
pub const node = @import("node.zig");
const CandidateQueue = node.CandidateQueue;
const ResultQueue = node.ResultQueue;
const HNSW = node.HNSW;
const HNSWConfig = node.HNSWConfig;
const HNSWError = node.HNSWError;

test "slice vector" {
    const allocator = std.testing.allocator;
    const x = [_]f32{ 1, 2, 3, 4, 5 };
    const y = [_]f32{ 1, 2, 3, 4, 6 };

    var vx = try node.vec.fromF32Slice(allocator, &x);
    var vy = try node.vec.fromF32Slice(allocator, &y);
    defer vx.deinit(allocator);
    defer vy.deinit(allocator);
    const result = vx.l2squared(vy);
    try std.testing.expectEqual(@as(f32, 1.0), result);
}

test "candidate queue correct order" {
    const allocator = std.testing.allocator;
    var candidates = CandidateQueue.init(allocator, {});
    defer candidates.deinit();
    try candidates.add(.{ .node_id = 1, .distance = 0.01 });
    try candidates.add(.{ .node_id = 2, .distance = 0.03 });
    try candidates.add(.{ .node_id = 3, .distance = 0.05 });
    const popped = candidates.remove();
    try std.testing.expectEqual(@as(usize, 1), popped.node_id);
}

test "result queue correct order" {
    const allocator = std.testing.allocator;
    var results = ResultQueue.init(allocator, {});
    defer results.deinit();
    try results.add(.{ .node_id = 1, .distance = 0.01 });
    try results.add(.{ .node_id = 2, .distance = 0.03 });
    try results.add(.{ .node_id = 3, .distance = 0.05 });
    const popped = results.remove();
    try std.testing.expectEqual(@as(usize, 3), popped.node_id);
}

test "insert incorrect dimension" {
    const allocator = std.testing.allocator;
    const config = HNSWConfig{
        .dimension = 2,
        .ef_construction = 32,
        .M = 10,
    };
    var hnsw_graph = try HNSW.init(config);
    defer hnsw_graph.deinit(allocator);

    var vector: [3]f32 = .{ 0.0, 0.0, 0.0 };
    const should_error = hnsw_graph.insert(&vector, allocator);
    try std.testing.expectError(HNSWError.BadVectorDimension, should_error);
}

test "entry point" {
    const allocator = std.testing.allocator;
    const config = HNSWConfig{
        .dimension = 2,
        .ef_construction = 32,
        .M = 10,
    };
    var hnsw_graph = try HNSW.init(config);
    defer hnsw_graph.deinit(allocator);

    var data: [3][2]f32 = .{
        .{ 0.5, 0.5 },
        .{ 0.4, 0.6 },
        .{ 0.9, 0.9 },
        // .{ 0.1, 0.1 },
        // .{ 0.3, 0.3 },
    };
    for (&data) |vector| {
        try hnsw_graph.insert(vector[0..], allocator);
    }
}
