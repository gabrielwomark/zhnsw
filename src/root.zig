const std = @import("std");
const simd = std.simd;
const testing = std.testing;
const vec = @import("vector.zig");
const node = @import("node.zig");
pub const hnsw = @import("hnsw.zig");

const CandidateQueue = hnsw.CandidateQueue;
const ResultQueue = hnsw.ResultQueue;
const HNSWConfig = hnsw.HNSWConfig;
const HNSW = hnsw.HNSW;
const HNSWError = hnsw.HNSWError;

test "slice vector" {
    const allocator = std.testing.allocator;
    const x = [_]f32{ 1, 2, 3, 4, 5 };
    const y = [_]f32{ 1, 2, 3, 4, 6 };

    var vx = try vec.fromF32Slice(allocator, &x);
    var vy = try vec.fromF32Slice(allocator, &y);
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
