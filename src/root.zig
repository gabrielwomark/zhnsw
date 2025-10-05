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

pub fn buildTestIndex(allocator: std.mem.Allocator) !HNSW {
    const config = HNSWConfig{
        .dimension = 2,
        .ef_construction = 32,
        .M = 10,
    };
    var hnsw_graph = try HNSW.init(config);
    var data: [3][2]f32 = .{
        .{ 0.4, 0.6 },
        .{ 0.9, 0.9 },
        .{ 0.5, 0.5 },
    };
    for (&data) |vector| {
        try hnsw_graph.insert(vector[0..], allocator);
    }
    return hnsw_graph;
}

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
    try std.testing.expectEqual(@as(usize, 3), results.items[0].node_id);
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

test "search" {
    const allocator = std.testing.allocator;
    var hnsw_graph = try buildTestIndex(allocator);
    defer hnsw_graph.deinit(allocator);
    var query_slice: []f32 = try allocator.alloc(f32, 2);
    query_slice[0] = 0.51;
    query_slice[1] = 0.51;
    defer allocator.free(query_slice);

    var search_results = try hnsw_graph.search(query_slice, 2, 2, allocator);
    defer search_results.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 2), search_results.node_ids.items.len);
    try std.testing.expectEqual(@as(usize, 2), search_results.vectors.items.len);

    try std.testing.expectEqual(@as(usize, 2), search_results.node_ids.items[0]);
    try std.testing.expectEqual(@as(usize, 0), search_results.node_ids.items[1]);
}
