const std = @import("std");
pub const vec = @import("vector.zig");
const Allocator = std.mem.Allocator;
const Order = std.math.Order;
const Layer = std.ArrayList(usize);
pub const Vector = vec.Vector;
pub const HNSWError = error{
    BadVectorDimension,
};

const MAX_LAYERS = 3;
const P = @exp(-1.0);
var prng = std.Random.DefaultPrng.init(12345);

const QueueEntry = struct {
    node_id: usize,
    distance: f32,
};

fn closestEntry(_: void, a: QueueEntry, b: QueueEntry) Order {
    return std.math.order(a.distance, b.distance);
}

fn furthestEntry(_: void, a: QueueEntry, b: QueueEntry) Order {
    return std.math.order(a.distance, b.distance).invert();
}

pub const CandidateQueue = std.PriorityQueue(QueueEntry, void, closestEntry);
pub const ResultQueue = std.PriorityQueue(QueueEntry, void, furthestEntry);

fn randomLayer(prob: comptime_float) usize {
    var max_layer: usize = 0;
    for (0..MAX_LAYERS) |i| {
        const rand = prng.random().float(f32);
        if (rand > prob) {
            max_layer = i;
            break;
        }
    }
    return max_layer;
}

pub const Node = struct {
    vector: Vector,
    max_layer: usize,
    layers: std.ArrayList(Layer),

    pub fn fromSlice(slice: []const f32, max_layer: usize, M: usize, allocator: Allocator) !Node {
        const vector = try vec.fromF32Slice(allocator, slice);

        var layers = try std.ArrayList(Layer).initCapacity(allocator, max_layer + 1);
        layers.expandToCapacity();
        for (layers.items) |*layer| {
            layer.* = try Layer.initCapacity(allocator, M);
        }

        return Node{ .vector = vector, .max_layer = max_layer, .layers = layers };
    }

    pub fn deinit(self: *Node, allocator: Allocator) void {
        for (self.layers.items) |*layer| {
            layer.deinit(allocator);
        }
        self.layers.deinit(allocator);
        self.vector.deinit(allocator);
    }
};

const NodeList = std.ArrayList(Node);

pub const HNSWConfig = struct {
    dimension: usize,
    M: usize, // max neighbors
    ef_construction: usize,
};

pub const HNSW = struct {
    config: HNSWConfig,
    max_level: usize,
    entry_point: ?usize,
    nodes: NodeList,

    pub fn init(config: HNSWConfig) !HNSW {
        const nodes = NodeList.empty;
        return HNSW{
            .config = config,
            .entry_point = null,
            .max_level = 0,
            .nodes = nodes,
        };
    }

    pub fn deinit(self: *HNSW, allocator: Allocator) void {
        for (self.nodes.items) |*node| {
            node.deinit(allocator);
        }
        self.nodes.deinit(allocator);
    }

    fn connectNode(self: *const HNSW, a: usize, b: usize, layer: usize, allocator: Allocator) !void {
        const node_a = self.nodes.items[a];
        const node_b = self.nodes.items[b];
        var layer_a = &node_a.layers.items[layer];
        var layer_b = &node_b.layers.items[layer];
        try layer_a.append(allocator, b);
        try layer_b.append(allocator, a);
    }

    fn greedySearchLayer(self: *const HNSW, vector: Vector, ep: usize, layer: usize) usize {
        var current: usize = ep;
        var current_dist: f32 = vector.l2squared(self.nodes.items[ep].vector);
        while (true) {
            var improved: bool = false;
            const current_node = &self.nodes.items[current];
            const layer_data = current_node.layers.items[layer];

            for (layer_data.items) |neighbor| {
                const neighbor_node = self.nodes.items[neighbor];
                const new_dist = vector.l2squared(neighbor_node.vector);
                if (new_dist < current_dist) {
                    current = neighbor;
                    current_dist = new_dist;
                    improved = true;
                }
            }

            if (!improved) {
                break;
            }
        }
        return current;
    }

    fn searchLayer(self: *const HNSW, allocator: Allocator, current: usize, ep: usize, vector: Vector, layer: usize) !ResultQueue {
        var candidates: CandidateQueue = CandidateQueue.init(allocator, {});
        var results: ResultQueue = ResultQueue.init(allocator, {});
        var visited: std.DynamicBitSet = try std.DynamicBitSet.initEmpty(allocator, 1064 * 1064);

        const current_vector = self.nodes.items[current].vector;
        const ep_vector = self.nodes.items[ep].vector;
        const start_dist = current_vector.l2squared(ep_vector);
        try candidates.add(.{ .distance = start_dist, .node_id = ep });
        try results.add(.{ .distance = start_dist, .node_id = ep });

        defer candidates.deinit();
        defer visited.deinit();

        while (candidates.count() > 0) {
            const candidate_entry = candidates.remove();
            const candidate = candidate_entry.node_id;
            const candidate_dist = candidate_entry.distance;

            const maybe_furthest_result = results.peek();
            const furthest_reult = maybe_furthest_result.?;
            if (candidate_dist > furthest_reult.distance) {
                break;
            }

            const candidate_node = self.nodes.items[candidate];
            const candidate_neighbors = candidate_node.layers.items[layer];
            for (candidate_neighbors.items) |neighbor| {
                if (visited.isSet(neighbor)) {
                    continue;
                }
                visited.set(neighbor);

                const neighbor_vector = self.nodes.items[neighbor].vector;
                const neighbor_dist = vector.l2squared(neighbor_vector);
                if ((results.count() < self.config.ef_construction) or (neighbor_dist < furthest_reult.distance)) {
                    try candidates.add(.{ .distance = neighbor_dist, .node_id = neighbor });
                    try results.add(.{ .distance = neighbor_dist, .node_id = neighbor });

                    // We found something better than our worst result.
                    if (results.count() > self.config.ef_construction) {
                        _ = results.remove();
                    }
                }
            }
        }
        return results;
    }

    // candidates is sorted by furthest distance
    fn selectNeighbors(self: *const HNSW, candidates: ResultQueue, M: usize, allocator: Allocator) !std.ArrayList(usize) {
        var i: usize = candidates.items.len;
        var selected: std.ArrayList(usize) = try std.ArrayList(usize).initCapacity(allocator, M);

        while (i > 0) : (i -= 1) {
            const idx = i - 1;
            var ok: bool = true;
            const candidate = candidates.items[idx];
            const candidate_vector = self.nodes.items[candidate.node_id].vector;
            const candidate_distance = candidate.distance;

            for (selected.items) |neighbor| {
                const neighbor_vector = self.nodes.items[neighbor].vector;
                const neighbor_distance = neighbor_vector.l2squared(candidate_vector);
                if (neighbor_distance < candidate_distance) {
                    ok = false;
                    break;
                }
            }

            if (ok) {
                selected.appendAssumeCapacity(candidate.node_id);
            }
            if (selected.items.len == M) {
                break;
            }
        }
        return selected;
    }

    pub fn insert(self: *HNSW, vector: []const f32, allocator: Allocator) !void {
        if (vector.len != self.config.dimension) {
            return HNSWError.BadVectorDimension;
        }
        const L = randomLayer(P);
        const node = try Node.fromSlice(vector, L, self.config.M, allocator);
        try self.nodes.append(allocator, node);

        if (self.entry_point == null) {
            self.entry_point = 0;
            self.max_level = node.max_layer;
            return;
        }

        var curr_layer: usize = self.max_level;
        var layer_ep: usize = self.entry_point.?;
        while (curr_layer > L) : (curr_layer -= 1) {
            layer_ep = self.greedySearchLayer(node.vector, layer_ep, curr_layer);
        }

        const curr_node_id = self.nodes.items.len - 1;
        curr_layer = @min(L, self.max_level);
        var curr_layer_i: isize = @intCast(curr_layer);
        while (curr_layer_i >= 0) : (curr_layer_i -= 1) {
            const layer_idx: usize = @intCast(curr_layer_i);
            var candidates = try self.searchLayer(allocator, curr_node_id, layer_ep, node.vector, layer_idx);
            defer candidates.deinit();
            var neighbors = try self.selectNeighbors(candidates, self.config.M, allocator);
            defer neighbors.deinit(allocator);
            // std.debug.print("neighbors length {} layer idx {}\n", .{ neighbors.items.len, layer_idx });
            for (neighbors.items) |neighbor_id| {
                try self.connectNode(curr_node_id, neighbor_id, layer_idx, allocator);
            }
        }

        if (L > self.max_level) {
            self.max_level = L;
            self.entry_point = curr_node_id;
        }
    }

    pub fn exportDot(self: *const HNSW, writer: anytype) !void {
        try writer.print("graph HNSW {{\n", .{});
        for (self.nodes.items, 0..) |node, id| {
            std.debug.print("node id {}\n", .{id});
            try writer.print("  {d} [label=\"{d}\"]", .{ id, id });
            for (node.layers.items) |layer| {
                for (layer.items) |nbr| {
                    if (nbr > id) {
                        std.debug.print("node id {}, nbr id{}\n", .{ id, nbr });
                        try writer.print("  {} -- {};\n", .{ id, nbr });
                    }
                }
            }
        }
        try writer.print("}}\n", .{});
    }
};
