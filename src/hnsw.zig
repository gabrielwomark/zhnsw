const std = @import("std");
const Order = std.math.Order;
const Allocator = std.mem.Allocator;
const nodelib = @import("node.zig");
pub const veclib = @import("vector.zig");
pub const Vector = veclib.Vector;
const Node = nodelib.Node;
const NodeList = nodelib.NodeList;

// Probability factor for random layer assignment
const P = @exp(-1.0);

const QueueEntry = struct {
    node_id: usize,
    distance: f32,
};

pub const SearchResults = struct {
    node_ids: std.ArrayList(usize),
    vectors: std.ArrayList(Vector),

    pub fn deinit(self: *SearchResults, allocator: Allocator) void {
        self.node_ids.deinit(allocator);
        self.vectors.deinit(allocator);
    }
};

fn closestEntry(_: void, a: QueueEntry, b: QueueEntry) Order {
    return std.math.order(a.distance, b.distance);
}

fn furthestEntry(_: void, a: QueueEntry, b: QueueEntry) Order {
    return std.math.order(a.distance, b.distance).invert();
}

pub const CandidateQueue = std.PriorityQueue(QueueEntry, void, closestEntry);
pub const ResultQueue = std.PriorityQueue(QueueEntry, void, furthestEntry);
pub const HNSWError = error{
    BadVectorDimension,
};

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

    fn searchLayer(self: *const HNSW, allocator: Allocator, ep: usize, query_vector: Vector, layer: usize, ef: usize) !ResultQueue {
        var candidates: CandidateQueue = CandidateQueue.init(allocator, {});
        var results: ResultQueue = ResultQueue.init(allocator, {});
        var visited: std.DynamicBitSet = try std.DynamicBitSet.initEmpty(allocator, 1064 * 1064);

        const current_vector = query_vector;
        const ep_vector = self.nodes.items[ep].vector;
        const start_dist = current_vector.l2squared(ep_vector);
        try candidates.add(.{ .distance = start_dist, .node_id = ep });
        try results.add(.{ .distance = start_dist, .node_id = ep });
        visited.set(ep);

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
                const neighbor_dist = query_vector.l2squared(neighbor_vector);
                if ((results.count() < ef) or (neighbor_dist < furthest_reult.distance)) {
                    try candidates.add(.{ .distance = neighbor_dist, .node_id = neighbor });
                    try results.add(.{ .distance = neighbor_dist, .node_id = neighbor });

                    // We found something better than our worst result.
                    if (results.count() > ef) {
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
        const L = nodelib.randomLayer(P);
        const node = try Node.fromSlice(vector, L, self.config.M, allocator);
        try self.nodes.append(allocator, node);
        const curr_node_id = self.nodes.items.len - 1;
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

        curr_layer = @min(L, self.max_level);
        var curr_layer_i: isize = @intCast(curr_layer);
        while (curr_layer_i >= 0) : (curr_layer_i -= 1) {
            const layer_idx: usize = @intCast(curr_layer_i);
            var candidates = try self.searchLayer(allocator, layer_ep, node.vector, layer_idx, self.config.ef_construction);
            defer candidates.deinit();
            var neighbors = try self.selectNeighbors(candidates, self.config.M, allocator);
            defer neighbors.deinit(allocator);
            for (neighbors.items) |neighbor_id| {
                try self.connectNode(curr_node_id, neighbor_id, layer_idx, allocator);
            }
        }

        if (L > self.max_level) {
            self.max_level = L;
            self.entry_point = curr_node_id;
        }
    }

    // search
    // SearchResults fields must be freed by user
    pub fn search(self: *const HNSW, slice: []f32, k: usize, ef_search: usize, allocator: Allocator) !SearchResults {
        var results: SearchResults = .{
            .node_ids = std.ArrayList(usize).empty,
            .vectors = std.ArrayList(Vector).empty,
        };

        if (slice.len != self.config.dimension) {
            return HNSWError.BadVectorDimension;
        }

        if (self.entry_point == null) {
            return results;
        }

        const vector: Vector = try veclib.fromF32Slice(allocator, slice);
        defer vector.deinit(allocator);
        var curr_layer = self.max_level;
        var layer_ep = self.entry_point.?;
        while (curr_layer > 0) : (curr_layer -= 1) {
            layer_ep = self.greedySearchLayer(vector, layer_ep, curr_layer);
        }

        // candidates is sorted by descending distance
        var candidates = try self.searchLayer(allocator, layer_ep, vector, curr_layer, ef_search);
        defer candidates.deinit();

        var i: usize = candidates.count();
        const minimum = ef_search - @min(k, ef_search);
        while (i > minimum) : (i -= 1) {
            const idx = i - 1;
            const candidate = candidates.items[idx];
            const candidate_id = candidate.node_id;
            const candidate_vector = self.nodes.items[candidate_id].vector;
            try results.node_ids.append(allocator, candidate_id);
            try results.vectors.append(allocator, candidate_vector);
        }
        return results;
    }

    pub fn exportDot(self: *const HNSW, writer: anytype) !void {
        try writer.print("graph HNSW {{\n", .{});
        for (self.nodes.items, 0..) |node, id| {
            try writer.print("  {d} [label=\"{d}\"]", .{ id, id });
            for (node.layers.items) |layer| {
                for (layer.items) |nbr| {
                    if (nbr > id) {
                        try writer.print("  {} -- {};\n", .{ id, nbr });
                    }
                }
            }
        }
        try writer.print("}}\n", .{});
    }
};
