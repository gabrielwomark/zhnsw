const std = @import("std");
const Allocator = std.mem.Allocator;
const Order = std.math.Order;
const vec = @import("vector.zig");
const Vector = vec.Vector;

pub const Layer = std.ArrayList(usize);

var prng = std.Random.DefaultPrng.init(12345);

pub fn randomLayer(prob: comptime_float) usize {
    var max_layer: usize = 0;
    var i: usize = 0;
    while (true) : (i += 1) {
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

pub const NodeList = std.ArrayList(Node);
