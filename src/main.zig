//! By convention, main.zig is where your main function lives in the case that
//! you are building an executable. If you are making a library, the convention
//! is to delete this file and start with root.zig instead.

const std = @import("std");

const lib = @import("hnsw_lib");
const Vector = lib.node.Vector;
const HNSW = lib.node.HNSW;
const HNSWConfig = lib.node.HNSWConfig;

/// The structure of a single JSON line.
const Record = struct {
    word: []const u8,
    emb: []f32,
};

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();

    const allocator = arena.allocator();

    // HNSW setup removed for clarity, but you can re-enable it.
    const config = HNSWConfig{
        .dimension = 50,
        .ef_construction = 100,
        .M = 16,
    };
    var hnsw_graph = try HNSW.init(config);
    defer hnsw_graph.deinit(allocator);

    const file = try std.fs.cwd().openFile("glove_data.txt", .{ .mode = .read_only });
    defer file.close();

    // In Zig 0.15, the buffer is part of the reader type.
    // The size of the buffer is a compile-time constant, so we define it here.
    var buffer: [4096]u8 = [_]u8{0} ** 4096;
    var file_reader = file.reader(&buffer);
    const reader = &file_reader.interface;

    var jbuf: [4096]u8 = [_]u8{0} ** 4096;
    var json_buffer = std.heap.FixedBufferAllocator.init(&jbuf);

    var i: f32 = 0.0;
    while (reader.takeDelimiterExclusive('\n')) |line| {
        json_buffer.reset();
        const json_allocator = json_buffer.allocator();

        // Parse the JSON from the line.
        var parsed = try std.json.parseFromSlice(
            Record,
            json_allocator,
            line,
            .{},
        );
        defer parsed.deinit();

        const record = parsed.value;

        try hnsw_graph.insert(record.emb, allocator);
        if (@mod(i, 5000) == 0) {
            std.debug.print("{d} rows indexed\n", .{i});
        }
        i += 1.0;
    } else |err| {
        if (err != error.EndOfStream) {
            return err;
        }
    }
}
