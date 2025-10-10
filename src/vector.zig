const std = @import("std");
const Allocator = std.mem.Allocator;
const SIMD_SIZE = 8;

pub fn fromF32Slice(allocator: Allocator, slice: []const f32) !Vector {
    var sv = try allocator.create(SliceVector(f32));
    sv.* = try SliceVector(f32).fromSlice(slice, allocator);
    return sv.vector();
}

pub const Vector = struct {
    ptr: *anyopaque,
    dotFn: *const fn (this: *const anyopaque, other: *const anyopaque) f32,
    l2squaredFn: *const fn (this: *const anyopaque, other: *const anyopaque) f32,
    deinitFn: *const fn (this: *anyopaque, allocator: Allocator) void,
    lengthFn: *const fn (this: *const anyopaque) usize,
    sliceFn: ?*const fn (this: *const anyopaque) []f32 = null,

    pub fn init(ptr: anytype) Vector {
        const T = @TypeOf(ptr);
        const ptr_info = @typeInfo(T);

        const gen = struct {
            pub fn dot(this_ptr: *const anyopaque, other_ptr: *const anyopaque) f32 {
                const self: T = @ptrCast(@alignCast(@constCast(this_ptr)));
                const other: T = @ptrCast(@alignCast(@constCast(other_ptr)));
                return ptr_info.pointer.child.dot(self, other);
            }

            pub fn l2squared(this_ptr: *const anyopaque, other_ptr: *const anyopaque) f32 {
                const self: T = @ptrCast(@alignCast(@constCast(this_ptr)));
                const other: T = @ptrCast(@alignCast(@constCast(other_ptr)));
                return ptr_info.pointer.child.l2squared(self, other);
            }

            pub fn length(this_ptr: *const anyopaque) usize {
                const self: T = @ptrCast(@alignCast(@constCast(this_ptr)));
                return ptr_info.pointer.child.length(self);
            }

            pub fn deinit(this_ptr: *anyopaque, allocator: Allocator) void {
                const self: T = @ptrCast(@alignCast(@constCast(this_ptr)));
                ptr_info.pointer.child.deinit(self, allocator);
            }

            pub fn slice(this_ptr: *const anyopaque) []f32 {
                const self: T = @ptrCast(@alignCast(@constCast(this_ptr)));
                return ptr_info.pointer.child.toSlice(self);
            }
        };

        return Vector{
            .ptr = ptr,
            .dotFn = gen.dot,
            .l2squaredFn = gen.l2squared,
            .deinitFn = gen.deinit,
            .lengthFn = gen.length,
            .sliceFn = if (@hasDecl(ptr_info.pointer.child, "toSlice")) gen.slice else null,
        };
    }

    pub fn dot(self: Vector, other: Vector) f32 {
        return self.dotFn(self.ptr, other.ptr);
    }

    pub fn l2squared(self: Vector, other: Vector) f32 {
        return self.l2squaredFn(self.ptr, other.ptr);
    }

    pub fn length(self: Vector) usize {
        return self.lengthFn(self.ptr);
    }

    pub fn slice(self: Vector) ?[]const f32 {
        if (self.sliceFn) |f| {
            return f(self.ptr);
        }
        return null;
    }

    pub fn deinit(self: Vector, allocator: Allocator) void {
        self.deinitFn(self.ptr, allocator);
    }
};

pub fn SliceVector(comptime T: type) type {
    const SimdVec = @Vector(SIMD_SIZE, T);
    const sliceVector = struct {
        data: []T,

        pub fn fromSlice(slice: []const T, allocator: Allocator) !@This() {
            const buf = try allocator.alloc(T, slice.len);
            @memcpy(buf, slice);
            return @This(){
                .data = buf,
            };
        }

        pub fn deinit(self: *@This(), allocator: Allocator) void {
            allocator.free(self.data);
            allocator.destroy(self);
        }

        pub fn dot(self: *const @This(), other: *const @This()) T {
            var sum: T = 0.0;
            for (self.data, other.data) |a, b| {
                sum += a * b;
            }
            return sum;
        }

        pub fn l2squared(self: *const @This(), other: *const @This()) T {
            var result: T = 0.0;
            var sum_vec: SimdVec = @splat(0.0);
            var i: usize = 0.0;
            while (i + SIMD_SIZE <= self.data.len) : (i += SIMD_SIZE) {
                const vthis: SimdVec = self.data[i..][0..SIMD_SIZE].*;
                const vother: SimdVec = other.data[i..][0..SIMD_SIZE].*;
                const diff = vthis - vother;
                sum_vec += diff * diff;
            }

            result = @reduce(std.builtin.ReduceOp.Add, sum_vec);

            while (i < self.data.len) : (i += 1) {
                const diff = self.data[i] - other.data[i];
                result += diff * diff;
            }
            return result;
        }

        pub fn length(self: *const @This()) usize {
            return self.data.len;
        }

        pub fn vector(self: *@This()) Vector {
            return Vector.init(self);
        }

        pub fn toSlice(self: *const @This()) []f32 {
            return self.data;
        }
    };
    return sliceVector;
}
