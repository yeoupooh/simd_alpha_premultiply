#include <metal_stdlib>
using namespace metal;

kernel void premultiply_rgba(
    device const uchar4* in  [[buffer(0)]],
    device uchar4* out       [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    uchar4 p = in[gid];
    ushort a = p.w;

    out[gid] = uchar4(
        (ushort(p.x) * a) / 255,
        (ushort(p.y) * a) / 255,
        (ushort(p.z) * a) / 255,
        p.w
    );
}
