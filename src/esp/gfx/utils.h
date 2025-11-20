// #pragma once

// #include <cuda_runtime.h> // for float2, float4, uint2 etc.
// #include <cstdint>

// static inline size_t align(size_t size) {
//     return (size + 127) & ~127;
// }

// template<typename T>
// size_t required(size_t P) {
//     char* size = nullptr;
//     T::fromChunk(size, P);
//     return ((size_t)size) + 128;
// }

// struct GeometryState {
//     size_t scan_size;
//     float* depths;
//     char* scanning_space;
//     bool* clamped;
//     int* internal_radii;
//     float2* means2D;
//     float* cov3D;
//     float4* conic_opacity;
//     float* rgb;
//     uint32_t* point_offsets;
//     uint32_t* tiles_touched;
//     static inline GeometryState fromChunk(char*& chunk, size_t P);
// };

// struct ImageState {
//     uint2* ranges;
//     uint32_t* n_contrib;
//     float* accum_alpha;
//     static inline ImageState fromChunk(char*& chunk, size_t N);
// };

// struct BinningState {
//     size_t sorting_size;
//     uint64_t* point_list_keys_unsorted;
//     uint64_t* point_list_keys;
//     uint32_t* point_list_unsorted;
//     uint32_t* point_list;
//     char* list_sorting_space;
//     static inline BinningState fromChunk(char*& chunk, size_t P);
// };

// const size_t CUB_TEMP_STORAGE_ESTIMATE = 32 * 1024 * 1024;

// inline GeometryState GeometryState::fromChunk(char*& chunk, size_t P) {
//     GeometryState gs;
//     gs.depths = (float*)chunk; chunk += align(P * sizeof(float));
//     gs.clamped = (bool*)chunk; chunk += align(P * 3 * sizeof(bool));
//     gs.internal_radii = (int*)chunk; chunk += align(P * sizeof(int));
//     gs.means2D = (float2*)chunk; chunk += align(P * sizeof(float2));
//     gs.cov3D = (float*)chunk; chunk += align(P * 6 * sizeof(float));
//     gs.conic_opacity = (float4*)chunk; chunk += align(P * sizeof(float4));
//     gs.rgb = (float*)chunk; chunk += align(P * 3 * sizeof(float));
//     gs.tiles_touched = (uint32_t*)chunk; chunk += align(P * sizeof(uint32_t));
//     gs.scan_size = CUB_TEMP_STORAGE_ESTIMATE;
//     gs.scanning_space = chunk;
//     chunk += align(gs.scan_size);
//     gs.point_offsets = (uint32_t*)chunk; chunk += align(P * sizeof(uint32_t));
//     return gs;
// }

// inline BinningState BinningState::fromChunk(char*& chunk, size_t P) {
//     BinningState bs;
//     bs.point_list_keys_unsorted = (uint64_t*)chunk; chunk += align(P * sizeof(uint64_t));
//     bs.point_list_keys = (uint64_t*)chunk; chunk += align(P * sizeof(uint64_t));
//     bs.point_list_unsorted = (uint32_t*)chunk; chunk += align(P * sizeof(uint32_t));
//     bs.point_list = (uint32_t*)chunk; chunk += align(P * sizeof(uint32_t));
//     bs.sorting_size = CUB_TEMP_STORAGE_ESTIMATE;
//     bs.list_sorting_space = chunk;
//     chunk += align(bs.sorting_size);
//     return bs;
// }

// inline ImageState ImageState::fromChunk(char*& chunk, size_t N) {
//     ImageState is;
//     is.ranges = (uint2*)chunk; chunk += align(N * sizeof(uint2));
//     is.n_contrib = (uint32_t*)chunk; chunk += align(N * sizeof(uint32_t));
//     is.accum_alpha = (float*)chunk; chunk += align(N * sizeof(float));
//     return is;
// }