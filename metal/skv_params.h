// Shared by the host and the shader. The host prepends this file to sharedkv.metal
// before compiling, so there are no #include lines in either file.
struct SkvParams {
    uint nq;       // query heads
    uint hkv;      // KV heads
    uint grp;      // nq / hkv
    uint d;        // head dimension
    uint r;        // code width (coordinates per token, all layers)
    uint g;        // global coordinates every layer reads
    uint rl;       // coordinates this layer reads (g + local sector)
    uint s;        // start of this layer's local sector
    uint S;        // coded tokens
    uint nx;       // exact tokens (sinks + recent window)
    uint ntiles;   // ceil(S / 64)
    uint chunk;    // tokens per accumulation chunk (multiple of 64)
    uint nchunks;  // ceil(S / chunk)
    uint rh;       // rotated pairs per head (n_rot / 2)
    uint split;    // RoPE pairing: 0 = (2j, 2j+1), 1 = (j, j + rh)
    uint n;        // tokens in this encode batch
    uint pos0;     // position of coded token 0
    uint row0;     // first code row written by this encode batch
    float kq;      // attention scale, normally 1/sqrt(d)
    float pad0;
};
