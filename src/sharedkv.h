// sharedkv: attention over one shared 4-bit code per token, on Metal, with GGUF codecs.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace skv {
typedef uint32_t uint;
#include "../metal/skv_params.h"

// ---- GGUF ----
struct Tensor {
    std::vector<uint64_t> ne;      // GGUF order: fastest-varying dimension first
    uint32_t type = 0;             // 0 = F32, 1 = F16
    const uint8_t * data = nullptr;
    size_t bytes = 0;
};
struct Gguf {
    std::map<std::string, double>              num;
    std::map<std::string, std::string>         str;
    std::map<std::string, std::vector<double>> arr;
    std::map<std::string, Tensor>              tensors;
    explicit Gguf(const std::string & path);   // throws std::runtime_error
    ~Gguf();
    Gguf(const Gguf &) = delete;
    Gguf & operator=(const Gguf &) = delete;
private:
    void *  map_  = nullptr;
    size_t  size_ = 0;
};

// ---- device ----
struct Buffer { virtual ~Buffer() {} void * ptr = nullptr; size_t size = 0; };
typedef std::shared_ptr<Buffer> BufferP;
struct Device {
    virtual ~Device() {}
    virtual const char * name() const = 0;
    virtual BufferP alloc(size_t bytes, const void * init = nullptr) = 0;
    // Dispatches run in order; results are readable after finish().
    virtual void dispatch(const char * kernel, const std::vector<Buffer *> & bufs,
                          const SkvParams & p, uint x, uint y = 1, uint z = 1) = 0;
    virtual void finish() = 0;
};
std::unique_ptr<Device> make_metal_device(const std::string & shader_dir);   // metal_device.mm

// ---- codec + cache ----
struct Codec {
    struct Layer { int model_layer; uint s; BufferP WK, sK, cK, mu, WV, sV, cV, E, sE; };
    SkvParams base {};
    uint pos_limit = 0;            // positions covered by calibration
    std::vector<double> freq;      // rope inverse frequencies, [rh]
    std::vector<Layer> layers;
    BufferP bias;
    size_t bytes = 0;
    Codec(const std::string & path, Device & dev);
};

typedef uint16_t f16;              // IEEE half bits

class Cache {
public:
    // max_tokens: coded tokens. pos0: position of the first coded token (= sink count).
    Cache(Codec & codec, Device & dev, uint max_tokens, uint pos0);

    // Encode n consecutive tokens. k and v are [layers][n][hkv][d], after rotary embedding.
    void append(const f16 * k, const f16 * v, uint n);

    // One query token at one codec layer. q: [nq][d]; xk, xv: exact tokens [nx][hkv][d].
    // out: [nq][d], the attention output before the output projection.
    void attend(uint layer, const float * q, const f16 * xk, const f16 * xv, uint nx, float * out);

    uint size() const { return S_; }
    void clear() { S_ = 0; }
    const uint8_t * codes() const { return (const uint8_t *) Z_->ptr; }
    size_t code_bytes() const { return size_t(S_) * c_.base.r / 2; }
private:
    Codec & c_; Device & dev_;
    uint cap_, pos0_, S_ = 0;
    BufferP Z_, tcs_, ocs_, qt_, off_, ab_, sc_, lse_, nrm_, part_, u_, out_, q_, xk_, xv_, xs_;
    static const uint kChunk = 2048, kMaxExact = 512, kMaxEncode = 64;
};
} // namespace skv
