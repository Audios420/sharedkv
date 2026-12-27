# sharedkv

Long-context attention over one small shared code per token, for Apple GPUs, with codecs
stored as GGUF. An independent implementation of the method described in arXiv:2612.40502,
written from the paper. It uses none of the authors' code or codec files.

**Status: working prototype.** It is an engine and a set of tools, not yet a drop-in option in
llama.cpp or PocketPal.

| Part | State |
|---|---|
| Shader logic | Matches double-precision attention in CPU tests (relative error below 1e-4) |
| Metal host code | Written, **not yet compiled or run on Apple hardware**; the GitHub workflow does that |
| Capture from GGUF models | Works on tiny random Qwen3 and Llama models through llama.cpp |
| Codec fitting | Closed-form fit works; **no distillation step yet** |
| Quality on a real model | **Not measured** |

## Why distillation matters

The paper reports that a fit like this one copied only 18% of long passages cleanly at 32k
context. Distilling the codec against the full model raised that to 64% (80% for the exact
cache). Expect mistakes in names, numbers and code until that step exists. It needs PyTorch and
a GPU for a few hours per model.

## Test it on a Mac

    python3 -m venv venv && venv/bin/pip install numpy gguf
    cmake -B build && cmake --build build -j
    venv/bin/python tests/make_test_codec.py a.gguf
    ./build/selftest-metal a.gguf 777 metal

No Mac: push this folder to a GitHub repository. The `metal` workflow runs the same tests on a
hosted Mac; see the Actions tab.

## Make a codec for a GGUF model

Use the same model architecture and weights you will run. Needs a computer, not a phone.

    cmake -B build -DLLAMA_CPP_DIR=/path/to/llama.cpp && cmake --build build -j
    ./build/skv-capture model.gguf text.txt capture.gguf 16384 2048 36864
    python3 tools/fit_codec.py capture.gguf model.gguf codec.gguf
    python3 tests/check_codec.py capture.gguf codec.gguf

Captures are large: a Qwen3-4B capture of 16k tokens is about 7 GB, and fitting needs several
times that in RAM. Use `--code-width`, `--layer-width` and fewer tokens for a trial run.

Tested against llama.cpp commit fd36a77.

## Model support

- **Qwen3, Llama 3:** intended targets. The tiny test models use these architectures.
- **Qwen3.5:** capture keeps only the layers that have an ordinary KV cache. Untested.
- **Gemma 4:** not supported. Its layers do not share one head shape and window.
- Rotary scaling: none, linear and Llama 3 factors. YaRN is rejected.

## Use it from code

    auto dev = skv::make_metal_device("metal");       // folder with the shader files
    skv::Codec codec("codec.gguf", *dev);
    skv::Cache cache(codec, *dev, 32768, 4);          // first 4 tokens stay exact
    cache.append(k, v, 16);                           // tokens leaving the recent window
    cache.attend(layer, q, exact_k, exact_v, n_exact, out);

`attend` handles one query token and waits for the GPU each time. A real integration should
record these dispatches into the engine's own command buffer.

## Left to do for PocketPal

1. Pass the Metal workflow.
2. Add distillation and measure quality on a real model.
3. Add a llama.cpp cache type that calls these kernels in place of its own attention.
4. Update llama.rn and PocketPal to that build, then sign and install the app (needs Xcode).
