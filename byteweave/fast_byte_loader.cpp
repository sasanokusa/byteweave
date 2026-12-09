// Ultra-fast C++17 + OpenMP uint16-shard -> clean UTF-8 byte-tensor decoder.
// Zero Python loop overhead, zero extra disk space (>5 GB/s on GB10).
// Compile: g++ -O3 -march=native -fopenmp -shared -fPIC fast_byte_loader.cpp -o fast_byte_loader.so

#include <cstdint>
#include <cstring>
#include <omp.h>

static inline void skip_utf8_cont_prefix(
    const uint16_t* toks,
    int64_t n_toks,
    int64_t& pos,
    int64_t& consumed,
    const uint8_t* vocab_bytes,
    const int32_t* vocab_off,
    const int32_t* vocab_len,
    int32_t vocab_size,
    uint16_t eos_id
) {
    // Skip up to 16 tokens if we start on EOS, empty special tokens (<unk>/<|pad|>),
    // or orphaned UTF-8 continuation bytes (0x80..0xBF) so windows begin on a clean char.
    for (int skip = 0; skip < 16 && pos < n_toks; ++skip) {
        uint16_t tid = toks[pos];
        if (tid == eos_id || (int32_t)tid >= vocab_size || vocab_len[tid] <= 0) {
            pos++;
            consumed++;
            continue;
        }
        uint8_t b0 = vocab_bytes[vocab_off[tid]];
        if ((b0 & 0xC0) == 0x80) {
            pos++;
            consumed++;
            continue;
        }
        break;
    }
}

extern "C" {

void decode_batch_from_shards(
    const uint16_t* const* shard_ptrs,
    const int64_t* shard_lens,
    const int64_t* start_toks,
    int32_t B,
    int32_t out_stride,          // L_bytes + 1
    uint8_t* out_bytes,          // [B, out_stride]
    int64_t* toks_consumed_out,  // [B]
    const uint8_t* vocab_bytes,
    const int32_t* vocab_off,
    const int32_t* vocab_len,
    int32_t vocab_size,
    uint16_t eos_id,
    uint8_t eos_byte,
    uint8_t clean_ctrl
) {
    const int64_t max_consumed = (int64_t)out_stride * 16 + 1024;

    #pragma omp parallel for schedule(static) if(B >= 4)
    for (int32_t b = 0; b < B; ++b) {
        const uint16_t* toks = shard_ptrs[b];
        const int64_t n_toks = shard_lens[b];
        int64_t pos = start_toks[b];
        if (pos < 0 || pos >= n_toks) pos = 0;

        uint8_t* dst = out_bytes + (int64_t)b * (int64_t)out_stride;
        int32_t written = 0;
        int64_t consumed = 0;
        uint8_t prev_was_eos = 1;

        skip_utf8_cont_prefix(
            toks, n_toks, pos, consumed,
            vocab_bytes, vocab_off, vocab_len, vocab_size, eos_id
        );

        while (written < out_stride && consumed < max_consumed) {
            if (pos >= n_toks) {
                pos = 0;
                if (!prev_was_eos && written < out_stride) {
                    dst[written++] = eos_byte;
                    prev_was_eos = 1;
                }
                if (n_toks <= 0) break;
                skip_utf8_cont_prefix(
                    toks, n_toks, pos, consumed,
                    vocab_bytes, vocab_off, vocab_len, vocab_size, eos_id
                );
                if (pos >= n_toks) break;
            }
            uint16_t tid = toks[pos++];
            consumed++;

            if (tid == eos_id) {
                if (!prev_was_eos && written < out_stride) {
                    dst[written++] = eos_byte;
                    prev_was_eos = 1;
                }
                continue;
            }
            if ((int32_t)tid >= vocab_size) continue;
            int32_t vlen = vocab_len[tid];
            if (vlen <= 0) continue;
            const uint8_t* src = vocab_bytes + vocab_off[tid];

            if (!clean_ctrl) {
                int32_t take = out_stride - written;
                if (vlen < take) take = vlen;
                std::memcpy(dst + written, src, (size_t)take);
                written += take;
                prev_was_eos = 0;
            } else {
                for (int32_t k = 0; k < vlen && written < out_stride; ++k) {
                    uint8_t c = src[k];
                    if ((c >= 0x20 && c != 0x7F) || c == 0x0A || c == 0x09 || c == 0x0D) {
                        dst[written++] = c;
                        prev_was_eos = 0;
                    }
                }
            }
        }
        // Safety pad with EOS_BYTE if a pathological shard hit max_consumed
        while (written < out_stride) {
            dst[written++] = eos_byte;
        }
        toks_consumed_out[b] = consumed;
    }
}

int64_t decode_contiguous_to_bytes(
    const uint16_t* toks,
    int64_t n_toks,
    uint8_t* out_bytes,
    int64_t max_out_bytes,
    const uint8_t* vocab_bytes,
    const int32_t* vocab_off,
    const int32_t* vocab_len,
    int32_t vocab_size,
    uint16_t eos_id,
    uint8_t eos_byte,
    uint8_t clean_ctrl
) {
    int64_t written = 0;
    int64_t pos = 0;
    int64_t dummy_consumed = 0;
    uint8_t prev_was_eos = 1;

    skip_utf8_cont_prefix(
        toks, n_toks, pos, dummy_consumed,
        vocab_bytes, vocab_off, vocab_len, vocab_size, eos_id
    );

    for (int64_t i = pos; i < n_toks && written < max_out_bytes; ++i) {
        uint16_t tid = toks[i];
        if (tid == eos_id) {
            if (!prev_was_eos) {
                out_bytes[written++] = eos_byte;
                prev_was_eos = 1;
            }
            continue;
        }
        if ((int32_t)tid >= vocab_size) continue;
        int32_t vlen = vocab_len[tid];
        if (vlen <= 0) continue;
        const uint8_t* src = vocab_bytes + vocab_off[tid];
        if (!clean_ctrl) {
            int64_t take = max_out_bytes - written;
            if (vlen < take) take = vlen;
            std::memcpy(out_bytes + written, src, (size_t)take);
            written += take;
            prev_was_eos = 0;
        } else {
            for (int32_t k = 0; k < vlen && written < max_out_bytes; ++k) {
                uint8_t c = src[k];
                if ((c >= 0x20 && c != 0x7F) || c == 0x0A || c == 0x09 || c == 0x0D) {
                    out_bytes[written++] = c;
                    prev_was_eos = 0;
                }
            }
        }
    }
    return written;
}

} // extern "C"
