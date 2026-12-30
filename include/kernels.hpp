#pragma once
// ltx-strata :: kernels.hpp — Step 4 compute kernels (GPU) + CPU references.
// Dequant kernels are bit-exact vs the CPU references (which are bit-exact vs
// ComfyUI-GGUF/dequant.py): explicit __fmul_rn/__fsub_rn intrinsics prevent
// FMA contraction under --use_fast_math.

#include "gguf.hpp"  // GGUF type codes

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace ltx_strata {

enum class KernelStatus : int { OK = 0, ERR_CUDA = -1, ERR_CUBLASLT = -2, ERR_ARG = -3 };

// ---- dequantization (GPU) ----
// One thread per element. raw = on-disk quantized bytes (device memory).
// out: float* or __nv_bfloat16* (to_bf16 selects; RNE rounding).
void dequant_gguf_gpu(const void* raw, uint32_t type, size_t n_elements,
                      void* out, bool to_bf16, cudaStream_t stream = 0);

// ---- layernorm (f32, one block per row) ----
void layernorm_f32_gpu(const float* x, float* out, int rows, int cols, float eps,
                       const float* gamma, const float* beta, cudaStream_t stream = 0);
void layernorm_f32_cpu(const float* x, float* out, int rows, int cols, float eps,
                       const float* gamma, const float* beta);

// ---- adaLN modulation: out[i] = x[i] * (1 + scale[i % c]) + shift[i % c] ----
void adaln_modulate_gpu(const float* x, float* out, const float* scale, const float* shift,
                        int n, int c, cudaStream_t stream = 0);
void adaln_modulate_cpu(const float* x, float* out, const float* scale, const float* shift,
                        int n, int c);

// ---- bf16 conversions (host, RNE) ----
uint16_t f32_to_bf16_rne(float f) noexcept;
float bf16_to_f32_host(uint16_t h) noexcept;

// --- Step 5b stateless ops (bf16 bits as uint16; exact torch rounding chains) ---
// Row-wise RMS norm (no weight): out = bf16(x * bf16(rsqrt(bf16(mean(x^2)+eps))))
void rms_norm_bf16_gpu(const uint16_t* x, uint16_t* out, size_t rows, size_t D, float eps);
// Row-wise RMS norm with affine weight w [D] (q/k norm, eps 1e-5): out = bf16(bf16(x*r) * w)
void rms_norm_weighted_bf16_gpu(const uint16_t* x, const uint16_t* w, uint16_t* out, size_t rows, size_t D, float eps);
// Fused rms_adaln (comfy_kitchen eager ref): n = rms(x); out = bf16(bf16(n * bf16(1+scale)) + shift)
void rms_adaln_bf16_gpu(const uint16_t* x, const uint16_t* scale, const uint16_t* shift,
                        uint16_t* out, size_t rows, size_t D, float eps);
// GELU erf-exact (torch F.gelu default): 0.5*x*(1+erf(x/sqrt2))
void gelu_erf_bf16_gpu(const uint16_t* x, uint16_t* out, size_t n);
// Per-head attention gate: out = 2*sigmoid(x)
void gate2_sigmoid_bf16_gpu(const uint16_t* x, uint16_t* out, size_t n);

// Split-half RoPE (LTX-2.3 rope_type="split"; comfy_kitchen DISPATCH chain,
// identified via rope_chain_probe2: products rounded to bf16, sum f32, one final rounding).
// x: [rows, D] bf16 bits; rot: [rows, D/2, 2, 2] bf16 bits (rotation matrices, row-major);
// out[r, j] = bf16(bf16(cos*f) - bf16(sin*s)); out[r, p+j] = bf16(bf16(sin*f) + bf16(cos*s))
void rope_split_half_bf16_gpu(const uint16_t* x, const uint16_t* rot, uint16_t* out,
                              size_t rows, size_t D);

// ---- cuBLASLt GEMM ----
// Row-major C(M,N) = A(M,K) . B(K,N); A/B bf16, C f32, f32 accumulate.
// Call lt_init_workspace() once before first use (Step 5 moves the workspace
// into the arena's slot_io partition).
KernelStatus lt_init_workspace(size_t bytes);
void lt_destroy_workspace();
KernelStatus gemm_bf16_f32out(const __nv_bfloat16* A, const __nv_bfloat16* B, float* C,
                              int M, int K, int N, cudaStream_t stream = 0);
// C(M,N) = A(M,K) . B(N,K)^T — all row-major contiguous bf16 (A/B), f32 C. (QK^T case)
KernelStatus gemm_bf16_f32out_bt(const __nv_bfloat16* A, const __nv_bfloat16* B, float* C,
                                 int M, int K, int N, cudaStream_t stream = 0);
// C(M,N) = A(M,K) . B(K,N) with BF16 output (f32 accumulate) — production Linear semantics
// (comfy: dequant bf16 + F.linear). Used by dit_block projections/FF.
KernelStatus gemm_bf16_bf16out(const __nv_bfloat16* A, const __nv_bfloat16* B, uint16_t* C,
                               int M, int K, int N, cudaStream_t stream = 0);

// ---- attention helpers (Step 5b) ----
// Row-wise softmax with score scaling, bf16 output: P = softmax(S * scale), S f32 [rows, cols].
void softmax_scale_bf16out_gpu(const float* S, uint16_t* P, size_t rows, size_t cols, float scale);
// Head gather: x [T, H*D] bf16 -> out [T, D] bf16 (head h). Head scatter f32->bf16: src [T, D] -> dst [T, H*D] (head h).
void gather_head_bf16_gpu(const uint16_t* x, uint16_t* out, size_t T, size_t H, size_t D, size_t h);
void scatter_head_f32_gpu(const float* src, uint16_t* dst, size_t T, size_t H, size_t D, size_t h);

// ---- dit_block support kernels (Step 5b assembly) ----
// GELU tanh-approximate (LTX FeedForward = Linear + gelu_tanh + Linear, model.py:316):
// out = bf16(0.5*x*(1+tanhf(sqrt(2/pi)*(x+0.044715*x^3)))), f32-through, single rounding.
void gelu_tanh_bf16_gpu(const uint16_t* x, uint16_t* out, size_t n);
// C(M,N) = A(M,K).B(K,N) + bias[N]: cuBLASLt BIAS epilogue — f32 acc + f32(bias) -> ONE bf16
// rounding (matches torch addmm epilogue semantics). bias = bf16 bits [N].
KernelStatus gemm_bf16_bias_bf16out(const __nv_bfloat16* A, const __nv_bfloat16* B, const uint16_t* bias,
                                    uint16_t* C, int M, int K, int N, cudaStream_t stream = 0);
// C(M,N) = A(M,K).B(N,K)^T + bias[N] — B = GGUF flat buffer in ORIGINAL (out,in) row-major
// order (declared (in,out) is a mislabel). This is the production-faithful Linear for DiT weights.
KernelStatus gemm_bf16_bias_bf16out_bt(const __nv_bfloat16* A, const __nv_bfloat16* B, const uint16_t* bias,
                                       uint16_t* C, int M, int K, int N, cudaStream_t stream = 0);
// C[N,K] += alpha * lora_B[N,r] @ lora_A[r,K] — Step 8d-4 LoRA merge into the dequantized
// weight tile, production C6 formula: W' = bf16(f32(W) + f32(bf16(alpha*B@A))). Two-pass:
// cuBLASLt bf16-store delta (RNE), then residual add with f32 accumulation + one rounding
// (ComfyUI calculate_weight "weight += (strength*alpha*lora_diff).type(bf16)" semantics;
// bit-exact vs production, proven 2026-12-25). Internal delta scratch grows as needed.
// lora_B = (out, rank), lora_A = (rank, in), both bf16 row-major.
KernelStatus gemm_bf16_lora_merge(const __nv_bfloat16* lora_B, const __nv_bfloat16* lora_A,
                                  uint16_t* C, int N, int r, int K, float alpha,
                                  cudaStream_t stream = 0);
// Torch-eager per-op modulation (audio-side adaLN + text-ctx modulation):
// t1 = bf16(1+scale); t2 = bf16(base*t1); out = bf16(t2+shift) — three single roundings.
void ctx_modulate_bf16_gpu(const uint16_t* base, const uint16_t* scale, const uint16_t* shift,
                           uint16_t* out, size_t n);
// In-place gated residual (torch addcmul_): x = bf16(f32(x) + f32(y)*f32(gate)), one rounding.
void gated_residual_add_bf16_gpu(uint16_t* x, const uint16_t* y, const uint16_t* gate, size_t n);
// In-place residual add (torch add_): x = bf16(f32(x) + f32(y)), one rounding.
void residual_add_bf16_gpu(uint16_t* x, const uint16_t* y, size_t n);
// Per-head gate mul (in-place, CrossAttention): out[t, h*D+j] = bf16(f32(out)*f32(gate[t,h])).
void attn_gate_mul_bf16_gpu(uint16_t* out, const uint16_t* gate, size_t T, size_t H, size_t D);
// Elementwise bf16 multiply (torch a*b: f32 compute, one rounding): out = bf16(f32(a)*f32(b)).
void elem_mul_bf16_gpu(const uint16_t* a, const uint16_t* b, uint16_t* out, size_t n);

// ---- Step 5c scheduler kernels ----
// Sinusoidal timestep projection (diffusers get_timestep_embedding, flip_sin_to_cos=True,
// downscale_freq_shift=0, scale=1, dim 256): out [N,256] bf16 = [cos | sin] of t*exp(-ln(10000)*j/128).
// f32-through with DEVICE cosf/sinf/expf (torch CUDA parity), single bf16 rounding at store.
void sinusoidal_bf16_gpu(const float* t, uint16_t* out, size_t N);
// SiLU (torch nn.SiLU bf16): out = bf16(f32(x) * f32(1/(1+expf(-f32(x))))), f32-through one rounding.
void silu_bf16_gpu(const uint16_t* x, uint16_t* out, size_t n);
// Per-frame adaLN expansion (get_ada_values + CompressedTimestep.expand_for_computation):
//   out[t, d] = bf16( f32(table[C*dim + d]) + f32(emb[(t/ppf)*(emb_rows*dim) + E*dim + d]) )
// table: bf16 bits of the GGUF table in (rows, dim) ROW-MAJOR raw order — the GGUF declares
// (dim, rows) but the data buffer is the original (rows, dim) layout (production loader
// reshapes raw -> param WITHOUT transposing; verified 2026-12-23 vs dumped prod param).
// E = emb feature row (table[4:] gates with coeff-1 emb: C=4, E=0); ppf = patches per frame.
void ada_expand_bf16_gpu(const uint16_t* emb, const uint16_t* table, uint16_t* out,
                         size_t C, size_t E, size_t dim, size_t tbl_rows, size_t emb_rows,
                         size_t ppf, size_t T);
// PE finalize (freqs_cis_matrix): freqs f32 [N, F_real] -> rotation matrices bf16 [N*H, p, 2, 2],
// p = (F_real+pad)/H; positions k < pad are identity (cos=1, sin=0); else cos/sin of freqs[k-pad]
// via DEVICE cosf/sinf (torch CUDA parity) -> bf16. Matrix = [[c, -s], [s, c]] row-major.
void pe_build_bf16_gpu(const float* freqs, uint16_t* out, size_t N, size_t F_real, size_t H, size_t pad);

// ---------------- Step 6: video VAE kernels (all position-last PL [T,H,W,C]) ----

// im2col for Conv3d k3 (single-chunk causal=False semantics): input x [T,H,W,C] bf16;
// output col [tcount*H*W, 27*C] bf16 for output frames [t0, t0+tcount) with
// col[m, c*27 + dt*9+dh*3+dw] =
//   x[rep_t(t+dt-1), zero(h+dh-1), zero(w+dw-1), c]  (temporal: replicate edge frame;
//   spatial: zero pad). Matches conv weight flat (Cout, Cin*27) k-layout.
void im2col_conv3d_k3_pl_gpu(const uint16_t* x, uint16_t* col, size_t T, size_t H, size_t W, size_t C,
                             size_t t0, size_t tcount);
// Step 8a (latent upscaler): GroupNorm (affine) on PL [N,C], G groups; Conv2d k3 im2col.
void groupnorm_bf16_gpu(const uint16_t* x, const uint16_t* weight, const uint16_t* bias,
                        uint16_t* out, size_t N, size_t C, int G, float eps);
void im2col2d_k3_pl_gpu(const uint16_t* x, uint16_t* col, size_t T, size_t H, size_t W, size_t C);
// Conv3d k3 im2col with ZERO temporal padding (torch Conv3d parity; upscaler).
void im2col_conv3d_k3_zt_pl_gpu(const uint16_t* x, uint16_t* col, size_t T, size_t H, size_t W, size_t C,
                                size_t t0, size_t tcount);

// un_normalize (per_channel_statistics): out[i] = bf16(f32(bf16(f32(x[i])*f32(std[i%C])))
// + f32(mean[i%C])) — two single roundings, matching production (x*std)+mean in bf16.
void unnormalize_pl_gpu(const uint16_t* x, uint16_t* out, size_t n, size_t C,
                        const uint16_t* std_means, const uint16_t* mean_means);

// 8c-2: same per-channel stats on the CT layout [C,T,H,W] flat (channel first,
// c = (i/THW)%C) — the upscaler node wrapper's un_normalize/normalize operate
// on the CT latent. Division uses __fdiv_rn (IEEE) despite fast math.
void normalize_ct_gpu(const uint16_t* x, uint16_t* out, size_t n, size_t C, size_t THW,
                      const uint16_t* std_means, const uint16_t* mean_means);
void unnormalize_ct_gpu(const uint16_t* x, uint16_t* out, size_t n, size_t C, size_t THW,
                        const uint16_t* std_means, const uint16_t* mean_means);

// 8c-3: tiled video-VAE decode blend. Two W-overlapping decoded tiles t1 [C,T,H,W1],
// t2 [C,T,H,W2] (bf16) -> one f32 output [C,T,H,Wout], Wout = W1+W2-feather. Mirrors
// comfy.utils.tiled_scale_multidim's linear feather masks:
//   mask1(w)=1 (w<seam), (W1-w)/feather (seam<=w<W1);  mask2(w)=(w-seam+1)/feather
//   (seam<=w<W1), 1 (w>=W1);  out=(t1*m1 + t2*m2)/(m1+m2),  seam = W1-feather.
// f32 accumulate with IEEE mul/add/div (production tiler output is f32).
void tile_blend_w_gpu(const uint16_t* t1, const uint16_t* t2, float* out,
                      size_t total, size_t Wout, size_t W1, size_t W2,
                      size_t seam, int feather);

// unpatchify (production LTX rearrange, p=1 q=4 r=4): x [T,H,W,48] -> out [T,4H,4W,3];
// out(to,ho,wo,c) = x(to, ho/4, wo/4, 16c + 4*(wo%4) + (ho%4)). NOTE: transposed vs the
// generic d2s shuffle (h gets the o%4 factor, w gets the (o/4)%4 factor).
void unpatchify4_pl_gpu(const uint16_t* x, uint16_t* out, size_t T, size_t H, size_t W);

// PixelNorm (production chain): out[n,:] = x[n,:] / bf16(sqrt(bf16(mean_c(bf16(x_c^2)) + eps)))
// per position n over contiguous C (warp-per-position). Video VAE eps=1e-8, audio VAE eps=1e-6.
void pixel_norm_pl_gpu(const uint16_t* x, uint16_t* out, size_t N, size_t C, float eps);
// Audio VAE: 2D causal conv im2col (time-front zero-pad 2, freq zero-pad 1), position-last.
void im2col2d_causal_pl_gpu(const uint16_t* x, uint16_t* col, size_t T, size_t F, size_t C);
// Audio VAE ENCODE Downsample: stride-2 causal im2col (time-front pad 2, freq right-pad 1,
// Conv2d k3 s2 both axes). col[(t_out*F_out+f_out), c*9+dt*3+df]=x[2*t_out+dt-2, 2*f_out+df, c].
void im2col2d_causal_s2_gpu(const uint16_t* x, uint16_t* col, size_t T, size_t F, size_t C,
                            size_t T_out, size_t F_out);
// Nearest x2 upsample, position-last [T,F,C] -> [2T,2F,C].
void nearest_upsample2d_pl_gpu(const uint16_t* x, uint16_t* out, size_t T, size_t F, size_t C);
// Audio VAE denormalize + transpose: lat CT [8,T,F] -> PL [T,F,8], per-patch stats (c*F+f).
void denorm_patch_pl_gpu(const uint16_t* lat, uint16_t* out, size_t T, size_t F,
                         const uint16_t* stdm, const uint16_t* meanm);
// Audio VAE ENCODE tail (fused): encoder conv_out PL [T,F,16] (mean+logvar) -> normalized
// latent CT [8,T,F]. mode=first 8 ch; (x-mean)/std per patch (c*F+f), per-op bf16 rounding.
void enc_mode_norm_pl_ct_gpu(const uint16_t* x_pl, uint16_t* out_ct, size_t T, size_t F,
                             const uint16_t* stdm, const uint16_t* meanm);

// ---- BigVGAN vocoder kernels (channel-first [C,T], bf16, fp32 accumulate) ----
void conv1d_cf_gpu(const uint16_t* x, const uint16_t* w, const uint16_t* b, uint16_t* y,
                   int Co, int Ci, int T, int k, int d, int pad);
void convT_cf_gpu(const uint16_t* x, const uint16_t* w, const uint16_t* b, uint16_t* y,
                  int Ci, int Co, int T, int k, int s, int p);
void convT_dw_gpu(const uint16_t* x, const uint16_t* f, uint16_t* y, int C, int T, int k, int s, float scale);
void conv1d_dw_gpu(const uint16_t* x, const uint16_t* f, uint16_t* y, int C, int Tin, int k, int s);
void replicate_pad1d_gpu(const uint16_t* x, uint16_t* y, int C, int T, int L, int R);
void snake_beta_gpu(const uint16_t* x, const uint16_t* alpha, const uint16_t* beta, uint16_t* y, int C, int T);
void clamp_bf16_gpu(const uint16_t* x, uint16_t* y, size_t n, float lo, float hi);
void crop1d_cf_gpu(const uint16_t* x, uint16_t* y, int C, int Tin, int Tout, int start);
void add_bf16_gpu(const uint16_t* a, const uint16_t* b, uint16_t* out, size_t n);
void scale_bf16_gpu(const uint16_t* x, uint16_t* y, size_t n, float s);
// BWE: causal STFT conv (in=1, out=n_out, stride hop, zero left pad) + magnitude + log-mel proj.
void stft_conv_gpu(const uint16_t* x, const uint16_t* basis, uint16_t* y,
                   int C, int T, int n_frames, int hop, int nfft, int left_pad, int n_out);
void magnitude_gpu(const uint16_t* spec, uint16_t* mag, int C, int n_freqs, int n_frames);
void mel_proj_log_gpu(const uint16_t* mag, const uint16_t* mel_basis, uint16_t* out,
                      int C, int n_mel, int n_freqs, int n_frames);
// Text projection: per-(token,tap) RMS stats + aggregate scatter (movedim+flatten d*L+l + scale).
void text_rstd_gpu(const uint16_t* hidden, float* rstd, int B, int L, int S, int D);
void text_agg_scatter_gpu(const uint16_t* hidden, const float* rstd, uint16_t* agg_v, uint16_t* agg_a,
                          int B, int L, int S, int D, float scale_v, float scale_a);

// Space-to-depth inverse (DepthToSpaceUpsample shuffle): x [T,H,W,Ctot] with
// Ctot = C*p1*p2*p3; channel o = ((c*p1+dt)*p2+dh)*p3+dw -> out pos (t*p1+dt, h*p2+dh,
// w*p3+dw) channel c. drop_first: p1==2 -> shuffled frame 0 dropped (out T = T*p1-1).
void d2s_shuffle_pl_gpu(const uint16_t* x, uint16_t* out, size_t T, size_t H, size_t W,
                        size_t Ctot, size_t p1, size_t p2, size_t p3, bool drop_first);

// Channel-first <-> position-last transposes (latent in / video out).
void transpose_ct_pl_gpu(const uint16_t* x, uint16_t* out, size_t C, size_t T, size_t H, size_t W);
void transpose_pl_ct_gpu(const uint16_t* x, uint16_t* out, size_t C, size_t T, size_t H, size_t W);

// ---- VAE ENCODE (I2V image->latent) ----
// Causal im2col (CausalConv3d parity): taps (t-2, t-1, t), past filled by replicating
// the FIRST frame; spatial zero pad. Same k = c*27 + (dt*9+dh*3+dw) layout.
void im2col_conv3d_k3_causal_pl_gpu(const uint16_t* x, uint16_t* col, size_t T, size_t H, size_t W, size_t C,
                                    size_t t0, size_t tcount);
// patchify 4x4: x PL [H,W,3] -> out PL [H/4,W/4,48]; ch = c*16 + r*4 + q (r=w-offset, q=h-offset).
void patchify4_pl_gpu(const uint16_t* x, uint16_t* out, size_t H, size_t W);
// SpaceToDepthDownsample single chunk: out[to,ho,wo,k] = mean_G(fold(x)[kG..kG+G-1]) + fold(conv_y)[k];
// fold f = ((c*p1+ti)*p2+hi)*p3+wi; conv branch k = cc*P + ti*(p2*p3) + hi*p3 + wi.
void s2d_down_pl_gpu(const uint16_t* x, const uint16_t* conv_y, uint16_t* out,
                     size_t T, size_t H, size_t W, size_t Cin, size_t Cconv,
                     int p1, int p2, int p3, size_t G);
// Encoder tail: PL [T,H,W,129] raw conv_out -> normalized CT [1,128,T,H,W] bf16 bits
// (first 128 channels, (x-mean)/std per channel, f32 math, one bf16 rounding).
void normalize_pl_ct129_gpu(const uint16_t* x, uint16_t* out_ct, const uint16_t* dmean, const uint16_t* dstd,
                            size_t T, size_t H, size_t W);

} // namespace ltx_strata