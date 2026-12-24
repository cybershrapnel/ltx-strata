# LTX-2.3 Video VAE — Engine Architecture (Step 6)

Production reference: `comfy/ldm/lightricks/vae/causal_video_autoencoder.py` (VideoVAE/Decoder),
config = safetensors `__metadata__.config` (norm_layer **pixel_norm**, timestep_conditioning
**False**, causal_decoder **False**, patch_size **4**, spatial_padding **zeros**).
Ground truth: `build/vaeref/` (vae_ref.py — seeded latent [1,128,16,16,24] bf16 →
video [1,3,121,512,768] bf16, state_dict load 0 missing / 0 unexpected).

## Geometry (verified)
latent [1,128,T,H,W] → video [1,3,8T-7,32H,32W]. 16/16/24 → 121/512/768.

## Forward (up_blocks = reversed(decoder_blocks); single chunk, causal=False)
```
latent CT [1,128,T,H,W] --transpose--> PL [T,H,W,128]
un_normalize: x_c*std[c]+mean[c]  (per_channel_statistics, (128,), bf16, 2 roundings)
conv_in  CausalConv3d 128->1024 k3            @ (T,H,W)
ub0 res_x(2) @1024                            UNetMidBlock3D
ub1 D2S stride(2,2,2) red2: conv 1024->4096   -> shuffle -> 512 @ (2T-1,2H,2W) drop frame0
ub2 res_x(2) @512
ub3 D2S stride(2,2,2) red1: conv 512->4096    -> shuffle -> 512 @ (2T'-1,2H,2W) drop
ub4 res_x(4) @512
ub5 D2S stride(2,1,1) red2: conv 512->512     -> shuffle -> 256 @ (2T'-1,H,W) drop
ub6 res_x(6) @256
ub7 D2S stride(1,2,2) red2: conv 256->512     -> shuffle -> 128 @ (T',2H,2W)
ub8 res_x(4) @128
PixelNorm -> SiLU -> conv_out 128->48 -> unpatchify4 [48->3, 4H, 4W]  (TRANSPOSED map!)
--transpose--> CT [1,3,8T-7,32H,32W]
```
T/H/W trace (single-shot): 16,16,24 →(ub1 2,2,2) 31,32,48 →(ub3 2,2,2) 61,64,96 →
(ub5 2,1,1) 121,64,96 →(ub7 1,2,2) 121,128,192 →(conv_out+unpatchify4) 121,512,768.
unpatchify4 is NOT the generic d2s shuffle: production `"(c p r q) f h w -> c (f p)(h q)(w r)"`
puts the o%4 factor on H and the (o/4)%4 factor on W (transposed) — dedicated kernel.

## CausalConv3d single-chunk (causal=False, is_end=True)
temporal pad: front = replicate frame 0 ×1, back = replicate last frame ×1 (k=3, s=1);
spatial: zero pad 1,1. dilation 1 everywhere. Output T unchanged.

## ResnetBlock3D (pixel_norm, no noise, no timestep, identity shortcut)
```
h = x + conv2_bf16( SiLU( PixelNorm( conv1_bf16( SiLU( PixelNorm(x) ) ) ) ) )
```
PixelNorm: out = x / bf16(sqrt(bf16(mean_c(bf16(x_c^2)) + 1e-8))) — per (t,h,w) position,
RMS over channel dim, NO affine. (chain rounding replicated in kernel; accumulation order
is the only allowed ~1ulp difference.)

## DepthToSpaceUpsample (D2S)
conv: in → prod(stride)·in/reduction, k3 causal=False.
shuffle (einops "b (c p1 p2 p3) d h w -> b c (d p1)(h p2)(w p3)"):
channel o = ((c·p1+dt)·p2+dh)·p3+dw → out pos (t·p1+dt, h·p2+dh, w·p3+dw), channel c.
drop_first: stride_t==2 → shuffled frame 0 dropped (out T = T·p1 − 1).

## Weights (84 tensors, bf16 safetensors, flat buffers)
- decoder.conv_in.conv.{weight,bias} (1024,128,3,3,3)/(1024)
- decoder.conv_out.conv.{weight,bias} (48,128,3,3,3)/(48)
- up_blocks.{0,2,4,6,8}.res_blocks.{j}.conv{1,2}.conv.{weight,bias} — 18 blocks ×4
  (counts: ub0=2, ub2=2, ub4=4, ub6=6, ub8=4)
- up_blocks.{1,3,5,7}.conv.conv.{weight,bias} — 4 D2S convs
- per_channel_statistics.{std-of-means,mean-of-means} (128)
Weight flat = (Cout, Cin·27) row-major, k = cin·27 + dt·9 + dh·3 + dw (matches conv
weight layout [Cout,Cin,3,3,3] and the im2col col layout).

## Engine kernels (all bf16, f32 opmath, single bf16 rounding per op — same rules as DiT)
- im2col_conv3d_k3_pl: PL input → col [T·H·W, 27C]; temporal replicate pad, spatial zeros.
- conv = per-frame: im2col(frame t) → gemm_bf16_bias_bf16out_bt (M=H·W, K=27Cin, N=Cout)
  → write output frame t. Weights/bias H2D direct (no dequant; bf16 safetensors).
- pixel_norm_pl: warp-per-position RMS over contiguous C (sq rounded to bf16 per element
  like torch; mean/eps/sqrt/div rounded per chain step).
- d2s_shuffle_pl: channel→space inverse + first-frame drop.
- transpose_ct_pl / transpose_pl_ct: latent in, video out.
- SiLU (existing silu_bf16_gpu), residual add (residual_add_bf16_gpu in-place), GEMM
  (gemm_bf16_bias_bf16out_bt) all reused from the DiT stack.

## Memory plan (3060 12GB)
Max activation = ub7/ub8 stage (121,128,192)@128 = 380.6M elems = 760MB. Three act buffers
(A=frozen shortcut x, B/Cbuf scratch) = 3×760MB = 2.3GB; col tile 512MB (ub8 im2col 85M elems
= 170MB/frame, batched ×3); wtile ≤ 226MB (ub1 conv 4096×1024×27); out 285MB. Total ≈ 3.3GB.
DiT weights streamed separately (not resident during the VAE phase).

## Gate — `--vae-test <video_vae.safetensors> build/vaeref`  →  **PASS (2026-12-24)**
Loads the production-dumped latent (vae_ref.py, seed 42), decodes with the engine,
compares vs the production VideoVAE output:
```
video: relL2=6.74e-03  maxabs=0.053  bitexact=29.2%  nonfinite=0   (gate relL2 <= 5e-2)
VAE TEST: PASS
```
Per-stage (engine vs single-shot production, env LTX_VAE_STAGES bisect): worst relL2 =
1.51e-2 (s1_ub0, first res block — bf16 accumulation), final s10 = 6.73e-3; conv_in
matches at 2.67e-3 (validates im2col + GEMM_bt + un_normalize + transpose). All noise level.

### Two bugs found & fixed
1. **res_block residual clobber** — pixel_norm/silu ran IN-PLACE on the shortcut buffer A,
   destroying x before `A += conv2(...)`: engine computed `silu(pn(x)) + conv2(...)` instead
   of `x + conv2(...)`. Fixed: A frozen; chain routes B/Cbuf (conv1 B→Cbuf, pn Cbuf→B,
   conv2 B→Cbuf, A+=Cbuf). Was THE divergence (s1_ub0 relL2 1.16 → 1.5e-2).
2. **unpatchify mapping** — production `"(c p r q) f h w -> c (f p) (h q) (w r)"` is
   TRANSPOSED vs the generic d2s shuffle (h gets o%4, w gets (o/4)%4). Dedicated
   `unpatchify4_pl_gpu` added (was wrongly d2s_shuffle(1,4,4)).

### Chunking transparency (verified)
Production `run_up` chunks temporally when a block activation exceeds
`get_max_chunk_size(device)`, threading CausalConv3d caches + add_exchange_cache between
chunks (only the last chunk `ended`). Single-shot (get_max_chunk_size → huge) == chunked at
relL2 3.6e-3 (58.6% bitexact) — pure bf16 noise. So single-shot is a valid target; chunked
run hook shapes are per-chunk artifacts (last chunk wins), NOT the true geometry. True
single-shot: T 16→31→61→121, H/W 16/24→32/48→64/96→128/192→512/768 — matches engine.