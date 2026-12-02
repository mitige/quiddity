#!/usr/bin/env python3
"""VRAM + throughput budgets for a looped transformer on RTX 3060 12GB (10,057 MiB free).
Model: pre-LN transformer, tied embeddings (V=32768), head_dim 64, FFN 4d, one shared block of
L_u unique layers applied K times. Mixed precision AdamW = 16 B/param."""
import math
MiB = 1024*1024
V, HD = 32768, 64
FREE_MIB = 10057          # nvidia-smi (Hyprland etc. resident)
RESERVE_MIB = 600         # CUDA context + cuBLAS workspaces + allocator slack
USABLE = FREE_MIB - RESERVE_MIB
FP32_PEAK, BF16_PEAK, TF32_PEAK = 12.74e12, 25.5e12, 12.7e12   # dense TFLOPS (FP16/FP16-acc = 51.2)
BW = 360e9
models = [("20M", 384, 4), ("40M", 512, 6), ("80M", 768, 8), ("150M", 1024, 9)]

def params(d, L):  # unique params
    return 12*d*d*L + V*d

def act_bytes_per_token(d, L, K, T, ckpt, flash=True):
    # per layer per token (bf16 stored): LN1-out 2d, QKV 6d, attn-out 2d, LN2-in 2d, LN2-out 2d, GELU-in 8d, GELU-out 8d = 30d
    per_layer = 30*d
    if not flash:                       # naive attention: scores (2aT) + softmax (2aT) + dropout mask (aT), a = d/64
        per_layer += 5*(d//HD)*T
    if ckpt:                            # store only each layer's input (2d) ; transient +30d (one layer recompute)
        stored = K*L*2*d + per_layer
    else:
        stored = K*L*per_layer
    head_per_sample = T*2*d + 6*V*min(T, 256)  # LN_f inputs for all T tokens + one chunk of CE (bf16 logits + fp32 softmax + bf16 grad), 256-token chunks
    return stored, head_per_sample

print(f"usable VRAM = {FREE_MIB} - {RESERVE_MIB} = {USABLE} MiB")
print("\n## Per-N weights/optimizer (16 B/param) and KV-cache / latent")
for name, d, L in models:
    N = params(d, L)
    kv_tok = K_ = None
    print(f"N={name}: d={d} L_u={L} unique params={N/1e6:.2f}M  weights+opt={16*N/MiB:.0f} MiB  "
          f"bf16 weights={2*N/MiB:.0f} MiB  fp32 weights={4*N/MiB:.0f} MiB  "
          f"KV/token (K=4) bf16={4*L*d*4/1024:.1f} KiB -> T=1024: {4*L*d*4*1024/MiB:.0f} MiB  "
          f"latent 4096 x d fp32={4096*d*4/MiB:.1f} MiB")

print("\n## Activations per sample (MiB) and max batch B for usable VRAM (flash attn, chunked CE)")
rows = []
for name, d, L in models:
    N = params(d, L); W = 16*N/MiB
    for K in (2, 4):
        for T in (256, 512, 1024):
            for ckpt in (False, True):
                act, head = act_bytes_per_token(d, L, K, T, ckpt)
                per_sample = (act*T + head)/MiB
                Bmax = int((USABLE - W) // per_sample) if per_sample > 0 else 0
                rows.append((name, d, L, K, T, "ckpt" if ckpt else "none", act*T/MiB, head/MiB, per_sample, Bmax))
for r in rows:
    print(f"| {r[0]} | d={r[1]} L_u={r[2]} | K={r[3]} | T={r[4]} | {r[5]:5s} | act {r[6]:8.1f} | head {r[7]:7.1f} | total {r[8]:8.1f} | B_max {r[9]} |")

print("\n## Naive (non-flash) attention penalty per sample, B=1, no ckpt (MiB)")
for name, d, L in models:
    for T in (512, 1024):
        f = act_bytes_per_token(d, L, 4, T, False, True)[0]; n = act_bytes_per_token(d, L, 4, T, False, False)[0]
        print(f"{name} T={T} B=1 K=4: flash {f*T/MiB:.0f} MiB vs naive {n*T/MiB:.0f} MiB (+{100*(n-f)/f:.0f}%)")

print("\n## Throughput: FLOPs/token incl. attention quadratic term (12*T*d*K*L_u)")
scen = [("A cuBLAS bf16+fused (35% of 25.5)", 0.35*BF16_PEAK), ("B cuBLAS fp32/tf32 (30% of 12.74)", 0.30*FP32_PEAK), ("C hand fp32 kernels (8% of 12.74)", 0.08*FP32_PEAK)]
for name, d, L in models:
    N = params(d, L); K, T = 4, 1024
    F = 6*N + 12*T*d*K*L
    line = f"{name}: 6N={6*N/1e6:.0f}M  +attn {12*T*d*K*L/1e6:.0f}M = {F/1e6:.0f}M FLOPs/token (K=4,T=1024); "
    for s, eff in scen:
        tps = eff/F; h1b = 1e9/tps/3600
        line += f" | {s.split(' ')[0]}: {tps/1e3:.1f}k tok/s, 1B tok={h1b:.1f}h"
    # inference decode: memory bound, bf16 weights read K times for block + embeddings
    bytes_tok = 2*(K*12*d*d*L + V*d) + 4*L*d*K*T  # weights + KV
    dec = 0.6*BW/bytes_tok
    pre = 0.25*BF16_PEAK/(2*N + 4*T*d*K*L)
    line += f" | decode(B=1) ~{dec:.0f} tok/s, prefill ~{pre/1e3:.1f}k tok/s"
    print(line)

print("\n## Sanity check: user run 38M, 17M env steps in 3375 s")
steps_s = 17e6/3375
for tok_per_step in (1, 4, 8):
    mfu = 6*38e6*steps_s*tok_per_step/FP32_PEAK
    print(f"  if 1 step = {tok_per_step} token(s): {steps_s:.0f} steps/s -> {steps_s*tok_per_step/1e3:.1f}k tok/s, MFU(fp32 peak) = {100*mfu:.1f}%  ; 1B tokens would take {1e9/(steps_s*tok_per_step)/3600:.1f} h")
