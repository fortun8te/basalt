# Qwen 4 35B-A3B on one RTX 5080 (16 GB)

## Summary

This fork of Basalt serves Qwen4-35B-A3B (NVFP4 experts) on a single RTX 5080 with 16 GB of VRAM. About 15 GB of the model sits in VRAM, the remaining experts run from system RAM behind an expert cache, the KV cache is int8, and context goes up to 1M. Decoding uses MTP drafting with speculative depth 8. Measured on 4 Dec 2026, a single chat decodes at 303 tok/s and eight concurrent chats reach 494 tok/s through the gateway. The fork carries the patches needed for this setup, and every build is checked against a fixed quality gate.

## Hardware and setup

- GPU: NVIDIA RTX 5080, 16 GB, 84 SMs, power capped at 250 W ("Quiet")
- Host: Windows, 64 GB or more of RAM
- Model pack: Qwen4-35B-A3B NVFP4, 46 GB pack, experts 4-bit NVFP4
- Placement: about 15 GB in VRAM; remaining experts in RAM with about 97% expert-cache hit rate
- KV cache: int8; context up to 1M
- Drafter: MTP, speculative depth 8, 16K draft vocabulary

## Speed

Measured 4 Dec 2026. Single chat unless stated.

| Workload | tok/s |
|---|---|
| Single chat | 303 |
| Single thinking | 301 |
| Single code edit | 547 |
| Single chat, 128K context | 221 |
| Single chat, 256K context | 170-190 |
| Code tasks through OpenAI-compatible gateway | 290-315 |
| 4 concurrent chats, gateway (total, about 82 each) | 330 |
| 6 concurrent chats, gateway (total) | 444 |
| 8 concurrent chats, gateway (total) | 494 |
| 8 concurrent chats, engine direct (total) | 505 |

Rebased on upstream main `fb5945a3` (4 Dec 2026, 16:00), same card, basalt serve, one run each:

| Workload | previous build | this branch |
|---|---|---|
| Chat | 285 | 304 |
| Structured output | 290 | 284 |
| Code edit | 558 | 560 |
| 128K context decode | 206 | 218 |
| 128K prompt read | 16.3 s | 15.3 s |
| Through the gateway, code task | 290-315 | 294-333 |

Context: 1M (1,048,576 tokens) starts with int8 KV; a 700K-token needle test found the hidden code (prompt read 164 s).

KV fp16 instead of int8 (lossless storage) measured 3-10% slower (code edit 512 vs 558, 128K 202 vs 206), so int8 stays.

Prefill: a 121K-token prompt reads in about 15-16 s. The same prompt from the conversation cache takes 2.2 s; a follow-up turn takes 0.8 s.

Reference points (different hardware or setup, not directly comparable):

- Upstream community run, RTX 5090 32 GB: 605 tok/s
- Strata without drafting, RTX 5080: 188 tok/s
- Basalt without drafting, RTX 5080: 182-185 tok/s

## Quality

Every build must pass:

- 768 exact-answer questions, 8 at a time, with 0 wrong answers
- Logprob and token parity checks against a reference
- For kernel changes: bit-for-bit identical results in the kernel parity tests (`hc_fused_parity`, `mid_chain_parity`)

This gate caught upstream bug #1279: CPU experts were strided at the wrong row width, which silently changed answers. It was fixed upstream in #1284.

## Changes on top of upstream Basalt

- Device-planned MoE tail on one card at width 512 (upstream PR #1293).
- `dec_moe_parity` test for Qwen4 shapes.
- 16-row batch windows for top-8 models.
- Hit-path width fix and out-of-bounds write fix in the token path (PR #1290).
- CPU expert dispatch row stride fix (#1279, fixed upstream in #1284).
- GDN mid-chain split tuned for 84 SMs: +2% without drafting, +1-2% with MTP.
- Fused hc read takes the down sums from L2 for windows of up to two tokens.
- Prefill fixes from upstream PRs #1208 and #1227.
- (Off by default, unsafe for now: under real agent traffic it crashed with "a prompt's loan is still out".) Long prompts are read in 8K-token parts between other chats' decode steps (`--exp q4_between=8192`). With 4 chats running and a 120K prompt arriving, the other chats pause at most 1.4 s instead of 15 s. Cost: the long prompt's first token arrives about 9 s later (15 s to 24 s).
- DFlash2 block-input tap, upstreamed as PR #1296. Measured gains for DFlash2: +34%, +142%, +20%.

## What we tried and rejected

| Idea | Result |
|---|---|
| DFlash2 as the live drafter | Single code 255 vs 290-315 with MTP; 8 chats 448 vs 494. Only wins single-chat thinking (360). |
| Speculative depth 10, 12, 16 | Draft length does not grow; no gain. |
| 256x8 fused router port | Bit-exact, but 1-5% slower. |
| L2 prefetch of the next hc read | Flat. |
| hc read pre-claim overlap | Bit-exact, 0% gain; the read is a dependency chain. |
| 16K prompt parts instead of 8K | Other chats pause 2.4 s; no faster. |
| 6 lanes instead of 8 | 8 wins: 494 vs 387. |

## How to run

Example config (host, port and model path are examples; change them for your machine):

```json
{
  "version": 2,
  "server": { "host": "127.0.0.1", "port": 8080 },
  "models": [
    {
      "alias": "qwen4-35b-a3b",
      "model": "Qwen4-35B-A3B-NVFP4.basalt",
      "kv": "int8",
      "max-context": 1048576
    }
  ],
  "engine": {
    "spec": 8,
    "drafter": "mtp",
    "resident-experts": true,
    "expert-cache": "auto",
    "ram-reserve-mib": 4096,
    "prompt-cache": 10
  }
}
```

```bash
basalt serve --config cfg.json
```

## Rollback and notes

- Patches live as separate commits on this branch on top of upstream main, so each can be dropped or upstreamed on its own. Our DFlash2 tap patch was dropped once upstream merged it (891bfb62).
- `--exp q4_between=8192` is off: it crashed under real agent traffic. Without it, other chats pause while a long prompt reads (about 15 s for 120K).
- All numbers come from one machine, measured on 4 Dec 2026. Nothing else is recorded here.
