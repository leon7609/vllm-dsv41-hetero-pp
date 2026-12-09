# Same quality, 2–3× the speed and load: running DeepSeek-V4.1-Flash in production on five GPUs

Over the last 80 days we worked on one constraint for our DeepSeek-V4.1-Flash server: keep output quality unchanged while making the same five GPUs faster and able to hold more concurrent users.

Our September launch build against the final build, on the same five GPUs and the same benchmark script:

- First token on a 1M-token prompt: 311 s → 104 s, **3.0×**
- Prefill on a 128K-token prompt: 5,064 → 10,714 tok/s, **2.1×**
- Aggregate decode with 4 users: 167 → 375 tok/s, **2.2×**
- Aggregate decode at full load: about 214 tok/s on 6 seats in September → about 560 tok/s on 8 seats now, **2.6×** (the latter measured in production)
- Single-user decode on code: 90–107 → about 143 tok/s (about 120 on prose)

Quality held up. GPQA Diamond came in at 93.4 against NVIDIA's 92.8 reference, and needle retrieval from 100K to 900K tokens scored 31 of 32.

In production it now handles 25B input tokens a week (97.8% served from prefix cache) and 130M output tokens; its busiest day so far served 30,512 requests. We shipped 30 production releases in 46 days.

Below is what we changed, grouped by where the time went.

## 1. The machine

The box has one RTX PRO 6000 (Blackwell, 96 GB) and four CMP 170HX cards. The CMP 170HX uses GA100 silicon, the same die as the A100. After the community ga100vfi hard unlock, it effectively becomes an A100-plus with 80 GB and 110–124 healthy SMs on each die (the A100 ships with 108 enabled). Right now we only use 64 GB and 70 SMs on each card.

Two GPU generations share one pipeline. There is no NVLink and no P2P between the cards, just PCIe at about 1.6 GB/s. NVIDIA's profilers don't run on the CMPs either, so we timed everything with our own timestamps in code.

The model has 40 layers plus 3 DSpark speculative draft layers. We split it by memory across five stages (12 / 8 / 7 / 7 / 6 layers): the RTX PRO 6000 holds the first 12 layers along with the embeddings, vision tower, and Engram, while the last CMP also runs the draft layers and the sampler. The 189 GB Engram tables don't fit in RAM, so they live on NVMe and get read on demand. Context is 1M-token with vision on, running on our own five-stage pipeline customization of vLLM 0.34.

## 2. What the real load looks like

A benchmark only asks one user to be fast. Our real load is 8 agent sessions running at once: the average request carries 186K input tokens and produces only about 1,000 output tokens, and every so often a cold document of several hundred thousand to a million tokens lands in the queue. Under that load, one long document cannot stall the other seven users while it prefills, and repeated turns in a conversation cannot keep recomputing tokens we already processed.

On its busiest day so far (Friday, December 4) it served 30,512 requests, averaging 186K input tokens and 1,023 output tokens each.

## 3. Where the time goes

Every request goes through the same path: queue and admission, prefix-cache lookup, prefill for whatever missed the cache, and then decode step by step. Because every step crosses all five cards, time ends up in six places:

1. Cards waiting on each other
2. One user blocking everyone else
3. Slow kernels on the CMPs
4. Prefill of long prompts
5. Recomputing what was already computed, and running out of memory
6. Each decode step

The rest of this writeup walks through those six areas in order.

## 4. Between the cards

At the September launch, inter-card communication took about 30% of every 128K prefill chunk.

Stage-to-stage transfers originally went through NCCL, which uses GPU compute cores to move data and competes with the actual compute. Moving them to the GPU copy engines sped up prefill by 13–14%. Decode had a worse version of the same issue: every stage kept an NCCL sampling relay kernel resident until the last stage finished sampling, slowing neighboring forward passes by 21–23%. We replaced it with a shared-memory ring ordered by stream memory operations, cutting out both Python threads and NCCL. Decode step time at 4 and 6 concurrent users dropped from 52.2 / 72.4 ms to 40.9 / 55.8 ms (−22% / −23%).

Removing NCCL caused an unexpected regression: single-user decode got 12% slower. NCCL's busy-waiting had been holding the CMP clocks up; without it they dropped to 1,206 MHz when idle. Locking a 1,440 MHz clock floor fixed it. After that, overlapping the next chunk's copy with the current chunk's compute shaved another 19 / 21 / 13% off 32K / 128K / 1M prefill.

## 5. Keeping one user from blocking everyone

A pipeline runs first-in, first-out, so a cold 700K-token document used to stall everyone else behind it.

We brought over an approach we had already proven on GLM-5.3: between the layers of a long prefill, we slot in a decode micro-batch for every waiting user. On a replay of a real hour of traffic, stall time dropped by about 40% right away.

Reading the code turned up a hidden wait: during long prefills, a decode batch could sit idle for up to 300 ms, and 43% of batches waited the full 300 ms. Turning that wait off took no new code. Pairing it with shortest-first admission and a guaranteed slot for the head of the queue cut p99 time to first token for regular requests from 93 s to 13 s, and brought p90 for agent turns arriving during a long prefill down from 137 s to 17 s.

Add a larger KV pool, faster kernels, a cap on chunk size for very long prefills, and opening capacity to 8 seats, and hourly stall time on the replay went from 3,177 s to 737 s (−77%).

## 6. Getting more out of the GA100s

We switched the CMPs to the community humming kernels, using W4A8 for MoE and W8A16 for dense layers, for 1.52× and 1.15–1.31× speedups at the kernel level.

Even then, MoE on the CMPs was only using half of its memory bandwidth. Unpacking 4-bit weights into integers took about 20 integer instructions per 8 weights, saturating the ALUs while pure data movement could reach 1,681 GB/s. We retuned the tiles and rewrote the core unpack step to save two byte-permute instructions, then checked all 2^32 possible inputs bit for bit to verify identical output. Per-user decode on the replay improved by about 8%.

Attention decode now picks its launch configuration by query row count, giving 1.2–1.6× at the kernel level. In the final rounds we also replaced a naive mHC pre-GEMM kernel on the CMPs that reached only 201 GB/s and burned 16.7 ms per chunk; moving it to Triton TF32 tensor cores made it 5× faster. Switching wo_a to W8A16 on both card types freed a few hundred MB on each card for the KV cache.

## 7. Long-prompt prefill

For sparse attention, having the indexer process two query rows per thread block stayed bit-exact and made 1M prefill about 5% faster.

A bigger gain came from the compressed-KV gather on the CMPs, which used to dequantize the whole segment for every chunk. Making it row-parallel (bit-exact) and adding a per-chunk pre-filter before top-k pushed 900K cold prefill from 5,221 to 7,331 tok/s (+40%). When an 896K-token cold request ran alongside 7 decoding users, its first token arrived 27% sooner while their decode ran 22% faster.

Later we moved the prefill indexer to INT8 and switched Engram lookups to host-side hashing, no sync, and asynchronous copies, taking 1M cold prefill from 119.6 s down to 93.2 s. On the same benchmark script, first-token latency ended up going from 25.5 s to 12.1 s on 128K and from 311 s to 104 s on 1M.

## 8. Caching and memory capacity

First came the client side. Claude Code changes a billing header and appends a total_tokens message every turn, so the prefix cache hit only 1% of the time. Stripping the header and rendering that message in place raised the hit rate to 94.5–97.4%.

To catch blocks evicted from GPU memory, we added a second cache tier in host RAM and loaded blocks back on a hit. The first version actually lost time: reload copies competed with prefill for the same PCIe link, and with a hybrid KV layout a hit needed every group present, leaving coverage at only a quarter. We fixed both root causes before shipping it, and cold-computed tokens then dropped by another ~12%. Later we added lookups that stitch GPU and RAM blocks together.

The third tier handled the "window tail" of sliding-window layers, which used to be recomputed after every hit. We first tried replaying exactly 2,816 tokens after a hit; it was correct, but under our agent load it tripled prefill volume, so we dropped it. Instead we store the window tails of layers 0–20 in the prefix cache and load them back on a hit. On the first day in production, time to first token improved by 24–38% across context-length buckets.

Tokenization was another big slice of overhead: in long conversations, 93–94% of preprocessing time went into tokenizing the prompt. Splitting at special tokens and only tokenizing the new segment each turn cut 300K tokens from 361 ms to 17 ms.

On capacity, unified sliding-window pages, a per-card KV budget, an allocator cap, and splitting large temporaries grew the KV pool from 4.21M tokens in September to 5.72M (+36%), with the RAM tier sitting behind it. Today 97.8% of input tokens are served from the prefix cache, and an agent's next turn gets its first token in 0.7–0.8 s instead of 1.4–1.7 s.

## 9. Faster decode steps

Switching DSpark speculative decoding to probabilistic draft sampling raised accepted tokens per step from 3.17 to 3.63, about 3.72 today. Porting the engine to a newer upstream (the vLLM 0.34 branch point) gave +15.7% on pure decode.

The model is designed so that from layer 20 on, each chunk only needs its last 128 rows. Implementing that decoder-side trimming across the five-stage pipeline added +6.8% to per-user decode. In the last two rounds we fused draft sampling into one kernel and added fused kernels and pinned staging on the sampling path; together with the mHC and W8A16 work above, paired decode improved by 6.1% and 5% in those two rounds, and end-to-end p99 dropped 20.6%.

Overall, single-user decode went from 90–107 tok/s to about 143 tok/s, and aggregate decode with 4 users went from 167 to 375 tok/s.

## 10. Three problems that only showed up in production

Four and a half hours after one release went live, full-load step time crept from 54 ms to 66 ms. The replay never showed it, and turning on timing probes made it vanish. The cause was the host running ahead of the GPU: cross-stage waits queued early were blocking unrelated work in the default 8 hardware queues. One environment variable, CUDA_DEVICE_MAX_CONNECTIONS=32, fixed it and brought step time from 55.6 to 48.2 ms. Since then our replays keep each request's own temperature, because a greedy replay can't reproduce this kind of slowdown.

The same input run twice gave 99,955 positions with none of them bit-identical. The root cause was a kernel on the Blackwell card writing partial sums with unordered BF16 atomic adds. Moving to ordered accumulation made prefill bit-for-bit reproducible.

Twice the GPU ran out of memory, once short by just 20 MB while nvidia-smi still showed 1 GB free. We added an allocator cap and split the indexer's several-hundred-MB temporaries into 64 MB and 16 MB pieces released as soon as they're used. Our pass criterion also changed from checking free memory to requiring zero allocator retries.

## 11. How we judged and shipped

We judged releases against real traffic rather than custom benchmarks. On the same night and the same machine, we replayed a recorded hour of production traffic (2,258 requests) against both the candidate and the live build, checking an overall balanced metric with guard rails per context-length bucket. Every major release also ran a 7-part quality suite (GPQA, IFBench, tool calling, multimodal, long-context retrieval, cache consistency, among others) with pass lines fixed in advance.

Day and night had separate jobs. Days were for writing code, refactoring, and running CPU tests while production kept serving; nights were for a GPU window to stop production, deploy the candidate, replay, promote if it passed, and have the service back before 9 am. Every release came with a rollback chain, letting us ship 30 production releases in 46 days.

After 116 commits and about 140 feature switches, patches started interfering with each other. We stopped and refactored everything into one codebase with 4 runtime knobs, proving with event-by-event CPU comparison that behavior was unchanged. The following week we shipped 3 production releases.

Most of the work was done by AI agents: Claude ran the project, verified results, and shipped releases; Codex did reviews and audits; Gemini led the final optimization rounds. The humans set direction, granted GPU windows, and signed off on promotions.

## 12. What didn't work

A few ideas didn't hold up once we measured them:

- Nesting decode two levels deep: per-user decode fell 55% at 4 and 6 users.
- Tencent's DFly2 draft model: 2.44 accepted tokens per step versus 3.67 for DSpark.
- Exact replay after a cache hit: correct, but it tripled prefill.
- Variable-length DSpark verification: at most +0.3%.
- Reserving 256 GPU blocks for decode: decode got 2.5% slower.

## Closing

Everything above runs on 70 SMs per CMP, out of 110 to 124 on each die. Once you see where the time is going, five GPUs are enough to carry a production LLM service, and the cards still have a lot left to give.
