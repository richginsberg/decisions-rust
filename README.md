# decisions-rust-nvfp4

A Rust GPU container that serves **pplx-decider v1.2** (an NVFP4 quantization of Perplexity's Qwen3.5-27B decision model) 
on one Blackwell GPU, with the same HTTP contract, and the model's forward pass written as CUDA kernels called from
Rust instead of PyTorch, Triton and Python.

Why: the Python server spends its time launching ~1,500 small kernels per pass, padding mixed-length batches,
and re-tuning Triton kernels for minutes at every start. Here the launch overhead is a few milliseconds, passes
are packed without padding, the small kernels around each matrix multiply are fused (norm + residual + FP4
quantization, SiLU-gate + FP4 quantization, gated norm + FP8 quantization), and the image starts in seconds
with no JIT. The matrix multiplies themselves (62% of a long pass) run on the same cuBLASLt NVFP4 and FP8
tensor-core paths as before.

## Layout

| Path | What |
|---|---|
| `src/protocol.rs` | The joint prompt, tokenization and answers, token for token as pplx_decider's `protocol.py`, in both protocol versions (3: v1.2, 4: v1.3) |
| `src/locate.rs` | The `locate` question type on the CPU: request rules, the prompt and its token offsets, the span head's scoring, span clean-up (pplx_decider's `locate.py`) |
| `src/api.rs` | autojev's HTTP contract: routes, Bearer auth, request and response shape, error codes |
| `src/metrics.rs` | `/metrics`: the counters, gauges and histograms and their Prometheus rendering |
| `src/batcher.rs` | Continuous batching in front of the GPU thread |
| `src/model.rs` | What the server needs from a model; a CPU fake for the tests |
| `src/images.rs` | Image checks and the Qwen2-VL preprocessing (`smart_resize`, patches) |
| `src/weights.rs` | The checkpoint's safetensors: NVFP4 layouts, memory-mapped shards |
| `src/config.rs` | `config.json`, `decision_config.json`, `joint_config.json` |
| `src/cuda/blas.rs` | (feature `cuda`) cuBLASLt matmuls: NVFP4 block-scaled, FP8 row-scaled, bf16 |
| `src/cuda/device.rs` | Weights onto the device (FP4 scales re-tiled, gate/up merged, linear-attention projections to FP8), the workspace, the `Model` |
| `src/cuda/forward.rs` | The text backbone over packed sequences and the readout |
| `src/cuda/vision.rs` | The vision tower: patches to text-space embeddings |
| `src/cuda/locate.rs` | (feature `cuda`) The Locate adapter's weights and its forward pass: low-rank updates beside every matmul, isolated question blocks |
| `src/cuda/kernels.rs` | The fatbin and typed launchers for every kernel |
| `kernels/quant.cu` | NVFP4 / FP8 activation quantization fused with the RMSNorm, residual add and SiLU-gate that feed it |
| `kernels/attention.cu` | Non-causal attention on the tensor cores (bf16 `mma.sync`, online softmax), text and vision |
| `kernels/deltanet.cu` | The gated delta rule (chunked, fp32) and its gated RMSNorm |
| `kernels/layers.cu` | Head norms + multimodal rotary, the causal conv, gathers, LayerNorm, GELU, vision rotary and position embedding |
| `Dockerfile`, `scripts/start.sh`, `scripts/fetch_model.py` | The image: build with the CUDA toolkit, run on the CUDA runtime, fetch the checkpoint to the volume |
| `scripts/compare_servers.py` | Send the same decisions to the Python and Rust servers and compare their probabilities |
| `fixtures/encoder.json` | What the Python encoder produced for 156 requests (`scripts/make_encoder_fixture.py`) |
| `fixtures/locate.json` | What v1.3's own `locate.py` produced for 20 requests: rules, prompts, token offsets, 1,109 spans (`scripts/make_locate_fixture.py`) |
| `fixtures/encoder_v4.json` | What v1.3's own `protocol.py` produced for 162 requests, 353 sequences, with real images (`scripts/make_encoder_fixture_v4.py`) |

## Building and testing without a GPU

```bash
cargo test
```

Runs the encoder (prompt text), batcher, schema and route tests with the fake model. With a checkpoint directory
(at least `tokenizer.json` and `decision_config.json`) the token ids are checked against the Python encoder too:

```bash
DECISION_CHECKPOINT=/path/to/pplx-decider-v1.2-NVFP4 cargo test --test encoder
```

`DECISION_CHECKPOINT_V4` does the same for a version 4 checkpoint (pplx-decider v1.3).

The server also runs end to end with the fake model: `cargo run -- --fake`.

## Checkpoints and protocol versions

The server reads the protocol a checkpoint declares in `joint_config.json` and encodes requests accordingly; the
model, kernels and HTTP contract are the same for both. Anything else is refused at startup.

| Checkpoint | Protocol | A request becomes |
|---|---|---|
| pplx-decider v1.2 | 3, `joint-question-inline-readout-v1` | one sequence: the state and every numbered question |
| pplx-decider v1.3 | 4, `joint-chunked-readout-v1` (`separate` layout) | one sequence per question: the context, `<|fim_middle|>`, that question |

Under version 4 every answer is independent of the request's other questions, and a request of Q questions
runs its state Q times, so many-question requests over long states cost more than under version 3. Not
implemented from v1.3: the `isolated` layout for decision questions. Switch checkpoints with `DECISION_MODEL_ID`
and `DECISION_MODEL_REVISION`; the tuned-algorithm cache is per checkpoint directory.

## Batch invariance

By default a request's probabilities can depend on the other requests in flight. The batcher packs waiting
sequences into one pass, the pass's row count selects each matmul's cuBLASLt algorithm (tuned per row bucket), and
different algorithms sum in different orders. That is noise in the last bits, but every layer re-quantizes its
activations to 4 bits, so it can flip a rounding step and grow: most decisions move by about 0.01, a few
sensitive ones by 0.1 or more. Sent alone, a request always lands in the same bucket and repeats exactly.
Everything else in a pass is computed per sequence and does not see its neighbors.

`DECISION_BATCH_INVARIANT=1` pins one algorithm per layer shape for every pass size (the heuristic's choice at
1024 rows) and turns off per-bucket tuning, which costs the few percent tuning gained. Whether that makes results
identical is checked at startup on the GPU itself: one sequence runs alone and inside seven other packings (before
and after other sequences, in several buckets) and its probabilities are compared bit for bit. If they are not
identical, the server logs it and serves one sequence per pass instead, which is invariant by construction but
batches nothing. Without the setting the same check runs and logs how far results move, so the startup log
always says which behavior a Pod has. `DECISION_MAX_BATCH_ROWS=1` forces the one-sequence behavior directly.

## Metrics

`GET /metrics` returns Prometheus text (format 0.0.4). It needs the same Bearer key as the decision routes:
without a valid `Authorization: Bearer <AUTOJEV_API_KEY>` it answers 401 and discloses nothing. A scrape config
sets `authorization: {credentials: <key>}`.

The page mirrors vLLM's where a line item applies, with vLLM's names, types and labels (`model_name`, and
`engine="0"`, since there is one engine), so dashboards and autoscalers written for vLLM read this server.
Counters reset when the process restarts.

**Carried over from vLLM**

| Metric | Type | What it counts here |
|---|---|---|
| `vllm:num_requests_running` | gauge | Requests with at least one sequence run or running, not yet answered |
| `vllm:num_requests_waiting` | gauge | Requests admitted and waiting for their first forward pass |
| `vllm:prompt_tokens_total` | counter | Tokens of the sequences run through the model (text, template and image positions) |
| `vllm:request_success_total{finished_reason}` | counter | Finished requests: `stop` answered, `abort` the client went away first, `error` a forward pass failed with a server error |
| `vllm:admission_rejections_total{reason}` | counter | Requests refused because the queue was full (HTTP 529); `reason="max_num_queued_tokens"` |
| `vllm:request_prompt_tokens` | histogram | Tokens per answered request, over all its sequences |
| `vllm:e2e_request_latency_seconds` | histogram | Admission to answer, per answered request |
| `vllm:request_queue_time_seconds` | histogram | Admission to the request's first forward pass |
| `vllm:request_inference_time_seconds` | histogram | First forward pass to answer (a request's sequences can span several passes) |
| `http_requests_total{handler,method,status}` | counter | Responses by route, method and status class (`2xx`, `4xx`, `5xx`); unknown paths are `handler="none"` |
| `http_request_duration_seconds{handler}` | histogram | Response time by route, including parsing and tokenization |
| `process_start_time_seconds` | gauge | When the process started |

Differences to know about. The latency histograms keep every bucket boundary vLLM emits (0.3 s to 7680 s) and add
finer ones below 0.3 s, since a decision takes 20 to 500 ms and would otherwise fall in one bucket; the HTTP
duration histogram likewise adds boundaries around the instrumentator's 0.1, 0.5 and 1. A request is counted
`error` only for a server error (5xx): one refused for what it asked (4xx) is in `decision:request_failures_total`
and `http_requests_total` instead. The two `http_*` items follow prometheus-fastapi-instrumentator's defaults as
vLLM's server exposes them; the `vllm:*` items were checked against vLLM's source.

Not carried over, because nothing here corresponds: output tokens and everything timed per token
(`generation_tokens`, `time_to_first_token`, `inter_token_latency`, `request_decode_time`, `request_prefill_time`,
which would equal the inference time), sampling parameters (`request_params_*`, `request_max_num_generation_tokens`),
the KV and prefix caches, preemptions, LoRA, speculative decoding and the engine sleep state.

**This server's own** (prefix `decision:`, label `model_name`)

| Metric | Type | How it works |
|---|---|---|
| `decision:questions_total{type}` | counter | Questions in answered requests, by type: `choice`, `score`, `noul`, `locate`. Counted when the response is sent |
| `decision:sequences_total{kind}` | counter | Token sequences that completed a forward pass. `kind` is `decision` or `locate`. Under protocol 4 a decision question is one sequence; under protocol 3 a request is one; a request's locate questions share one |
| `decision:passes_total{kind}` | counter | Forward passes that completed. One pass batches several decision sequences, or runs one locate sequence |
| `decision:pass_failures_total{kind}` | counter | Forward passes that returned an error. A failed multi-sequence pass is retried one sequence at a time, and each retry counts as its own pass |
| `decision:pass_tokens{kind}` | histogram | Tokens in a pass: the sum of its sequences, before padding to the row bucket |
| `decision:pass_sequences{kind}` | histogram | Sequences batched into a pass. Its average is the batching the server is getting |
| `decision:pass_duration_seconds{kind}` | histogram | Wall time of a pass on the GPU thread, upload to results |
| `decision:request_failures_total{status}` | counter | Responses with an error on `/v1/decisions` and `/v1/systemone`, by exact status: 401, 413, 422, 500, 503, 529. A status appears once it has occurred |
| `decision:request_images_total` | counter | Images in answered requests |
| `decision:locate_spans_total` | counter | Spans returned for locate questions |
| `decision:queued_tokens` | gauge | The batcher's backpressure estimate: tokens of requests admitted and not yet answered. Admission refuses new requests when this would exceed what the server clears in `DECISION_MAX_QUEUE_SECONDS` |
| `decision:throughput_tokens_per_second` | gauge | Moving average of tokens per second over recent passes longer than 50 ms (0 until there is one). The rate admission uses |
| `decision:info{...}` | gauge | Always 1; its labels are the serving configuration: `version`, `protocol_version`, `locate`, `max_batch_tokens`, `max_batch_rows` (1 when batch invariance fell back to single sequences), `low_memory` |

Useful queries: queue pressure is `vllm:num_requests_waiting` and `decision:queued_tokens`; throughput is
`rate(vllm:prompt_tokens_total[1m])`; batching is `rate(decision:sequences_total[5m]) / rate(decision:passes_total[5m])`;
p95 latency is `histogram_quantile(0.95, rate(vllm:e2e_request_latency_seconds_bucket[5m]))`.

## Locate questions

A version 4 checkpoint with a `locate-span/` folder (pplx-decider v1.3) also answers `"locate"` questions:
`{"type": "locate", "instructions": "Person names"}` returns the spans of the state that match the label (the
instructions, or the question's key without them):

```json
{"type": "locate", "spans": [{"start": 53, "end": 61, "text": "Jane Doe", "score": 0.93}]}
```

`start` and `end` are character offsets into `state` (Unicode code points, end exclusive), spans are sorted by
position, and a span is kept when its probability reaches the adapter's cutoff (0.5). The rules are
pplx_decider's: a text state, no images, at most 128 questions in the request, text or null instructions.
Locate and decision questions mix in one request; answers come back in the request's order.

How it runs: every locate question of a request shares one sequence (the context, then a block per question,
split in halves only over the length limit), in a pass of its own with the adapter on. The adapter is a rank-64
update on every linear layer of the language model, applied in bf16 beside each quantized matmul, plus a trained
embedding for the `<|locate|>` marker; question blocks are isolated from each other in attention and in the
delta rule's state. A locate pass runs eagerly, one sequence at a time, with about twenty extra small
matmuls per layer, so it costs more than a decision pass of its length (not yet measured). The adapter takes about 1 GB of GPU memory and loads at startup after the model; if it fails to
load or its startup check fails, the server logs why and serves decisions without it. `DECISION_LOCATE=0` leaves
it out; low memory mode and version 3 checkpoints never load it, and locate questions then get a 422.

Two differences from the reference: the base model is the NVFP4 quantization of the one the adapter was trained
on (the reference runs Locate only on its full-precision path), so scores near the cutoff can fall either side;
and the file hashes the adapter records for its base are not enforced, since quantization changes `config.json`.
`scripts/compare_servers.py --locate` compares the two servers' spans.

## Building with the GPU

Needs a CUDA 13.1+ toolkit (`nvcc`, for the kernels; the `cudarc` bindings are pinned to 13.4) and a Blackwell GPU
with a CUDA 13 driver at runtime:

```bash
NVCC=/usr/local/cuda/bin/nvcc cargo build --release --features cuda
```

`DECISION_CUDA_ARCHS` picks the cubins (default `100,120`; `120` alone halves the kernel build for a 5090).
The toolkit is only needed at build time: the binary loads the driver, cuBLASLt and the embedded fatbin at startup.

## Deploying on RunPod

```bash
docker build -t decision-rust .            # DECISION_CUDA_ARCHS=120 as --build-arg for a 5090-only image
docker push <registry>/decision-rust
```

Start a Pod on an RTX 5090 (or any Blackwell GPU) with a network volume at `/workspace`, HTTP port 8000 exposed,
and the same environment as the Python server: `AUTOJEV_API_KEY` (required), optionally `DECISION_MODEL_ID` /
`DECISION_MODEL_REVISION`, `DECISION_MAX_BATCH_TOKENS` and the other limits below. The first start downloads the
checkpoint (~25 GB) to the volume; later starts load it in about a minute. Clients keep their URL scheme: the
routes, auth and response shape are the Python server's.

To check the port against the Python server before switching clients:

```bash
python3 scripts/compare_servers.py https://<python-pod>:8000 https://<rust-pod>:8000 --key $AUTOJEV_API_KEY
```

## Environment

The Pod's settings carry over: `AUTOJEV_API_KEY` (required),
`AUTOJEV_CHECKPOINT`, `DECISION_MAX_LENGTH` (32768), `DECISION_MAX_BATCH_TOKENS` (16384),
`DECISION_MAX_BATCH_ROWS` (64), `DECISION_MAX_QUEUE_SECONDS` (30), `DECISION_MODEL_NAME`, `PORT` (8000).
`DECISION_PACKED` (1) packs a pass's sequences end to end instead of padding them.
`DECISION_AUTOTUNE` (1): during the warm-up passes at load (every row bucket to 4096 tokens), time cuBLASLt's
candidate algorithms for each matmul shape of 512 rows or more and keep the fastest; shapes first met on a live
request take the heuristic's first choice (0 does so always).
`DECISION_GRAPHS` (1): replay a captured CUDA graph of the text layers for requests without images in the
buckets warmed at load (to 4096 tokens), instead of some 700 kernel launches; 0 launches eagerly.
`DECISION_PREFETCH_THREADS` (8): readers that pull each weight shard into the page cache in parallel while it
loads, for cold volumes; 0 disables.
`DECISION_TUNING_CACHE` (`<checkpoint>/.decision-tuning`): where the tuned cuBLASLt algorithms are kept between
runs, per GPU and cuBLASLt version, so only the first start on a volume pays the tuning; empty disables.
`DECISION_BATCH_INVARIANT` (0): with 1, a sequence's result does not depend on what else shares its forward pass
(see "Batch invariance" below).
`DECISION_LOCATE` (1): load the checkpoint's `locate-span/` adapter and answer `locate` questions; 0 leaves it out.
`DECISION_PROFILE` (0): with 1, every pass stage is timed (a stream sync after each) and reported in the
`server-timing` response header and the log; for profiling only, since the syncs slow passes down.

## Status

Phase 1 (no GPU): protocol, API, batcher, weights loader, image preprocessing: done and tested.

Phase 2: the kernels, the forward pass (text and vision) and the Docker image: done and verified on an RTX 5090
(2026-10-31) against the Python server on the same checkpoint: 316 labeled decisions all agree, accuracy 96.5% on
both; `scripts/compare_servers.py` sees probabilities within 0.07 (0.02 on average), where app.py accepts 0.2.
On consumer Blackwell cuBLASLt has no rowwise FP8 scaling, so the FP8 projections run with scalar scales and a
rescale kernel (`scale_rows_cols`).

Phase 3 (2026-11-01): server-side medians on the 5090, proxy excluded, against the Python server on the same
checkpoint: a 3,400-token pass 266 ms vs about 540; 1,000 tokens 79 vs 143; 150 tokens 30 vs 40; many-question
medium requests about 2x. 315 of 316 labeled decisions agree (the one is a 0.50 vs 0.52 coin flip), accuracy
96.2% vs 96.5%. Done: cuBLASLt plans cached per row bucket and their algorithms tuned at load; the delta rule on
the tensor cores in fla's three-kernel structure (it was 73% of a long pass on CUDA cores); attention with
cp.async double buffering and ldmatrix; the FP8 rescale fused into its consumers; warm-up passes at load;
CUDA graphs of the text layers per bucket. Short passes 22 ms at 135 tokens with the layers replayed as a CUDA
graph. Startup is 46 s from a warm volume and about 86 s from a cold one. Where a long pass goes now: NVFP4
matmuls 37%, FP8 matmuls 22%, both near the GPU's peak; the delta rule 15%; attention 10%; elementwise kernels
16%. Not done: the last layer computing every token rather than only the marker rows (about 1%).

Since then (2026-11): protocol version 4 for pplx-decider v1.3, the `locate` question type with its adapter, and
the batch-invariant mode. Their CPU sides are checked against the v1.3 reference code; none of the three has run
on a GPU yet. Locate and batch invariance each run a check at startup and log its result.
