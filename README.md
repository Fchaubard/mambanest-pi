<p align="center">
  <img src="assets/mambanest.png" alt="MambaNest: a nest of small snakes" width="560">
</p>

# mambanest-pi (v2 — Mac `pi` Harness + On-Device iOS App)

**MambaNest** is a recurrent **Mamba-2 Mixture-of-Models** coding and research assistant designed for Apple Silicon Macs (`MLX`) and iPhones (`Apple Metal`).

Instead of running one monolithic Transformer whose KV cache grows `O(N)` with sequence length, MambaNest activates **4 Mamba-2 bodies per token (`k = 4`)**:
- **1 shared `812M` (`800m`) v7 SFT+GRPO Mamba-2 seed** (`d = 2048`, 31 blocks) — live hot-swappable across all **10** T-shirt seed widths (`80k` through `4b`)
- **3 dynamically routed `81M` Mamba-2 domain experts** (`d = 1024`, 11 blocks, `59.5 MB` each) selected per turn from a bank of `193` specialized experts by `HybridMambaCentroidRouter` and fused in hidden space via `Aligned-Set-MLP-64` + `DualWidthGateMLP64`
- **`40m` decode-layout speculative drafter (`body_verify_m`)** + `int4` bodies / `int6` heads (`fp16` special chat/tool/tape rows `200019..200031`), sustaining **95–165+ tok/s** in **~4.8 GB unified RAM** on a 16 GB M5 MacBook (`200+ tok/s` on Mac Studio)
- **`O(1)` recurrent working state + `1,048,576`-token (`1M`) MemGPT archival tape** (`~4.3 MB` RAM per `1M` tokens, zero KV cache bloat)
- **Full tool grounding (`read`, `bash`, `edit`, `write`, `web_search`, `web_fetch`)** inside both the [pi](https://github.com/earendil-works/pi) terminal coding agent on macOS and the native SwiftUI + Metal **iOS app** (`ios/`)

---

## 1. Quick Start on Mac (`pi` Terminal Agent)

One command sets up a local `.venv-chat` (`mlx`, `numpy`, `tiktoken`, `safetensors`), installs `pi 1.6.1` locally into `.pi-local/` if needed (no `sudo`, nothing global), fetches the core startup weights + active routed experts from the [`weights-v2` GitHub Release](https://github.com/Fchaubard/mambanest-pi/releases/tag/weights-v2) into `~/.cache/mambanest`, and opens `pi`:

```bash
git clone https://github.com/Fchaubard/mambanest-pi && cd mambanest-pi && ./mambanest
```

To work inside any existing codebase so `pi`'s file and shell tools operate on that directory:

```bash
cd /path/to/your/project
/path/to/mambanest-pi/mambanest
```

To run a single non-interactive prompt from Terminal:

```bash
./mambanest -- --no-session -p "What is tanh(1.2) to 8 decimal places?"
```

To run in full-precision lossless `int6` body / `int8` head mode (~75–138 tok/s):

```bash
MAMBANEST_QUANT=int6 ./mambanest
```

### Live Slash Commands Inside `pi` (Zero Restart)

| Command | Description |
|---|---|
| `/status` or `/nest` | Active routed experts, combiner weights, decode `tok/s`, TTFT, unified RAM, and archival tape stats |
| `/seed_size <size>` | Live hot-swap across all 10 v7 GRPO seeds: `80k`, `400k`, `800k`, `4m`, `8m`, `40m`, `80m`, `400m`, `800m` (default), `4b` |
| `/k <1..16>` | Active bodies per token (`4` default = `800m` seed + 3 routed `81M` experts; `1` = seed alone) |
| `/reroute <mode>` | Router cadence (`turn` default, `once`, `2048`, `1024`, `512`) or `/route` to force immediate rerouting |
| `/tools on\|off` | Enable or disable tool calls (`read`, `bash`, `edit`, `write`, `web_search`, `web_fetch`) |
| `/tape on\|off` | Enable or disable the `1M`-token self-grep archival tape |
| `/temp`, `/minp`, `/rep`, `/max` | Live sampler tuning without losing recurrent state |

---

## 2. Quick Start on iOS (`ios/` — 100% On-Device SwiftUI + Apple Metal)

The `ios/` directory contains a standalone, zero-dependency Xcode project (`ios/MambaNest.xcodeproj`) that runs the MambaNest dual-width mixture **100% locally on the iPhone GPU via Apple Metal** (`~1.38 GB` flat unified RAM footprint on iPhone 15 Pro / 16 / 17, zero cloud or Mac server required), with a ChatGPT-style UI, emerald Mamba Snake branding, native Markdown + KaTeX/LaTeX math rendering, conversation drawer, live RAM & `tok/s` telemetry, and all 6 on-device `pi` tools.

### Two Ways to Run on Simulator or Physical iPhone

1. **Zero-Setup Over-the-Air First Launch (Fastest from `git clone`):**
   ```bash
   open ios/MambaNest.xcodeproj
   ```
   Select **iPhone 17 Pro** (Simulator) or your plugged-in iPhone and press **`Cmd + R`**. When `Resources/Models/` is empty, the app automatically streams the core `1.43 GB` `16 KB` VM-page-aligned `.mbn` Metal pack (`800m` seed + `81M` head + router/combiner + 8 routed `81M` experts) from GitHub Release `weights-v2` into `Application Support/MambaNest/Models/` (`isExcludedFromBackup = true`) with `MBNPACK1` integrity verification. Optional T-shirt seeds (`400m`, `80m`, `40m`, `8m`) download lazily on demand when selected via `/seed_size` or the top model pill.

2. **Pre-Bundled Offline `.app` Build (USB Physical iPhone Install):**
   ```bash
   cd ios
   ./scripts/fetch_ios_models.sh          # or --all to bundle all 5 T-shirt seeds (2.29 GB)
   ./run_on_iphone.sh                     # builds Release, signs, installs & launches on plugged-in iPhone
   ```
   *(If you already have the Mac `.safetensors` weights downloaded, `python3 ios/scripts/export_ios_models.py` can also build every `.mbn` Metal container locally from scratch.)*

See [`ios/README.md`](ios/README.md) for full details on the zero-copy `mmap` + `MTLDevice.makeBuffer(bytesNoCopy:)` `.mbn` format and Metal compute kernels.

---

## 3. How Weights & Routed Experts Are Delivered (`weights-v2`)

Model weights are **never committed into git** (`git clone` is ~6 MB). Instead, all Mac `.safetensors`/`.npz` and iOS `.mbn` assets are hosted on GitHub Releases under [`weights-v2`](https://github.com/Fchaubard/mambanest-pi/releases/tag/weights-v2) using deterministic flat asset names (`/` mapped to `__`):

- **Lazy On-Demand Expert Streaming (Mac):**
  - First run downloads only the core startup set (`pi-memgpt-4096` manifest, shared `81M` `int8` head, `HybridMambaCentroidRouter` + `HiddenCombiner`, `800m` v7 GRPO seed, and `40m` speculative drafter) using **12-stream parallel HTTP `Range` requests** into `~/.cache/mambanest/`, checking every file's byte size and **SHA-256** before atomic rename.
  - Whenever `HybridMambaCentroidRouter` picks a new `81M` expert (`59.5 MB`), `soma_bptt/chat/fetch.py` fetches and verifies just that expert on demand.
  - Pre-download everything for 100% offline flight/field use anytime with:
    ```bash
    ./mambanest fetch --all
    ```
  - Oversize weights exceeding GitHub's 2.0 GiB per-asset limit (such as `4b/body_int6.safetensors` at 3.0 GB) are transparently split into `<= 1.9 GB` `.part0`/`.part1` shards by `scripts/publish_weights_v2.sh` and automatically stitched + SHA-256 verified by `soma_bptt/chat/fetch.py`.
- **Self-Contained Offline Folder Mode:**
  - If a local `./weights/pi-memgpt-4096` directory is placed next to `./mambanest`, the launcher automatically sets `MAMBANEST_OFFLINE=1` and runs 100% from local disk with zero network calls.

---

## 4. Repository Structure

| Path | Description |
|---|---|
| `mambanest` / `setup_and_run.sh` | One-command macOS launchers (auto-bootstrap `.venv-chat`, local `pi 1.6.1`, and lazy weight cache) |
| `soma_bptt/` | Core MLX Mamba-2 fused kernels, `body_verify_m` decode-layout speculative verifier, 12-stream HTTP Range fetcher (`fetch.py`), and `pi` provider extension (`mambanest.ts`) |
| `pi_harness/` | Dual-width `800m + 3×81M` engine (`seed_upgrade_mlx.py`), `HybridMambaCentroidRouter` (`router_2048_mlx.py`), `HiddenCombinerMLX`, `1M`-token archival self-grep tape, OpenAI-compatible server (`server.py`), and grounded web tools (`web.ts`) |
| `ios/` | 100% On-Device SwiftUI + Apple Metal iPhone/iPad app (`MambaNest.xcodeproj`, zero-copy `.mbn` engine, OTA `MambaModelDownloader`, and all 6 on-device `pi` tools) |
| `scripts/` | Zero-copy hard-link release stager (`stage_weights_v2.py`), batched resumable GitHub Release uploader (`publish_weights_v2.sh`), and HTTP Range test server |
| `benchmarks/` | M5 golden greedy parity & 17-check E2E regression suite (`m5_test_and_bench_suite.py`) + real online chat traffic harness evaluator (`eval_real_chat/run_pi_real_traffic_eval.py` across WildChat-1M, MT-Bench, LMSYS Arena, AlpacaEval & OpenAI SimpleQA) |
| `tests/` | Fast CPU unit tests (`pytest tests`) |

---

## 5. Verification & Benchmarks

Run the fast unit tests (no GPU or weights required):

```bash
./.venv-chat/bin/python -m pytest tests
```

Run the M5 golden token-level greedy parity (`5/5` exact, `dNLL = 0.00000`) + live multi-turn E2E server suite:

```bash
./.venv-chat/bin/python benchmarks/m5_test_and_bench_suite.py \
  --verify-baseline benchmarks/m5_golden_baseline.json \
  --e2e
```

Run the real-world online chat traffic evaluator directly through the `pi` CLI (`--mode json` with all 6 tools active):

```bash
./.venv-chat/bin/python benchmarks/eval_real_chat/run_pi_real_traffic_eval.py --scale quick --out /tmp/real_chat_eval.json
```

---

## License

Apache 2.0 for both source code and model weights. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
