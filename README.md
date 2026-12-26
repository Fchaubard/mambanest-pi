<p align="center">
  <img src="assets/mambanest.png" alt="MambaNest: a nest of small snakes" width="560">
</p>

# MambaNest `pi` Harness (v2 - Whole-Nest v10r2 Mac Release + On-Device iOS App)

**MambaNest** is a recurrent **Mamba-2 Mixture-of-Models** coding and research assistant built for Apple Silicon Macs (`MLX`) and iPhones (`Apple Metal`).

Instead of running one monolithic Transformer whose KV cache grows `O(N)` with sequence length, MambaNest activates **4 Mamba-2 bodies per token (`k = 4`)**:
- **1 shared `812M` (`800m`) v10r2 SFT+GRPO Mamba-2 seed** (`d = 2048`, 31 blocks) - live hot-swappable across all **10** T-shirt seed widths (`80k`, `400k`, `800k`, `4m`, `8m`, `40m`, `80m`, `400m`, `800m`, `4b`).
- **3 dynamically routed `81M` Mamba-2 domain experts** (`d = 1024`, 11 blocks) selected per turn from an offline bank of **`768` post-trained `81M` experts** by `HybridMambaCentroidRouter` and fused in hidden space with `Aligned-Set-MLP-64` and `DualWidthGateMLP64`.
- **Lossless speculative decoding (`body_verify_m`)** using the bundled `40m` / `80m` GRPO draft seed with `int4` bodies and `int6`/`int8` heads (`fp16` special chat/tool/tape rows `200019..200031`), sustaining **`205-218 tok/s`** in **`4.8-5.3 GB` unified RAM** on Mac Studio (`99-147 tok/s` on a 16 GB Apple M5 MacBook).
- **Fixed-size `O(1)` recurrent working state + `1,048,576`-token (`1M`) MemGPT archival tape** (`<|grep|>`, ~4.3 MB RAM per `1M` tokens, zero `O(N)` KV cache growth).
- **Full tool grounding (`read`, `bash`, `edit`, `write`, `web_search`, `web_fetch`)** inside the [pi](https://github.com/earendil-works/pi) terminal coding agent on macOS and the native SwiftUI + Metal **iOS app** (`ios/`).

---

## 1. Run the Self-Contained Offline Mac Bundle (`MambaNest-Mac-Prof.zip`)

The `MambaNest-Mac-Prof.zip` bundle is 100% self-contained (`MAMBANEST_OFFLINE=1`). It includes standalone Python 3.12, offline MLX wheels, Node.js, `pi 1.6.1`, `ripgrep`, `fd`, all **10** T-shirt GRPO seeds (`80k` through `4b`), all **`768`** post-trained `81M` experts, and the refitted router, combiner, and dual-width gate. No sudo, global packages, API keys, or cloud downloads are required.

### Setup on Any Apple Silicon Mac (macOS 14+, arm64)

1. Extract `MambaNest-Mac-Prof.zip` (either double-click in Finder or extract in Terminal with `ditto`):
   ```bash
   ditto -x -k ~/Downloads/MambaNest-Mac-Prof.zip ~/Downloads/
   ```
2. Enter the extracted folder and run the single setup and launch script:
   ```bash
   cd ~/Downloads/MambaNest-Mac-Prof
   ./setup_and_run.sh
   ```
   On first launch (~3 seconds), `setup_and_run.sh` clears macOS Gatekeeper quarantine flags, creates a local `.venv-chat` from the bundled offline wheels, starts the local MLX MambaNest server on `127.0.0.1`, and opens the interactive `pi` terminal harness in `./workspace`.

### Run Inside an Existing Codebase or Run a Single Prompt

To run `pi` directly on any local project folder so `read`, `bash`, `edit`, and `write` operate on that project:

```bash
cd /path/to/your/project
~/Downloads/MambaNest-Mac-Prof/setup_and_run.sh
```

To run a single non-interactive prompt from Terminal:

```bash
./setup_and_run.sh -- --no-session -p "What is tanh(5) to 8 decimal places?"
```

To run in `int6` body / `int8` head precision mode instead of default `int4` speculative mode:

```bash
MAMBANEST_QUANT=int6 ./setup_and_run.sh
```

---

## 2. Live Slash Commands Inside `pi` (Zero Restart)

| Command | Description |
|---|---|
| `/status` or `/nest` | Show active routed experts, combiner weights, decode `tok/s`, TTFT, unified RAM, and archival tape stats |
| `/seed_size <size>` | Live hot-swap across all 10 bundled GRPO seeds: `80k`, `400k`, `800k`, `4m`, `8m`, `40m`, `80m`, `400m`, `800m` (default), `4b` |
| `/k <1..16>` | Active bodies per token (`4` default = active seed + 3 routed `81M` experts; `1` = seed alone) |
| `/reroute <mode>` | Router cadence (`turn` default, `once`, `2048`, `1024`, `512`) or `/route` to reroute immediately |
| `/tools on\|off` | Enable or disable tool calls (`read`, `bash`, `edit`, `write`, `web_search`, `web_fetch`) |
| `/tape on\|off` | Enable or disable the `1,048,576`-token (`1M`) self-grep archival tape |
| `/temp`, `/minp`, `/rep`, `/max` | Adjust sampler parameters live without resetting recurrent state |

---

## 3. Whole-Nest v10r2 Architecture & Benchmarks

### Mixture Configuration

- **Expert Bank (`weights/pi-wholenest-v10/`)**: `768` disjointly pretrained and v10r2 post-trained `81M` Mamba-2 experts (`d = 1024`, 11 blocks) plus shared frozen `200,064`-vocab `int8` decode head (`fp16` rows `200019..200031`).
- **Router**: `HybridMambaCentroidRouter` (`769`-way Mamba-2 trunk + blended warm/post-train TF-IDF and hidden-state centroids). Selects top `k - 1 = 3` experts per turn with zero full-bank forward pass.
- **Combiner**: `Aligned-Set-MLP-64` (`dim = 1024`, `width = 64`, Plato's Key affine hidden-space alignment across `769` bodies; `-0.771` nats validation NLL gain over uncalibrated init).
- **Dual-Width Gate**: `DualWidthGateMLP64` (`12`-feature entropy/margin MLP-64 mixing the active `d_seed` head with the fused `1024`-d `81M` expert head; `-0.047` nats over static mixing).

### Held-Out Evaluation & Apple Silicon Performance (`k = 4`, `AA-dev` = `1,293,218` tokens, `TARGET-dev` = `3,521,191` tokens)

| Configuration (`k = 4` unless noted) | `AA-dev` Index-Weighted NLL | `AA-dev` Token PPL | `TARGET-dev` Token PPL | Stage-3 GRPO `pass@1` | Mac Studio Decode (`int4` Spec) | Peak Unified RAM |
|---|---:|---:|---:|---:|---:|---:|
| `80m` Stage-1 Pretrain (`k = 1`) | `3.78485` | `8.5883` | `10.6790` | `29.69%` | - | - |
| **`80m` v10r2 + 3 x `81M` (`k = 4`)** | **`3.25632`** | **`7.8445`** | **`8.8306`** | **`40.62%`** | **`412.9 tok/s`** | **`0.49 GB`** |
| `400m` Stage-1 Pretrain (`k = 1`) | `3.39028` | `5.4139` | `6.3287` | `20.31%` | - | - |
| **`400m` v10r2 + 3 x `81M` (`k = 4`)** | **`2.98294`** | **`5.5492`** | **`6.3690`** | **`44.53%`** | **`245+ tok/s`** | **`3.4 GB`** |
| `800m` Stage-1 Pretrain (`k = 1`) | `3.29571` | `4.8997` | `5.6398` | `24.22%` | - | - |
| **`800m` v10r2 + 3 x `81M` (`k = 4`, default)** | **`2.77847`** | **`5.0296`** | **`5.7017`** | **`46.88%`** | **`205-218 tok/s`** | **`4.8-5.3 GB`** |
| `4b` Stage-1 Pretrain (`k = 1`) | `2.79609` | `4.1718` | `4.6668` | `33.59%` | - | - |
| **`4b` v10r2 + 3 x `81M` (`k = 4`, `/seed_size 4b`)** | **`2.39533`** | **`4.1648`** | **`4.6818`** | **`55.47%`** | **`86.2-100.3 tok/s`** | **`3.2-5.8 GB`** |

### `1,048,576`-Token (`1M`) Needle-in-a-Haystack & Live `pi 1.6.1` Suites (`800m` + 3 x `81M`, `k = 4`)

- **`1,048,576`-Token (`1M`) Needle-in-a-Haystack (`11` lengths `1K..1M` x `7` depths `0%..100%`, `385` trials)**:
  - Raw Mamba-2 recurrent state without archival tape (pre-harness): `63.3%` overall (`42.4%` across `16K..1M`).
  - MambaNest `pi` harness with MemGPT `<|grep|>` archival tape (post-harness): **`100.0%` (`385 / 385`)** across every length up to `1,048,576` tokens at **`170.8 tok/s`** in **`5.25 GB` unified RAM**.
- **Live End-to-End `pi 1.6.1` Harness Verification**:
  - Professor 15-turn multi-domain suite (architecture, `1M` recall, ArXiv comparison, exact Python math, factual false-premise check, live officeholder/list grounding, Vitter Algorithm R uniformity, multi-step `pytest` bugfix, academic drafting): **`100.0%`**.
  - Multi-session real `pi 1.6.1` CLI gauntlet (`31/31`), messy-human CLI suite (`21/21`), Trace-4 archival tape + single-row footer suite (`16/16`), and M5 E2E regression suite (`17/17`): **`100.0%`**.

---

## 4. Quick Start from GitHub (`git clone` Thin Mode + iOS App)

When cloned from GitHub without a local `./weights` folder (~6 MB repo), `./mambanest` creates `.venv-chat`, installs `pi 1.6.1` locally into `.pi-local/`, and streams required weights on demand from GitHub Releases (`weights-v2`) with SHA-256 verification:

```bash
git clone https://github.com/Fchaubard/mambanest-pi && cd mambanest-pi && ./mambanest
```

The `ios/` directory also provides a standalone zero-dependency Xcode project (`ios/MambaNest.xcodeproj`) that runs MambaNest locally on iPhone / iPad GPUs via Apple Metal (~1.38 GB flat unified RAM). See [`ios/README.md`](ios/README.md) for iOS build instructions.

---

## 5. Repository Structure & Verification

| Path | Description |
|---|---|
| `setup_and_run.sh` / `mambanest` | One-command macOS launchers (`MAMBANEST_OFFLINE=1` when `./weights` is bundled) |
| `soma_bptt/` | Core MLX Mamba-2 fused kernels, `body_verify_m` lossless speculative verifier, and `pi` provider (`mambanest.ts`) |
| `pi_harness/` | Dual-width `seed + 3 x 81M` engine (`seed_upgrade_mlx.py`), `HybridMambaCentroidRouter`, `HiddenCombinerMLX`, `1M`-token archival tape, OpenAI-compatible server (`server.py`), and grounded web tools (`web.ts`) |
| `benchmarks/` | M5 golden greedy parity + 17-check E2E suite (`m5_test_and_bench_suite.py`) and real chat traffic harness evaluator |
| `tests/` | Fast CPU unit tests (`./.venv-chat/bin/python -m pytest tests`) |

Run unit tests and M5 golden greedy parity + E2E checks locally:

```bash
./.venv-chat/bin/python -m pytest tests
./.venv-chat/bin/python benchmarks/m5_test_and_bench_suite.py --verify-baseline benchmarks/m5_golden_baseline.json --e2e
```

---

## License

Apache 2.0 for both source code and model weights. See [`LICENSE`](LICENSE).
