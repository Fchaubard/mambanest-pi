# MambaNest for iOS (`pi` Harness Edition)

100% On-Device iOS chat & coding app running the **MambaNest Dual-Width Mixture** (`800m` / `400m` / `80m` / `40m` / `8m` T-shirt SFT+GRPO seeds + `8` specialized `81M` `pi` routed experts, `HybridMambaCentroidRouter`, `HiddenCombiner` `Aligned-Set-MLP-64`, `DualWidthGateMLP64`, `o200k_base` BPE tokenizer, and `1M`-token MemGPT self-grep archival tape) directly on the iPhone GPU via **Apple Metal** — with **zero** Mac or cloud server required.

---

## 1. Two Ways to Deliver Model Weights on iOS

Weights (`*.mbn`, `*.tiktoken`) are excluded from git so cloning the repository stays fast (~6 MB). The iOS app supports **two seamless weight delivery modes**:

### Mode A: Automatic Over-the-Air (OTA) First-Launch Download (Zero CLI Setup)
Open `ios/MambaNest.xcodeproj` in Xcode and press **`Cmd + R`** on an iOS Simulator or physical iPhone.
- On first launch, `MambaModelDownloader.swift` detects that `Resources/Models/` is empty and streams the core `1.43 GB` Metal model pack (`800m` seed + `81M` shared head + router/combiner + 8 routed `81M` experts) directly from [`https://github.com/Fchaubard/mambanest-pi/releases/tag/weights-v2`](https://github.com/Fchaubard/mambanest-pi/releases/tag/weights-v2) (`ios__*` assets) into `Application Support/MambaNest/Models/` (`isExcludedFromBackup = true`).
- Every `.mbn` container is verified for `16,384`-byte VM page alignment and `MBNPACK1` header magic before atomic commit.
- Additional T-shirt seeds (`400m`, `80m`, `40m`, `8m`) download lazily on demand if you switch `/seed_size` in the app.

### Mode B: Pre-Bundled Offline `.app` Build (Instant Offline Boot)
Download the pre-built `.mbn` Metal weights into `ios/MambaNestApp/Resources/Models/` before building in Xcode so they are bundled directly inside `MambaNest.app`:

```bash
cd ios
./scripts/fetch_ios_models.sh          # Core 800m + 8 experts (~1.43 GB)
# OR:
./scripts/fetch_ios_models.sh --all    # Core + 400m, 80m, 40m, 8m T-shirt seeds (~2.29 GB)
```

*(Alternatively, if you already have the Mac `.safetensors` weights locally, run `../.venv-chat/bin/python scripts/export_ios_models.py` to quantize and pack the `.mbn` files locally.)*

---

## 2. Run on a Physical iPhone or Simulator

### Physical iPhone (One-Command USB Install — Works With Any Free or Paid Apple ID)
1. Sign into Xcode once with your Apple ID (*Xcode → Settings → Accounts*), enable **Developer Mode** on your iPhone (*Settings → Privacy & Security → Developer Mode*), plug in via a data-capable USB-C cable, and unlock the screen (click **Allow** on Mac and **Trust** on iPhone if prompted).
2. Run:
   ```bash
   cd ios
   ./run_on_iphone.sh            # Fast 2 MB install -> streams 1.43 GB .mbn weights over Wi-Fi on first launch
   # OR:
   ./run_on_iphone.sh --bundle   # Pre-bundles the 1.43 GB .mbn Metal pack inside the .app for instant offline boot
   ```
   `run_on_iphone.sh` automatically detects your local Apple Development `TEAM_ID` from Keychain and namespaces the bundle identifier (`com.mambanest.app.<team_id>`) so external contributors never have to manually edit `Signing & Capabilities` (requires zero paid Apple Developer entitlements because steady footprint is `~1.38 GB`).

### iOS Simulator
```bash
open ios/MambaNest.xcodeproj
```
Select **iPhone 17 Pro** (or any Apple Silicon iOS 17+ Simulator) and press **`Cmd + R`**.

---

## 3. On-Device Metal Architecture & UX Highlights

- **Zero-Copy Page-Aligned Metal Engine (`MambaMetalEngine.swift`, `MambaPackLoader.swift`):**
  - `16 KB` VM-page-aligned `.mbn` containers mapped via `mmap` + `MTLDevice.makeBuffer(bytesNoCopy:, deallocator:)` so clean weight pages never duplicate into dirty heap RAM (steady `~1.38 GB` unified RAM across multi-turn chats for `800m + 3 × 81M`).
  - Custom SIMD-reduced `int4` (`group_size=64`) body QMV, `int8` (`200,064`-vocab + exact `fp16` special rows `200019..200031`) head QMV, causal `conv1d + SiLU`, `float16` selective SSM scan, GPU `log_softmax` + entropy/margin reduction, and `DualWidthGateMLP64` dynamic log-prob mixing.
- **ChatGPT iOS UX + Emerald Mamba Snake Branding + `pi` Harness Controls:**
  - **Top Model & Router Pill (`MambaNest 800m · k=4 ⌄`):** Tap anytime to hot-swap seed size (`800m`, `400m`, `80m`, `40m`, `8m`), adjust active panel `k` (`1..5`), inspect live routed expert weights and unified RAM telemetry, toggle `pi` tools & `1M` archival tape, or tune sampling.
  - **Native Markdown & Math Rendering (`MessageBubbleView.swift`):** Renders headings, tables, code blocks with copy button, and inline/display LaTeX math expressions cleanly.
  - **Native On-Device `pi` Tools (`PiToolsExecutor.swift`):**
    - `web_search` & `web_fetch`: Live stock quotes + Yahoo Finance headlines, Open-Meteo weather forecasts, ArcGIS local POI search, MediaWiki plain-text & infobox retrieval, and DuckDuckGo web search.
    - `bash`: Sandboxed on-device shell (`ls`, `cat`, `grep`, `wc`, `head`, `tail`, `pwd`, `date`) + `python3 -c` exact math/float evaluator via JavaScriptCore.
    - `read`, `write`, `edit`: Direct file creation & surgical code editing inside the on-device workspace (exposed in the iOS **Files** app under *On My iPhone -> MambaNest*).
  - **Live `/` Slash Commands:** `/seed_size`, `/k`, `/route`, `/nest`, `/status`, `/tools`, `/tape`, `/weights`, `/temp`, `/rep`, `/max`, `/new`, `/clear`.
