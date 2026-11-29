<p align="center">
  <img src="assets/mambanest.png" alt="MambaNest: a nest of small snakes" width="560">
</p>

# mambanest-pi

MambaNest is a small language model that runs on an Apple Silicon Mac.
This repository runs it inside [pi](https://github.com/earendil-works/pi), a terminal coding agent, so the model can read files, edit files, run commands and search the web.
Everything runs on your machine: one command installs what is missing, downloads the weights and opens pi.

```
git clone https://github.com/Fchaubard/mambanest-pi && cd mambanest-pi && ./mambanest
```

## What you need

| | |
|---|---|
| Machine | A Mac with Apple Silicon (M1 or later), macOS 14 or later |
| Python | 3.10 to 3.14 (`brew install python@3.12`) |
| Node.js | 22.19 or later, with npm, for pi (`brew install node`) |
| Disk | About 0.9 GB to start: 0.3 GB of weights, 0.3 GB for the Python packages, 0.2 GB for pi. About 8.5 GB if you download every expert |
| Network | For the first start. Later starts work without it |

We tested on one machine: a MacBook Pro with the base M5 chip, 16 GB of memory and macOS 26.0.

## Install and first run

Run the one command above. Later, run `./mambanest` from the folder you want to work in, for example `~/code/mambanest-pi/mambanest`.

The first start does these steps and says each one:

1. It checks the machine: Apple Silicon, macOS, Python. If something is missing it says what and stops.
2. It makes `.venv` in this repository and installs three packages: `mlx`, `numpy`, `tiktoken`.
3. It looks for pi. If pi is not on your PATH, it installs pi 1.6.1 into `.pi-local` in this repository with npm. It does not use sudo and it installs nothing globally.
4. It downloads the weights it needs to start, 295 MB, from this project's GitHub release into `~/.cache/mambanest-pi`. It checks every file against its SHA-256. A download that stops continues where it stopped on the next run.
5. It starts the model as a local server on a free port of `127.0.0.1`.
6. It opens pi on that server, in the folder you started in, with tools on.

When you leave pi (Ctrl-D), the launcher stops the server.

The model has one main body (the seed) and 128 expert bodies of 60 MB each. A router picks 3 experts for your text and the launcher downloads them when they are first picked. So the first answer of a first session waits for 178 MB more.

How long the first start takes, measured on our machine (see [docs/USER_TEST.md](docs/USER_TEST.md)):

| Step | Time |
|---|---|
| Python packages (pip) | about 10 s on a fast line |
| pi (npm) | about 8 s on a fast line |
| 295 MB of weights and the first answer, with the 3 experts, at 100 Mbit/s | about 40 s |
| A later start, to the end of a short request | about 1 s |

## Try this

Make a scratch folder with two small files, then start pi in it:

```
mkdir ~/mambanest-try && cd ~/mambanest-try
printf '{\n  "name": "demo",\n  "port": 8080\n}\n' > settings.json
seq 1 37 > data.csv
~/mambanest-pi/mambanest        # the path of your clone
```

Type these requests, one at a time:

1. `List the files in this folder.`
2. `What port is set in settings.json?`
3. `In settings.json, change the port to 9001.`
4. `Run the command wc -l data.csv and tell me the number of lines.`
5. `Search the web: who wrote the novel Dune?`

Then look at `settings.json` yourself. In pi, `/nest` shows the bodies in use and the speed of the last answer. Escape stops an answer. Ctrl-D leaves.

For one request without the screen, use pi's print mode: `./mambanest -- -p "List the files in this folder."`

## Options

| Option | What it does |
|---|---|
| `--tools off` | A chat in pi. The model gets no tools |
| `--tools on` | read, bash, edit, write and the web tools. This is the default |
| `--tools read,bash,edit,write,web` | Any subset. `web` is `web_search` and `web_fetch` |
| `--k 1` to `--k 4` | Bodies in the mixture. The default is 4: the seed and the router's 3 experts. The seed is always one of them. `--k 1` is the seed alone and is faster |
| `--temp`, `--min-p`, `--top-k`, `--rep`, `--seed` | Sampling. The default is temperature 0.3 and repetition penalty 1.1 |
| `--max-tokens N` | The longest answer. The default is 1024 |
| `--reroute X` | How often the router is asked again: `once`, `turn`, or every 8192, 4096, 2048 (default) or 1024 tokens |
| `--online` | Lets pi use the network for itself (update check, helper programs). Off by default |
| `--no-install` | Does not install pi when it is missing |
| `--global-install` | Installs a missing pi with `npm -g` |
| `-- ...` | Everything after `--` goes to pi, for example `-- -p "a request"` |

Other commands:

| Command | What it does |
|---|---|
| `./mambanest chat` | A plain chat in the terminal, without pi and without tools |
| `./mambanest serve` | Only the local OpenAI-compatible server, on `http://127.0.0.1:8080/v1` |
| `./mambanest fetch --all` | Downloads every expert now (7.6 GB) |
| `./mambanest clean` | Deletes the downloaded experts |
| `./mambanest --help` | The full list, with the environment variables |

To set the tools once, copy `mambanest.toml.example` to `mambanest.toml` and edit it. A flag on the command line wins over the file.

Environment variables: `MAMBANEST_SOURCE` (another address or a local folder for the weights), `MAMBANEST_CACHE` (where the weights are kept, default `~/.cache/mambanest-pi`), `MAMBANEST_OFFLINE=1` (download nothing).

Speed on the base M5: about 189 tokens per second with 4 bodies and about 333 with `--k 1`. In our test requests pi's footer showed the seed with 0.99 to 1.00 of the weight, so for coding requests `--k 1` gives close to the same answers.

## Limits

This is a small model. Each body has about 82 million weights. All bodies share one embedding and output layer of 205 million weights. It makes mistakes that large models do not make.

What we measured:

- In our own set of 52 short terminal tasks it finished 50.
- In the user test of this repository ([docs/USER_TEST.md](docs/USER_TEST.md)), each request ran 3 times. Listing files, reading a file, changing a value in a JSON file, running a command and one web question passed 3 of 3.
- Appending a line to a file failed 3 of 3 in that test. Twice the model replaced the last line with the new one and then said that it had added the line. Once it repeated a failing edit and the server stopped it.
- So: it sometimes edits the wrong line and says it is done. Check every change. Use git, or work on a copy.
- Web answers are the weakest part. In our own probes 9 of 12 web questions got the right answer.
- With `--tools off` it cannot look at your files. Asked to list them, it invented file names in our test.
- When the model writes the same tool call a third time, the server does not send it. The answer then ends with a line that says so.
- Long sessions are not covered by our tests. Every tested request was short.

With tools on, the model runs shell commands and changes files in the folder you start in, with your rights. Start it in a folder where a wrong command does little harm.

## Privacy

- The model runs on your Mac. Your requests, your files and the answers are not sent to us or to any model service.
- The web tools reach the internet only when the model calls them. `web_search` sends the search text to DuckDuckGo, or to Wikipedia when DuckDuckGo does not answer. `web_fetch` sends a request to the page's host. `--tools read,bash,edit,write` leaves the web tools out.
- The `bash` tool runs what the model writes. A command the model writes can use the network.
- The first start downloads from four places: PyPI (the Python packages), the npm registry (pi, only when it is missing), GitHub (the weights) and OpenAI's public file server (tiktoken downloads its vocabulary once, 3.6 MB, and checks its SHA-256).
- The launcher starts pi with `PI_OFFLINE=1` and `PI_TELEMETRY=0`. With `--online`, pi may check for updates and fetch its helper programs once.
- The launcher does not touch your own pi settings. pi gets a settings folder of its own in `~/.cache/mambanest-pi/pi-agent`. pi keeps the sessions of these runs in `~/.cache/mambanest-pi/pi-sessions`, on your disk.
- The local server listens on `127.0.0.1` only.

## Troubleshooting

| What you see | What to do |
|---|---|
| `Python 3.10 to 3.14 is needed` | `brew install python@3.12`, then run `./mambanest` again. Or name one: `MAMBANEST_PYTHON=/path/to/python3 ./mambanest` |
| `pi needs Node.js 22.19.0 or newer` | `brew install node`, then run again. Without Node, `./mambanest chat` still works |
| `manifest.json was not found ... (HTTP 404)` | The weights release is not published, or `MAMBANEST_SOURCE` is wrong |
| `cannot reach github.com` | Check the network. Behind a proxy, set `HTTPS_PROXY` |
| A download stops | Run `./mambanest` again. It continues from the bytes on the disk |
| `not enough disk` | Free some space. `./mambanest clean` deletes the downloaded experts. `MAMBANEST_MIN_FREE_GB` sets how much must stay free (default 2) |
| The first answer takes long | The 3 experts are downloading (178 MB). `~/.cache/mambanest-pi/server.log` shows each file. On a slow line, use `--k 1` (no experts), or download ahead with `./mambanest fetch --all` |
| `the model's server did not start` | The last lines of `~/.cache/mambanest-pi/server.log` are printed with the message. They say why |
| An MLX error about a Metal kernel | The launcher sets `MLX_METAL_GPU_ARCH=applegpu_g16g`, a kernel set that also works on an M5 with a macOS older than 26.2. To let MLX choose: `MLX_METAL_GPU_ARCH= ./mambanest` |
| Print mode hangs in a script | pi waits for its standard input. Add `< /dev/null` |
| `I tried the same step twice ...` | The model repeated a tool call and the server stopped it. Say the request in other words, or do that step yourself |

To start over, delete `.venv` and `.pi-local` in this repository and the folder `~/.cache/mambanest-pi`. To remove everything, delete the clone too.

## What is in this repository

| Path | What it is |
|---|---|
| `mambanest` | The launcher (bash) |
| `mambanest_pi/` | The runtime: the model on MLX, the router, the server, the pi launcher, the downloader |
| `mambanest_pi/pi/` | Two small pi extensions: the local provider with the status line, and the web tools |
| `scripts/` | Release tools (`make_release.py`, `publish_release.sh`), a file server with Range support, and the user test |
| `tests/` | Unit tests. They need no model and no GPU: `.venv/bin/python -m pip install pytest`, then `.venv/bin/python -m pytest tests` |
| `docs/USER_TEST.md` | What passed and what failed when we ran the launcher as a new user |

The weights are not in the repository. They are assets of the GitHub release `weights-v1`: `manifest.json`, the output layer (218 MB), the seed (60 MB), the router (17 MB) and 128 experts (60 MB each).

## License

License: Apache 2.0, for the code and the model weights. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Third-party software

The launcher installs these on your machine. Their code is not in this repository. Each has its own licence.

| Software | Used for | Licence |
|---|---|---|
| [MLX](https://github.com/ml-explore/mlx) | Running the model on the Mac's GPU | MIT |
| [NumPy](https://numpy.org) | The router and small array work | BSD 3-Clause |
| [tiktoken](https://github.com/openai/tiktoken) | The tokenizer (`o200k_base` vocabulary) | MIT |
| [pi](https://github.com/earendil-works/pi) (`@earendil-works/pi-coding-agent` 1.6.1) | The terminal agent: the screen and the tools | MIT |
