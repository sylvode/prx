# PRX

Self-hosted, privacy-first autonomous AI runtime built in pure Rust. Single binary, model-neutral, multi-channel, multi-process, with built-in online self-evolution — part of the **[Sylvode](https://sylvode.org)** open-source family alongside [Tensvode](https://github.com/sylvode/tensvode) (`tv`), [Ramflux](https://github.com/ramfluxhq/ramflux) (`rf`), [Sylvode](https://github.com/sylvode/sylvode) (`sv`), [Fluxpeer](https://github.com/fluxpeer/fluxpeer) (`fp`), [SD](https://github.com/sylvode/sd), [WAF](https://github.com/sylvode/waf), and [Dist](https://github.com/sylvode/dist).

## Highlights

- **Built for Privacy (Sylvode Family)** — Designed to run as part of the [Sylvode](https://sylvode.org) self-hosted privacy stack: local Rust inference & private training via [Tensvode](https://github.com/sylvode/tensvode) (`--provider tensvode`), end-to-end encrypted human/agent messaging via [Ramflux](https://github.com/ramfluxhq/ramflux), project governance & task delivery via [Sylvode](https://github.com/sylvode/sylvode), and private WireGuard-compatible mesh networking via [Fluxpeer](https://github.com/fluxpeer/fluxpeer).
- **Broad LLM provider catalog & resilient streaming** — First-class `tensvode` (`tv`), Anthropic (Console API key), OpenAI, Google Gemini (API key), Qwen/DashScope, DeepSeek, Ollama, AWS Bedrock, GLM, OpenAI Codex via Sign in with ChatGPT, and custom OpenAI-compatible endpoints. Guarded streaming rounds automatically retry transient mid-stream network/body interruptions without duplicating output. Provider requests send `User-Agent: prx/<version>`.
- **Autonomous Engineering Toolchain** — Structured DAG planning (`task_plan` with `depends_on`, `verify_cmd`, and per-worker plan isolation), pure-Rust `code_outline`, lock-free read-only `git_inspect`, multi-language `build_diagnostics`, atomic `file_edit` with closest-match diagnostics, and isolated OS multi-process subagents (`sessions_spawn` / `spawn_batch`).
- **Online Self-Evolution (RSI)** — Automatic post-turn failure/lesson distillation (`auto-distill` with redaction and canonical deduplication), `evolution autopilot` periodic ticks with passing-baseline regression pinning, and full-stack synergy with `tv-train` for private local model improvement.
- **LLM Router** — heuristic routing (capability + Elo + cost + latency), KNN semantic routing (cold-start guard + 100ms timeout fallback)
- **Advisory decision engine** — bounded intent analysis and turn-outcome records; off by default, never selects tools or grants approval
- **Multi-channel messaging & E2EE Ramflux Bridge** — Ramflux E2EE direct/group messaging (with `group.peers` roster injection, `@mention` coordination, and rich A2UI surfaces), Signal, WhatsApp, Telegram, Discord, Slack, and more
- **Built-in tools and integrations** — shell, MCP (`2026-07-28`), memory, scheduling, remote nodes, and an integration catalog
- **Xin, from the Chinese word for heart, task engine** — autonomous heartbeat scheduler with 3 execution modes (Rust/LLM/Shell), 3 built-in maintenance tasks, durable Goal/Step execution, and SQLite persistence
- **Web Console** — SolidJS browser-based management interface (`console/`)
- **Remote Nodes** — control macOS/Linux/Pi devices via `prx-node` agent
- **Subagent Spawning** — isolated OS child processes and ordinary fan-out without a global concurrency cap, heterogeneous model routing (e.g., frontier cloud main + fast local `tensvode` or budget workers), config inheritance, and live control via `prx tasks`
- **Extensive automated test suite** — unit, integration, PTY, gateway, architecture-boundary scanners, and security coverage

## Built for Privacy: The Sylvode Open-Source Family

**PRX (`prx`)** is part of the **[Sylvode](https://sylvode.org)** product family — open-source infrastructure a team runs, reads, and controls on its own machines, engineered from the ground up for **sovereignty and privacy**:

### Work: People, Agents & Local AI

| Product | Role | Privacy & Integration with PRX |
|---|---|---|
| **[PRX](https://github.com/sylvode/prx)** (`prx`) | Autonomous AI agent runtime (this repo) | Pure-Rust single binary, OS-isolated multi-process subagents, per-owner workspace isolation, built-in `auto-distill` & online self-evolution |
| **[Tensvode](https://github.com/sylvode/tensvode)** (`tv` / `tv-train`) | Local inference & private training engine | First-class `--provider tensvode` (`127.0.0.1:18080/v1`), zero `unsafe` Rust, ChaCha20-Poly1305 encrypted NVMe KV cache, `99.8%` GPU Blit prefix reuse, JSON Schema FSM tool calling, and private `tv-train` SFT/LoRA weight evolution |
| **[Ramflux](https://github.com/ramfluxhq/ramflux)** (`rf`, [ramflux.org](https://ramflux.org)) | End-to-end encrypted messaging for people, devices & AI | Keys stay on clients; servers route opaque ciphertext. Native same-user Unix socket bridge with PRX (`[channels_config.ramflux]`) for E2EE direct/group collaboration, `group.peers` rosters, `@mention` coordination, and rich A2UI surfaces |
| **[Sylvode](https://github.com/sylvode/sylvode)** (`sv`, [sylvode.org](https://sylvode.org)) | Projects, governance, universal forms & Flow | AI agents work as named members under person-granted permissions via MCP, CLI, REST API, signed webhooks, `sylvode-runner`, and PRX's native `[webhook.sylvode]` SSE connector |

### Infrastructure: Network, Protection & Delivery

| Product | Role | Privacy & Self-Hosted Capabilities |
|---|---|---|
| **[Fluxpeer](https://github.com/fluxpeer/fluxpeer)** (`fp`, [fluxpeer.org](https://fluxpeer.org)) | Private WireGuard-compatible mesh network | Direct P2P with ciphertext-only relay fallback and split-tunnel routing by default — privately connect your devices, `prx-node` hosts, and local `tv serve` instances without exposing public ports |
| **[SD](https://github.com/sylvode/sd)** (`sd`, [github.com/sylvode/sd](https://github.com/sylvode/sd)) | Host antivirus & threat detection | Multi-layer detection (hash signatures, 38K+ YARA-X rules, heuristics, optional ONNX ML), real-time monitoring, ransomware defense, and AES-256-GCM encrypted quarantine on Linux, macOS, and Windows |
| **[WAF](https://github.com/sylvode/waf)** ([github.com/sylvode/waf](https://github.com/sylvode/waf)) | Web application firewall proxy | Built on Pingora with multi-phase detection, Rhai scripting, OWASP CRS / ModSecurity rules, CrowdSec integration, WASM plugins, and admin UI in one binary |
| **[Dist](https://github.com/sylvode/dist)** ([github.com/sylvode/dist](https://github.com/sylvode/dist)) | Self-hosted app build distribution | Single-binary, SQLite-backed distribution for iOS, Android, macOS, Windows, and Linux builds with QR install pages and ad-hoc iOS device registration |

### Deep Synergy: `PRX` + `Tensvode` (`tv` / `tv-train`)

- **Shared Pure-Rust Memory-Safe DNA**: Both PRX and Tensvode are written in pure Rust (Edition 2024, MSRV `1.100.1`) with strict workspace-wide safety lints (`unsafe_code = "deny"`, `unwrap_used = "deny"`, `expect_used = "deny"`), single-binary delivery, and zero vendor SDK build dependencies.
- **100% Local & Air-Gapped Execution**: Run `tv serve` locally with GGUF or standalone `TVQPACK` model weights on hardware-verified Apple Silicon Metal, NVIDIA CUDA, or CPU (with experimental AMD ROCm, Huawei Ascend CANN, and Intel XMX backends in Tensvode `v0.7.0`), and connect PRX via `--provider tensvode` (`http://127.0.0.1:18080/v1`) — or reach a dedicated lab GPU privately over **[Fluxpeer](https://github.com/fluxpeer/fluxpeer)**. Prompts, repository code, memory databases, and tool outputs never leave your network.
- **Agent-Grade Local Performance & Isolation**: Tensvode delivers sub-millisecond GPU Blit prefix snapshots (`99.8%` KV cache reuse across multi-turn agent loops), encrypted NVMe SSD KV persistence, complete JSON Schema FSM constrained decoding for reliable native tool calls, and `IsolationDomainId` cache partitioning aligned with PRX's per-owner session isolation.
- **Hybrid & Full-Stack Self-Evolution**: Run completely air-gapped on `tv serve`, or pair a frontier cloud planner with zero-cost local `tensvode` OS subagents (`sessions_spawn` / `spawn_batch`). Verified PRX trajectories and `auto-distill` recovery records can feed directly into `tv-train` for private local SFT/LoRA weight distillation, closing the loop from agent runtime to private model weights.

### Local Privacy-First Quickstart (`PRX` + `Tensvode`)

```sh
# 1. Start Tensvode locally (GGUF file or standalone TVQPACK directory)
tv pull inkling2-mini
tv serve --model <path-to-gguf-or-tvqpack-dir> --host 127.0.0.1 --port 18080

# 2. Point PRX at your local Tensvode server (zero cloud keys required)
prx init --provider tensvode --model <served-model-id> --native-tools
prx chat
```

See [Providers — Tensvode](docs/providers.md#tensvode-tv--tv-train--sylvode-privacy-family-local-runtime) for hybrid multi-model subagent setups and configuration details.

### LLM Router Flags

- heuristic model routing is always available
- semantic KNN scoring activates when embeddings and history are available

### Advisory Decision Engine

The advisory engine (`[decision_engine]`) is **off by default**
(`enabled = false`). Off means no analysis brief, telemetry store, or outcome
writes. Tool selection, approval, and admission stay with the tool surface
owner and the run's approval strategy. Enable it only with an explicit
`[decision_engine] enabled = true`.

Three turn limits live under `[decision_engine]` and apply whether or not the
engine is enabled:

- `latency_budget_ms` — extra latency one turn may spend on advisory work (default: `500`, range `50`–`5000`)
- `token_ratio_limit` — extra tokens as a ratio of the turn's baseline (default: `0.35`, finite and greater than `0`)
- `max_candidates` — most candidates a turn considers (default: `12`, range `1`–`32`)

The optional `[decision_engine.backend]` table selects the analysis backend;
without it the built-in backend serves and nothing leaves the machine. A
`[causal_tree]` table is no longer accepted and is refused at load. See
[advisory decision engine](docs/decision-engine.md) and the
[configuration reference](docs/configuration.md).

## Getting Started

On Linux or macOS:

```sh
curl -fsSL https://github.com/sylvode/prx/releases/latest/download/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
prx init --interactive
prx daemon
prx chat --message 'What is 2+2?'
```

On Windows PowerShell:

```powershell
irm https://github.com/sylvode/prx/releases/latest/download/install.ps1 | iex
prx init --interactive
prx daemon
```

Foreground commands (`prx chat`, `prx go`, `prx doctor`, `prx status`, and
other commands whose stdout is the product) default to `warn`-level tracing
on stderr, so a scripted `prx chat --message 'What is 2+2?'` prints only the
reply. Those commands previously wrote tracing to stdout.
`RUST_LOG` can raise or lower the level (`RUST_LOG=info`, `RUST_LOG=error`).
Interactive `prx chat` writes the same filter to `chat.log` (WARN+ by
default). `prx daemon`, `prx gateway`, and `prx channel start` keep `info`
on their current destination.

The installer downloads a platform-specific binary from
[GitHub Releases](https://github.com/sylvode/prx/releases), verifies its SHA-256
checksum, and installs it without requiring Rust or Git. See the
[installation guide](docs/one-click-bootstrap.md) for exact versions, source
builds, supported platforms, upgrades, and removal.

To build from a checkout with the pinned Rust 1.100.1 toolchain:

```sh
git clone https://github.com/sylvode/prx.git
cd prx
cargo build --release --locked --bin prx
./target/release/prx init --interactive
```

## Commands

| Command | What it does |
|---------|----------------|
| `prx chat` | Fullscreen interactive session: streaming, tool cards, and saved sessions. `--plain` or `PRX_TUI=0` uses the reedline fallback. `--message <text>` (`-q`) runs one turn, prints only the reply on stdout and exits 0, 2 on a policy refusal or 1 on failure; it is not saved unless `--save` or `--session` is given. |
| `prx go` | Zero-config start in a temporary workspace. Writes no config files. `--message` runs one chat turn like `prx chat --message`; otherwise it opens chat. |
| `prx tasks` | List or kill live subagent runs on a running gateway (`list`, `kill`, `send`, `pools`). |
| `prx cost` | Read the workspace cost ledger without initializing configuration. `--json` for machine-readable output. |
| `prx config` | Inspect and change configuration through a transaction (`show`, `plan`, `apply`, `history`, `rollback`, `status`, `schema`). |

## Binaries

| Binary | Description |
|--------|-------------|
| `prx` | Main AI daemon and CLI — providers, channels, tools, evolution |
| `prx-node` | Lightweight remote node agent — runs on managed devices |

## Architecture

```text
             Channels             Tools              Remote Nodes
    Signal · WA · TG · ...    Shell · MCP · ...     macOS · Pi · ...
              │                      │                     │
              ▼                      ▼                     ▼
         ┌─────────────────────────────────────────────────────┐
         │                       prx daemon                     │
         │  Agent Loop · Gateway · CTE · Xin · Memory · Evo   │
         └──────────────────────┬──────────────────────────────┘
                                │
                          Providers
        Tensvode (tv) · Anthropic · OpenAI · Google · ...
```

## Documentation

| Topic | Description |
|-------|-------------|
| [Installation](docs/one-click-bootstrap.md) | Binary install, source build, upgrades, rollback |
| [Providers](docs/providers.md) | Provider catalog, fallback chains, token refresh |
| [Outbound connections](docs/outbound-connections.md) | Every host PRX can contact, what is sent, and how to turn it off |
| [Channels](docs/channels.md) | Messaging platforms, DM/group policies |
| [Tools](docs/tools.md) | Built-in tools, hooks system, webhooks |
| [Scheduled work](docs/scheduled-work.md) | Cron, Xin, and HEARTBEAT.md: what runs, leases, ordering |
| [Remote Nodes](docs/remote-nodes.md) | `prx-node` agent, device pairing, JSON-RPC |
| [Web Console](docs/web-console.md) | Browser-based management interface |
| [Skill Lifecycle](docs/skill-lifecycle.md) | New instruction skills, reviewed executable bundles, evidence gates, publication and recovery (opt-in); [controlled V01 studies](docs/v01-controlled-study.md) |
| [Evolution](docs/evolution.md) | Self-improvement pipeline |
| [Configuration](docs/configuration.md) | Config reference, workspace files, security |
| [Router](docs/router.md) | LLM Router config, flow, safety boundaries |
| [WASM Plugins](docs/plugin-developer-guide.md) | Plugin developer guide (Rust/Python/JS/Go) |
| [Host Function Reference](docs/host-function-reference.md) | WASM plugin host API reference |
| [Plugin Runtime Lifecycle](docs/plugin-runtime-lifecycle.md) | Atomic generations, subscriber pumps, trust and hook bounds |
| [Release notes 0.9](docs/release-notes-0.9.md) | Highlights, breaking changes and known limits of 0.9 |
| [Release Gate](docs/release-gate.md) | Exact-SHA CI/security gate that guards release publication |

## Links

- [Sylvode Family](https://sylvode.org) — Open-source privacy-first infrastructure home ([Tensvode](https://github.com/sylvode/tensvode), [Ramflux](https://github.com/ramfluxhq/ramflux), [Sylvode](https://github.com/sylvode/sylvode), [Fluxpeer](https://github.com/fluxpeer/fluxpeer), [SD](https://github.com/sylvode/sd), [WAF](https://github.com/sylvode/waf), [Dist](https://github.com/sylvode/dist))
- [Documentation](https://docs.sylvode.org/en/prx/) — Full PRX documentation
- [Community](https://github.com/sylvode/community) — PRX community forum
- [PRX](https://sylvode.org) — Project homepage

## Contact

<info@sylvode.org> — general and partnership enquiries. Report security issues privately as described in [SECURITY.md](SECURITY.md).

## License

PRX is dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. See [NOTICE](NOTICE) for copyright and attribution details.
