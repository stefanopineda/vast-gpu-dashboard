# vast-gpu-dashboard

A small, dependency-free (Python 3 standard library + one HTML file) live dashboard for a
[Vast.ai](https://vast.ai) GPU host. Plug in your Vast API key and machine ID and it shows:

- per-GPU temperature, power draw, utilization, memory and fan (from `nvidia-smi`)
- temperature / power history (4 h, 24 h, 7 d) and averages, stored locally as JSONL
- Vast.ai host data: rentals and occupancy, run rate, earnings, reliability, listing and machine info
- whole-machine CPU / RAM from Vast's machine telemetry archive, plus an estimated whole-system power figure
- a price-vs-market chart for your GPU model

**Desktop, full page:**

![Dashboard on desktop, full page](docs/dashboard-desktop.png)

**Mobile width (430 px):**

<img src="docs/dashboard-mobile.png" alt="Dashboard at mobile width" width="430">

*Screenshots of a live 4x RTX PRO 6000 rig. The hostname, IP and machine ID in the collapsed "Vast.ai machine" panel are replaced with placeholders.*

It was written for one specific build (a single 4-GPU workstation host), so it is not very flexible.
Fork it and tweak it. Things that are specific to that build and easy to change:

- the layout and history buffers assume 4 GPUs (`GD_NUM_GPUS`, default 4); the UI grid in `index.html` is laid out for 4 cards
- the "whole-system power" estimate in `gpu_dash.py` (`80 + 240 * cpu% + 120 W platform`) is a rough model for one CPU/platform; change it to match yours
- the power bar scale in `index.html` assumes about 1.4 kW max
- the default GPU model name fallback in `gpu_dash.py`

## Requirements

- Python 3.9+ (no pip packages)
- A Vast.ai API key and your host machine ID
- `nvidia-smi` on the rig, either on the same machine as the dashboard or reachable by ssh

## Setup

```bash
git clone https://github.com/<you>/vast-gpu-dashboard.git
cd vast-gpu-dashboard
cp .env.example .env
# edit .env: set VAST_API_KEY and VAST_MACHINE_ID at minimum
set -a; . ./.env; set +a
python3 gpu_dash.py
```

Then open http://127.0.0.1:8842/ (or whatever `GD_BIND` / `GD_PORT` you set).

### Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `VAST_API_KEY` | (required) | Vast.ai API key |
| `VAST_MACHINE_ID` | (required) | Your host machine ID |
| `GD_HOST` | empty | Empty runs local `nvidia-smi`. `user@host` reads it over ssh |
| `GD_KEY` | empty | ssh private key path, used with `GD_HOST` |
| `GD_NUM_GPUS` | `4` | GPUs in the rig |
| `GD_BIND` | `127.0.0.1` | Interface to listen on |
| `GD_PORT` | `8842` | Port |
| `GD_TITLE` | `GPU Rig` | Page title and heading |
| `GD_DATA_DIR` | `./data` | History files (`history.jsonl`, `rent.jsonl`) |

### GPU stats: local or over ssh

**Local:** run the dashboard on the rig itself and leave `GD_HOST` empty. It runs

```
nvidia-smi --query-gpu=index,name,power.draw,power.limit,temperature.gpu,utilization.gpu,memory.used,memory.total,fan.speed --format=csv,noheader,nounits -l 1
```

**Remote (ssh):** run the dashboard on another machine and set `GD_HOST=user@rig` and `GD_KEY`.
The dashboard just opens the ssh session and reads CSV lines in the format above, so the safest
setup is a dedicated key restricted to that one command in the rig's `~/.ssh/authorized_keys`:

```
restrict,command="nvidia-smi --query-gpu=index,name,power.draw,power.limit,temperature.gpu,utilization.gpu,memory.used,memory.total,fan.speed --format=csv,noheader,nounits -l 1" ssh-ed25519 AAAA... dashboard
```

(Generate the key with `ssh-keygen -t ed25519 -f ./dashboard_key -N ""`, and keep the private key out of git.)

### Run as a service

See `vast-gpu-dashboard.service.example` (systemd, loads `.env`).

### Exposing it

The server has **no authentication** and shows your earnings and machine details. It binds to
localhost by default. If you want remote access, put it behind a VPN (for example a WireGuard-style VPN or
an SSH tunnel) or an authenticating reverse proxy. Do not expose it to the open internet.

## Endpoints

- `/` the page
- `/api/snapshot` current GPU + Vast state (JSON)
- `/api/stream` the same as Server-Sent Events
- `/api/history?hours=24&points=240` bucketed temp/power history
- `/api/performance` earnings, utilization, reliability and market data

## Notes

- Vast data is polled from `console.vast.ai` (contracts and machine every 30 s; earnings/market every 10 min). These are the Vast host API endpoints and may change.
- History and rental samples are written under `GD_DATA_DIR` and are git-ignored.

## License

MIT, see [LICENSE](LICENSE).

