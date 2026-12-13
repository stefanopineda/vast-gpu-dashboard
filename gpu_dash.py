#!/usr/bin/env python3
"""vast-gpu-dashboard: live power/temp for a Vast.ai host's GPUs + rental occupancy.
Reads nvidia-smi either locally or over a locked-down ssh key (forced command, no
network listener on the rig) and serves a page + /api/snapshot + /api/stream (SSE)
on GD_BIND:GD_PORT (default 127.0.0.1:8842). See README.md for configuration.
Vast.ai occupancy comes from the host API (machine contracts), polled every 30s.
Whole-system CPU/RAM diagnostics come from the Vast machine telemetry archive."""
import json, subprocess, threading, time, os, urllib.parse, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import gpu_perf

HERE = os.path.dirname(os.path.abspath(__file__))
# GPU stats source: leave GD_HOST empty to run nvidia-smi locally, or set it to
# user@host to read it over ssh using the key at GD_KEY.
HOST = os.environ.get("GD_HOST", "").strip()
KEY = os.environ.get("GD_KEY", "").strip()
NGPU = int(os.environ.get("GD_NUM_GPUS", "4"))
BIND = os.environ.get("GD_BIND", "127.0.0.1")
PORT = int(os.environ.get("GD_PORT", "8842"))
TITLE = os.environ.get("GD_TITLE", "GPU Rig")
DATA_DIR = os.environ.get("GD_DATA_DIR", os.path.join(HERE, "data"))
SMI_CMD = ["nvidia-smi",
           "--query-gpu=index,name,power.draw,power.limit,temperature.gpu,utilization.gpu,memory.used,memory.total,fan.speed",
           "--format=csv,noheader,nounits", "-l", "1"]
HIST_FILE = os.environ.get("GD_HIST", os.path.join(DATA_DIR, "history.jsonl"))
HIST_KEEP_S = 7 * 24 * 3600 + 600
HIST_STEP_S = 10
RENT_FILE = os.environ.get("GD_RENT", os.path.join(DATA_DIR, "rent.jsonl"))
RENT_KEEP_S = 30 * 24 * 3600
rent_samples = []     # [ts, rented_gpus, num_gpus, gpu_hr, storage_hr, run_hr]
rent_lock = threading.Lock()
rent_meta = {"known": {}, "listed": None, "running_gpu": None, "num": NGPU, "gpu_name": None}
VAST_KEY = os.environ.get("VAST_API_KEY", "").strip()
VAST_MACHINE = os.environ.get("VAST_MACHINE_ID", "").strip()
VAST_BASE = f"https://console.vast.ai/api/v0/machines/{VAST_MACHINE}"
hist = []            # [ts, [temp0..temp3], [power0..power3]]
hist_lock = threading.Lock()

def hist_load():
    cut = time.time() - HIST_KEEP_S
    try:
        for l in open(HIST_FILE):
            try:
                r = json.loads(l)
                if r[0] >= cut: hist.append(r)
            except Exception: pass
    except FileNotFoundError: pass
    os.makedirs(os.path.dirname(HIST_FILE), exist_ok=True)
    with open(HIST_FILE, "w") as f:  # compact: drop expired rows
        for r in hist: f.write(json.dumps(r) + "\n")

def rent_load():
    cut = time.time() - RENT_KEEP_S
    os.makedirs(os.path.dirname(RENT_FILE), exist_ok=True)
    try:
        for line in open(RENT_FILE):
            try:
                row = json.loads(line)
                if row[0] >= cut: rent_samples.append(row)
            except Exception: pass
    except FileNotFoundError: pass

def rent_add(rented, num, gpu_hr, storage_hr, run_hr):
    now = time.time()
    row = [round(now, 1), int(rented), int(num), round(gpu_hr, 4), round(storage_hr, 4), round(run_hr, 4)]
    with rent_lock:
        if rent_samples and now - rent_samples[-1][0] < 60 and rent_samples[-1][1] == row[1]:
            return
        rent_samples.append(row)
        while rent_samples and rent_samples[0][0] < now - RENT_KEEP_S: rent_samples.pop(0)
        try:
            with open(RENT_FILE, "a") as f: f.write(json.dumps(row) + "\n")
        except Exception: pass

def hist_add(gpus):
    now = time.time()
    with hist_lock:
        if hist and now - hist[-1][0] < HIST_STEP_S: return
        row = [round(now, 1), [gpus[i]["temp"] if i in gpus else None for i in range(NGPU)],
               [gpus[i]["power"] if i in gpus else None for i in range(NGPU)]]
        hist.append(row)
        while hist and hist[0][0] < now - HIST_KEEP_S: hist.pop(0)
        try: open(HIST_FILE, "a").write(json.dumps(row) + "\n")
        except Exception: pass

def hist_stats_windows():
    """Raw averages for 4h, 24h, and 7d. Total power is only averaged when all four GPUs report."""
    now = time.time()
    windows = (4, 24, 168)
    temp = [[[0.0, 0] for _ in range(NGPU)] for _ in windows]
    power = [[[0.0, 0] for _ in range(NGPU)] for _ in windows]
    total = [[0.0, 0] for _ in windows]
    with hist_lock: rows = list(hist)
    for ts, temps, pws in rows:
        age = now - ts
        if age < 0: continue
        for wi, hours in enumerate(windows):
            if age > hours * 3600: continue
            for i in range(NGPU):
                if temps[i] is not None:
                    temp[wi][i][0] += temps[i]; temp[wi][i][1] += 1
                if pws[i] is not None:
                    power[wi][i][0] += pws[i]; power[wi][i][1] += 1
            if all(p is not None for p in pws):
                total[wi][0] += sum(pws); total[wi][1] += 1
    out = {}
    for wi, hours in enumerate(windows):
        mean = lambda z: round(z[0] / z[1], 1) if z[1] else None
        t = mean(total[wi])
        out[str(hours)] = {
            "hours": hours,
            "samples": total[wi][1],
            "temp": [mean(z) for z in temp[wi]],
            "power": [mean(z) for z in power[wi]],
            "power_total": t,
            "energy_wh": round(t * hours, 1) if t is not None else None,
        }
    return out

def hist_series(hours, points):
    """mean temp/power per GPU in `points` equal buckets over the last `hours`; None where no data."""
    t1 = time.time(); t0 = t1 - hours * 3600; step = (t1 - t0) / points
    acc = [[[0.0, 0] for _ in range(points)] for _ in range(2 * NGPU)]
    total_acc = [[0.0, 0] for _ in range(points)]
    with hist_lock: rows = [r for r in hist if r[0] >= t0]
    for ts, temps, pw in rows:
        b = min(points - 1, int((ts - t0) / step))
        for i in range(NGPU):
            if temps[i] is not None: acc[i][b][0] += temps[i]; acc[i][b][1] += 1
            if pw[i] is not None: acc[NGPU + i][b][0] += pw[i]; acc[NGPU + i][b][1] += 1
        if all(p is not None for p in pw):
            total_acc[b][0] += sum(pw); total_acc[b][1] += 1
    f = lambda a: [round(s / n, 1) if n else None for s, n in a]
    return {"t0": t0, "t1": t1, "step": step,
            "temp": [f(acc[i]) for i in range(NGPU)],
            "power": [f(acc[NGPU + i]) for i in range(NGPU)],
            "power_total": f(total_acc),
            "stats": hist_stats_windows()}

state = {"ts": 0, "gpus": {}, "error": "starting"}
cv = threading.Condition()

vast = {"ok": False, "error": "starting", "machine_id": VAST_MACHINE}
vast_lock = threading.Lock()
system = {"ok": False, "error": "starting", "machine_id": VAST_MACHINE}
system_lock = threading.Lock()
TELE_CACHE = {"token": None, "url": "https://telemetry.vast.ai", "expires": 0}

def http_json(url, token=None, payload=None, timeout=15):
    headers = {"Accept": "application/json"}
    if token: headers["Authorization"] = "Bearer " + token
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode()
    req = urllib.request.Request(url, headers=headers, data=data)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def vast_fetch(path):
    return http_json(VAST_BASE + path, VAST_KEY)

def vast_telemetry_session():
    now = time.time()
    if TELE_CACHE["token"] and TELE_CACHE["expires"] > now + 60:
        return TELE_CACHE["token"], TELE_CACHE["url"]
    body = http_json("https://console.vast.ai/api/v0/telemetry/token/", VAST_KEY)
    TELE_CACHE["token"] = body["token"]
    TELE_CACHE["url"] = body.get("telemetry_url", "https://telemetry.vast.ai").rstrip("/")
    TELE_CACHE["expires"] = now + int(body.get("expires_in_sec") or 600)
    return TELE_CACHE["token"], TELE_CACHE["url"]

def system_poll():
    while True:
        try:
            if not VAST_KEY:
                raise RuntimeError("VAST_API_KEY not set")
            token, base = vast_telemetry_session()
            meta = http_json(f"{base}/api/v1/archives/machine/{VAST_MACHINE}/meta", token)
            stop = int(meta["extent"]["end"])
            start = stop - 6 * 3600
            payload = {
                "start": start,
                "stop": stop,
                "sections": {
                    "metric": {
                        "points": 120,
                        "series": [
                            "cpu_user", "cpu_sys", "cpu_iowait", "cpu_steal", "cpu_idle",
                            "load_1m", "mem_total_kib", "mem_available_kib", "mem_free_kib",
                            "cached_kib", "buffers_kib", "swap_total_kib", "swap_free_kib",
                            "proc_count",
                        ],
                    }
                },
            }
            query = http_json(
                f"{base}/api/v1/archives/machine/{VAST_MACHINE}/query",
                token, payload, timeout=20)
            metric = query.get("sections", {}).get("metric", {})
            times = metric.get("t") or []
            channels = metric.get("channels") or {}
            if not times or not channels:
                raise RuntimeError("no telemetry samples in last 6h")

            def avg(name):
                vals = channels.get(name, {}).get("avg") or []
                return float(vals[-1]) if vals else None

            idx = -1
            cpu_idle = avg("cpu_idle")
            if cpu_idle is None:
                raise RuntimeError("CPU telemetry incomplete")
            cpu_util = round(max(0.0, min(100.0, 100.0 - cpu_idle)), 1)
            total_kib = avg("mem_total_kib") or 0
            available_kib = avg("mem_available_kib") or 0
            used_kib = max(0.0, total_kib - available_kib)
            gib = lambda kib: round((kib or 0) / (1024 * 1024), 1) if kib is not None else None
            info = {
                "ok": True,
                "machine_id": VAST_MACHINE,
                "ts": float(times[idx]),
                "cpu_util": cpu_util,
                "cpu_user": avg("cpu_user"),
                "cpu_system": avg("cpu_sys"),
                "cpu_iowait": avg("cpu_iowait"),
                "cpu_steal": avg("cpu_steal"),
                "cpu_idle": cpu_idle,
                "load_1m": avg("load_1m"),
                "proc_count": avg("proc_count"),
                "ram_total_gib": gib(total_kib),
                "ram_used_gib": gib(used_kib),
                "ram_used_pct": round(100.0 * used_kib / total_kib, 1) if total_kib else None,
                "ram_available_gib": gib(available_kib),
                "ram_free_gib": gib(avg("mem_free_kib")),
                "ram_cached_gib": gib(avg("cached_kib")),
                "ram_buffers_gib": gib(avg("buffers_kib")),
                "swap_total_gib": gib(avg("swap_total_kib")),
                "swap_free_gib": gib(avg("swap_free_kib")),
                "source": "Vast machine telemetry archive",
            }
        except Exception as e:
            info = {"ok": False, "machine_id": VAST_MACHINE, "error": str(e)[:140]}
        with system_lock:
            system.clear(); system.update(info)
        time.sleep(60)

def vast_poll():
    while True:
        try:
            if not VAST_KEY:
                raise RuntimeError("VAST_API_KEY not set")
            cs = vast_fetch("/contracts/").get("contracts", [])
            run = [c for c in cs if c.get("state") == "running"]
            slots = sorted({int(s) for c in run for s in (c.get("gpu_slots") or [])})
            mach = vast_fetch("/")
            if isinstance(mach, list): mach = mach[0] if mach else {}
            num = int(mach.get("num_gpus") or NGPU)
            rented_n = min(num, sum(int(c.get("num_gpus") or 0) for c in run))
            rates = [(float(c.get("gpu_price_dph") or 0), int(c.get("num_gpus") or 0)) for c in run]
            price = round(sum(p * n for p, n in rates) / max(1, sum(n for _, n in rates)), 2) if rates else None
            eh = float(mach.get("earn_hour") or 0)
            ed = float(mach.get("earn_day") or 0)
            info = dict(ok=True, machine_id=VAST_MACHINE, hostname=mach.get("hostname"),
                        num_gpus=num,
                        rented=rented_n,
                        slots=slots,
                        contracts=len(run),
                        rental_types=sorted({c.get("rental_type") for c in run if c.get("rental_type")}),
                        earn_hour=round(eh, 2),
                        earn_day=round(ed, 2),
                        rev_hour=round(eh, 2), rev_hour_gpu=round(eh / max(1, rented_n), 2),
                        rev_day=round(ed, 2), rev_day_gpu=round(ed / max(1, rented_n), 2),
                        listed=bool(mach.get("listed")),
                        reliability=round(float(mach.get("reliability2") or 0) * 100, 2),
                        verification=mach.get("verification"),
                        geo=mach.get("geolocation"), ip=mach.get("public_ipaddr"),
                        vm=bool(mach.get("vms_enabled")),
                        vol_gb=round(float(mach.get("volume_total_size") or 0), 1),
                        cuda=mach.get("cuda_max_good"),
                        flops=round(float(mach.get("total_flops") or 0), 2),
                        vram=round(float(mach.get("gpu_ram") or 0) / 1000, 1),
                        gpu_bw=mach.get("gpu_mem_bw"),
                        ports=mach.get("direct_port_count"),
                        net_up=mach.get("inet_up"), inet_down=mach.get("inet_down"),
                        cpu=mach.get("cpu_name"), cores=mach.get("cpu_cores"),
                        ram=round(float(mach.get("cpu_ram") or 0) / 1000, 0),
                        disk=mach.get("disk_name"), disk_bw=mach.get("disk_bw"),
                        disk_alloc=mach.get("alloc_disk_space"), disk_total=mach.get("max_disk_space"),
                        mobo=mach.get("mobo_name"), pci_gen=mach.get("pci_gen"),
                        lanes=mach.get("gpu_lanes"), pcie_bw=mach.get("pcie_bw"),
                        occ=(mach.get("gpu_occupancy") or "").split(),
                        running=dict(d=int(mach.get("current_rentals_running_on_demand") or 0),
                                     i=int(mach.get("current_rentals_running_interruptible") or 0),
                                     r=int(mach.get("current_rentals_running_reserved") or 0)),
                        stored=dict(d=int(mach.get("current_rentals_on_demand") or 0),
                                    i=int(mach.get("current_rentals_interruptible") or 0),
                                    r=int(mach.get("current_rentals_reserved") or 0)),
                        gpu_temp=mach.get("gpu_max_cur_temp"),
                        min_gpu=mach.get("listed_min_gpu_count"),
                        price_gpu=mach.get("listed_gpu_cost"),
                        rent_price_gpu=price,
                        gpu_name=mach.get("gpu_name"),
                        end_date=mach.get("client_end_date") or mach.get("end_date"),
                        ts=time.time())
            rent = gpu_perf.rent_view(cs, num, mach.get("listed_gpu_cost"))
            info["rent"] = rent
            with rent_lock:
                rent_meta["known"] = {str(c.get("contract_id")): max(1, int(c.get("num_gpus") or 1)) for c in cs}
                rent_meta["listed"] = mach.get("listed_gpu_cost")
                rent_meta["running_gpu"] = rent.get("running_gpu_dph")
                rent_meta["num"] = num
                rent_meta["gpu_name"] = mach.get("gpu_name")
            rent_add(rent["rented_gpus"], num, rent["gpu_hr"], rent["storage_hr"], rent["run_hr"])
        except Exception as e:
            info = dict(ok=False, machine_id=VAST_MACHINE, error=str(e)[:140], ts=time.time())
        with vast_lock:
            vast.clear(); vast.update(info)
        time.sleep(30)

raw_lock = threading.Lock()
raw = {"earnings": None, "active": None, "view": None, "pricing": None, "current": None,
       "error": "starting", "fetched": 0, "gpu_name": None}

def perf_fetch_once():
    q = urllib.parse.urlencode({"last_days": 30, "machid": VAST_MACHINE})
    earn = http_json("https://console.vast.ai/api/v0/users/current/machine-earnings/?" + q, VAST_KEY, timeout=40)
    token, base = vast_telemetry_session()
    meta = http_json(f"{base}/api/v1/archives/machine/{VAST_MACHINE}/meta", token)
    stop = int(meta["extent"]["end"])
    start = stop - 30 * 86400
    query = http_json(f"{base}/api/v1/archives/machine/{VAST_MACHINE}/query", token,
                      {"start": start, "stop": stop, "sections": {"conts": {}}}, timeout=60)
    conts = (query.get("sections") or {}).get("conts") or {}
    with vast_lock:
        gpu_name = vast.get("gpu_name") or rent_meta.get("gpu_name") or "RTX PRO 6000 Max-Q"
    name = urllib.parse.quote(gpu_name)
    now = int(time.time())
    pricing, current = None, []
    try:
        hist = http_json("https://console.vast.ai/api/v0/metrics/gpu/history/?gpu_name=" + name
                         + f"&start={now - 8 * 86400}&verified=yes&hosting_type=all", VAST_KEY, timeout=40)
        cur = http_json("https://console.vast.ai/api/v0/metrics/gpu/current/?verified=yes&hosting_type=all",
                        VAST_KEY, timeout=30)
        pricing = ((hist.get("gpus") or {}).get(gpu_name) or {}).get("pricing")
        current = cur.get("gpus") or []
    except Exception:
        pass
    with raw_lock:
        raw.update(earnings=earn.get("per_day") or [], active=conts.get("active") or [],
                   view=conts.get("view"), pricing=pricing, current=current,
                   error=None, fetched=time.time(), gpu_name=gpu_name)

def perf_poll():
    while True:
        try:
            if not VAST_KEY:
                raise RuntimeError("VAST_API_KEY not set")
            perf_fetch_once()
            time.sleep(600)
        except Exception as e:
            with raw_lock:
                raw["error"] = str(e)[:180]
            time.sleep(30)

def perf_body():
    with raw_lock:
        snap = {k: raw.get(k) for k in ("earnings", "active", "view", "pricing", "current", "error", "fetched", "gpu_name")}
    if not snap.get("fetched"):
        return {"ok": False, "error": snap.get("error") or "loading"}
    with rent_lock:
        samples = list(rent_samples)
        meta = dict(rent_meta)
        meta["known"] = dict(rent_meta["known"])
    try:
        body = gpu_perf.build(
            time.time(), meta.get("num") or NGPU, snap["earnings"], snap["active"], meta.get("known") or {},
            snap["view"], snap["pricing"], snap["current"], snap.get("gpu_name") or meta.get("gpu_name"),
            meta.get("listed"), meta.get("running_gpu"), samples)
        body["fetched"] = snap["fetched"]
        if snap.get("error"):
            body["note"] = (body.get("note") or "") + " Last refresh failed: " + snap["error"]
        return body
    except Exception as e:
        return {"ok": False, "error": str(e)[:180]}

def reader():
    while True:
        try:
            if HOST:
                cmd = ["ssh", "-i", KEY, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
                       "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2", "-o", "ConnectTimeout=8", HOST]
                if not KEY: cmd = [c for c in cmd if c not in ("-i", KEY)]
            else:
                cmd = SMI_CMD
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            batch = {}
            for line in p.stdout:
                f = [x.strip() for x in line.split(",")]
                if len(f) < 9: continue
                def n(v):
                    try: return float(v)
                    except ValueError: return None
                i = int(f[0])
                if i in batch:  # new sample began -> publish previous
                    publish(batch); batch = {}
                batch[i] = dict(index=i, name=f[1], power=n(f[2]), power_limit=n(f[3]), temp=n(f[4]),
                                util=n(f[5]), mem_used=n(f[6]), mem_total=n(f[7]), fan=n(f[8]))
                if len(batch) == NGPU: publish(batch); batch = {}
            p.wait()
        except Exception as e:
            publish(None, str(e))
        publish(None, "rig unreachable, retrying")
        time.sleep(3)

def publish(gpus, err=None):
    with cv:
        if gpus is not None:
            state.update(ts=time.time(), gpus=gpus, error=None); hist_add(gpus)
        else:
            state["error"] = err
        cv.notify_all()

def snap():
    with cv:
        base = {**state, "gpus": [state["gpus"][k] for k in sorted(state["gpus"])]}
    with vast_lock:
        base["vast"] = dict(vast)
    with system_lock:
        sys_state = dict(system)
    gpu_total = sum(g["power"] for g in base["gpus"] if g.get("power") is not None)
    if sys_state.get("ok") and base["gpus"]:
        util = sys_state.get("cpu_util") or 0
        sys_state["gpu_power_w"] = round(gpu_total, 1)
        sys_state["cpu_power_est_w"] = round(80 + 240 * util / 100, 0)
        sys_state["platform_power_est_w"] = 120
        sys_state["power_est_w"] = round(gpu_total + sys_state["cpu_power_est_w"] + 120, 0)
        sys_state["estimator"] = "measured GPU draw + estimated CPU package + 120 W platform/other"
    base["system"] = sys_state
    return json.dumps(base)

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, body, ct):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code); self.send_header("Content-Type", ct)
        self.send_header("Content-Length", str(len(b))); self.send_header("Cache-Control", "no-store")
        self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            html = open(os.path.join(HERE, "index.html"), "rb").read().replace(b"__TITLE__", TITLE.encode())
            self._send(200, html, "text/html; charset=utf-8")
        elif path == "/api/snapshot":
            self._send(200, snap(), "application/json")
        elif path == "/api/performance":
            self._send(200, json.dumps(perf_body()), "application/json")
        elif path == "/api/history":
            q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            h = max(1, min(168, int(q.get("hours", ["4"])[0]))); n = max(20, min(600, int(q.get("points", ["240"])[0])))
            self._send(200, json.dumps(hist_series(h, n)), "application/json")
        elif path == "/api/stream":
            self.send_response(200); self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store"); self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            try:
                last = None
                while True:
                    with cv:
                        cv.wait(timeout=5)
                    with vast_lock:
                        vts = vast.get("ts", 0)
                    key = (state["ts"], vts)
                    s = snap()
                    self.wfile.write((f"data: {s}\n\n" if key != last or state["error"] else ": keepalive\n\n").encode())
                    self.wfile.flush(); last = key
            except (BrokenPipeError, ConnectionResetError): pass
        else:
            self._send(404, "not found", "text/plain")

if __name__ == "__main__":
    if not VAST_MACHINE:
        print("warning: VAST_MACHINE_ID is not set; Vast panels will show errors")
    hist_load()
    rent_load()
    threading.Thread(target=reader, daemon=True).start()
    threading.Thread(target=vast_poll, daemon=True).start()
    threading.Thread(target=system_poll, daemon=True).start()
    threading.Thread(target=perf_poll, daemon=True).start()
    ThreadingHTTPServer((BIND, PORT), H).serve_forever()
