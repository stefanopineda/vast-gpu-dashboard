"""Pure rental math for the GPU dashboard.

100% utilization is every GPU on the rig rented for the whole UTC day.
Past days come from Vast container runtime. A contract still on the machine
uses its real GPU count. A contract that has already disappeared counts as
one GPU, so those days can sit a little low. Samples of the live slot count
replace that estimate as soon as they exist.
"""
import time

MONTH_H = 30 * 24  # Vast per-contract earn_hour matches GB * $/GB-month / 720
STEP = 15 * 60


def storage_hourly(disk_gb, price_per_gb_month):
    return float(disk_gb or 0) * float(price_per_gb_month or 0) / MONTH_H


def _money(n):
    return round(float(n or 0), 4)


def rent_view(contracts, num_gpus, listed_gpu=None):
    """Live run rate from host contracts. Running GPUs earn gpu_price_dph.
    Stopped contracts keep the disk charge and release the GPUs."""
    num_gpus = int(num_gpus or 0)
    per = {
        i: {"slot": i, "state": "free", "gpu_dph": None, "contract_id": None,
            "disk_gb": None, "storage_hr": 0.0}
        for i in range(num_gpus)
    }
    running, stored = [], []
    gpu_hr = stor_run = stor_held = run_hr = 0.0
    slots = set()
    unassigned = 0
    for c in contracts or []:
        state = c.get("state") or ""
        n = int(c.get("num_gpus") or 0)
        owned = [int(s) for s in (c.get("gpu_slots") or []) if str(s).lstrip("-").isdigit()]
        gpu_dph = float(c.get("gpu_price_dph") or 0)
        disk = float(c.get("disk_size_gb") or 0)
        sh = storage_hourly(disk, c.get("disk_price_dpgbm"))
        eh = float(c.get("earn_hour") or 0)
        active = state == "running"
        gh = gpu_dph * n if active else 0.0
        item = {
            "id": c.get("contract_id"),
            "state": state,
            "type": c.get("rental_type"),
            "slots": owned,
            "num_gpus": n,
            "gpu_dph": round(gpu_dph, 4),
            "gpu_hr": round(gh, 4),
            "disk_gb": round(disk, 1),
            "storage_hr": round(sh, 4),
            "earn_hour": round(eh, 4),
        }
        run_hr += eh
        if active:
            running.append(item)
            gpu_hr += gh
            stor_run += sh
            if owned:
                slots.update(s for s in owned if 0 <= s < num_gpus)
            else:
                unassigned += n
            for s in owned:
                if s not in per:
                    continue
                per[s] = {
                    "slot": s, "state": "running", "gpu_dph": round(gpu_dph, 4),
                    "contract_id": c.get("contract_id"),
                    "disk_gb": round(disk, 1) if n <= 1 else None,
                    "storage_hr": round(sh, 4) if n <= 1 else 0.0,
                }
        else:
            stored.append(item)
            stor_held += sh
    rented = min(num_gpus, len(slots) + unassigned) if num_gpus else 0
    storage_hr = stor_run + stor_held
    other = run_hr - gpu_hr - storage_hr
    if -0.05 < other < 0:
        storage_hr = max(0.0, storage_hr + other)
        other = 0.0
    running.sort(key=lambda r: (min(r["slots"]) if r["slots"] else 99, r["id"] or 0))
    stored.sort(key=lambda r: -r["storage_hr"])
    rates = [g["gpu_dph"] for g in per.values() if g["state"] == "running" and g["gpu_dph"] is not None]
    return {
        "gpu_hr": round(gpu_hr, 4),
        "storage_hr": round(storage_hr, 4),
        "storage_running_hr": round(stor_run, 4),
        "storage_held_hr": round(stor_held, 4),
        "other_hr": round(max(0.0, other), 4),
        "run_hr": round(gpu_hr + storage_hr + max(0.0, other), 4),
        "rented_gpus": rented,
        "num_gpus": num_gpus,
        "occ_now": round(100.0 * rented / num_gpus, 1) if num_gpus else None,
        "gpus": [per[i] for i in range(num_gpus)],
        "running": running,
        "stored": stored,
        "running_n": len(running),
        "stored_n": len(stored),
        "listed_gpu": listed_gpu,
        "running_gpu_dph": round(sum(rates) / len(rates), 4) if rates else None,
    }


def earnings_rows(per_day, now):
    today = int(now // 86400)
    rows = []
    for d in per_day or []:
        day = int(d["day"])
        gpu = float(d.get("gpu_earn") or 0)
        sto = float(d.get("sto_earn") or 0)
        bw = float(d.get("bwu_earn") or 0) + float(d.get("bwd_earn") or 0)
        rel = d.get("reliability")
        partial = day == today
        rows.append({
            "day": day,
            "date": time.strftime("%Y-%m-%d", time.gmtime(day * 86400)),
            "gpu": round(gpu, 2),
            "storage": round(sto, 2),
            "bandwidth": round(bw, 2),
            "total": round(gpu + sto + bw, 2),
            "reliability": None if partial or rel is None else round(float(rel) * 100, 2),
            "partial": partial,
        })
    rows.sort(key=lambda r: r["day"])
    return rows


def runs_from_conts(active):
    out = []
    for c in active or []:
        spans = []
        for run in c.get("runs") or []:
            try:
                a = int(run["start"]); b = int(run["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if b > a:
                spans.append((a, b))
        if spans:
            out.append((str(c.get("id")), spans))
    return out


def _segments(runs, known):
    segs = []
    for cid, spans in runs or []:
        g = int(known.get(str(cid), 1) or 1)
        for a, b in spans:
            segs.append((a, b, g))
    return segs


def _count_at(segs, t, cap):
    n = 0
    for a, b, g in segs:
        if a <= t < b:
            n += g
            if n >= cap:
                return cap
    return n


def _local_mean(samples, t, step):
    vals = [row[1] for row in samples if t <= row[0] < t + step]
    if not vals:
        return None
    return sum(vals) / len(vals)


def _walk(t0, t1, step, segs, samples, cap, containers=True):
    """One rented-GPU count per step. Local slot samples win. Without a
    container archive, a bucket with no sample stays None instead of zero."""
    pts = []
    used = 0
    known = 0
    t = t0
    while t < t1:
        local = _local_mean(samples, t, step)
        if local is not None:
            n = min(cap, local)
            used += 1
            known += 1
        elif containers:
            n = _count_at(segs, t, cap)
            known += 1
        else:
            n = None
        pts.append((t, n))
        t += step
    present = [(t, n) for t, n in pts if n is not None]
    if not present:
        src = None
    elif used == 0:
        src = "containers"
    elif used == known:
        src = "slots"
    else:
        src = "mixed"
    return pts, src


def attach_occupancy(days, runs, known, num_gpus, view, now, rent_samples, step=STEP):
    num_gpus = int(num_gpus or 0) or 1
    segs = _segments(runs, known)
    samples = sorted(rent_samples or [], key=lambda r: r[0])
    view_start = view[0] if view else None
    view_end = view[1] if view else None
    for d in days:
        start = d["day"] * 86400
        end = start + 86400
        limit = min(end, now)
        t0, t1 = start, limit
        if view_start is not None:
            t0 = max(t0, int(view_start))
        if view_end is not None:
            t1 = min(t1, int(view_end))
        # Live slot samples still count when the container archive has a hole.
        containers = view_start is not None
        local_lo = next((row[0] for row in samples if start <= row[0] < limit), None)
        if local_lo is not None:
            t0 = min(t0, int(local_lo))
        if not containers and local_lo is None:
            d.update(occ=None, occ_source=None, occ_full=False, gpu_hours=None)
            continue
        if t1 - t0 < step:
            d.update(occ=None, occ_source=None, occ_full=False, gpu_hours=None)
            continue
        pts, src = _walk(t0, t1, step, segs, samples, num_gpus, containers=containers)
        present = [(t, n) for t, n in pts if n is not None]
        target = limit - start
        if not present or not target:
            d.update(occ=None, occ_source=None, occ_full=False, gpu_hours=None)
            continue
        covered = len(present) * step
        avg_n = sum(n for _, n in present) / len(present)
        d["occ"] = round(100.0 * avg_n / num_gpus, 1)
        d["occ_source"] = src
        d["occ_full"] = covered >= 0.9 * target
        d["gpu_hours"] = round(avg_n * min(covered, target) / 3600.0, 2)
    return days


def build_timeline(now, runs, known, num_gpus, rent_samples, hours=48, step=STEP, containers=True):
    num_gpus = int(num_gpus or 0) or 1
    t1 = now
    t0 = now - hours * 3600
    pts, _ = _walk(t0, t1, step, _segments(runs, known), rent_samples or [], num_gpus, containers=containers)
    return [{"t": int(t), "rented": None if n is None else round(n, 2), "n": num_gpus} for t, n in pts]


def _avg(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(sum(vals) / len(vals), 2) if vals else None


def summarize(days):
    complete = [d for d in days if not d.get("partial")]
    today = next((d for d in reversed(days) if d.get("partial")), None)
    last7 = complete[-7:]
    last30 = complete[-30:]
    occ7 = [d for d in last7 if d.get("occ") is not None and d.get("occ_full")]
    occ30 = [d for d in last30 if d.get("occ") is not None and d.get("occ_full")]
    hours7 = round(sum(d.get("gpu_hours") or 0 for d in occ7), 2)
    gpu7 = round(sum(d["gpu"] for d in occ7), 2)
    return {
        "earn_today": today["total"] if today else None,
        "gpu_today": today["gpu"] if today else None,
        "occ_today": today.get("occ") if today else None,
        "earn_7d": round(sum(d["total"] for d in last7), 2),
        "earn_30d": round(sum(d["total"] for d in last30), 2),
        "gpu_7d": round(sum(d["gpu"] for d in last7), 2),
        "storage_7d": round(sum(d["storage"] for d in last7), 2),
        "bandwidth_7d": round(sum(d["bandwidth"] for d in last7), 2),
        "occ_7d": _avg(occ7, "occ"),
        "occ_30d": _avg(occ30, "occ"),
        "rel_7d": _avg(last7, "reliability"),
        "rel_30d": _avg(last30, "reliability"),
        "gpu_hours_7d": hours7,
        "realized_gpu_hr_7d": round(gpu7 / hours7, 3) if hours7 else None,
        "complete_days": len(complete),
    }


def price_series(pricing, step=3 * 3600):
    if not pricing:
        return []
    ts = pricing.get("timestamps") or []
    keys = ("rented_median", "rented_p10", "rented_p90", "avail_median", "avail_p10")
    cols = {k: pricing.get(k) or [] for k in keys}
    out = []
    bucket = None
    hold = None
    def emit(item):
        if item:
            out.append(item)
    for i, t in enumerate(ts):
        b = int(t) // step
        item = {"t": int(t)}
        for k, col in cols.items():
            if i < len(col) and isinstance(col[i], (int, float)):
                item[k] = round(float(col[i]), 4)
        if bucket is None:
            bucket = b
        if b != bucket:
            emit(hold)
            bucket = b
        hold = item
    emit(hold)
    return out


def market_now(current_gpus, gpu_name):
    for g in current_gpus or []:
        if g.get("gpu_name") == gpu_name:
            return {
                "gpu_name": gpu_name,
                "rented_median": g.get("price_median"),
                "rented_p10": g.get("price_p10"),
                "rented_p90": g.get("price_p90"),
                "usage": g.get("usage"),
            }
    return {"gpu_name": gpu_name}


def build(now, num_gpus, per_day, conts_active, known, view, pricing, current_gpus,
          gpu_name, listed_gpu, running_gpu_dph, rent_samples):
    days = earnings_rows(per_day, now)
    runs = runs_from_conts(conts_active)
    have_containers = conts_active is not None and view is not None
    attach_occupancy(days, runs, known, num_gpus, view if have_containers else None, now, rent_samples)
    market = market_now(current_gpus, gpu_name)
    market["listed"] = listed_gpu
    market["running_gpu_dph"] = running_gpu_dph
    return {
        "ok": True,
        "now": int(now),
        "num_gpus": num_gpus,
        "days": days,
        "summary": summarize(days),
        "market": market,
        "price": price_series(pricing),
        "timeline": build_timeline(now, runs, known, num_gpus, rent_samples, containers=have_containers),
        "note": (
            "100% is every GPU rented for the whole UTC day. "
            "Days already in the slot log use the live rented count. "
            "Earlier days use Vast container runtime. A rental that has ended "
            "and left the machine is counted as one GPU."
        ),
    }
