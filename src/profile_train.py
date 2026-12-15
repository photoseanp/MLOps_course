"""DVC stage `profile`: PyTorch Profiler (CPU time) + psutil (RSS memory).

Run: uv run python -m src.profile_train
"""

import json
import time
from pathlib import Path

import psutil
from torch.profiler import ProfilerActivity, profile

from src.pipeline import load_params, train


def main() -> None:
    params = load_params()
    process = psutil.Process()
    rss = [process.memory_info().rss]
    started = time.perf_counter()
    with profile(
        activities=[ProfilerActivity.CPU], profile_memory=True, record_shapes=True
    ) as prof:
        train(**params, callback=lambda *_: rss.append(process.memory_info().rss))
    metrics = {
        "profile_seconds": round(time.perf_counter() - started, 3),
        "sampled_peak_rss_mb": round(max(rss) / 1024**2, 2),
    }
    out = Path("artifacts")
    out.mkdir(exist_ok=True)
    (out / "profile.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    table = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15)
    (out / "profile.txt").write_text(table, encoding="utf-8")
    prof.export_chrome_trace(str(out / "trace.json"))
    print(metrics)


if __name__ == "__main__":
    main()
