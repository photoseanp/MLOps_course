# Runs INSIDE the cluster: kubectl exec -i mlops-client -- python -u - < check_rollout.py
import json
import time
import urllib.request

URL = "http://mlops-serve/health"
TOTAL = 150
errors = 0
versions: dict[str, int] = {}
for i in range(TOTAL):
    try:
        with urllib.request.urlopen(URL, timeout=2) as r:
            v = json.loads(r.read())["version"]
            versions[v] = versions.get(v, 0) + 1
    except Exception as exc:
        errors += 1
        print(f"request {i}: {exc}")
    time.sleep(0.2)
print(f"total={TOTAL} errors={errors} versions={versions}")
