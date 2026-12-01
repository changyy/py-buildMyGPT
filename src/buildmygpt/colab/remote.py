"""全程在 terminal 用 Colab GPU：透過官方 Colab CLI（`colab`，pip/uv 套件 google-colab-cli）。

  buildmygpt colab run tang_char_a100 --gpu A100
  buildmygpt colab run shakespeare_char_a100 --gpu A100 --run a100_smoke max_iters=200
  buildmygpt colab run tang_char_a100 --dry-run          # 只產生 job.py，不開機、不花運算單元

流程（每一步都是本機呼叫 `colab` 指令）：
  colab usage                       記下開始前的運算單元
  colab new -s <session> --gpu A100 開一台 VM
  colab exec -s <session> -f job.py 在 VM 上：安裝 buildMyGPT → 準備資料 → 訓練 → 把結果檔印在輸出裡
  colab stop -s <session>           一定會執行（try/finally），避免空燒點數
  colab usage                       記下結束後的運算單元

設計重點：只依賴 `colab exec` 這一個有清楚規格的指令。
- 套件：給 --wheel 時把 wheel 用 base64 嵌進 job.py（套件還沒上 PyPI 也能用，不需要 GitHub token）；否則 pip install buildMyGPT==<目前版本>
- 資料：公開資料（tiny shakespeare、全唐詩）直接在 VM 上產生；自己的小型資料可用 --upload-data 一併嵌入
- 結果：job.py 最後把 log.jsonl / sample.txt 夾在標記中間印出來，本機從輸出還原成 runs/<run>/ 下的檔案
"""
import base64
import datetime as _dt
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .._version import __version__

FILE_BEGIN = "=====BUILDMYGPT-FILE {path}====="
FILE_END = "=====BUILDMYGPT-END====="
RE_FILE = re.compile(r"^=====BUILDMYGPT-FILE (.+?)=====\n(.*?)^=====BUILDMYGPT-END=====$", re.S | re.M)
PUBLIC_PREPARE = {"shakespeare_char": "shakespeare", "tang": "poetry", "song": "poetry --collection song",
                  "tang_song": "poetry --collection tang+song"}
MAX_EMBED_MB = 40


def _config_data_dir(config, overrides):
    from ..nanogpt.train import parse_config
    return parse_config([config, *overrides])["data_dir"]


def build_job(config, overrides, run, wheel=None, prepare="auto", upload_data=False, workdir="/content/buildmygpt"):
    """產生在 Colab VM 上執行的 Python 程式碼（字串）。"""
    data_dir = _config_data_dir(config, overrides)
    name = os.path.basename(os.path.normpath(data_dir))
    if prepare == "auto":
        prepare = PUBLIC_PREPARE.get(name, "")
    payload = {}
    if wheel:
        payload["wheel"] = (os.path.basename(wheel), base64.b64encode(Path(wheel).read_bytes()).decode())
    if upload_data:
        files = {f.name: base64.b64encode(f.read_bytes()).decode()
                 for f in sorted(Path(data_dir).glob("*")) if f.is_file() and f.suffix in {".bin", ".pkl", ".npy", ".json"}}
        size = sum(len(v) for v in files.values()) * 3 / 4 / 1e6
        if size > MAX_EMBED_MB:
            raise SystemExit(f"{data_dir} is {size:.0f} MB — too large to embed; put it on Drive or use public data")
        payload["data"] = files
    if not prepare and not upload_data:
        raise SystemExit(f"data_dir {data_dir!r} is not a public dataset; pass --prepare '<prepare args>' or --upload-data")
    spec = None if wheel else f"buildMyGPT=={__version__}"
    train_args = [config if not os.path.exists(config) else os.path.basename(config), f"data_dir=data/{name}",
                  f"out_dir=runs/{run}", *overrides]
    config_src = Path(config).read_text(encoding="utf-8") if os.path.exists(config) else None
    # 寫進 Python 程式碼的值一律用 repr（json.dumps 會把 None 寫成 null）
    return JOB_TEMPLATE.format(
        payload=json.dumps(payload), spec=repr(spec), workdir=repr(workdir), name=repr(name),
        prepare=repr(prepare), train_args=repr(train_args), run=repr(run),
        config_name=repr(os.path.basename(config)), config_src=repr(config_src),
        begin=repr(FILE_BEGIN), end=repr(FILE_END))


JOB_TEMPLATE = r'''# buildMyGPT remote job (generated) — runs inside the Colab kernel
import base64, json, os, shlex, subprocess, sys, time
PAYLOAD = json.loads({payload!r})
SPEC, WORKDIR, NAME, PREPARE = {spec}, {workdir}, {name}, {prepare}
TRAIN_ARGS, RUN, CONFIG_NAME, CONFIG_SRC = {train_args}, {run}, {config_name}, {config_src}
BEGIN, END = {begin}, {end}
T0 = time.time()

def sh(cmd, label):
    t = time.time()
    print(f"\n== {{label}}: {{cmd}}", flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")   # 子程序（訓練）的輸出即時傳回，而不是累積成一大塊
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    print(f"== {{label}} took {{time.time() - t:.1f}} s (exit {{rc}})", flush=True)
    if rc:
        raise SystemExit(rc)

LOCAL_TEST = os.environ.get("BUILDMYGPT_JOB_LOCAL_TEST") == "1"   # 在本機測 job 本身（不開 Colab）
WORKDIR = os.environ.get("BUILDMYGPT_JOB_WORKDIR", WORKDIR)
os.makedirs(WORKDIR, exist_ok=True)
os.chdir(WORKDIR)
if not LOCAL_TEST:
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", "gpu")
if "wheel" in PAYLOAD:
    whl, b64 = PAYLOAD["wheel"]
    open(whl, "wb").write(base64.b64decode(b64))
    sh(f"{{sys.executable}} -m pip install -q {{shlex.quote(whl)}}", "install")
else:
    sh(f"{{sys.executable}} -m pip install -q {{shlex.quote(SPEC)}}", "install")
sh("buildmygpt doctor", "doctor")
if "data" in PAYLOAD:
    os.makedirs(f"data/{{NAME}}", exist_ok=True)
    for fn, b64 in PAYLOAD["data"].items():
        open(f"data/{{NAME}}/{{fn}}", "wb").write(base64.b64decode(b64))
    print(f"data/{{NAME}}: {{len(PAYLOAD['data'])}} files from the Mac", flush=True)
elif not os.path.exists(f"data/{{NAME}}/train.bin"):
    sh(f"buildmygpt prepare {{PREPARE}} --out data/{{NAME}}", "prepare")
if CONFIG_SRC is not None:
    open(CONFIG_NAME, "w", encoding="utf-8").write(CONFIG_SRC)
sh("buildmygpt train " + " ".join(shlex.quote(a) for a in TRAIN_ARGS), "train")
sh(f"buildmygpt summary runs/{{RUN}}", "summary")
# 推論用的模型：只留權重（float16）與建模型需要的資訊，去掉 optimizer，檔案小很多，方便下載回本機
ck = f"runs/{{RUN}}/ckpt.pt"
if os.path.exists(ck):
    import torch
    full = torch.load(ck, map_location="cpu")
    slim = {{"model": {{k: (v.half() if v.is_floating_point() else v) for k, v in full["model"].items()}},
            "model_args": full["model_args"], "config": full["config"], "iter_num": full["iter_num"],
            "best_val_loss": full["best_val_loss"], "weights_only": True}}
    torch.save(slim, f"runs/{{RUN}}/model.pt")
    print(f"== model: runs/{{RUN}}/model.pt {{os.path.getsize(f'runs/{{RUN}}/model.pt') / 1e6:.1f}} MB (fp16 weights, best iter {{full['iter_num']}})", flush=True)
    print(f"== remote model path: {{os.path.abspath(f'runs/{{RUN}}/model.pt')}}", flush=True)
meta = f"data/{{NAME}}/meta.pkl"
if os.path.exists(meta):
    print(BEGIN.replace("FILE", "B64FILE").format(path=f"runs/{{RUN}}/meta.pkl"), flush=True)
    print(base64.b64encode(open(meta, "rb").read()).decode(), flush=True)
    print(END, flush=True)
for fn in ("log.jsonl", "sample.txt"):
    path = f"runs/{{RUN}}/{{fn}}"
    if os.path.exists(path):
        print(BEGIN.format(path=path), flush=True)
        print(open(path, encoding="utf-8").read().rstrip("\n"), flush=True)
        print(END, flush=True)
print(f"\n== job total {{time.time() - T0:.1f}} s", flush=True)
'''


RE_B64FILE = re.compile(r"^=====BUILDMYGPT-B64FILE (.+?)=====\n(.*?)^=====BUILDMYGPT-END=====$", re.S | re.M)


def extract_files(output, dest_root="."):
    """從 job 的輸出還原 runs/<run>/ 下的檔案（文字檔與 base64 的二進位檔）。回傳寫出的路徑。"""
    written = []
    for path, body in RE_FILE.findall(output):
        out = Path(dest_root) / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(body, encoding="utf-8")
        written.append(str(out))
    for path, body in RE_B64FILE.findall(output):
        out = Path(dest_root) / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(base64.b64decode("".join(body.split())))
        written.append(str(out))
    return written


def download_model(session, output, run_name):
    """關機前把 VM 上的 runs/<run>/model.pt 拉回本機 runs/<run>/ckpt.pt。遠端路徑寫法依序嘗試；失敗只警告。"""
    m = re.search(r"^== remote model path: (\S+)$", output, re.M)
    if not m:
        return None
    remote_abs = m.group(1)
    local = Path("runs") / run_name / "ckpt.pt"
    candidates = [remote_abs, remote_abs.removeprefix("/content/"), remote_abs.lstrip("/")]
    exe = shutil.which("colab")
    for remote in dict.fromkeys(candidates):
        print(f"$ colab download -s {session} {remote} {local}", flush=True)
        r = subprocess.run([exe, "download", "-s", session, remote, str(local)], capture_output=True, text=True,
                           stdin=subprocess.DEVNULL, timeout=1800)
        if r.returncode == 0 and local.exists() and local.stat().st_size > 0:
            print(f"downloaded {local} ({local.stat().st_size / 1e6:.1f} MB)", flush=True)
            return str(local)
        print(f"  not downloaded: {(r.stdout + r.stderr).strip().splitlines()[-1:] or ['?']}", flush=True)
    print("[buildmygpt] could not download the model; the training results above are still saved", flush=True)
    return None


def _colab(args, capture=False, check=True):
    exe = shutil.which("colab")
    if not exe:
        raise SystemExit("Colab CLI not found. Install it with `uv tool install google-colab-cli`, then run `colab usage` once to sign in.")
    print("$ colab " + " ".join(args), flush=True)
    if capture:
        r = subprocess.run([exe, *args], capture_output=True, text=True)
        if check and r.returncode:
            raise SystemExit(f"colab {args[0]} failed ({r.returncode}):\n{r.stdout}{r.stderr}")
        return r.stdout + r.stderr
    return subprocess.run([exe, *args], check=check).returncode


def classify_new_failure(text, gpu):
    """把 `colab new` 的失敗訊息翻成人看得懂的原因。"""
    t = text.lower()
    if "service unavailable" in t or " 503" in t:
        return f"no free {gpu} right now (Colab answered 503 Service Unavailable after its own retries)"
    if "toomanyassignments" in t or "too many" in t:
        return "too many active Colab sessions — run `colab sessions` and `colab stop -s <name>`"
    if "forbidden" in t or " 403" in t or "not entitled" in t or "quota" in t:
        return f"{gpu} is not available for this account / plan (or no compute units left)"
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return lines[-1][:200] if lines else "colab new failed"


def provision(session, gpus, timeout=900):
    """依序嘗試每種 GPU，回傳 (拿到的 GPU 或 None, 每次嘗試的紀錄)。失敗的嘗試不會產生計費。"""
    import time
    exe = shutil.which("colab")
    attempts = []
    for g in gpus:
        at = _dt.datetime.now().isoformat(timespec="seconds")   # 每次嘗試的時間：事後看哪些時段要得到 GPU
        print(f"[{at}] $ colab new -s {session} --gpu {g}    (Colab retries internally; this can take a few minutes)", flush=True)
        t = time.time()
        try:
            r = subprocess.run([exe, "new", "-s", session, "--gpu", g], capture_output=True, text=True,
                               stdin=subprocess.DEVNULL, timeout=timeout)
        except subprocess.TimeoutExpired:
            attempts.append({"gpu": g, "at": at, "ok": False, "s": round(time.time() - t, 1), "reason": f"no answer within {timeout} s"})
            print(f"[buildmygpt] {g}: no answer within {timeout} s — check `colab sessions` that nothing was left running", flush=True)
            continue
        out = (r.stdout + r.stderr).strip()
        if r.returncode == 0:
            attempts.append({"gpu": g, "at": at, "ok": True, "s": round(time.time() - t, 1)})
            print(out[-500:], flush=True)
            return g, attempts
        reason = classify_new_failure(out, g)
        attempts.append({"gpu": g, "at": at, "ok": False, "s": round(time.time() - t, 1), "reason": reason})
        print(f"[buildmygpt] {g} not started: {reason}. No compute units are used for a failed start.", flush=True)
    return None, attempts


def parse_duration(text):
    """'90' → 90 秒；'30m'、'2h'、'45s' 也可以。"""
    if text in (None, "", "0"):
        return 0
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smh]?)\s*", str(text))
    if not m:
        raise SystemExit(f"bad duration {text!r} — use seconds or e.g. 30m, 2h")
    return float(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600}[m.group(2)]


def provision_with_retry(session, gpus, retry_for=0, retry_every=300, sleep=None, now=None):
    """一輪依序試每種 GPU；都拿不到就等 retry_every 秒再來一輪，直到成功或超過 retry_for。等待期間不計費。"""
    import time
    sleep, now = sleep or time.sleep, now or time.time
    deadline = now() + retry_for
    attempts, rounds = [], 0
    while True:
        rounds += 1
        got, tried = provision(session, gpus)
        for t in tried:
            t["round"] = rounds
        attempts += tried
        if got:
            return got, attempts
        left = deadline - now()
        if left <= 0:
            return None, attempts
        wait = min(retry_every, left)
        print(f"[buildmygpt] round {rounds}: no {'/'.join(gpus)} free. Waiting {wait / 60:.1f} min before the next round "
              f"({left / 60:.0f} min left; waiting costs nothing; Ctrl+C to give up)", flush=True)
        sleep(wait)


def session_name(stamp, run_name):
    """Colab session 名稱：時間 + run 名稱 + 隨機尾碼。同一秒啟動兩個 run 也不會撞名（撞名會共用、互相關掉同一台 VM）。"""
    slug = re.sub(r"[^a-z0-9]+", "-", run_name.lower()).strip("-")[:24] or "run"
    return f"bmg-{stamp}-{slug}-{os.urandom(2).hex()}"


def run(config, overrides, gpu="L4", run_name=None, wheel=None, prepare="auto", upload_data=False, dry_run=False,
        retry_for=0, retry_every=300, download=True):
    if not dry_run:
        print("preflight:")
        if not print_checks(preflight(config, overrides, gpu, wheel, prepare, upload_data)):
            sys.exit(2)
        print()
    if wheel == "auto":
        wheel = build_wheel()
        print(f"built {wheel}")
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = run_name or f"{Path(config).stem}-{gpu.lower()}"
    out_dir = Path("runs") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    job = build_job(config, overrides, run_name, wheel=wheel, prepare=prepare, upload_data=upload_data)
    job_path = out_dir / "colab_job.py"
    job_path.write_text(job, encoding="utf-8")
    print(f"wrote {job_path} ({len(job) / 1e3:.0f} KB)")
    if dry_run:
        print("dry run: nothing was started on Colab. Test the job locally with: "
              f"python {job_path}  (it installs into the current environment)")
        return None

    session = session_name(stamp, run_name)
    gpus = [g.strip() for g in gpu.split(",") if g.strip()]
    record = {"run": run_name, "gpu_requested": gpus, "session": session, "config": config, "overrides": overrides}
    record["usage_before"] = _colab(["usage"], capture=True, check=False).strip()
    t0 = __import__("time").time()
    try:
        got, attempts = provision_with_retry(session, gpus, retry_for=retry_for, retry_every=retry_every)
    except KeyboardInterrupt:
        print("\n[buildmygpt] stopped while waiting for a GPU — nothing was started", flush=True)
        _colab(["stop", "-s", session], check=False)   # 萬一剛好在分配途中被中斷，確保不留下 VM
        sys.exit(130)
    record["provision_attempts"] = attempts
    record["provision_wait_s"] = round(__import__("time").time() - t0, 1)
    if not got:
        record["usage_after"] = _colab(["usage"], capture=True, check=False).strip()
        (out_dir / "colab_record.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        others = [g for g in ("L4", "A100", "G4", "H100") if g not in gpus]
        print(f"\nno GPU could be started ({', '.join(gpus)}); nothing ran and no compute units were used.\n"
              f"Colab had no free machine of that type — try again later, or add other types, e.g. "
              f"--gpu {','.join(gpus + others[:2])}. compute units now:\n{record['usage_after']}")
        sys.exit(3)
    record["gpu_used"] = got
    output = ""
    try:
        t1 = __import__("time").time()
        record["provision_s"] = round(t1 - t0, 1)
        exe = shutil.which("colab")
        print(f"$ colab exec -s {session} -f {job_path} --timeout 0", flush=True)
        proc = subprocess.Popen([exe, "exec", "-s", session, "-f", str(job_path), "--timeout", "0"],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        chunks = []
        for line in proc.stdout:
            print(line, end="", flush=True)
            chunks.append(line)
        record["exec_exit"] = proc.wait()
        record["exec_s"] = round(__import__("time").time() - t1, 1)
        output = "".join(chunks)
        if download and record["exec_exit"] == 0:
            t2 = __import__("time").time()
            record["model_downloaded"] = download_model(session, output, run_name)
            record["download_s"] = round(__import__("time").time() - t2, 1)
    finally:
        _colab(["stop", "-s", session], check=False)
        record["wall_s"] = round(__import__("time").time() - t0, 1)
        record["usage_after"] = _colab(["usage"], capture=True, check=False).strip()
        (out_dir / "colab_output.txt").write_text(output, encoding="utf-8")
        files = extract_files(output)
        record["files"] = files
        (out_dir / "colab_record.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nsaved {out_dir}/colab_output.txt, colab_record.json and {len(files)} result file(s)")
        print(f"compute units before:\n{record['usage_before']}\nafter:\n{record['usage_after']}")
        print("note: the balance can lag by a few minutes — run `buildmygpt colab usage` again later for the final number")
    if record.get("exec_exit"):
        sys.exit(record["exec_exit"])
    return record


# ---------------------------------------------------------------- preflight / usage / wheel

def usage(timeout=60):
    """`colab usage`：運算單元餘額與消耗速率。回傳 (ok, text)。未登入時 CLI 會要求貼授權碼，這裡不接受輸入，直接判定未登入。"""
    exe = shutil.which("colab")
    if not exe:
        return False, "Colab CLI not installed"
    try:
        r = subprocess.run([exe, "usage"], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, "colab usage timed out"
    text = (r.stdout + r.stderr).strip()
    if r.returncode or "accounts.google.com" in text or "authorization code" in text.lower():
        return False, text
    return True, text


def source_root():
    """套件是從原始碼目錄安裝時（例如 editable），回傳專案根目錄；否則 None。"""
    root = Path(__file__).resolve().parents[3]
    pp = root / "pyproject.toml"
    if pp.exists() and 'name = "buildMyGPT"' in pp.read_text(encoding="utf-8"):
        return root
    return None


def build_wheel(dest="runs/_wheel"):
    root = source_root()
    if not root:
        raise SystemExit("--wheel auto needs buildMyGPT installed from a source checkout")
    uv = shutil.which("uv")
    cmd = [uv, "build", "--wheel", "-o", str(Path(dest).resolve())] if uv else [sys.executable, "-m", "build", "--wheel", "-o", str(Path(dest).resolve())]
    shutil.rmtree(dest, ignore_errors=True)
    subprocess.run(cmd, cwd=root, check=True, capture_output=True)
    wheels = sorted(Path(dest).glob("buildmygpt-*.whl"))
    if not wheels:
        raise SystemExit(f"no wheel produced in {dest}")
    return str(wheels[-1])


def _on_pypi(version):
    import requests
    try:
        return requests.get(f"https://pypi.org/pypi/buildmygpt/{version}/json", timeout=10).status_code == 200
    except Exception:
        return None


def preflight(config, overrides, gpu="L4", wheel=None, prepare="auto", upload_data=False):
    """開機前把該檢查的都檢查完。回傳 [(ok, item, detail, fix)]，ok 為 None 表示只是提醒。"""
    checks = []
    exe = shutil.which("colab")
    checks.append((bool(exe), "Colab CLI", exe or "not found",
                   "uv tool install google-colab-cli   (official CLI, macOS / Linux)"))
    if exe:
        ok, text = usage()
        detail = " / ".join(l.strip() for l in text.splitlines() if l.strip())[:300] or "(no output)"
        checks.append((ok, "Colab login + compute units", detail,
                       "run `colab usage` once in your own terminal and paste the authorization code"))
    try:
        data_dir = _config_data_dir(config, overrides)
        checks.append((True, "config", f"{config} (data_dir={data_dir})", ""))
    except Exception as e:  # noqa: BLE001
        checks.append((False, "config", str(e), "use a builtin name (buildmygpt train --help-keys) or an existing .py"))
        return checks
    name = os.path.basename(os.path.normpath(data_dir))
    prep = PUBLIC_PREPARE.get(name, "") if prepare == "auto" else prepare
    if upload_data:
        files = [f for f in Path(data_dir).glob("*") if f.suffix in {".bin", ".pkl", ".npy", ".json"}]
        size = sum(f.stat().st_size for f in files) / 1e6
        ok = bool(files) and size <= MAX_EMBED_MB
        checks.append((ok, "data", f"upload {len(files)} files from {data_dir} ({size:.1f} MB)",
                       f"prepare {data_dir} locally first; the limit for embedding is {MAX_EMBED_MB} MB" if not ok else ""))
    elif prep:
        checks.append((True, "data", f"built on the VM: buildmygpt prepare {prep} (nothing to upload)", ""))
    else:
        checks.append((False, "data", f"{data_dir} is not a public dataset",
                       "pass --upload-data (small datasets) or --prepare '<prepare args>'"))
    if wheel == "auto":
        root = source_root()
        checks.append((bool(root), "package", f"wheel built from source {root}" if root else "not a source install",
                       "pass --wheel path/to/buildmygpt-*.whl"))
    elif wheel:
        checks.append((os.path.exists(wheel), "package", f"wheel {wheel}", "check the wheel path"))
    else:
        on = _on_pypi(__version__)
        checks.append((on, "package", f"pip install buildMyGPT=={__version__} " + {True: "(on PyPI)", False: "(NOT on PyPI)", None: "(PyPI unreachable)"}[on],
                       "pass --wheel auto (build from this source checkout) or --wheel <file>"))
    checks.append((None, "GPU", f"{gpu} requested — availability is not guaranteed; the VM is billed from `colab new` until `colab stop`", ""))
    return checks


def print_checks(checks):
    mark = {True: "OK  ", False: "MISS", None: "NOTE"}
    for ok, item, detail, fix in checks:
        print(f"[{mark[ok]}] {item:<28} {detail}")
        if ok is False and fix:
            print(f"       → {fix}")
    missing = [c for c in checks if c[0] is False]
    print("\nall set — ready to run" if not missing else f"\n{len(missing)} item(s) missing — fix them, then run again")
    return not missing


# ---------------------------------------------------------------- watch

def parse_usage(text):
    """`colab usage` 的輸出 → {"balance": 123.45, "rate": 2.33, "active": 1}（抓不到的欄位為 None）。"""
    def num(pattern, cast=float):
        m = re.search(pattern, text or "", re.I)
        return cast(m.group(1)) if m else None
    return {"balance": num(r"balance:\s*([\d.]+)"), "rate": num(r"rate:\s*([\d.]+)"),
            "active": num(r"assignments:\s*(\d+)", int)}


def sessions():
    exe = shutil.which("colab")
    if not exe:
        return ""
    try:
        r = subprocess.run([exe, "sessions"], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
    except subprocess.TimeoutExpired:
        return "(colab sessions timed out)"
    text = (r.stdout + r.stderr).strip()
    return "" if "no active sessions" in text.lower() else text


def watch(every=300, warn_after=5400, until_idle=False, log_path="runs/colab_watch.log", sleep=None, now=None,
          max_checks=None):
    """定期看餘額與執行中的 VM：有變化才印一行；VM 開太久就警告；--until-idle 在沒有 VM 時結束。全部檢查寫進 log。"""
    import time
    sleep, now = sleep or time.sleep, now or time.time
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    prev, active_since, warned, checks = None, None, False, 0
    print(f"watching Colab every {every / 60:.0f} min (log: {log_path}; Ctrl+C to stop)", flush=True)
    while True:
        checks += 1
        ok, text = usage()
        u = parse_usage(text) if ok else {"balance": None, "rate": None, "active": None}
        sess = sessions() if ok else ""
        stamp = _dt.datetime.fromtimestamp(now()).strftime("%Y-%m-%d %H:%M:%S")
        line = (f"{stamp}  balance {u['balance']}  rate {u['rate']}/h  active {u['active']}"
                + (f"  | {' / '.join(l.strip() for l in sess.splitlines())[:160]}" if sess else ""))
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + ("" if ok else f"  | usage failed: {text[:120]}") + "\n")
        state = (u["active"], sess) if ok else ("error", text[:80])
        if state != prev:
            print(line if ok else f"{stamp}  colab usage failed: {text[:200]}", flush=True)
            prev = state
        if u["active"]:
            if active_since is None:
                active_since = now()
            if not warned and now() - active_since >= warn_after:
                print(f"{stamp}  WARNING: a Colab VM has been running for {(now() - active_since) / 60:.0f} min "
                      f"(burning {u['rate']}/h). If nothing should be running: colab sessions, then colab stop -s <name>", flush=True)
                warned = True
        else:
            active_since, warned = None, False
            if until_idle and ok:
                print(f"{stamp}  no Colab VM running — done", flush=True)
                return u
        if max_checks and checks >= max_checks:
            return u
        sleep(every)
