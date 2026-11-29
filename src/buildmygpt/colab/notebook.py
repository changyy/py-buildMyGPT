"""產生 Colab A100 訓練用 notebook（.ipynb）。

流程：檢查 GPU → 掛載 Drive → 安裝 buildMyGPT → clone 私有 workspace（可選）
→ 從 Drive 複製資料到本機 SSD → 訓練（ckpt/log 直接寫進 Drive）→ 結果回寫 workspace（可選）→ 釋放 runtime。
GitHub token 只從 Colab Secrets 讀取（左側鑰匙圖示，名稱預設 GH_TOKEN），不寫進 notebook。
"""
import json

PARAMS = '''# @title 參數
DATASET = "shakespeare_char"              # 資料：Drive 上 {DRIVE_ROOT}/data/<DATASET>/；沒有的話依 PREPARE 在 Colab 現場產生
PREPARE = "auto"                          # Drive 沒有資料時的產生方式："auto"（shakespeare_char→shakespeare、tang→poetry）、
                                          # 或 prepare 參數如 "poetry --collection song --author 蘇軾"；"" = 一定要從 Drive 讀
CONFIG = "configs/shakespeare_char_a100.py"  # workspace 內的 config 檔；沒有 workspace 時可填內建名稱，如 "shakespeare_char_a100"
RUN_NAME = "shakespeare_char_a100"        # 輸出到 {DRIVE_ROOT}/runs/<RUN_NAME>/
EXTRA_ARGS = ""                           # 例如 "max_iters=2000 time_budget_min=30"
DRIVE_ROOT = "/content/drive/MyDrive/buildMyGPT"
WORKSPACE_REPO = ""                       # 私有 workspace，例如 "github.com/<you>/<workspace>"；留空則不 clone
WORKSPACE_SUBDIR = ""                     # workspace 在 repo 的子目錄時填，例如 "mineGPT"
PACKAGE_SPEC = "buildMyGPT"             # 套件尚未上 PyPI 時可改成 "git+https://{token}@github.com/<owner>/py-buildMyGPT.git"
GH_TOKEN_SECRET = "GH_TOKEN"              # Colab Secrets 名稱（fine-grained token，只給需要的 repo、Contents 權限）
PUSH_RESULTS = False                      # True：把 log.jsonl / sample.txt 複製進 workspace 並 git push
AUTO_RELEASE = True                       # 結束後自動釋放 runtime，避免空燒 compute units
'''

CELLS = [
    ("markdown", "# buildMyGPT · Colab A100 training run\n\n"
                 "1. 確認 **執行階段類型** 選 A100 GPU\n"
                 "2. 第一次測試：參數都不用改，直接 **執行階段 › 全部執行**（在 Colab 現場產生 tiny shakespeare、用內建 A100 config）；"
                 "正式跑自己的資料時再改下方參數\n"
                 "3. 斷線時：重新連線後再全部執行一次（config 設 `init_from = \"resume\"` 會從 Drive 上的 ckpt 接著跑）"),
    ("code", PARAMS),
    ("code", '''import subprocess, torch
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
assert torch.cuda.is_available(), "沒有 GPU：請到 執行階段 › 變更執行階段類型 選 A100"
print(torch.cuda.get_device_name(), "bf16:", torch.cuda.is_bf16_supported())'''),
    ("code", '''from google.colab import drive
drive.mount("/content/drive")
import os
os.makedirs(f"{DRIVE_ROOT}/runs", exist_ok=True)'''),
    ("code", '''import os, subprocess

def gh_token():
    try:
        from google.colab import userdata
        return userdata.get(GH_TOKEN_SECRET)
    except Exception:
        return ""

def run(cmd, secret=""):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    out = (r.stdout + r.stderr).replace(secret, "***") if secret else r.stdout + r.stderr
    print(out[-3000:])
    if r.returncode:
        raise RuntimeError(f"command failed ({r.returncode})")

tok = gh_token() if ("{token}" in PACKAGE_SPEC or WORKSPACE_REPO) else ""
run(f"pip install -q '{PACKAGE_SPEC.format(token=tok)}'", tok)
run("buildmygpt doctor")'''),
    ("code", '''WS = "/content/workspace"
if WORKSPACE_REPO:
    if not os.path.exists(WS):
        run(f"git clone -q --depth 1 https://x-access-token:{tok}@{WORKSPACE_REPO}.git {WS}", tok)
    else:
        run(f"git -C {WS} pull -q", tok)
else:
    os.makedirs(WS, exist_ok=True)
PROJ = os.path.join(WS, WORKSPACE_SUBDIR)
%cd {PROJ}'''),
    ("code", '''# Drive(FUSE) 讀取慢：先複製到 VM 本機 SSD 再訓練
SRC, DST = f"{DRIVE_ROOT}/data/{DATASET}", f"/content/data/{DATASET}"
prep = {"shakespeare_char": "shakespeare", "tang": "poetry"}.get(DATASET, "") if PREPARE == "auto" else PREPARE
if os.path.exists(f"{SRC}/train.bin"):
    run(f"mkdir -p {DST} && cd {SRC} && cp train.bin val.bin meta.pkl $(ls pairs_* 2>/dev/null) {DST}/ && ls -la {DST}")
elif prep:
    # 以時間換空間：不佔 Drive，直接在這台 VM 下載並產生（全唐詩約 1 分鐘，內建指紋會驗證資料一致）
    run(f"buildmygpt prepare {prep} --out {DST}")
else:
    raise FileNotFoundError(f"找不到 {SRC}/train.bin：設定 PREPARE，或先在本機 prepare 後上傳（buildmygpt drive push {DATASET}）")'''),
    ("code", '''OUT = f"{DRIVE_ROOT}/runs/{RUN_NAME}"
!buildmygpt train {CONFIG} data_dir={DST} out_dir={OUT} {EXTRA_ARGS}'''),
    ("code", '''import shutil
run(f"buildmygpt summary {OUT}")  # JOURNAL.md 草稿：數字全部來自 log.jsonl
if PUSH_RESULTS and WORKSPACE_REPO:
    dst = f"{PROJ}/notes/runs/{RUN_NAME}"
    os.makedirs(dst, exist_ok=True)
    run(f"buildmygpt summary {OUT} > {dst}/summary.md")
    for name in ["log.jsonl", "sample.txt"]:
        if os.path.exists(f"{OUT}/{name}"):
            shutil.copy(f"{OUT}/{name}", dst)
    run(f"cd {PROJ} && git add notes/runs/{RUN_NAME} && git -c user.name=colab -c user.email=colab@localhost "
        f"commit -q -m 'results: {RUN_NAME}' && git push -q", tok)'''),
    ("code", '''# 釋放 runtime：ckpt / log 都已在 Drive 上
if AUTO_RELEASE:
    from google.colab import runtime
    runtime.unassign()'''),
]


def build() -> dict:
    cells = []
    for kind, src in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "A100", "machine_shape": "hm", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def write(path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(build(), f, indent=1, ensure_ascii=False)
    return path
