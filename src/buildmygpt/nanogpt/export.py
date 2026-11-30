"""把訓練好的 run 打包成「拿來用」的精簡版：只留權重（預設 float16）＋詞典，放進一個自足的目錄。

  buildmygpt export runs/tang_char_mac_full                 # → runs/tang_char_mac_full-export/
  buildmygpt export runs/tang_char_mac_full -o ~/backup/tangGPT --fp32
  buildmygpt export runs/tang_char_mac_full --pack          # → runs/tang_char_mac_full.tar.xz（最小，含 manifest 與 sha256）
  buildmygpt export runs/tang_char_mac_full --zip           # → .zip（任何解壓工具都能開，但較大）
  buildmygpt import tang_char_mac_full.tar.xz               # → models/tang_char_mac_full/（驗證 sha256）

產出的目錄裡有 ckpt.pt（權重、模型形狀、設定，不含 optimizer）與 meta.pkl（詞典），
複製到任何裝了 buildMyGPT 的電腦，就能直接 `buildmygpt sample <目錄>` / `compose` / `complete`。
不含 optimizer，所以不能接著訓練；要接著訓練請保留原本的 ckpt.pt。
"""
import datetime as _dt
import hashlib
import json
import os
import pickle
import io
import shutil
import tarfile
import zipfile

FORMAT = "buildmygpt-model/1"
FILES = ("ckpt.pt", "meta.pkl", "log.jsonl", "sample.txt")



def usage_hint(model_dir):
    """任務模型用 complete；語言模型用 sample / compose。依 log.jsonl 記錄的 task 判斷
    （meta.pkl 有 pairs 不代表是任務模型：prepare poetry 的詞典本來就帶著詩題任務的設定）。"""
    task = "lm"
    try:
        for line in open(os.path.join(model_dir, "log.jsonl"), encoding="utf-8"):
            rec = json.loads(line)
            if rec.get("event") == "start":
                task = rec.get("config", {}).get("task", "lm")
    except (OSError, ValueError):
        pass
    if task == "pairs":
        try:
            end = pickle.load(open(os.path.join(model_dir, "meta.pkl"), "rb")).get("pairs", {}).get("end", "\n")
        except Exception:  # noqa: BLE001
            end = "\n"
        return f"buildmygpt complete {model_dir} --text '...'" + (" --max-tokens 80" if len(end) > 1 else "")
    return f"buildmygpt sample {model_dir} --start '...'   |   buildmygpt compose {model_dir} --title ..."


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_archive(folder, path, slim, vocab, name=None):
    """把匯出的資料夾包成單一檔案：檔案 + manifest.json（格式、版本、模型形狀、每個檔案的 sha256）。
    .tar.xz：xz 最高壓縮（float16 權重約剩 77%），macOS / Linux 內建 tar 就能解；
    .zip：標準 deflate，任何解壓工具都能開，但權重幾乎壓不動（約 92%）。"""
    from .._version import __version__

    files = [f for f in FILES if os.path.exists(os.path.join(folder, f))]
    manifest = {"format": FORMAT, "name": name or os.path.basename(os.path.normpath(folder)).removesuffix("-export"),
                "buildmygpt_version": __version__, "created": _dt.datetime.now().isoformat(timespec="seconds"),
                "model_args": slim["model_args"], "iter": slim["iter_num"], "best_val_loss": slim["best_val_loss"],
                "vocab_size": vocab, "files": {f: _sha256(os.path.join(folder, f)) for f in files}}
    data = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if path.endswith(".zip"):
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            z.writestr("manifest.json", data)
            for f in files:
                z.write(os.path.join(folder, f), f)
    else:
        with tarfile.open(path, "w:xz", preset=9) as t:
            info = tarfile.TarInfo("manifest.json")
            info.size, info.mtime = len(data), int(_dt.datetime.now().timestamp())
            t.addfile(info, io.BytesIO(data))
            for f in files:
                t.add(os.path.join(folder, f), arcname=f)
    return manifest


def import_model(archive, out_dir=None, force=False):
    """匯入 export --pack（.tar.xz）或 --zip 產生的檔案：解到 models/<name>/，逐一驗證 sha256。"""
    is_zip = zipfile.is_zipfile(archive)
    with (zipfile.ZipFile(archive) if is_zip else tarfile.open(archive, "r:*")) as a:
        raw = a.read("manifest.json") if is_zip else a.extractfile("manifest.json").read()
        manifest = json.loads(raw)
        if manifest.get("format") != FORMAT:
            raise SystemExit(f"{archive}: not a buildMyGPT model archive (format {manifest.get('format')!r})")
        out_dir = out_dir or os.path.join("models", manifest["name"])
        if os.path.exists(os.path.join(out_dir, "ckpt.pt")) and not force:
            raise SystemExit(f"{out_dir}/ckpt.pt already exists — pass --force to overwrite")
        os.makedirs(out_dir, exist_ok=True)
        for f in manifest["files"]:            # 只解 manifest 列出的檔名（不信任壓縮檔裡的路徑）
            if os.path.basename(f) != f:
                raise SystemExit(f"{archive}: unexpected path {f!r}")
            data = a.read(f) if is_zip else a.extractfile(f).read()
            with open(os.path.join(out_dir, f), "wb") as out:
                out.write(data)
    bad = [f for f, h in manifest["files"].items() if _sha256(os.path.join(out_dir, f)) != h]
    if bad:
        raise SystemExit(f"sha256 mismatch after import: {', '.join(bad)} — the archive is damaged")
    print(f"imported {out_dir}/ ({', '.join(manifest['files'])}; sha256 OK)")
    print(f"  model: {manifest['model_args'].get('n_layer')} layers / {manifest['model_args'].get('n_embd')} dims, "
          f"vocab {manifest['vocab_size']:,}, best val {manifest['best_val_loss']:.4f} @ iter {manifest['iter']}, "
          f"made with buildMyGPT {manifest['buildmygpt_version']}")
    print(f"  use it:  {usage_hint(out_dir)}")
    return out_dir, manifest


def export(run_dir, out_dir=None, fp32=False, data_dir=None, archive=None):
    import torch

    src = os.path.join(run_dir, "ckpt.pt")
    full = torch.load(src, map_location="cpu")
    out_dir = out_dir or os.path.normpath(run_dir) + "-export"
    os.makedirs(out_dir, exist_ok=True)
    weights = full["model"] if fp32 else {k: (v.half() if v.is_floating_point() else v) for k, v in full["model"].items()}
    slim = {"model": weights, "model_args": full["model_args"], "config": full["config"],
            "iter_num": full.get("iter_num"), "best_val_loss": full.get("best_val_loss"), "weights_only": True}
    torch.save(slim, os.path.join(out_dir, "ckpt.pt"))

    # 詞典：優先用 run 目錄裡的（Colab 帶回來的），否則用訓練時的 data_dir
    candidates = [os.path.join(run_dir, "meta.pkl"), os.path.join(data_dir or full["config"]["data_dir"], "meta.pkl")]
    meta = next((m for m in candidates if os.path.exists(m)), None)
    if not meta:
        raise SystemExit(f"meta.pkl not found in {candidates} — run `buildmygpt prepare` for the data first")
    if os.path.abspath(meta) != os.path.abspath(os.path.join(out_dir, "meta.pkl")):
        shutil.copy2(meta, os.path.join(out_dir, "meta.pkl"))
    with open(os.path.join(out_dir, "meta.pkl"), "rb") as f:
        vocab = pickle.load(f)["vocab_size"]
    for name in ("log.jsonl", "sample.txt"):  # 訓練紀錄一起帶著，方便日後查
        if os.path.exists(os.path.join(run_dir, name)):
            shutil.copy2(os.path.join(run_dir, name), os.path.join(out_dir, name))

    size = os.path.getsize(os.path.join(out_dir, "ckpt.pt")) / 1e6
    print(f"exported {out_dir}/ckpt.pt {size:.1f} MB ({'float32' if fp32 else 'float16'} weights, "
          f"from iter {slim['iter_num']}, best val {slim['best_val_loss']:.4f}) + meta.pkl (vocab {vocab:,})")
    if archive:
        if archive in ("tar.xz", "zip"):
            archive = os.path.normpath(out_dir).removesuffix("-export") + "." + archive
            name = os.path.basename(os.path.normpath(run_dir))
        else:  # 指定了檔名：用檔名當模型名稱（匯入時解到 models/<name>/）
            name = os.path.basename(archive).removesuffix(".tar.xz").removesuffix(".zip")
        manifest = write_archive(out_dir, archive, slim, vocab, name=name)
        print(f"packed {archive} {os.path.getsize(archive) / 1e6:.1f} MB (manifest with sha256 of "
              f"{len(manifest['files'])} files) — import elsewhere with: buildmygpt import {os.path.basename(archive)}")
        return archive
    print(f"use it anywhere buildMyGPT is installed:  {usage_hint(out_dir)}")
    return out_dir
