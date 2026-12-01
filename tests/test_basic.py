import json
import pickle

import numpy as np

from buildmygpt.cli import main
from buildmygpt.micrograd.engine import Value
from buildmygpt.nanogpt.train import parse_config


def test_micrograd_backward():
    a, b = Value(2.0), Value(-3.0)
    c = a * b + a          # dc/da = b + 1 = -2 ; dc/db = a = 2
    c.backward()
    assert (a.grad, b.grad) == (-2.0, 2.0)


def test_gradcheck_matches_torch():
    from buildmygpt.micrograd.demo import gradcheck
    assert gradcheck()


def make_char_dataset(path, text):
    """The dataset format documented in templates/workspace/scripts/README.md."""
    path.mkdir(parents=True)
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = np.array([stoi[c] for c in text], dtype=np.uint16)
    n = int(len(ids) * 0.9)
    ids[:n].tofile(path / "train.bin")
    ids[n:].tofile(path / "val.bin")
    with open(path / "meta.pkl", "wb") as f:
        pickle.dump({"vocab_size": len(chars), "stoi": stoi, "itos": dict(enumerate(chars))}, f)


def test_train_tiny_and_resume(tmp_path):
    data = tmp_path / "data"
    make_char_dataset(data, "這是一段測試文字，用來訓練小模型。hello world\n" * 300)
    run = tmp_path / "run"
    args = ["shakespeare_char_mac", f"data_dir={data}", f"out_dir={run}", "lr_decay_iters=20",
            "eval_interval=10", "eval_iters=2", "batch_size=4", "block_size=32", "n_layer=1", "n_embd=32",
            "n_head=2", "sample_tokens=20", "device='cpu'"]
    main(["train", *args, "max_iters=20"])
    events = [json.loads(l)["event"] for l in open(run / "log.jsonl")]
    assert events[0] == "start" and events[-1] == "end"
    assert (run / "ckpt.pt").exists() and (run / "sample.txt").exists()
    main(["train", *args, "max_iters=30", "init_from='resume'"])
    evals = [json.loads(l) for l in open(run / "log.jsonl") if '"eval"' in l]
    assert evals[-1]["iter"] == 30


def test_sample_seed(tmp_path, capsys):
    data = tmp_path / "data"
    make_char_dataset(data, "這是一段測試文字，用來訓練小模型。hello world\n" * 300)
    run = tmp_path / "run"
    main(["train", "shakespeare_char_mac", f"data_dir={data}", f"out_dir={run}", "max_iters=10", "lr_decay_iters=10",
          "eval_interval=10", "eval_iters=2", "batch_size=4", "block_size=32", "n_layer=1", "n_embd=16", "n_head=2",
          "sample_tokens=10", "device='cpu'"])
    capsys.readouterr()

    def gen(seed):
        main(["sample", str(run), "--start", "這", "-n", "2", "--tokens", "30", "--seed", str(seed)])
        return capsys.readouterr().out

    assert gen(3) == gen(3)                      # same seed → same text
    assert gen(3) != gen(4)                      # different seed → different text


def test_config_override():
    c = parse_config(["shakespeare_char_mac", "max_iters=7", "dropout=0.3"])
    assert c["max_iters"] == 7 and c["dropout"] == 0.3 and c["n_layer"] == 4


def test_init_workspace(tmp_path):
    main(["init", str(tmp_path / "ws"), "--name", "demo"])
    ws = tmp_path / "ws"
    for rel in ["PLAN.md", "JOURNAL.md", "CLAUDE.md", "scripts/README.md", ".gitignore",
                "configs/shakespeare_char_a100.py", ".claude/skills/build-my-gpt/SKILL.md", "colab/train_on_a100.ipynb"]:
        assert (ws / rel).exists(), rel
    assert "demo" in (ws / "PLAN.md").read_text()
    nb = json.loads((ws / "colab/train_on_a100.ipynb").read_text())
    assert nb["metadata"]["colab"]["gpuType"] == "A100"


def test_attention_check():
    from buildmygpt.nanogpt.attention import check
    assert check()


def test_ablation_switches_train_and_show(tmp_path, capsys):
    data = tmp_path / "data"
    make_char_dataset(data, "注意力就是軟性的檢索。attention\n" * 200)
    for name, flag in [("no_pos", "use_pos_emb=False"), ("no_causal", "causal=False")]:
        run = tmp_path / name
        main(["train", "shakespeare_char_mac", f"data_dir={data}", f"out_dir={run}", "max_iters=10",
              "lr_decay_iters=10", "eval_interval=5", "eval_iters=2", "batch_size=4", "block_size=16",
              "n_layer=1", "n_embd=16", "n_head=2", "sample_tokens=10", "device='cpu'", flag])
        main(["attention", "show", str(run), "--text", "注意力就是"])
    out = capsys.readouterr().out
    assert "layer 0, head mean" in out and "→" in out


def test_init_scripts_and_summary(tmp_path, capsys):
    import os
    from buildmygpt.nanogpt.summary import summarize
    from buildmygpt.nanogpt.train import resolve_config
    ws = tmp_path / "ws"
    main(["init", str(ws)])
    for name in ("quickstart.sh", "keep_run.sh", "a100_roundtrip.sh"):
        assert os.access(ws / "scripts" / name, os.X_OK), name
    # Colab without a workspace: a workspace-relative config path falls back to the builtin one
    assert resolve_config("configs/shakespeare_char_a100.py").name == "shakespeare_char_a100.py"

    data = tmp_path / "data"
    make_char_dataset(data, "summary test text\n" * 200)
    run = tmp_path / "run"
    args = ["shakespeare_char_mac", f"data_dir={data}", f"out_dir={run}", "max_iters=10", "lr_decay_iters=10",
            "eval_interval=5", "eval_iters=2", "batch_size=4", "block_size=16", "n_layer=1", "n_embd=16",
            "n_head=2", "sample_tokens=10", "device='cpu'"]
    main(["train", *args])
    main(["train", *args])  # same out_dir from scratch again: log.jsonl is appended
    text = summarize(str(run))
    assert "best val" in text and "<fill in>" in text and "resumed" not in text
    main(["train", *args, "max_iters=15", "init_from='resume'"])
    assert "resumed 1 time(s)" in summarize(str(run))


def test_pairs_finetune_complete_evaluate(tmp_path, capsys):
    from buildmygpt.nanogpt.evaluate import bigrams, prf
    from buildmygpt.nanogpt.tasks import pairs_batch
    from buildmygpt.data.pairs import load_pairs

    poems = [(f"春風{i}吹柳綠，夜雨{i}打窗寒。", f"春夜{i % 5}") for i in range(80)]
    data = tmp_path / "data"
    make_char_dataset(data, "".join(f"{t}\n{b}\n\n" for b, t in poems) + "標題：0123456789")
    jsonl = tmp_path / "pairs.jsonl"
    jsonl.write_text("\n".join(json.dumps({"input": b, "output": t}, ensure_ascii=False) for b, t in poems), encoding="utf-8")
    main(["prepare", "pairs", "--jsonl", str(jsonl), "--meta", str(data / "meta.pkl"), "--out", str(data)])

    # masking: only the title and the end newline are targets
    toks, idx = load_pairs(data, "train", np.uint16)
    meta = pickle.load(open(data / "meta.pkl", "rb"))
    x, y = pairs_batch(toks, idx, [0], 32)
    itos = meta["itos"]
    target = "".join(itos[int(t)] for t in y[0] if t != -1)
    s, ps, os_, e = idx[0]
    assert target == "".join(itos[int(t)] for t in toks[os_:e])

    common = [f"data_dir={data}", "eval_interval=5", "eval_iters=2", "batch_size=4", "block_size=32",
              "n_layer=1", "n_embd=16", "n_head=2", "sample_tokens=10", "device='cpu'"]
    lm, ft = tmp_path / "lm", tmp_path / "ft"
    main(["train", "shakespeare_char_mac", f"out_dir={lm}", "max_iters=10", "lr_decay_iters=10", *common])
    main(["train", "shakespeare_char_mac", f"out_dir={ft}", "task='pairs'", "init_from='finetune'",
          f"init_ckpt='{lm / 'ckpt.pt'}'", "max_iters=10", "lr_decay_iters=10", *common])
    assert "reference:" in (ft / "sample.txt").read_text(encoding="utf-8")
    main(["complete", str(ft), "--text", "春風吹柳綠"])
    main(["evaluate", str(ft), "-n", "5"])
    out = json.loads((ft / "eval_val.json").read_text(encoding="utf-8"))
    assert set(out["metrics"]) == {"model", "tfidf", "most_common"} and out["n"] > 0
    assert prf(bigrams("春夜一"), bigrams("春夜二"))[2] > 0


def test_poetry_prepare_offline(tmp_path, monkeypatch):
    from buildmygpt.data import poetry
    cache = tmp_path / "cache" / poetry.COMMIT[:7]
    cache.mkdir(parents=True)
    rows = [{"author": "李白" if i % 2 else "杜甫", "title": f"題{i}", "paragraphs": [f"床前明月光{i}，", "疑是地上霜。"], "id": f"id{i}"}
            for i in range(40)]
    (cache / "poet.tang.0.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setitem(poetry.COLLECTIONS, "tang", ("全唐诗", "poet.tang", 1))
    stats = poetry.prepare(str(tmp_path / "tang_李白"), author="李白", cache_dir=str(tmp_path / "cache"))
    assert stats["poems"] == 20 and stats["poems_train"] + stats["poems_val"] == 20
    meta = pickle.load(open(tmp_path / "tang_李白" / "meta.pkl", "rb"))
    assert meta["pairs"]["prompt"] == "\n題：" and all(c in meta["stoi"] for c in "\n題：")


def test_poetry_tang_plus_song_keeps_each_poems_split(tmp_path, monkeypatch):
    from buildmygpt.data import poetry
    cache = tmp_path / "cache" / poetry.COMMIT[:7]
    cache.mkdir(parents=True)
    tang = [{"author": "李白", "title": f"唐{i}", "paragraphs": [f"床前明月光{i}，", "疑是地上霜。"], "id": f"t{i}"} for i in range(40)]
    song = [{"author": "蘇軾", "title": f"宋{i}", "paragraphs": [f"大江東去浪{i}，", "淘盡千古風。"], "id": f"s{i}"} for i in range(40)]
    (cache / "poet.tang.0.json").write_text(json.dumps(tang, ensure_ascii=False), encoding="utf-8")
    (cache / "poet.song.0.json").write_text(json.dumps(song, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setitem(poetry.COLLECTIONS, "tang", ("全唐诗", "poet.tang", 1))
    monkeypatch.setitem(poetry.COLLECTIONS, "song", ("全唐诗", "poet.song", 1))
    monkeypatch.setattr(poetry, "REFERENCE", {})
    monkeypatch.chdir(tmp_path)
    one = poetry.prepare(collection="tang", cache_dir=str(tmp_path / "cache"))
    both = poetry.prepare(collection="tang+song", cache_dir=str(tmp_path / "cache"))
    assert (tmp_path / "data" / "tang_song" / "meta.pkl").exists()
    assert both["poems"] == 80 and both["poems_val"] >= one["poems_val"]
    # a 唐詩 poem in val stays in val after merging: the combined val text contains every 唐詩 val poem
    meta = pickle.load(open(tmp_path / "data" / "tang_song" / "meta.pkl", "rb"))
    itos = meta["itos"]
    val = "".join(itos[int(i)] for i in np.fromfile(tmp_path / "data" / "tang_song" / "val.bin", dtype=np.uint16))
    val_tang = [p for p in tang if poetry.hash_split(p["id"], 5.0) == "val"]
    assert all(f"{p['title']}\n" in val for p in val_tang)
    import pytest
    with pytest.raises(SystemExit):
        poetry.parts("tang+tang")


def test_colab_session_names_differ_for_runs_started_together():
    from buildmygpt.colab.remote import session_name
    a, b = session_name("20261201-080655", "tang_song_30m"), session_name("20261201-080655", "tang_song_100m")
    assert a != b and a.startswith("bmg-20261201-080655-tang-song-30m-")


def test_poetry_fingerprint_expect_and_no_cache(tmp_path, monkeypatch):
    from buildmygpt.data import poetry
    cache = tmp_path / "cache"
    src = cache / poetry.COMMIT[:7]
    src.mkdir(parents=True)
    rows = [{"author": "王維", "title": f"山居{i}", "paragraphs": [f"空山新雨後{i}，", "天氣晚來秋。"], "id": f"w{i}"} for i in range(30)]
    (src / "poet.tang.0.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setitem(poetry.COLLECTIONS, "tang", ("全唐诗", "poet.tang", 1))
    monkeypatch.setattr(poetry, "REFERENCE", {})
    out = tmp_path / "a"
    first = poetry.prepare(str(out), cache_dir=str(cache))
    again = poetry.prepare(str(out), cache_dir=str(cache), expect=str(out / "stats.json"))  # deterministic rebuild
    assert first["fingerprint"] == again["fingerprint"]
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    stats["fingerprint"]["train.bin"] = "0" * 64
    (tmp_path / "bad.json").write_text(json.dumps(stats), encoding="utf-8")
    import pytest
    with pytest.raises(SystemExit):
        poetry.prepare(str(tmp_path / "b"), cache_dir=str(cache), expect=str(tmp_path / "bad.json"))
    poetry.prepare(str(tmp_path / "c"), cache_dir=str(cache), keep_cache=False)
    assert not (src / "poet.tang.0.json").exists()


def test_eject_copy_is_the_one_imported(tmp_path):
    import subprocess
    import sys
    main(["eject", str(tmp_path)])
    lab = tmp_path / "lab"
    assert (lab / "buildmygpt" / "__init__.py").exists() and (lab / "buildmygpt" / "configs" / "tang_char_mac.py").exists()
    out = subprocess.run([sys.executable, "-c", "import buildmygpt; print(buildmygpt.__file__)"], cwd=lab,
                         capture_output=True, text=True).stdout
    assert str(lab.resolve()) in str(__import__("pathlib").Path(out.strip()).resolve())


def test_time_budget_stops_training(tmp_path):
    data = tmp_path / "data"
    make_char_dataset(data, "時間預算測試文字。\n" * 300)
    run = tmp_path / "run"
    main(["train", "shakespeare_char_mac", f"data_dir={data}", f"out_dir={run}", "max_iters=100000",
          "lr_decay_iters=100000", "eval_interval=50", "eval_iters=2", "batch_size=4", "block_size=16",
          "n_layer=1", "n_embd=16", "n_head=2", "sample_tokens=5", "device='cpu'", "time_budget_min=0.02"])
    end = [json.loads(l) for l in open(run / "log.jsonl") if '"end"' in l][-1]
    assert end["iter"] < 100000 and end["elapsed_s"] < 30


def test_evaluate_ignores_unk_marker():
    from buildmygpt.nanogpt.evaluate import TfidfTitle, bigrams
    assert bigrams("宿<unk>舍") == {"宿舍"}
    t = TfidfTitle(["宿舍<unk>生活", "考試<unk>"], ["宿舍生活"])
    assert "<" not in t("宿舍<unk>生活") and "nk" not in t("宿舍<unk>生活")


def test_colab_remote_job_and_extract(tmp_path, monkeypatch):
    import ast
    from buildmygpt.colab import remote
    monkeypatch.chdir(tmp_path)
    job = remote.build_job("tang_char_a100", ["max_iters=10"], "smoke")
    ast.parse(job)                                     # generated job is valid Python
    assert "'poetry'" in job and "buildMyGPT==" in job and "data_dir=data/tang" in job
    out = ("noise\n" + remote.FILE_BEGIN.format(path="runs/smoke/log.jsonl") + '\n{"event": "end"}\n'
           + remote.FILE_END + "\nmore noise\n")
    files = remote.extract_files(out, tmp_path)
    assert (tmp_path / "runs/smoke/log.jsonl").read_text() == '{"event": "end"}\n' and len(files) == 1
    import pytest
    with pytest.raises(SystemExit):                    # private data needs --upload-data or --prepare
        remote.build_job("shakespeare_char_mac", ["data_dir=data/mine"], "x")


def test_colab_preflight_without_cli(monkeypatch):
    from buildmygpt.colab import remote
    monkeypatch.setattr(remote.shutil, "which", lambda name: None)
    monkeypatch.setattr(remote, "_on_pypi", lambda v: False)
    checks = remote.preflight("tang_char_a100", [], gpu="A100")
    status = {item: ok for ok, item, _, _ in checks}
    assert status["Colab CLI"] is False and status["data"] is True and status["package"] is False


def test_colab_dry_run_writes_job(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    main(["colab", "run", "shakespeare_char_a100", "max_iters=5", "--run", "dry", "--dry-run"])
    assert (tmp_path / "runs/dry/colab_job.py").exists() and "nothing was started" in capsys.readouterr().out


def test_colab_provision_falls_back_and_explains(monkeypatch, capsys):
    from buildmygpt.colab import remote
    calls = []

    class R:
        def __init__(self, rc, out):
            self.returncode, self.stdout, self.stderr = rc, out, ""

    def fake_run(cmd, **kw):
        calls.append(cmd[cmd.index("--gpu") + 1])
        return R(1, "ColabRequestError: ... accelerator=A100: Service Unavailable") if calls[-1] == "A100" else R(0, "[colab] Session ready")

    monkeypatch.setattr(remote.shutil, "which", lambda n: "/usr/bin/colab")
    monkeypatch.setattr(remote.subprocess, "run", fake_run)
    got, attempts = remote.provision("s", ["A100", "L4"])
    assert got == "L4" and calls == ["A100", "L4"]
    assert "no free A100 right now" in attempts[0]["reason"] and attempts[1]["ok"]
    assert "No compute units are used" in capsys.readouterr().out


def test_gpu_peak_flops_matching():
    from buildmygpt.nanogpt.model import gpu_peak_flops
    assert gpu_peak_flops("NVIDIA L4", "bfloat16") == 121e12
    assert gpu_peak_flops("NVIDIA A100-SXM4-40GB", "bfloat16") == 312e12
    assert gpu_peak_flops("NVIDIA L40S", "bfloat16") is None      # unknown GPUs report no MFU rather than a wrong one


def test_colab_retry_until_a_gpu_is_free(monkeypatch, capsys):
    from buildmygpt.colab import remote
    assert remote.parse_duration("30m") == 1800 and remote.parse_duration("2h") == 7200 and remote.parse_duration("90") == 90
    results = iter([(None, [{"gpu": "L4", "ok": False}]), (None, [{"gpu": "L4", "ok": False}]), ("L4", [{"gpu": "L4", "ok": True}])])
    monkeypatch.setattr(remote, "provision", lambda session, gpus: next(results))
    clock = [0.0]
    sleeps = []

    def fake_sleep(s):
        sleeps.append(s)
        clock[0] += s

    got, attempts = remote.provision_with_retry("s", ["L4"], retry_for=3600, retry_every=300,
                                                sleep=fake_sleep, now=lambda: clock[0])
    assert got == "L4" and sleeps == [300, 300] and [a["round"] for a in attempts] == [1, 2, 3]
    assert "waiting costs nothing" in capsys.readouterr().out
    # gives up once the time is used up
    monkeypatch.setattr(remote, "provision", lambda session, gpus: (None, [{"gpu": "L4", "ok": False}]))
    clock[0] = 0.0
    got, attempts = remote.provision_with_retry("s", ["L4"], retry_for=600, retry_every=300,
                                                sleep=fake_sleep, now=lambda: clock[0])
    assert got is None and len(attempts) == 3


def test_colab_watch_parses_and_warns(monkeypatch, tmp_path, capsys):
    from buildmygpt.colab import remote
    assert remote.parse_usage("Current balance: 123.45 compute units\nUsage rate: 2.33/hr\nActive assignments: 1") == \
        {"balance": 123.45, "rate": 2.33, "active": 1}
    texts = iter(["Current balance: 100.00 compute units\nUsage rate: 2.33/hr\nActive assignments: 1"] * 3
                 + ["Current balance: 99.90 compute units\nUsage rate: 0.00/hr\nActive assignments: 0"])
    monkeypatch.setattr(remote, "usage", lambda: (True, next(texts)))
    monkeypatch.setattr(remote, "sessions", lambda: "")
    clock = [0.0]
    remote.watch(every=3600, warn_after=7200, until_idle=True, log_path=str(tmp_path / "w.log"),
                 sleep=lambda s: clock.__setitem__(0, clock[0] + s), now=lambda: clock[0])
    out = capsys.readouterr().out
    assert "WARNING: a Colab VM has been running for 120 min" in out and "no Colab VM running — done" in out
    assert len((tmp_path / "w.log").read_text().splitlines()) == 4


def test_early_stopping(tmp_path):
    data = tmp_path / "data"
    make_char_dataset(data, "early stop\n" * 400)
    run = tmp_path / "run"
    # lr 0 → the val loss never improves after the first saved eval, so patience 2 stops it early
    main(["train", "shakespeare_char_mac", f"data_dir={data}", f"out_dir={run}", "max_iters=1000", "lr_decay_iters=1000",
          "eval_interval=5", "eval_iters=2", "batch_size=4", "block_size=16", "n_layer=1", "n_embd=16", "n_head=2",
          "sample_tokens=5", "device='cpu'", "learning_rate=0.0", "min_lr=0.0", "early_stop_patience=2", "dropout=0.0"])
    events = [json.loads(l) for l in open(run / "log.jsonl")]
    stop = [e for e in events if e["event"] == "early_stop"]
    assert stop and stop[0]["iter"] < 1000 and stop[0]["stale_evals"] == 2


def test_downloaded_weights_only_model_samples_with_run_meta(tmp_path, monkeypatch):
    import shutil
    import torch
    from buildmygpt.colab import remote
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data" / "mine"
    make_char_dataset(data, "權重下載測試。\n" * 300)
    main(["train", "shakespeare_char_mac", "data_dir=data/mine", "out_dir=runs/src", "max_iters=10", "lr_decay_iters=10",
          "eval_interval=5", "eval_iters=2", "batch_size=4", "block_size=16", "n_layer=1", "n_embd=16", "n_head=2",
          "sample_tokens=5", "device='cpu'"])
    full = torch.load("runs/src/ckpt.pt", map_location="cpu")
    slim = {"model": {k: v.half() for k, v in full["model"].items()}, "model_args": full["model_args"],
            "config": full["config"], "iter_num": full["iter_num"], "best_val_loss": full["best_val_loss"], "weights_only": True}
    # what comes back from Colab: weights-only fp16 model + meta.pkl (base64 in the output), no local data dir
    out = (remote.FILE_BEGIN.replace("FILE", "B64FILE").format(path="runs/back/meta.pkl") + "\n"
           + __import__("base64").b64encode((data / "meta.pkl").read_bytes()).decode() + "\n" + remote.FILE_END + "\n")
    remote.extract_files(out)
    torch.save(slim, "runs/back/ckpt.pt")
    shutil.rmtree("data")
    main(["sample", "runs/back", "--start", "權", "-n", "1", "--tokens", "5"])
    import pytest
    with pytest.raises(SystemExit):   # weights-only cannot resume
        main(["train", "shakespeare_char_mac", "out_dir=runs/back", "init_from='resume'", "device='cpu'",
              "data_dir=runs/back"])


def test_compose_scoring_and_rank():
    from buildmygpt.nanogpt import compose as c
    poem = "孤燈照夜雨，故園何處歸。\n寒窗風不定，歸夢入柴扉。"
    assert c.parse_poem(poem + "\n\n下一首\n天涯") == poem
    assert c.parse_poem("長安歸路遠，歸客思悠悠。\n誰能念歸路，") == "長安歸路遠，歸客思悠悠。"   # truncated line dropped
    assert c.score_form(poem, "五言絕句") == 1.0 and c.score_form(poem, "七言絕句") == 0.0
    assert c.score_imagery(poem, ["夜雨", "孤燈", "故園"]) == 1.0
    assert c.score_imagery("風月滿江樓。", ["夜雨"]) == 0.0
    index = {"孤燈照夜雨"}
    assert c.score_originality(poem, index) == 0.75
    assert c.repetition_penalty("春春春，花花。") > 0
    rows = c.rank([poem, "春風吹楊柳，春風吹楊柳。"], form="五言絕句", imagery=["夜雨"], index=index, losses=[2.0, 1.0])
    assert rows[0]["poem"] == poem


def test_compose_end_to_end_tiny(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data" / "poems"
    make_char_dataset(data, "春夜\n孤燈照夜雨，故園何處歸。\n寒窗風不定，歸夢入柴扉。\n\n" * 200)
    main(["train", "shakespeare_char_mac", "data_dir=data/poems", "out_dir=runs/p", "max_iters=20", "lr_decay_iters=20",
          "eval_interval=10", "eval_iters=2", "batch_size=4", "block_size=32", "n_layer=1", "n_embd=16", "n_head=2",
          "sample_tokens=5", "device='cpu'"])
    main(["compose", "runs/p", "--title", "春夜", "--imagery", "夜雨,故園", "--form", "五言絕句", "-n", "4", "--device", "cpu"])
    out = capsys.readouterr().out
    assert "4 candidates for 「春夜」" in out and "score" in out


def test_export_self_contained(tmp_path, monkeypatch):
    import shutil
    monkeypatch.chdir(tmp_path)
    make_char_dataset(tmp_path / "data" / "m", "匯出測試文字。\n" * 300)
    main(["train", "shakespeare_char_mac", "data_dir=data/m", "out_dir=runs/r", "max_iters=10", "lr_decay_iters=10",
          "eval_interval=5", "eval_iters=2", "batch_size=4", "block_size=16", "n_layer=1", "n_embd=16", "n_head=2",
          "sample_tokens=5", "device='cpu'"])
    main(["export", "runs/r", "-o", "pack"])
    shutil.rmtree("data"); shutil.rmtree("runs")          # only the exported folder is left
    assert (tmp_path / "pack" / "meta.pkl").exists() and (tmp_path / "pack" / "log.jsonl").exists()
    main(["sample", "pack", "--start", "匯", "-n", "1", "--tokens", "5"])


def test_export_zip_and_import(tmp_path, monkeypatch):
    import shutil
    import zipfile
    monkeypatch.chdir(tmp_path)
    make_char_dataset(tmp_path / "data" / "z", "壓縮匯入測試。\n" * 300)
    main(["train", "shakespeare_char_mac", "data_dir=data/z", "out_dir=runs/zz", "max_iters=10", "lr_decay_iters=10",
          "eval_interval=5", "eval_iters=2", "batch_size=4", "block_size=16", "n_layer=1", "n_embd=16", "n_head=2",
          "sample_tokens=5", "device='cpu'"])
    import tarfile
    main(["export", "runs/zz", "--pack"])
    main(["export", "runs/zz", "--zip"])
    with tarfile.open(tmp_path / "runs" / "zz.tar.xz") as t:
        assert {"manifest.json", "ckpt.pt", "meta.pkl"} <= set(t.getnames())
    with zipfile.ZipFile(tmp_path / "runs" / "zz.zip") as z:
        assert z.getinfo("ckpt.pt").compress_type == zipfile.ZIP_DEFLATED
    for f in ("zz.tar.xz", "zz.zip"):
        shutil.move(str(tmp_path / "runs" / f), tmp_path / f)
    shutil.rmtree("runs"); shutil.rmtree("data")
    main(["import", "zz.tar.xz"])
    main(["sample", "models/zz", "--start", "壓", "-n", "1", "--tokens", "5"])
    main(["import", "zz.zip", "-o", "models/zz2"])
    import pytest
    with pytest.raises(SystemExit):           # refuses to overwrite without --force
        main(["import", "zz.tar.xz"])


def test_pack_out_name_sets_model_name(tmp_path, monkeypatch):
    import json
    import tarfile
    monkeypatch.chdir(tmp_path)
    make_char_dataset(tmp_path / "data" / "n", "命名測試。\n" * 300)
    main(["train", "shakespeare_char_mac", "data_dir=data/n", "out_dir=runs/long_run_v2", "max_iters=5", "lr_decay_iters=5",
          "eval_interval=5", "eval_iters=2", "batch_size=4", "block_size=16", "n_layer=1", "n_embd=16", "n_head=2",
          "sample_tokens=5", "device='cpu'"])
    main(["export", "runs/long_run_v2", "-o", "tmpx", "--pack-out", "backup/short.tar.xz"])
    with tarfile.open("backup/short.tar.xz") as t:
        assert json.loads(t.extractfile("manifest.json").read())["name"] == "short"
    main(["import", "backup/short.tar.xz"])
    assert (tmp_path / "models" / "short" / "ckpt.pt").exists()


def test_prepare_text_folder_and_single_file(tmp_path, capsys):
    from buildmygpt.data.text import clean_markdown

    md = "---\ntitle: x\ndraft: true\n---\n# 標題\n\n![img](a.png) 看[這裡](https://e.x)。<br>\n\n```py\nprint(1)\n```\n結尾\n"
    assert clean_markdown(md).split() == ["#", "標題", "看這裡。", "結尾"]

    src = tmp_path / "src"
    (src / "sub").mkdir(parents=True)
    (src / ".git").mkdir()
    (src / ".git" / "skip.txt").write_text("不該被讀到", encoding="utf-8")
    for i in range(40):
        (src / ("sub" if i % 2 else "") / f"doc{i:02d}.{'md' if i % 3 else 'txt'}").write_text(
            f"第{i}篇文章。今天天氣很好，我們去公園散步。\r\n\n第二段{i}。\n", encoding="utf-8")
    out = tmp_path / "data"
    main(["prepare", "text", "--input", str(src), "--out", str(out), "--val-percent", "20", "--min-freq", "2"])
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    meta = pickle.load(open(out / "meta.pkl", "rb"))
    assert stats["files"] == 40 and stats["split_by"] == "file"
    assert stats["docs_train"] + stats["docs_val"] == 40 and stats["docs_val"] > 0
    assert meta["itos"][0] == "<unk>" and all(c in meta["stoi"] for c in "\n標題：")  # prepare pairs prompt
    assert "\r" not in meta["stoi"] and "該" not in meta["stoi"]
    train = np.fromfile(out / "train.bin", dtype=np.uint16)
    assert len(train) == stats["chars_train"]
    # deterministic rebuild, checked against the fingerprint
    main(["prepare", "text", "--input", str(src), "--out", str(out), "--val-percent", "20", "--min-freq", "2",
          "--expect", str(out / "stats.json")])
    assert "fingerprint OK" in capsys.readouterr().out

    book = tmp_path / "book.txt"
    book.write_text("\n\n".join(f"第{i}段，山高水長。" for i in range(30)), encoding="utf-8")
    main(["prepare", "text", "--input", str(book), "--out", str(tmp_path / "book")])
    st = json.loads((tmp_path / "book" / "stats.json").read_text(encoding="utf-8"))
    assert st["split_by"] == "paragraph" and st["docs_train"] + st["docs_val"] == 30 and st["docs_val"] >= 1

    run = tmp_path / "run"
    main(["train", "text_char_mac", f"data_dir={out}", f"out_dir={run}", "max_iters=6", "lr_decay_iters=6",
          "eval_interval=3", "eval_iters=2", "batch_size=4", "block_size=16", "n_layer=1", "n_embd=16", "n_head=2",
          "sample_tokens=10", "device='cpu'"])
    assert (run / "ckpt.pt").exists()


def test_vernacular_query_understanding():
    from buildmygpt.nanogpt import vernacular as v
    corpus = ("夜雨寄北\n君問歸期未有期，巴山夜雨漲秋池。\n\n"
              "思歸\n孤燈照夜雨，故園何處歸。思歸不得歸。\n\n"
              "春望\n國破山河在，城春草木深。\n\n") * 5
    terms = v.analyse("好想家，窗外一直下雨，一個人點著燈睡不著", corpus)
    words = [t for t, *_ in terms]
    assert "思歸" in words and "夜雨" in words and "燈" in words and "我" not in words
    imagery = v.pick_imagery(terms)
    assert len(imagery) == 3 and not ("雨" in imagery and "夜雨" in imagery)
    assert v.synth_title(terms) == "夜雨思歸"                       # scene + feeling
    titles = [t for t, _ in v.search_titles(terms, v.split_poems(corpus))]
    assert titles[0] in ("思歸", "夜雨寄北") and "春望" not in titles


def test_compose_from_text_tiny(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    make_char_dataset(tmp_path / "data" / "poems",
                      "思歸\n孤燈照夜雨，故園何處歸。\n寒窗風不定，歸夢入柴扉。\n\n夜雨\n巴山夜雨時，故園無人歸。\n\n" * 100)
    main(["train", "shakespeare_char_mac", "data_dir=data/poems", "out_dir=runs/p", "max_iters=10", "lr_decay_iters=10",
          "eval_interval=5", "eval_iters=2", "batch_size=4", "block_size=32", "n_layer=1", "n_embd=16", "n_head=2",
          "sample_tokens=5", "device='cpu'"])
    main(["compose", "runs/p", "--text", "想家，下雨的晚上", "--form", "五言絕句", "-n", "4", "--device", "cpu"])
    out = capsys.readouterr().out
    assert "query understanding" in out and "imagery" in out and "candidates, ranked" in out


def test_pairs_multiline_output_end_marker(tmp_path):
    import pytest
    import torch
    from buildmygpt.nanogpt.model import GPT, GPTConfig
    from buildmygpt.nanogpt.tasks import complete

    poem = "思歸\n孤燈照夜雨，故園何處歸。"
    data = tmp_path / "data"
    make_char_dataset(data, ("好想家，下雨的晚上\n詩：" + poem + "\n\n") * 20)
    jsonl = tmp_path / "pairs.jsonl"
    jsonl.write_text("\n".join(json.dumps({"input": f"好想家，下雨的晚上{i}", "output": poem}, ensure_ascii=False)
                               for i in range(40)), encoding="utf-8")
    with pytest.raises(ValueError, match="end marker"):           # default end "\n" is inside the output
        main(["prepare", "pairs", "--jsonl", str(jsonl), "--meta", str(data / "meta.pkl"), "--out", str(data),
              "--prompt", "\n詩："])
    main(["prepare", "pairs", "--jsonl", str(jsonl), "--meta", str(data / "meta.pkl"), "--out", str(data),
          "--prompt", "\n詩：", "--end", "\n\n"])
    meta = pickle.load(open(data / "meta.pkl", "rb"))
    assert meta["pairs"]["end"] == "\n\n"

    # a scripted model that always writes the poem, then "\n\n", then keeps going: complete must stop at "\n\n"
    stoi, itos = meta["stoi"], meta["itos"]
    encode = lambda t: [stoi[c] for c in t]                       # noqa: E731
    decode = lambda ids: "".join(itos[i] for i in ids)            # noqa: E731
    prompt_ids = encode("好想家，下雨的晚上\n詩：")
    script = encode(poem + "\n\n" + poem)

    class Scripted(GPT):
        def forward(self, idx, targets=None):
            k = min(idx.size(1) - len(prompt_ids), len(script) - 1)
            logits = torch.zeros(idx.size(0), idx.size(1), self.config.vocab_size)
            logits[:, -1, script[k]] = 10.0
            return logits, None

    model = Scripted(GPTConfig(block_size=64, vocab_size=meta["vocab_size"], n_layer=1, n_head=1, n_embd=8))
    out = complete(model, encode, decode, "好想家，下雨的晚上", "\n詩：", "\n\n", max_new_tokens=60)
    assert out == poem                                             # both lines, cut at "\n\n"
    # prefix: the start of the output is written for the model; it continues from there and the prefix is kept
    assert complete(model, encode, decode, "好想家，下雨的晚上", "\n詩：", "\n\n", max_new_tokens=60,
                    prefix="思歸\n") == poem
    y = model.generate(torch.tensor([prompt_ids]), 60, temperature=0, stop_seq=encode("\n\n"))
    assert y.size(1) == len(prompt_ids) + len(poem) + 2            # stopped right after the marker, not at 60


def test_constrained_decoding_always_keeps_the_form():
    import re
    import torch
    from buildmygpt.nanogpt import constrained
    from buildmygpt.nanogpt.model import GPT, GPTConfig

    chars = ["<unk>"] + list("\n，。？！：春風夜雨孤燈故園歸思明月山水花落天涯人不見長安") + list("abc")
    stoi = {c: i for i, c in enumerate(chars)}
    itos = dict(enumerate(chars))
    torch.manual_seed(0)
    model = GPT(GPTConfig(block_size=64, vocab_size=len(chars), n_layer=1, n_head=1, n_embd=8))  # untrained: random
    x = torch.tensor([[stoi[c] for c in "春風："]] * 8)
    for form, size in (("五言絕句", 5), ("七言絕句", 7)):
        outs = constrained.generate(model, x, 40, stoi, itos, form, title=True, temperature=1.0, top_k=None,
                                    rep_penalty=1.3)
        line = f"[^，。？！\\n]{{{size}}}，[^，。？！\\n]{{{size}}}[。？！]"
        for o in outs:
            title, body = o.split("\n", 1)
            assert 1 <= len(title) <= constrained.MAX_TITLE and re.fullmatch(r"[^\W\d_a-z]+", title)
            assert re.fullmatch(f"{line}\\n{line}", body), o
            assert not re.search(r"(.)\1\1", body) and not re.search(r"(.)\1", title)
    body = constrained.generate(model, x, 40, stoi, itos, "五言絕句", title=False, temperature=0)[0]
    assert re.fullmatch(r"[^，。？！\n]{5}，[^，。？！\n]{5}[。？！]\n[^，。？！\n]{5}，[^，。？！\n]{5}[。？！]", body)
    # header=1：詩題前先有一行不限內容的說明（例如「意象：月、故鄉」），之後格式照樣保證
    line5 = r"[^，。？！\n]{5}，[^，。？！\n]{5}[。？！]"
    for o in constrained.generate(model, x, 40, stoi, itos, "五言絕句", title=True, temperature=1.0, top_k=None,
                                  header=1):
        head, title, body = o.split("\n", 2)
        assert 1 <= len(head) <= constrained.MAX_HEADER and "<unk>" not in head
        assert 1 <= len(title) <= constrained.MAX_TITLE and re.fullmatch(f"{line5}\n{line5}", body), o
    # start: part of the output is already written (here the title) — the form continues from there, no second title
    for o in constrained.generate(model, x, 40, stoi, itos, "五言絕句", title=True, temperature=1.0, top_k=None,
                                  start="春風\n"):
        assert re.fullmatch(f"{line5}\n{line5}", o), o


def test_prepare_text_gpt2_bpe_train_sample_and_pairs(tmp_path, capsys):
    import pytest
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    src = tmp_path / "src"
    src.mkdir()
    docs = [f"Story {i}. The quick brown fox jumps over the lazy dog, again and again." for i in range(30)]
    for i, d in enumerate(docs):
        (src / f"s{i:02d}.txt").write_text(d + "\n", encoding="utf-8")
    out = tmp_path / "bpe"
    main(["prepare", "text", "--input", str(src), "--out", str(out), "--tokenizer", "gpt2", "--val-percent", "20"])
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    meta = pickle.load(open(out / "meta.pkl", "rb"))
    assert meta == {"vocab_size": 50257, "encoding": "gpt2"} and stats["tokenizer"] == "gpt2"
    train = np.fromfile(out / "train.bin", dtype=np.uint16)
    assert len(train) == stats["tokens_train"] and stats["chars_per_token"] > 2   # English: several chars per token
    # every document ends with <|endoftext|>, and decoding gives the documents back
    parts = enc.decode(train.tolist()).split("<|endoftext|>")
    assert parts[-1] == "" and all(p.rstrip("\n") in docs for p in parts[:-1])
    assert (train == enc.eot_token).sum() == stats["docs_train"]
    main(["prepare", "text", "--input", str(src), "--out", str(out), "--tokenizer", "gpt2", "--val-percent", "20",
          "--expect", str(out / "stats.json")])
    assert "fingerprint OK" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["prepare", "text", "--input", str(src), "--out", str(tmp_path / "x"), "--tokenizer", "gpt2",
              "--min-freq", "2"])
    # one file: paragraphs stay one document (blank lines between them), a single <|endoftext|> at the end
    book = tmp_path / "book.txt"
    book.write_text("\n\n".join(f"Chapter {i}. It was a dark and stormy night." for i in range(20)), encoding="utf-8")
    main(["prepare", "text", "--input", str(book), "--out", str(tmp_path / "book"), "--tokenizer", "gpt2"])
    book_ids = np.fromfile(tmp_path / "book" / "train.bin", dtype=np.uint16)
    assert (book_ids == enc.eot_token).sum() == 1 and book_ids[-1] == enc.eot_token
    assert "night.\n\nChapter" in enc.decode(book_ids.tolist())

    # train → sample on BPE data
    run = tmp_path / "run"
    common = ["eval_interval=5", "eval_iters=2", "batch_size=4", "block_size=32", "n_layer=1", "n_embd=16",
              "n_head=2", "sample_tokens=10", "device='cpu'"]
    main(["train", "text_char_mac", f"data_dir={out}", f"out_dir={run}", "max_iters=5", "lr_decay_iters=5", *common])
    capsys.readouterr()
    main(["sample", str(run), "--start", "The quick", "-n", "1", "--tokens", "8"])
    assert capsys.readouterr().out.startswith("The quick")

    # task pairs reuse the BPE vocabulary: prepare → fine-tune → complete
    jsonl = tmp_path / "pairs.jsonl"
    jsonl.write_text("\n".join(json.dumps({"input": d, "output": f"Fox {i}"}) for i, d in enumerate(docs)),
                     encoding="utf-8")
    main(["prepare", "pairs", "--jsonl", str(jsonl), "--meta", str(out / "meta.pkl"), "--out", str(out),
          "--prompt", "\nTitle:", "--end", "\n"])
    ft = tmp_path / "ft"
    main(["train", "text_char_mac", f"data_dir={out}", f"out_dir={ft}", "task='pairs'", "init_from='finetune'",
          f"init_ckpt='{run / 'ckpt.pt'}'", "max_iters=5", "lr_decay_iters=5", *common])
    capsys.readouterr()
    main(["complete", str(ft), "--text", docs[0], "--max-tokens", "5"])   # runs end to end on BPE tokens
    with pytest.raises(SystemExit, match="character-level"):
        main(["complete", str(ft), "--text", docs[0], "--form", "五言絕句"])


def test_couplets_prepare_and_match_input_decoding(tmp_path, monkeypatch):
    import re
    import torch
    from buildmygpt.data import couplets, poetry
    from buildmygpt.nanogpt import constrained
    from buildmygpt.nanogpt.model import GPT, GPTConfig

    cache = tmp_path / "cache" / poetry.COMMIT[:7]
    cache.mkdir(parents=True)
    lu = ["國破山河在，城春草木深。", "感時花濺淚，恨別鳥驚心。", "烽火連三月，家書抵萬金。", "白頭搔更短，渾欲不勝簪。"]
    rows = [{"author": "杜甫", "title": f"春望{i}", "paragraphs": lu, "id": f"d{i}"} for i in range(3)]    # same couplets
    rows += [{"author": "王維", "title": f"山居{i}", "id": f"w{i}",
              "paragraphs": ["空山新雨後，天氣晚來秋。", f"明月{c}間照，清泉{c}上流。", "竹喧歸浣女，蓮動下漁舟。",
                             "隨意春芳歇，王孫自可留。"]}
             for i, c in enumerate("一二三四五六七八九十甲乙丙丁戊己庚辛壬癸東南西北春夏秋冬天地")]
    rows += [{"author": "x", "title": "絕句", "paragraphs": ["兩箇黃鸝鳴翠柳，一行白鷺上青天。"], "id": "j"},     # not 律詩
             {"author": "x", "title": "缺", "paragraphs": ["□" + lu[0][1:], *lu[1:]], "id": "q"}]
    (cache / "poet.tang.0.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setitem(poetry.COLLECTIONS, "tang", ("全唐诗", "poet.tang", 1))
    monkeypatch.setattr(poetry, "REFERENCE", {})
    poetry.prepare(str(tmp_path / "tang"), cache_dir=str(tmp_path / "cache"))
    stats = couplets.prepare(str(tmp_path / "couplet"), meta=str(tmp_path / "tang" / "meta.pkl"),
                             cache_dir=str(tmp_path / "cache"))
    # 杜甫 ×3 dedupes to 2 couplets; each 王維 poem: 頷聯 differs per poem, 頸聯 identical → 30 + 1; 絕句 and □ skipped
    assert stats["couplets"] == 2 + 30 + 1 and stats["couplets_train"] + stats["couplets_val"] == 33
    meta = pickle.load(open(tmp_path / "couplet" / "meta.pkl", "rb"))
    assert meta["pairs"] == {"prompt": "\n下聯：", "end": "\n"}
    rows_out = couplets.extract(poetry.load_poems("tang", cache_dir=str(tmp_path / "cache")))
    assert ("d0", "感時花濺淚", "恨別鳥驚心") in rows_out
    again = couplets.prepare(str(tmp_path / "couplet"), meta=str(tmp_path / "tang" / "meta.pkl"),
                             cache_dir=str(tmp_path / "cache"), expect=str(tmp_path / "couplet" / "stats.json"))
    assert again["fingerprint"] == stats["fingerprint"]

    # --match-input decoding: same shape as the upper line, none of its characters, even from an untrained model
    assert constrained.match_pattern("春風送暖，旭日臨門") == "????，????"
    stoi, itos = meta["stoi"], meta["itos"]
    torch.manual_seed(0)
    model = GPT(GPTConfig(block_size=32, vocab_size=meta["vocab_size"], n_layer=1, n_head=1, n_embd=8))
    up = "感時花濺淚"
    x = torch.tensor([[stoi[c] for c in up + "\n下聯："]] * 6)
    for o in constrained.generate(model, x, 5, stoi, itos, None, title=False, temperature=1.0, top_k=None,
                                  pattern=constrained.match_pattern(up), avoid=up):
        assert len(o) == 5 and re.fullmatch(r"[^\W\d_a-z]+", o) and not set(o) & set(up), o

    # --pingze: a tiny 平水韻 page → tone table → per-position allow lists, still from an untrained model
    from buildmygpt.data import pingze
    page = ("{{Header|title=平水韻}}\n==上平聲部==\n上平聲一{{++|東}}\n\n東風山河城春花時心天秋空明清泉流舟歸芳王孫留看\n"
            "\n【詞】雲\n==下平聲部==\n下平聲一{{++|先}}\n\n深年金簪連家書\n==上聲部==\n上聲一{{++|董}}\n\n雨火"
            "\n==去聲部==\n去聲一{{++|送}}\n\n感濺淚恨別破在草木萬抵更短欲勝看\n==入聲部==\n入聲一{{++|屋}}\n\n國鳥驚月白竹石看\n"
            "[[Category:韻書]]")
    tbl = pingze.parse(page)
    assert tbl["東"] == tbl["雲"] == tbl["深"] == "平" and tbl["國"] == tbl["淚"] == "仄" and tbl["看"] == "兩"
    assert "韻" not in tbl and "董" not in tbl              # header and category lines are skipped
    assert pingze.tones("國破山河在，", tbl) == "仄仄平平仄，"
    # 2nd and 4th character and the clause end take the opposite tone; the last character is always 平
    assert pingze.rule("國破山河在", tbl) == {1: "平", 3: "仄", 4: "平"}
    assert pingze.rule("春風，國破山河", tbl) == {1: "仄", 4: "平", 6: "平"}
    assert pingze.score("國破山河在", "城春草木深", tbl) == (3, 3)
    assert pingze.score("國破山河在", "城春草木淚", tbl) == (2, 3)
    up = "國破山河在"
    allow = {k: [c for c in stoi if pingze.fits(c, want, tbl)] for k, want in pingze.rule(up, tbl).items()}
    for o in constrained.generate(model, x[:, :0].new_tensor([[stoi[c] for c in up + "\n下聯："]] * 8), 5, stoi, itos,
                                  None, title=False, temperature=1.0, top_k=None,
                                  pattern=constrained.match_pattern(up), avoid=up, allow=allow):
        assert len(o) == 5 and not set(o) & set(up) and pingze.score(up, o, tbl) == (3, 3), (o, pingze.tones(o, tbl))
