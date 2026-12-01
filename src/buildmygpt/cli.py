"""buildmygpt command line."""
import argparse
import datetime as _dt
import shutil
import sys
from pathlib import Path

from ._version import __version__

PKG = Path(__file__).resolve().parent
TEMPLATE = PKG / "templates" / "workspace"
SKILL = PKG / "skill" / "build-my-gpt"


def _render(text, ctx):
    for k, v in ctx.items():
        text = text.replace("{{" + k + "}}", v)
    return text


def _copy_tree(src: Path, dst: Path, force: bool, ctx=None, rename=None):
    written = []
    for p in sorted(src.rglob("*")):
        if p.is_dir() or "__pycache__" in p.parts:
            continue
        rel = p.relative_to(src)
        if rename and rel.as_posix() in rename:
            rel = Path(rename[rel.as_posix()])
        out = dst / rel
        if out.exists() and not force:
            print(f"  skip   {out} (exists)")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        if ctx is not None and p.suffix in {".md", ".py", ""}:
            out.write_text(_render(p.read_text(encoding="utf-8"), ctx), encoding="utf-8")
        else:
            shutil.copy2(p, out)
        if out.suffix == ".sh":
            out.chmod(0o755)  # wheel 安裝後不一定保留執行權限
        written.append(out)
        print(f"  write  {out}")
    return written


def install_skill(target_root: Path, force=False):
    return _copy_tree(SKILL, target_root / ".claude" / "skills" / "build-my-gpt", force)


def cmd_init(a):
    from .colab.notebook import write

    dst = Path(a.dir).resolve()
    dst.mkdir(parents=True, exist_ok=True)
    ctx = {"name": a.name or dst.name, "date": _dt.date.today().isoformat(), "version": __version__}
    print(f"buildMyGPT {__version__}: init {dst}")
    _copy_tree(TEMPLATE, dst, a.force, ctx, rename={"gitignore": ".gitignore"})
    _copy_tree(PKG / "configs", dst / "configs", a.force)
    install_skill(dst, a.force)
    nb = dst / "colab" / "train_on_a100.ipynb"
    if a.force or not nb.exists():
        nb.parent.mkdir(exist_ok=True)
        write(nb)
        print(f"  write  {nb}")
    for d in ("data", "runs"):
        (dst / d).mkdir(exist_ok=True)
    print(f"\nnext:\n  cd {dst}\n  scripts/quickstart.sh --quick   # whole pipeline in a few minutes (doctor → checks → data → train → notes)"
          "\n  scripts/quickstart.sh           # the full Mac run\n  colab/train_on_a100.ipynb       # then the same on a Colab A100")


def cmd_skill(a):
    root = Path.home() if a.user else Path(a.dir).resolve()
    install_skill(root, a.force)


def cmd_eject(a):
    """把整個套件複製到 <workspace>/lab/buildmygpt。在 lab/ 底下執行 python -m buildmygpt ...，
    Python 會先找到目前目錄的這份（完整的 package，含 __init__.py 與 configs），改了就會生效。"""
    dst = Path(a.dir).resolve() / "lab" / "buildmygpt"
    _copy_tree(PKG, dst, a.force)
    print(f"\nsource copied to {dst} — edit freely, then run from {dst.parent}:\n"
          f"  cd {dst.parent} && python -m buildmygpt train ...   # uses this copy, not the installed package")


def cmd_where(a):
    print(PKG)


def cmd_doctor(a):
    import platform
    print(f"buildMyGPT {__version__}  python {platform.python_version()}  {platform.platform()}")
    try:
        import torch
        print(f"torch {torch.__version__}")
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            print(f"cuda: {p.name}  {p.total_memory / 2**30:.0f} GiB  bf16={torch.cuda.is_bf16_supported()}")
        elif torch.backends.mps.is_available():
            print("mps: available (Apple Silicon)")
        else:
            print("device: cpu only")
    except ImportError:
        print("torch: NOT installed")
    for mod in ("numpy", "tiktoken"):
        try:
            m = __import__(mod)
            print(f"{mod} {getattr(m, '__version__', '?')}")
        except ImportError:
            print(f"{mod}: NOT installed")


def cmd_micrograd(a):
    from .micrograd import demo
    if a.what == "gradcheck":
        sys.exit(0 if demo.gradcheck() else 1)
    demo.train_moons(steps=a.steps)


def cmd_attention(a):
    from .nanogpt import attention
    if a.what == "check":
        sys.exit(0 if attention.check() else 1)
    if not a.out_dir or a.text is None:
        sys.exit("usage: buildmygpt attention show <out_dir> --text TEXT [--layer N] [--head H] [--topk K]")
    attention.show(a.out_dir, a.text, layer=a.layer, head=a.head, topk=a.topk, data_dir=a.data_dir)


def cmd_prepare(a):
    if a.source == "shakespeare":
        from .data.shakespeare import prepare
        prepare(a.out or "data/shakespeare_char")
    elif a.source == "poetry":
        from .data.poetry import prepare
        prepare(a.out, collection=a.collection, author=a.author, val_percent=a.val_percent, min_freq=a.min_freq,
                expect=a.expect, keep_cache=not a.no_cache)
    elif a.source == "couplets":
        from .data.couplets import prepare
        prepare(a.out, collection=a.collection, meta=a.meta, val_percent=a.val_percent, expect=a.expect)
    elif a.source == "text":
        from .data.text import prepare
        if not (a.input and a.out):
            sys.exit("usage: buildmygpt prepare text --input <file|dir> [--input ...] --out data/<name>")
        prepare(a.input, a.out, val_percent=a.val_percent, min_freq=a.min_freq, raw=a.raw,
                extra_chars=a.extra_chars, expect=a.expect, tokenizer=a.tokenizer)
    else:
        from .data.pairs import DEFAULT_END, DEFAULT_PROMPT, prepare_from_jsonl
        if not (a.jsonl and a.meta and a.out):
            sys.exit("usage: buildmygpt prepare pairs --jsonl pairs.jsonl --meta data/<corpus>/meta.pkl --out data/<name>")
        prepare_from_jsonl(a.jsonl, a.out, a.meta, prompt=a.prompt or DEFAULT_PROMPT, end=a.end or DEFAULT_END,
                           val_percent=a.val_percent)


def cmd_tokenizers(a):
    from .data.tokenizers import compare
    compare(a.corpus, n_embd=a.n_embd, json_out=a.json)


def cmd_train(a):
    from .nanogpt.train import DEFAULTS, list_builtin_configs, train
    if a.help_keys:
        for k, v in DEFAULTS.items():
            print(f"{k} = {v!r}")
        print("\nbuiltin configs:", ", ".join(list_builtin_configs()))
        return
    if not a.args:
        sys.exit("usage: buildmygpt train <config|builtin-name> [key=value ...]   (--help-keys lists keys)")
    train(a.args)


def cmd_sample(a):
    from .nanogpt.sample import sample
    sample(a.out_dir, start=a.start, num_samples=a.n, max_new_tokens=a.tokens, temperature=a.temperature,
           top_k=a.top_k, seed=a.seed, data_dir=a.data_dir)


def cmd_complete(a):
    from .nanogpt.evaluate import complete_cli
    text = Path(a.file).read_text(encoding="utf-8") if a.file else a.text
    if not text:
        sys.exit("usage: buildmygpt complete <run_dir> --text TEXT | --file PATH")
    complete_cli(a.run_dir, text, data_dir=a.data_dir, temperature=a.temperature, num=a.num, max_tokens=a.max_tokens,
                 form=a.form, rep_penalty=a.rep_penalty, seed=a.seed, header_lines=a.header_lines, prefix=a.prefix,
                 match_input=a.match_input or a.pingze, pingze=a.pingze)


def cmd_pingze(a):
    from .data import pingze
    tbl = pingze.table()
    up = a.text[0]
    print(f"{up}    {pingze.tones(up, tbl)}")
    if len(a.text) > 1:
        down = a.text[1]
        ok, total = pingze.score(up, down, tbl)
        print(f"{down}    {pingze.tones(down, tbl)}")
        need = pingze.rule(up, tbl)
        marks = "".join(("✓" if pingze.fits(down[k], need[k], tbl) else "✗") if k in need and k < len(down) else " "
                        for k in range(len(down)))
        print(f"{marks}    平仄 {ok}/{total}（✓✗ = 有要求的位置：每句第 2、4、6 字與句尾跟上聯相反，最後一字收平）")


def cmd_evaluate(a):
    from .nanogpt.evaluate import evaluate
    evaluate(a.run_dir, n=a.n, split=a.split, data_dir=a.data_dir, json_out=a.json, show=a.show)


def cmd_compose(a):
    from .nanogpt.compose import compose, print_ranked
    imagery = [t.strip() for t in (a.imagery or "").replace("，", ",").split(",") if t.strip()]
    text = open(a.text_file, encoding="utf-8").read() if a.text_file else a.text
    if text:
        from .nanogpt import vernacular
        rows, query = vernacular.compose_from_text(a.run_dir, text, form=a.form, n=a.num, titles=a.titles,
                                                   imagery=imagery or None, title=a.title, temperature=a.temperature,
                                                   seed=a.seed, device=a.device, data_dir=a.data_dir,
                                                   strict=a.strict, rep_penalty=a.rep_penalty)
        vernacular.print_query(query)
        vernacular.print_ranked(rows, top=a.top)
        return
    if not a.title:
        sys.exit("usage: buildmygpt compose <run> --title T [--imagery a,b]   or   compose <run> --text \"白話文\"")
    rows, has_index = compose(a.run_dir, a.title, imagery=imagery, form=a.form, n=a.num, temperature=a.temperature,
                              seed=a.seed, start=a.start or "", device=a.device, data_dir=a.data_dir,
                              strict=a.strict, rep_penalty=a.rep_penalty)
    print_ranked(rows, a.title, top=a.top, has_index=has_index)


def cmd_export(a):
    from .nanogpt.export import export
    archive = a.pack_out or ("zip" if a.zip else "tar.xz" if a.pack else None)
    export(a.run_dir, out_dir=a.output, fp32=a.fp32, data_dir=a.data_dir, archive=archive)


def cmd_import(a):
    from .nanogpt.export import import_model
    import_model(a.archive, out_dir=a.output, force=a.force)


def cmd_summary(a):
    from .nanogpt.summary import summarize
    print(summarize(a.run_dir, name=a.name))


def cmd_drive(a):
    """Google Drive 同步（透過 rclone）。Drive 上的結構：<root>/data/<dataset>/、<root>/runs/<run>/"""
    import os
    import subprocess
    if not shutil.which("rclone"):
        sys.exit("rclone not found: install it (macOS: brew install rclone) and run `rclone config` to add a Drive remote")
    base = f"{a.remote}:{a.root}"
    if a.action == "push":
        cmd = ["rclone", "copy", "-P", os.path.join("data", a.name), f"{base}/data/{a.name}",
               "--include", "{train.bin,val.bin,meta.pkl,stats.json,pairs_*.bin,pairs_*.idx.npy}"]
    else:
        cmd = ["rclone", "copy", "-P", f"{base}/runs/{a.name}", os.path.join("runs", a.name)]
        if not a.ckpt:
            cmd += ["--exclude", "ckpt.pt*"]
    print(" ".join(cmd))
    sys.exit(subprocess.call(cmd))


def cmd_colab(a):
    if a.action == "notebook":
        from .colab.notebook import write
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        print(write(a.output))
        return
    from .colab import remote
    if a.action == "usage":
        ok, text = remote.usage()
        print(text)
        sys.exit(0 if ok else 1)
    if a.action == "watch":
        try:
            remote.watch(every=remote.parse_duration(a.every), warn_after=remote.parse_duration(a.warn_after),
                         until_idle=a.until_idle, log_path=a.log)
        except KeyboardInterrupt:
            print("\nstopped watching")
        return
    if not a.config:
        sys.exit(f"usage: buildmygpt colab {a.action} <config> [key=value ...] [--gpu A100] [--wheel auto]")
    if a.action == "check":
        ok = remote.print_checks(remote.preflight(a.config, a.overrides, a.gpu, a.wheel, a.prepare, a.upload_data))
        sys.exit(0 if ok else 2)
    remote.run(a.config, a.overrides, gpu=a.gpu, run_name=a.run, wheel=a.wheel, prepare=a.prepare,
               upload_data=a.upload_data, dry_run=a.dry_run,
               retry_for=remote.parse_duration(a.retry_for), retry_every=remote.parse_duration(a.retry_every),
               download=not a.no_download)


def build_parser():
    p = argparse.ArgumentParser(prog="buildmygpt", description="Build your own small GPT: data → pretrain → task fine-tune → evaluate, on a Mac or a Colab A100.")
    p.add_argument("--version", action="version", version=__version__)
    sp = p.add_subparsers(dest="cmd", required=True)

    s = sp.add_parser("init", help="create a research workspace (PLAN/JOURNAL/CLAUDE.md, configs, skill, Colab notebook)")
    s.add_argument("dir", nargs="?", default=".")
    s.add_argument("--name")
    s.add_argument("--force", action="store_true", help="overwrite existing files")
    s.set_defaults(fn=cmd_init)

    s = sp.add_parser("skill", help="install the build-my-gpt Claude Code skill")
    s.add_argument("action", choices=["install"])
    s.add_argument("--dir", default=".", help="project dir (default: .) → <dir>/.claude/skills/")
    s.add_argument("--user", action="store_true", help="install to ~/.claude/skills/ instead")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_skill)

    s = sp.add_parser("eject", help="copy the whole package into <workspace>/lab/buildmygpt for hacking")
    s.add_argument("dir", nargs="?", default=".", help="workspace directory (lab/ is created inside it)")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_eject)

    sp.add_parser("where", help="print the package source path").set_defaults(fn=cmd_where)
    sp.add_parser("doctor", help="check python / torch / device").set_defaults(fn=cmd_doctor)

    s = sp.add_parser("micrograd", help="micrograd experiments")
    s.add_argument("what", choices=["gradcheck", "moons"])
    s.add_argument("--steps", type=int, default=100)
    s.set_defaults(fn=cmd_micrograd)

    s = sp.add_parser("attention", help="attention by hand: check vs PyTorch | show what a checkpoint attends to")
    s.add_argument("what", choices=["check", "show"])
    s.add_argument("out_dir", nargs="?")
    s.add_argument("--text")
    s.add_argument("--layer", type=int, default=-1)
    s.add_argument("--head", type=int)
    s.add_argument("--topk", type=int, default=3)
    s.add_argument("--data-dir")
    s.set_defaults(fn=cmd_attention)

    s = sp.add_parser("prepare", help="prepare data: text (your files) | shakespeare | poetry (全唐詩/宋詩 + title pairs) | pairs (your JSONL) | couplets (律詩對仗 → 上聯→下聯 pairs)")
    s.add_argument("source", choices=["text", "shakespeare", "poetry", "pairs", "couplets"])
    s.add_argument("--out")
    s.add_argument("--collection", default="tang", choices=["tang", "song", "tang+song"], help="poetry / couplets: 全唐詩, 宋詩, or both (tang+song → data/tang_song)")
    s.add_argument("--author", help="poetry: keep one author only, e.g. 蘇軾")
    s.add_argument("--min-freq", type=int, default=1, help="text/poetry: rarer characters become <unk>")
    s.add_argument("--expect", help="text/poetry: stats.json from an earlier build; fail if the rebuilt data differs")
    s.add_argument("--no-cache", action="store_true", help="poetry: delete the downloaded JSON after building (re-download next time)")
    s.add_argument("--val-percent", type=float, default=5.0)
    s.add_argument("--input", action="append", help="text: a .txt/.md file or a folder of them (repeatable); one file is split by blank lines")
    s.add_argument("--raw", action="store_true", help="text: keep .md files as-is (default strips front matter, code blocks, images, HTML)")
    s.add_argument("--extra-chars", default="", help="text: characters to keep in the vocabulary, e.g. a task prompt for prepare pairs")
    s.add_argument("--tokenizer", default="char", choices=["char", "gpt2", "cl100k_base", "o200k_base"],
                   help="text: char (default; Chinese / Japanese / small corpora) or a tiktoken BPE — gpt2 (50,257 tokens) "
                        "suits English and large corpora, like nanoGPT's openwebtext")
    s.add_argument("--jsonl", help='pairs: one {"input": ..., "output": ..., "split": optional} per line')
    s.add_argument("--meta", help="pairs / couplets: meta.pkl whose vocabulary to reuse (the pretraining corpus; couplets default data/<collection>/meta.pkl)")
    s.add_argument("--prompt", help="pairs: text between input and output (default: newline + 標題：)")
    s.add_argument("--end", help="pairs: marks the end of an output (default: newline); use $'\\n\\n' when outputs span lines, e.g. a poem")
    s.set_defaults(fn=cmd_prepare)

    s = sp.add_parser("tokenizers", help="compare char N-gram vs BPE tokenizers on a corpus")
    s.add_argument("corpus")
    s.add_argument("--n-embd", type=int, default=384)
    s.add_argument("--json")
    s.set_defaults(fn=cmd_tokenizers)

    s = sp.add_parser("train", help="train a GPT: train <config> [key=value ...]")
    s.add_argument("args", nargs="*")
    s.add_argument("--help-keys", action="store_true")
    s.set_defaults(fn=cmd_train)

    s = sp.add_parser("sample", help="generate text from <out_dir>/ckpt.pt")
    s.add_argument("out_dir")
    s.add_argument("--start", default="\n")
    s.add_argument("-n", type=int, default=3)
    s.add_argument("--tokens", type=int, default=300)
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--top-k", type=int, default=200)
    s.add_argument("--seed", type=int, default=42, help="random seed; the same seed gives the same text (default 42)")
    s.add_argument("--data-dir")
    s.set_defaults(fn=cmd_sample)

    import os
    s = sp.add_parser("complete", help="task model: give an input (e.g. an article), get the output (e.g. a title)")
    s.add_argument("run_dir")
    s.add_argument("--text")
    s.add_argument("--file")
    s.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    s.add_argument("-n", "--num", type=int, default=1)
    s.add_argument("--max-tokens", type=int, default=48, help="longest output; generation stops earlier at the task's end marker")
    s.add_argument("--form", help="the output is a poem (title line + body): force 五言絕句 / 七言絕句 / 五言律詩 / 七言律詩 while generating")
    s.add_argument("--rep-penalty", type=float, default=1.0, help="with --form: >1 discourages characters already used in the poem, e.g. 1.3")
    s.add_argument("--seed", type=int, help="random seed for --temperature > 0; the same seed gives the same output")
    s.add_argument("--header-lines", type=int, default=0,
                   help="with --form: the model writes N free lines before the title (e.g. a plan line 意象：月、故鄉)")
    s.add_argument("--match-input", action="store_true",
                   help="couplets: the output has the same length and punctuation as the input and reuses none of its characters")
    s.add_argument("--pingze", action="store_true",
                   help="couplets (implies --match-input): 平仄 from 平水韻 — the 2nd/4th/6th character of each clause and its "
                        "last one take the opposite tone of the input, and the output ends on a level (平) tone")
    s.add_argument("--prefix", default="",
                   help="write the start of the output for the model, which continues from it (e.g. $'意象：狂風、風雨\\n')")
    s.add_argument("--data-dir")
    s.set_defaults(fn=cmd_complete)

    s = sp.add_parser("pingze", help="平仄 of each character (平水韻); with two lines, check a couplet: pingze 上聯 [下聯]")
    s.add_argument("text", nargs="+")
    s.set_defaults(fn=cmd_pingze)

    s = sp.add_parser("evaluate", help="task model on val pairs vs TF-IDF keyword and most-common-title baselines")
    s.add_argument("run_dir")
    s.add_argument("-n", type=int, default=300)
    s.add_argument("--split", default="val", choices=["val", "train"])
    s.add_argument("--data-dir")
    s.add_argument("--json")
    s.add_argument("--show", type=int, default=10)
    s.set_defaults(fn=cmd_evaluate)

    s = sp.add_parser("compose", help="write a poem from a title: generate candidates, rank them like search results")
    s.add_argument("run_dir")
    s.add_argument("--title", help="poem title (the theme), e.g. 夜雨思歸")
    s.add_argument("--text", help="白話文 → poem: expand to classical words, pick imagery, find titles by BM25, then compose")
    s.add_argument("--text-file", help="like --text, read from a UTF-8 file")
    s.add_argument("--titles", type=int, default=3, help="--text: how many titles to write under (new + retrieved)")
    s.add_argument("--strict", action="store_true", help="force the form while generating (needs a fixed --form, e.g. 五言絕句)")
    s.add_argument("--rep-penalty", type=float, default=1.0, help="with --strict: >1 discourages repeated characters, e.g. 1.3")
    s.add_argument("--imagery", help="comma-separated images the poem should contain, e.g. 夜雨,孤燈,故園")
    s.add_argument("--form", default="any", help="any | 五言 | 七言 | 五言絕句 | 七言絕句 | 五言律詩 | 七言律詩")
    s.add_argument("--start", help="force the first characters of the poem")
    s.add_argument("-n", "--num", type=int, default=20, help="candidates to generate")
    s.add_argument("--top", type=int, default=3, help="poems to print")
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--device", help="cpu | mps | cuda (default: best available)")
    s.add_argument("--data-dir", help="corpus for the originality index (default: the run's data_dir)")
    s.set_defaults(fn=cmd_compose)

    s = sp.add_parser("export", help="pack a run for use/backup: weights only (fp16) + vocabulary in one folder")
    s.add_argument("run_dir")
    s.add_argument("-o", "--output", help="output folder (default <run_dir>-export)")
    s.add_argument("--fp32", action="store_true", help="keep float32 weights (twice the size)")
    s.add_argument("--data-dir", help="where meta.pkl is, if not in the run folder or the training data_dir")
    s.add_argument("--pack", action="store_true", help="also pack it into one <run>.tar.xz with a manifest (xz -9: ~77%% of fp16 weights; macOS tar opens it)")
    s.add_argument("--zip", action="store_true", help="pack as a plain .zip instead (any unzip tool opens it, but weights barely compress)")
    s.add_argument("--pack-out", help="archive path, ending in .tar.xz or .zip")
    s.set_defaults(fn=cmd_export)

    s = sp.add_parser("import", help="import a model archive made by export --pack / --zip into models/<name>/ (sha256-checked)")
    s.add_argument("archive")
    s.add_argument("-o", "--output", help="target folder (default models/<name>)")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_import)

    s = sp.add_parser("summary", help="turn <run_dir>/log.jsonl into a JOURNAL.md entry draft (real numbers only)")
    s.add_argument("run_dir")
    s.add_argument("--name")
    s.set_defaults(fn=cmd_summary)

    s = sp.add_parser("drive", help="sync with Google Drive via rclone: push data/<name> | pull runs/<name>")
    s.add_argument("action", choices=["push", "pull"])
    s.add_argument("name", help="push: dataset name under data/; pull: run name under runs/")
    s.add_argument("--remote", default=os.environ.get("BUILDMYGPT_RCLONE_REMOTE", "gdrive"))
    s.add_argument("--root", default=os.environ.get("BUILDMYGPT_DRIVE_ROOT", "buildMyGPT"),
                   help="folder under My Drive (default: buildMyGPT)")
    s.add_argument("--ckpt", action="store_true", help="pull: include ckpt.pt")
    s.set_defaults(fn=cmd_drive)

    s = sp.add_parser("colab", help="Colab from the terminal (official Colab CLI): check | usage | run; or notebook")
    s.add_argument("action", choices=["check", "usage", "run", "watch", "notebook"])
    s.add_argument("config", nargs="?", help="check/run: builtin config name or .py file")
    s.add_argument("overrides", nargs="*", help="check/run: key=value overrides")
    s.add_argument("--gpu", default="L4", help="T4 | L4 | G4 | A100 | H100 (default L4: cheaper, easier to get); a list like A100,L4 tries them in order")
    s.add_argument("--run", help="run name (default <config>-<gpu>); results go to runs/<run>/")
    s.add_argument("--wheel", help="'auto' = build from this source checkout, or a .whl path (default: pip install from PyPI)")
    s.add_argument("--prepare", default="auto", help="prepare args for the VM, e.g. \"poetry --collection song --author 蘇軾\"")
    s.add_argument("--upload-data", action="store_true", help="embed the local data_dir files (small datasets only)")
    s.add_argument("--retry-for", default="0", help="keep trying to get a GPU for this long, e.g. 30m, 2h (waiting is free)")
    s.add_argument("--retry-every", default="5m", help="pause between retry rounds (default 5m)")
    s.add_argument("--dry-run", action="store_true", help="only write runs/<run>/colab_job.py; nothing starts on Colab")
    s.add_argument("--no-download", action="store_true", help="run: do not download the trained model (fp16 weights) before stopping")
    s.add_argument("--every", default="5m", help="watch: check interval")
    s.add_argument("--warn-after", default="90m", help="watch: warn when a VM has been running this long")
    s.add_argument("--until-idle", action="store_true", help="watch: exit once no Colab VM is running")
    s.add_argument("--log", default="runs/colab_watch.log", help="watch: append every check to this file")
    s.add_argument("-o", "--output", default="colab/train_on_a100.ipynb", help="notebook: output path")
    s.set_defaults(fn=cmd_colab)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
