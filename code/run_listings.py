"""Run every listing in code/listings and compare with the saved output.

    python code/run_listings.py            # check against code/outputs
    python code/run_listings.py --update   # rewrite code/outputs
    python code/run_listings.py s08 s09    # only some

A listing is split into cells at lines starting with "# %%". Cells share state,
like a notebook, and each cell's printed output is saved separately.
"""
import contextlib, io, json, os, pathlib, runpy, sys, warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "pumps"), str(HERE / "listings")]


def cells(path):
    out, cur = [], []
    for line in path.read_text().splitlines():
        if line.startswith("# %%"):
            if any(s.strip() for s in cur):
                out.append("\n".join(cur).strip("\n"))
            cur = []
        else:
            cur.append(line)
    if any(s.strip() for s in cur):
        out.append("\n".join(cur).strip("\n"))
    return out


def run(path):
    space, results = {"__name__": "__main__"}, []
    os.chdir(HERE)
    for i, src in enumerate(cells(path), 1):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(src, f"{path.name}:{i}", "exec"), space)
        results.append(buf.getvalue().rstrip("\n"))
    return results


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    update, bad = "--update" in sys.argv, 0
    for path in sorted((HERE / "listings").glob("s*.py")):
        if args and not any(path.stem.startswith(a) for a in args):
            continue
        got, saved = run(path), HERE / "outputs" / f"{path.stem}.json"
        if update:
            saved.write_text(json.dumps(got, indent=1) + "\n")
            print(f"== {path.stem}")
            for i, g in enumerate(got, 1):
                print(f"[{i}]\n{g}")
        else:
            same = saved.exists() and json.loads(saved.read_text()) == got
            bad += not same
            print("ok  " if same else "DIFF", path.stem)
    sys.exit(bool(bad))
