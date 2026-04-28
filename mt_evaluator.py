"""
mt_evaluator.py
===============
Evaluates translation accuracy of your GOV_DOC_TRANSLATOR project.

Metrics  : BLEU, chrF, TER, METEOR, Precision, Recall
Input    : source.en + reference.<code> + hypothesis.<code>
Datasets : Samanantar (cloned) OR your own DocAnalyser output

Usage:
    python mt_evaluator.py --setup            # create folder structure
    python mt_evaluator.py --download         # download data from samanantar
    python mt_evaluator.py --evaluate         # run all metrics
    python mt_evaluator.py --evaluate --lang hi
    python mt_evaluator.py --from-doc <file>  # evaluate your DocAnalyser output
    python mt_evaluator.py --status           # check what files exist
"""

import os, sys, argparse, csv, json, glob
from datetime import datetime

# ──────────────────────────────────────────────────────────────
# LANGUAGES
# ──────────────────────────────────────────────────────────────
SAMANANTAR_LANGS = {
    "as": "Assamese", "bn": "Bengali",  "gu": "Gujarati",
    "hi": "Hindi",    "kn": "Kannada",  "ml": "Malayalam",
    "mr": "Marathi",  "or": "Odia",     "pa": "Punjabi",
    "ta": "Tamil",    "te": "Telugu",
}

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATASETS_DIR = os.path.join(BASE_DIR, "datasets", "Samanantar")
RESULTS_DIR  = os.path.join(BASE_DIR, "evaluation_results")
NUM_SENTS    = 500

# ──────────────────────────────────────────────────────────────
# COLORS
# ──────────────────────────────────────────────────────────────
R="\033[0m"; BOLD="\033[1m"; GR="\033[92m"; YL="\033[93m"
CY="\033[96m"; RD="\033[91m"; BL="\033[94m"; MG="\033[95m"

def b(s):  return f"{BOLD}{s}{R}"
def g(s):  return f"{GR}{s}{R}"
def y(s):  return f"{YL}{s}{R}"
def c(s):  return f"{CY}{s}{R}"
def r(s):  return f"{RD}{s}{R}"
def sep(ch="─", w=70): return c(ch * w)

def bleu_c(v):
    s = "{:.2f}".format(v)
    if v >= 40: return g(s)
    if v >= 20: return y(s)
    return r(s)

def ter_c(v):
    s = "{:.2f}".format(v)
    if v <= 40: return g(s)
    if v <= 70: return y(s)
    return r(s)

def chrf_c(v):
    s = "{:.2f}".format(v)
    if v >= 60: return g(s)
    if v >= 40: return y(s)
    return r(s)

def meteor_c(v):
    s = "{:.2f}".format(v)
    if v >= 50: return g(s)
    if v >= 30: return y(s)
    return r(s)

# ──────────────────────────────────────────────────────────────
# DEPENDENCY CHECK
# ──────────────────────────────────────────────────────────────
def check_deps(need_datasets=False):
    missing = []
    try: 
        import sacrebleu
    except ImportError: missing.append("sacrebleu")
    try: 
        import nltk
    except ImportError: missing.append("nltk")
    if need_datasets:
        try: 
            import datasets
        except ImportError: 
            missing.append("datasets")
        try: 
            import pandas
        except ImportError: 
            missing.append("pandas")
        try: 
            import pyarrow
        except ImportError: 
            missing.append("pyarrow")
    if missing:
        print(r(f"\n  Missing packages: {', '.join(missing)}"))
        print(y(f"  Run: pip install {' '.join(missing)}"))
        sys.exit(1)

    # Download NLTK wordnet for METEOR
    import nltk
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        print(y("  Downloading NLTK wordnet for METEOR..."))
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)

# ──────────────────────────────────────────────────────────────
# SETUP FOLDER STRUCTURE
# ──────────────────────────────────────────────────────────────
def setup_folders():
    print()
    print(sep("═"))
    print(b(c("  SETTING UP FOLDER STRUCTURE")))
    print(sep("═"))

    os.makedirs(RESULTS_DIR, exist_ok=True)

    for code, name in SAMANANTAR_LANGS.items():
        folder = os.path.join(DATASETS_DIR, f"en-{code}")
        os.makedirs(folder, exist_ok=True)
        print(f"  {g('+')}  datasets/samanantar_sample/en-{code}/  ({name})")

    print()
    print(g("  Folders created successfully!"))
    print(f"  Root : {DATASETS_DIR}")
    print()

# ──────────────────────────────────────────────────────────────
# DOWNLOAD DATA
# ──────────────────────────────────────────────────────────────
def download_data(lang_filter=None):
    check_deps(need_datasets=True)
    from datasets import load_dataset

    print()
    print(sep("═"))
    print(b(c("  DOWNLOADING SAMANANTAR DATA")))
    print(sep("═"))
    print(f"  Sentences per language : {y(str(NUM_SENTS))}")
    print()

    langs = {k: v for k, v in SAMANANTAR_LANGS.items()
             if not lang_filter or k in lang_filter}

    ok = fail = 0
    for code, name in langs.items():
        folder   = os.path.join(DATASETS_DIR, f"en-{code}")
        src_path = os.path.join(folder, "source.en")
        ref_path = os.path.join(folder, f"reference.{code}")

        if os.path.exists(src_path) and os.path.exists(ref_path):
            n = sum(1 for _ in open(src_path, encoding="utf-8"))
            print(f"  {g('✔')} {name:<12} already exists ({n} sentences) — skipping")
            ok += 1
            continue

        print(f"  {y('↓')} {name:<12} downloading...", end=" ", flush=True)
        try:
            ds = load_dataset("ai4bharat/samanantar", f"en-{code}",
                              split="train", trust_remote_code=True)
            os.makedirs(folder, exist_ok=True)
            count = min(NUM_SENTS, len(ds))
            written = 0
            with open(src_path, "w", encoding="utf-8") as sf, \
                 open(ref_path, "w", encoding="utf-8") as rf:
                for item in ds.select(range(count)):
                    s = str(item.get("src","")).strip()
                    t = str(item.get("tgt","")).strip()
                    if s and t and s != "nan" and t != "nan":
                        sf.write(s + "\n")
                        rf.write(t + "\n")
                        written += 1
            print(g(f"✔  {written} sentences saved"))
            ok += 1
        except Exception as e:
            print(r(f"✗  {e}"))
            fail += 1

    print()
    print(f"  {g(str(ok))} downloaded    {r(str(fail))} failed")
    print()

# ──────────────────────────────────────────────────────────────
# READ FILE
# ──────────────────────────────────────────────────────────────
def read_lines(path, limit=None):
    if not os.path.exists(path): return []
    with open(path, encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    if limit:
        lines = lines[:limit]
    return lines
# ──────────────────────────────────────────────────────────────
# COMPUTE ALL METRICS
# ──────────────────────────────────────────────────────────────
def compute_all_metrics(hyps, refs):
    from sacrebleu.metrics import BLEU, CHRF, TER
    import nltk
    bleu  = BLEU(effective_order=True).corpus_score(hyps, [refs])
    chrf  = CHRF().corpus_score(hyps, [refs])
    ter   = TER().corpus_score(hyps, [refs])
    meteor_scores = []
    for h, r_ in zip(hyps, refs):
        try:
            score = nltk.translate.meteor_score.single_meteor_score(
                r_.split(), h.split()
            )
            meteor_scores.append(score * 100)
        except Exception:
            meteor_scores.append(0.0)
    meteor = sum(meteor_scores) / len(meteor_scores) if meteor_scores else 0.0
    total_prec = total_rec = 0.0
    for h, r_ in zip(hyps, refs):
        h_toks = set(h.lower().split())
        r_toks = set(r_.lower().split())
        if not h_toks or not r_toks:
            continue
        match = len(h_toks & r_toks)
        total_prec += match / len(h_toks)
        total_rec  += match / len(r_toks)
    n = len(hyps)
    precision = (total_prec / n * 100) if n else 0.0
    recall    = (total_rec  / n * 100) if n else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "BLEU"      : round(bleu.score,   2),
        "chrF"      : round(chrf.score,   2),
        "TER"       : round(ter.score,    2),
        "METEOR"    : round(meteor,        2),
        "Precision" : round(precision,     2),
        "Recall"    : round(recall,        2),
        "F1"        : round(f1,            2),
    }

# ──────────────────────────────────────────────────────────────
# PRINT METRICS BOX
# ──────────────────────────────────────────────────────────────
def print_metrics(scores, lang_name, n_sents):
    print(f"  {b(lang_name)}  —  {y(str(n_sents))} sentences evaluated")
    print()
    print(f"    {'Metric':<12}  {'Score':>8}  {'Range / Note'}")
    print(f"    {'──────':<12}  {'─────':>8}  {'──────────────────────'}")
    print(f"    {'BLEU':<12}  {bleu_c(scores['BLEU']):>16}  0-100  (>=40 good, >=20 ok)")
    print(f"    {'chrF':<12}  {chrf_c(scores['chrF']):>16}  0-100  (>=60 good, >=40 ok)")
    print(f"    {'TER':<12}  {ter_c(scores['TER']):>16}  0-inf  (<=40 good  — lower better)")
    print(f"    {'METEOR':<12}  {meteor_c(scores['METEOR']):>16}  0-100  (>=50 good, >=30 ok)")
    print(f"    {'Precision':<12}  {y('{:.2f}'.format(scores['Precision'])):>16}  token overlap precision")
    print(f"    {'Recall':<12}  {y('{:.2f}'.format(scores['Recall'])):>16}  token overlap recall")
    print(f"    {'F1':<12}  {y('{:.2f}'.format(scores['F1'])):>16}  harmonic mean P/R")
    print()

# ──────────────────────────────────────────────────────────────
# EVALUATE
# ──────────────────────────────────────────────────────────────
def evaluate(lang_filter=None, src_file=None, hyp_file=None, ref_file=None, lang_code="custom"):
    check_deps()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print()
    print(sep("═"))
    print(b(c("  MT EVALUATION  —  BLEU · chrF · TER · METEOR · P · R · F1")))
    print(sep("═"))
    print()

    results = []

    # ── Custom file mode (from DocAnalyser output) ──
    if src_file or hyp_file or ref_file:
        if not hyp_file or not ref_file:
            print(r("  --from-doc mode requires --hyp and --ref file paths."))
            sys.exit(1)
        hyps = read_lines(hyp_file)
        refs = read_lines(ref_file)
        if not hyps or not refs:
            print(r("  Could not read hypothesis or reference files."))
            sys.exit(1)
        if len(hyps) != len(refs):
            print(r(f"  Line mismatch — hyp: {len(hyps)}, ref: {len(refs)}"))
            sys.exit(1)
        scores = compute_all_metrics(hyps, refs)
        print_metrics(scores, f"Custom ({lang_code})", len(hyps))
        results.append({"language": "custom", "code": lang_code, **scores})

    else:
        # ── Dataset mode ──
        langs = {k: v for k, v in SAMANANTAR_LANGS.items()
                 if not lang_filter or k in lang_filter}

        for code, name in langs.items():
            folder   = os.path.join(DATASETS_DIR, f"en-{code}")
            ref_path = os.path.join(folder, f"reference.{code}")
            hyp_path = os.path.join(folder, f"hypothesis.{code}")

            hyps = read_lines(hyp_path)
            refs = read_lines(ref_path, limit=len(hyps))

            print(sep("·"))
            print(f"  {b(name)} ({y(code)})")
            print()

            if not refs:
                print(f"  {r('✗ reference missing')} — run --download first")
                print()
                continue
            if not hyps:
                print(f"  {r('✗ hypothesis missing')}")
                print(f"  {y('→')} Expected: {hyp_path}")
                print(f"  {y('→')} Generate using IndicTrans2 then re-run")
                print()
                continue
            if len(refs) != len(hyps):
                print(f"  {r('✗ line mismatch')}  ref:{len(refs)}  hyp:{len(hyps)}")
                print()
                continue

            scores = compute_all_metrics(hyps, refs)
            print_metrics(scores, name, len(refs))
            results.append({"language": name, "code": code, **scores})

    # ── Summary ──
    if len(results) > 1:
        print(sep("═"))
        print(b(c("  SUMMARY")))
        print(sep("═"))
        hdr = f"  {'Language':<13} {'BLEU':>7} {'chrF':>7} {'TER':>7} {'METEOR':>8} {'F1':>7}"
        print(b(hdr))
        print(sep())
        for row in sorted(results, key=lambda x: x["BLEU"], reverse=True):
            bl = "{:.2f}".format(row['BLEU'])
            ch = "{:.2f}".format(row['chrF'])
            te = "{:.2f}".format(row['TER'])
            me = "{:.2f}".format(row['METEOR'])
            f1 = "{:.2f}".format(row['F1'])
            print(f"  {row['language']:<13} "
                  f"{bleu_c(row['BLEU']):>16} "
                  f"{chrf_c(row['chrF']):>16} "
                  f"{ter_c(row['TER']):>16} "
                  f"{meteor_c(row['METEOR']):>17} "
                  f"{y(f1):>16}")

        avg = {k: sum(x[k] for x in results)/len(results)
               for k in ["BLEU","chrF","TER","METEOR","F1"]}
        print(sep())
        print(f"  {'AVERAGE':<13} "
              f"{bleu_c(avg['BLEU']):>16} "
              f"{chrf_c(avg['chrF']):>16} "
              f"{ter_c(avg['TER']):>16} "
              f"{meteor_c(avg['METEOR']):>17} "
              f"{y('{:.2f}'.format(avg['F1'])):>16}")
        print(sep("═"))

        best  = max(results, key=lambda x: x["BLEU"])
        worst = min(results, key=lambda x: x["BLEU"])
        print(f"\n  Best  BLEU : {g(best['language'])}  ->  {g('{:.2f}'.format(best['BLEU']))}")
        print(f"  Worst BLEU : {r(worst['language'])}  ->  {r('{:.2f}'.format(worst['BLEU']))}")
        print()

    # ── Save results ──
    if results:
        ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = os.path.join(RESULTS_DIR, f"results_{ts}.csv")
        fields   = ["language","code","BLEU","chrF","TER","METEOR","Precision","Recall","F1"]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(results)
        print(g(f"  Results saved → {csv_path}"))
        print()

# ──────────────────────────────────────────────────────────────
# STATUS
# ──────────────────────────────────────────────────────────────
def check_status():
    print()
    print(sep("═"))
    print(b(c("  FILE STATUS")))
    print(sep("═"))
    print(f"  {'Language':<13} {'source.en':>11} {'reference':>11} {'hypothesis':>12}  {'Status'}")
    print(sep())

    ready = 0
    for code, name in SAMANANTAR_LANGS.items():
        folder  = os.path.join(DATASETS_DIR, f"en-{code}")
        src_ok  = os.path.exists(os.path.join(folder, "source.en"))
        ref_ok  = os.path.exists(os.path.join(folder, f"reference.{code}"))
        hyp_ok  = os.path.exists(os.path.join(folder, f"hypothesis.{code}"))
        s = g("✔") if src_ok else r("✗")
        rf= g("✔") if ref_ok else r("✗")
        h = g("✔") if hyp_ok else y("pending")
        if src_ok and ref_ok and hyp_ok:
            status = g("READY"); ready += 1
        elif src_ok and ref_ok:
            status = y("need hypothesis")
        else:
            status = r("need download")
        print(f"  {name:<13} {s:>19} {rf:>19} {h:>20}  {status}")

    print(sep())
    print(f"\n  {g(str(ready))}/{len(SAMANANTAR_LANGS)} languages ready\n")

# ──────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description="MT Evaluator — BLEU, chrF, TER, METEOR, P, R, F1")
    p.add_argument("--setup",    action="store_true", help="Create folder structure")
    p.add_argument("--download", action="store_true", help="Download samanantar data")
    p.add_argument("--evaluate", action="store_true", help="Run evaluation")
    p.add_argument("--status",   action="store_true", help="Show file status")
    p.add_argument("--lang",   nargs="*", metavar="CODE", help="Filter langs e.g. hi bn ta")
    p.add_argument("--from-doc", metavar="FILE", help="Evaluate your DocAnalyser output")
    p.add_argument("--hyp",    metavar="FILE", help="Hypothesis file path")
    p.add_argument("--ref",    metavar="FILE", help="Reference file path")
    p.add_argument("--lang-code", default="custom", help="Language code for custom mode")
    args = p.parse_args()

    if not any([args.setup, args.download, args.evaluate, args.status, args.from_doc]):
        check_status()
        return

    lf = args.lang or None

    if args.setup:    
        setup_folders()
    if args.download: 
        download_data(lf)
    if args.status:   
        check_status()
    if args.evaluate or args.from_doc:
        evaluate(
            lang_filter=lf,
            src_file=args.from_doc,
            hyp_file=args.hyp,
            ref_file=args.ref,
            lang_code=args.lang_code
        )

if __name__ == "__main__":
    main()