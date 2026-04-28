"""
generate_hypothesis.py
======================
Generates hypothesis translation files using IndicTrans2
(ai4bharat/indictrans2-en-indic-1B)

Usage:
    python generate_hypothesis.py              # all 11 languages
    python generate_hypothesis.py --lang hi    # just Hindi
    python generate_hypothesis.py --lang hi bn ta
"""

import os
import argparse
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit.processor import IndicProcessor

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATASETS_DIR = os.path.join(BASE_DIR, "datasets", "samanantar")

LANGUAGES = {
    "as": ("Assamese",  "as"),
    "bn": ("Bengali",   "bn"),
    "gu": ("Gujarati",  "gu"),
    "hi": ("Hindi",     "hi"),
    "kn": ("Kannada",   "kn"),
    "ml": ("Malayalam", "ml"),
    "mr": ("Marathi",   "mr"),
    "or": ("Odia",      "or"),
    "pa": ("Punjabi",   "pa"),
    "ta": ("Tamil",     "ta"),
    "te": ("Telugu",    "te"),
}

FLORES = {
    "as": "asm_Beng", "bn": "ben_Beng", "gu": "guj_Gujr",
    "hi": "hin_Deva", "kn": "kan_Knda", "ml": "mal_Mlym",
    "mr": "mar_Deva", "or": "ory_Orya", "pa": "pan_Guru",
    "ta": "tam_Taml", "te": "tel_Telu"
}

R="\033[0m"; BOLD="\033[1m"; GR="\033[92m"
YL="\033[93m"; CY="\033[96m"; RD="\033[91m"
def b(s): return f"{BOLD}{s}{R}"
def g(s): return f"{GR}{s}{R}"
def y(s): return f"{YL}{s}{R}"
def c(s): return f"{CY}{s}{R}"
def r(s): return f"{RD}{s}{R}"
def sep(ch="─", w=65): return c(ch * w)


def translate_language(lang_code, lang_name, model, tokenizer, ip):
    folder      = os.path.join(DATASETS_DIR, f"en-{lang_code}")
    src_path    = os.path.join(folder, "source.en")
    hyp_path    = os.path.join(folder, f"hypothesis.{lang_code}")
    flores_code = FLORES[lang_code]

    if not os.path.exists(src_path):
        print(f"  {r('✗')} {lang_name:<12} source.en not found")
        return False

    sentences = [l.strip() for l in open(src_path, encoding="utf-8") if l.strip()]
    print(f"  {y('→')} {lang_name:<12} translating {len(sentences)} sentences...")

    translated = []
    for i in range(0, len(sentences), 4):
        batch   = sentences[i:i+4]
        inputs  = ip.preprocess_batch(batch, src_lang="eng_Latn", tgt_lang=flores_code)
        tokens  = tokenizer(inputs, truncation=True, padding="longest",
                            return_tensors="pt", return_attention_mask=True)
        with torch.no_grad():
            out = model.generate(**tokens, max_length=256, num_beams=5)
        decoded = tokenizer.batch_decode(out, skip_special_tokens=True,
                                         clean_up_tokenization_spaces=True)
        translated.extend(ip.postprocess_batch(decoded, lang=flores_code))
        if (i // 4 + 1) % 10 == 0:
            print(f"     {i+4}/{len(sentences)} done...", end="\r")

    with open(hyp_path, "w", encoding="utf-8") as f:
        f.writelines(l + "\n" for l in translated)

    print(f"  {g('✔')} {lang_name:<12} {len(translated)} sentences saved → {hyp_path}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Generate hypothesis files using IndicTrans2"
    )
    parser.add_argument("--lang", nargs="*", metavar="CODE",
                        help="Language codes e.g. hi bn ta. Omit for all.")
    args = parser.parse_args()

    langs = {k: v for k, v in LANGUAGES.items()
             if not args.lang or k in args.lang}

    print()
    print(sep("═"))
    print(b(c("  GENERATING HYPOTHESIS FILES")))
    print(sep("═"))
    print(f"  Translator : IndicTrans2 (ai4bharat/indictrans2-en-indic-1B)")
    print(f"  Languages  : {len(langs)}")
    print()

    print(y("  Loading IndicTrans2 model..."))
    model_dir = os.path.join(BASE_DIR, "indictrans2_model")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model     = AutoModelForSeq2SeqLM.from_pretrained(
                    model_dir, trust_remote_code=True,
                    torch_dtype=torch.float32).eval()
    ip        = IndicProcessor(inference=True)
    print(g("  Model loaded!"))
    print()

    ok = fail = 0
    for code, (name, _) in langs.items():
        result = translate_language(code, name, model, tokenizer, ip)
        print()
        if result: ok += 1
        else:      fail += 1

    print(sep("═"))
    print(f"  {g(str(ok))} done    {r(str(fail))} failed")
    print()
    if ok > 0:
        print(g("  Now run evaluation:"))
        print(f"  {c('python mt_evaluator.py --evaluate')}")
    print()


if __name__ == "__main__":
    main()








    