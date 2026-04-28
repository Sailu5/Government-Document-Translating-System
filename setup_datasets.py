"""
setup_datasets.py
=================
Run once from your project root to create the full datasets/ folder
with placeholder files for all 22 official Indian languages.

Usage:
    python setup_datasets.py
"""

import os

INDIAN_LANGUAGES = {
    "as":  "Assamese",
    "bn":  "Bengali",
    "brx": "Bodo",
    "doi": "Dogri",
    "gu":  "Gujarati",
    "hi":  "Hindi",
    "kn":  "Kannada",
    "ks":  "Kashmiri",
    "gom": "Konkani",
    "mai": "Maithili",
    "ml":  "Malayalam",
    "mni": "Manipuri",
    "mr":  "Marathi",
    "ne":  "Nepali",
    "or":  "Odia",
    "pa":  "Punjabi",
    "sa":  "Sanskrit",
    "sat": "Santali",
    "sd":  "Sindhi",
    "ta":  "Tamil",
    "te":  "Telugu",
    "ur":  "Urdu",
}

DATASETS = ["samanantar_sample", "flores200_sample"]

SAMPLE_EN = [
    "The government has issued new guidelines for public welfare.",
    "Citizens are requested to follow the official instructions carefully.",
    "The new policy will benefit all sections of society.",
    "Education and health are the top priorities of the government.",
    "The document must be submitted before the deadline.",
    "All applications should be filled in the prescribed format.",
    "The scheme aims to provide financial assistance to farmers.",
    "Digital literacy is essential for progress in modern India.",
    "Public transport services will be expanded in rural areas.",
    "The ministry has released the annual report for public review.",
]

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets")

GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
RESET  = "\033[0m"
BOLD   = "\033[1m"


def main():
    print(f"\n{BOLD}{CYAN}Setting up datasets folder...{RESET}\n")
    created = 0

    for dataset in DATASETS:
        print(f"  {YELLOW}[{dataset}]{RESET}")
        for code, name in INDIAN_LANGUAGES.items():
            folder = os.path.join(BASE, dataset, f"en-{code}")
            os.makedirs(folder, exist_ok=True)

            src = os.path.join(folder, "source.en")
            if not os.path.exists(src):
                with open(src, "w", encoding="utf-8") as f:
                    f.write(f"# English source sentences for {name} ({code}) translation\n")
                    for s in SAMPLE_EN:
                        f.write(s + "\n")
                created += 1

            ref = os.path.join(folder, f"reference.{code}")
            if not os.path.exists(ref):
                with open(ref, "w", encoding="utf-8") as f:
                    f.write(f"# Human reference translation in {name} ({code})\n")
                    f.write(f"# Replace the lines below with actual {name} translations\n")
                    for s in SAMPLE_EN:
                        f.write(f"# TODO: {s}\n")
                created += 1

            hyp = os.path.join(folder, f"hypothesis.{code}")
            if not os.path.exists(hyp):
                with open(hyp, "w", encoding="utf-8") as f:
                    f.write(f"# MT hypothesis output in {name} ({code})\n")
                    f.write(f"# Replace the lines below with your MT system output in {name}\n")
                    for s in SAMPLE_EN:
                        f.write(f"# TODO: {s}\n")
                created += 1

            print(f"    {GREEN}+{RESET}  en-{code}  ({name})")

    custom = os.path.join(BASE, "custom")
    os.makedirs(custom, exist_ok=True)
    readme = os.path.join(custom, "README.md")
    if not os.path.exists(readme):
        with open(readme, "w", encoding="utf-8") as f:
            f.write("# Custom Dataset\n\nDrop your own files here:\n\n")
            f.write("```\ncustom/\n  en-<code>/\n    source.en\n")
            f.write("    reference.<code>\n    hypothesis.<code>\n```\n")
        created += 1

    print(f"\n{GREEN}Done!{RESET}")
    print(f"  Location : {BASE}")
    print(f"  Datasets : {len(DATASETS)}")
    print(f"  Languages: {len(INDIAN_LANGUAGES)}")
    print(f"  Files    : {created} created\n")
    print(f"{YELLOW}Next steps:{RESET}")
    print("  1. Fill reference.<code> with human translations")
    print("  2. Fill hypothesis.<code> with your MT system output")
    print("  3. python evaluate_translations.py\n")


if __name__ == "__main__":
    main()