"""Build ICU-stay mortality samples from four local MIMIC-III CSV files."""

import argparse
import csv
import re
from pathlib import Path

import pandas as pd


ADMISSION_KEY = ["subject_id", "hadm_id"]
DEMOGRAPHIC_FIELDS = ["gender", "language", "ethnicity", "insurance"]
NOTE_COLUMNS = ["row_id", *ADMISSION_KEY, "charttime", "category", "iserror", "text"]
NOTE_CATEGORIES = {"Nursing", "Nursing/other", "Physician"}
TOKENIZER_NAME = "allenai/scibert_scivocab_uncased"
MAX_MODEL_TOKENS = 512
MAX_SUBSEQUENCES = 30
CHUNK_ROWS = 25_000

# Handle MIMIC markers and bare bracketed dates.
DEID_MARKER = re.compile(r"\[\*\*.*?\*\*\]|\[\d{4}-\d{1,2}-\d{1,2}\]", re.DOTALL)


def csv_options(columns):
    # Reading IDs as strings avoids accidental conversions such as '123' to '123.0'.
    return {
        "usecols": lambda header: header.lower() in columns,
        "dtype": "string",
        "keep_default_na": False,
        "encoding": "utf-8-sig",
    }


def clean_csv(frame, columns, filename):
    frame.columns = frame.columns.str.lower()
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{filename} is missing columns {', '.join(sorted(missing))}")
    for column in columns:
        stripped = frame[column].str.strip()
        frame[column] = stripped.mask(stripped.eq(""))
    return frame


def read_table(data_dir, filename, columns):
    frame = pd.read_csv(data_dir / filename, **csv_options(columns))
    return clean_csv(frame, columns, filename)


def parse_timestamp(values, allow_date=False):
    date_only = values.str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False)
    if allow_date:
        values = values.mask(date_only, values + " 00:00:00")
    else:
        values = values.mask(date_only)
    return pd.to_datetime(values, format="%Y-%m-%d %H:%M:%S", errors="coerce")


def age_at_admission(dob, admittime):
    if pd.isna(dob) or pd.isna(admittime) or admittime.date() < dob.date():
        return float("nan")
    had_birthday = (admittime.month, admittime.day) >= (dob.month, dob.day)
    age = admittime.year - dob.year - int(not had_birthday)
    return min(age, 90)


def load_stays(data_dir):
    patients = read_table(data_dir, "PATIENTS.csv", ["subject_id", "gender", "dob"])
    admissions = read_table(
        data_dir,
        "ADMISSIONS.csv",
        [*ADMISSION_KEY, "admittime", "language", "ethnicity", "insurance", "hospital_expire_flag"],
    )
    icu = read_table(data_dir, "ICUSTAYS.csv", [*ADMISSION_KEY, "icustay_id", "intime"])

    # Drop missing join keys first because pandas can match null keys to each other.
    patients = patients.dropna(subset=["subject_id"])
    admissions = admissions.dropna(subset=ADMISSION_KEY)
    stays = icu.dropna(subset=[*ADMISSION_KEY, "icustay_id"])
    if stays["icustay_id"].duplicated().any():
        raise ValueError("ICUSTAYS.csv contains duplicate icustay_id values")
    stays = stays.merge(admissions, on=ADMISSION_KEY, validate="many_to_one")
    stays = stays.merge(patients, on="subject_id", validate="many_to_one")

    stays["dob"] = parse_timestamp(stays["dob"], allow_date=True)
    stays["admittime"] = parse_timestamp(stays["admittime"], allow_date=True)
    stays["intime"] = parse_timestamp(stays["intime"])
    stays["hospital_expire_flag"] = pd.to_numeric(stays["hospital_expire_flag"], errors="coerce")
    valid = stays["intime"].notna() & stays["hospital_expire_flag"].isin([0, 1])
    stays = stays.loc[valid].copy()

    stays["window_end"] = stays["intime"] + pd.Timedelta(hours=48)
    print(f"ICU rows read {len(icu):,} | matched stays with start time and label {len(stays):,}")
    return stays


def load_eligible_notes(data_dir, stays):
    filename = "NOTEEVENTS.csv"
    windows = stays[[*ADMISSION_KEY, "icustay_id", "intime", "window_end"]]
    matches = []
    note_count = 0
    with (data_dir / filename).open(encoding="utf-8-sig", newline="") as source:
        # Some exports put the table name on a line before the CSV header.
        first_row = next(
            (row for row in csv.reader(source) if any(field.strip() for field in row)),
            [],
        )
        has_title = len(first_row) == 1 and first_row[0].strip().casefold() in {
            "noteevents",
            filename.casefold(),
        }
        if not has_title:
            source.seek(0)

        with pd.read_csv(source, chunksize=CHUNK_ROWS, **csv_options(NOTE_COLUMNS)) as reader:
            for frame in reader:
                note_count += len(frame)
                notes = clean_csv(frame, NOTE_COLUMNS, filename)
                is_error = pd.to_numeric(notes["iserror"], errors="coerce").eq(1).fillna(False)
                notes = notes.loc[~is_error & notes["category"].isin(NOTE_CATEGORIES)].copy()
                notes["charttime"] = parse_timestamp(notes["charttime"])
                notes["row_id"] = pd.to_numeric(notes["row_id"], errors="coerce")
                notes = notes.dropna(subset=[*ADMISSION_KEY, "charttime", "text"])

                # Notes have hadm_id but no icustay_id. Try each stay in the same admission.
                joined = notes.merge(windows, on=ADMISSION_KEY)
                in_window = joined["charttime"].between(joined["intime"], joined["window_end"])
                matches.append(joined.loc[in_window, ["icustay_id", "charttime", "row_id", "text"]])

    if not matches:
        return pd.DataFrame(columns=["icustay_id", "charttime", "row_id", "text"])
    eligible = pd.concat(matches, ignore_index=True)
    print(f"Notes read {note_count:,} | eligible note-to-stay matches {len(eligible):,}")
    return eligible.sort_values(["icustay_id", "charttime", "row_id"], ascending=[True, False, False])


def note_subsequences(text, tokenizer, token_budget):
    """Yield plain-text spans from a note's end, keeping words intact at cut points."""
    text = DEID_MARKER.sub(f" {tokenizer.unk_token} ", text)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    offsets = encoded["offset_mapping"]
    word_ids = encoded.word_ids()
    end = len(offsets)
    while end > 0:
        start = max(0, end - token_budget)
        # Advance past any word that would otherwise be cut between WordPieces.
        while 0 < start < end and word_ids[start] == word_ids[start - 1]:
            start += 1
        if start == end:
            raise ValueError("A word exceeds the subsequence token budget")
        yield text[offsets[start][0]:offsets[end - 1][1]]
        end = start


def build_samples(data_dir, tokenizer):
    """Return the requested nested list of dictionaries, one per ICU stay with notes."""
    data_dir = Path(data_dir)
    token_budget = MAX_MODEL_TOKENS - tokenizer.num_special_tokens_to_add(pair=False)
    stays = load_stays(data_dir)
    notes = load_eligible_notes(data_dir, stays)
    text_by_stay = notes.groupby("icustay_id", sort=False)["text"].agg(list).to_dict()

    samples = []
    for stay in stays.itertuples(index=False):
        subsequences = []
        for note in text_by_stay.get(stay.icustay_id, []):
            for subsequence in note_subsequences(note, tokenizer, token_budget):
                subsequences.append(subsequence)
                if len(subsequences) == MAX_SUBSEQUENCES:
                    break
            if len(subsequences) == MAX_SUBSEQUENCES:
                break
        if not subsequences:
            continue

        demographics = {"age": age_at_admission(stay.dob, stay.admittime)}
        for field in DEMOGRAPHIC_FIELDS:
            value = getattr(stay, field)
            demographics[field] = float("nan") if pd.isna(value) else value
        samples.append(
            {
                "visit_id": str(stay.icustay_id),
                "patient_id": str(stay.subject_id),
                "notes": subsequences,
                "demographics": demographics,
                "severity_scores": [float("nan")] * 3,  # OASIS, SAPS II, SOFA
                "label": int(stay.hospital_expire_flag),
            }
        )
    print(f"Stays without usable notes {len(stays) - len(samples):,}")
    return samples


def make_pyhealth_datasets(samples, seed=42):
    """Return the PyHealth dataset and its train, validation, and test subsets."""
    if not samples:
        raise ValueError("No stays with eligible notes were found")

    from pyhealth.datasets import create_sample_dataset, split_by_patient

    flat_samples = []
    for sample in samples:
        flat_sample = sample.copy()
        demographics = flat_sample.pop("demographics")
        flat_sample["age"] = float(demographics["age"])
        for field in DEMOGRAPHIC_FIELDS:
            value = demographics[field]
            flat_sample[field] = "<MISSING>" if pd.isna(value) else value
        flat_samples.append(flat_sample)

    input_fields = ["notes", "age", *DEMOGRAPHIC_FIELDS, "severity_scores"]
    dataset = create_sample_dataset(
        samples=flat_samples,
        input_schema=dict.fromkeys(input_fields, "raw"),
        output_schema={"label": "raw"},
        dataset_name="MIMIC-III",
        task_name="in_hospital_mortality",
    )
    train, val, test = split_by_patient(dataset, ratios=[0.8, 0.1, 0.1], seed=seed)
    patient_sets = [{sample["patient_id"] for sample in split} for split in (train, val, test)]
    if sum(map(len, patient_sets)) != len(set.union(*patient_sets)):
        raise RuntimeError("A patient appears in multiple splits")
    return dataset, train, val, test


def print_summary(name, samples):
    stay_count = len(samples)
    patient_count = len({sample["patient_id"] for sample in samples})
    lengths = pd.Series([len(sample["notes"]) for sample in samples], dtype="int64")
    print(f"\n{name} | {stay_count:,} stays | {patient_count:,} patients | {lengths.sum():,} subsequences")
    if not stay_count:
        return
    print(f"Subsequences per stay, min / median / max   {lengths.min()} / {lengths.median():g} / {lengths.max()}")
    labels = pd.Series([sample["label"] for sample in samples]).value_counts().reindex([0, 1], fill_value=0)
    print("Mortality labels (0 survived, 1 died)")
    for label, count in labels.items():
        print(f"  {label}   {count:,} ({count / stay_count:.1%})")

    demographics = pd.DataFrame([sample["demographics"] for sample in samples])
    age_bands = pd.cut(
        demographics["age"], bins=[0, 18, 40, 65, 80, 90, 91], right=False,
        labels=["0-17", "18-39", "40-64", "65-79", "80-89", "90 (capped)"],
    )
    distributions = {"Age at admission": age_bands, **{field: demographics[field] for field in DEMOGRAPHIC_FIELDS}}
    for field, values in distributions.items():
        print(field)
        values = values.astype(object).where(values.notna(), "<MISSING>")
        for value, count in values.value_counts().items():
            print(f"  {value}   {count:,} ({count / stay_count:.1%})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Directory containing the four MIMIC-III CSVs")
    parser.add_argument("--tokenizer", default=TOKENIZER_NAME, help="SciBERT tokenizer name or local tokenizer directory")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the patient-level split")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    samples = build_samples(args.data_dir, tokenizer)
    print_summary("All samples", samples)
    _, train, val, test = make_pyhealth_datasets(samples, seed=args.seed)
    samples_by_visit = {sample["visit_id"]: sample for sample in samples}
    for name, split in [("Train", train), ("Validation", val), ("Test", test)]:
        raw_split = [samples_by_visit[sample["visit_id"]] for sample in split]
        print_summary(name, raw_split)


if __name__ == "__main__":
    main()
