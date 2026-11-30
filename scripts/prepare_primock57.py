"""Build paired MedMemory benchmarks from the official PriMock57 TextGrids."""

import argparse
import copy
import json
import math
import re
from pathlib import Path


CASE_ID = re.compile(r"day\d+_consultation\d+")
INTERVAL = re.compile(
    r'^\s*intervals \[(\d+)\]:\s*\n\s*xmin\s*=\s*(\S+)\s*\n'
    r'\s*xmax\s*=\s*(\S+)\s*\n\s*text\s*=\s*"((?:[^\"]|\"\")*)"[ \t]*$',
    re.MULTILINE,
)
TRANSCRIBER_TAG = re.compile(r"</?UNSURE>|<UNIN\s*/>|<INAUDIBLE_SPEECH\s*/>", re.I)


def parse_track(path, role):
    grid = path.read_text(encoding="utf-8-sig")
    declared_counts = re.findall(r"intervals: size\s*=\s*(\d+)", grid)
    matches = INTERVAL.findall(grid)
    if len(declared_counts) != 1 or len(matches) != int(declared_counts[0]):
        raise ValueError(f"Unexpected TextGrid layout or interval count: {path.name}")
    bounds = re.search(r"(?m)^xmax\s*=\s*(\S+)", grid)
    duration = float(bounds[1]) if bounds else 0
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid recording duration: {path.name}")
    segments = []
    for index, begin, finish, mark in matches:
        start, end = float(begin), float(finish)
        if not (0 <= start <= end <= duration + 0.001):
            raise ValueError(f"Invalid timestamps: {path.name}, interval {index}")
        text = " ".join(TRANSCRIBER_TAG.sub("", mark.replace('""', '"')).split())
        if text:
            segments.append({"segment_id": f"{'d' if role == 'doctor' else 'p'}{int(index):03d}",
                             "start": start, "end": end, "speaker_id": role,
                             "speaker_role": role, "text": text})
    if not segments:
        raise ValueError(f"No usable utterances: {path.name}")
    return segments, duration


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--base-config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    base = json.loads(args.base_config.read_text(encoding="utf-8"))
    transcripts = args.dataset / "transcripts"
    doctor_cases = {path.name.removesuffix("_doctor.TextGrid") for path in transcripts.glob("*_doctor.TextGrid")}
    patient_cases = {path.name.removesuffix("_patient.TextGrid") for path in transcripts.glob("*_patient.TextGrid")}
    reference_cases = {path.stem for path in (args.dataset / "notes").glob("*.json")}
    if doctor_cases != patient_cases or doctor_cases != reference_cases or len(doctor_cases) != 57:
        raise ValueError("Expected exactly 57 matched doctor, patient and reference note triples")
    inventory = []
    for case in sorted(doctor_cases):
        if not CASE_ID.fullmatch(case):
            raise ValueError(f"Unexpected consultation ID: {case}")
        doctor, doctor_duration = parse_track(transcripts / f"{case}_doctor.TextGrid", "doctor")
        patient, patient_duration = parse_track(transcripts / f"{case}_patient.TextGrid", "patient")
        segments = sorted(doctor + patient, key=lambda item: (item["start"], item["end"], item["segment_id"]))
        duration = max(doctor_duration, patient_duration)
        recording = dict(session_id=f"primock57_{case}", source="primock57_manual", language="en",
                         duration_seconds=duration, segments=segments,
                         metadata={"dataset_case_id": case, "dataset_revision": args.revision})
        save_json(args.output / "transcripts" / f"{case}.json", recording)
        inventory.append({"id": case, "utterances": len(segments), "duration_seconds": duration})

    by_length = sorted(inventory, key=lambda item: (item["utterances"], item["id"]))
    pilot = {by_length[index]["id"] for index in (0, 11, 22, 33, 44, 56)}
    save_json(args.output / "inventory.json", {"revision": args.revision, "cases": inventory, "pilot": sorted(pilot)})
    strategies = base["strategies"]
    for split, rows in (("pilot", [r for r in inventory if r["id"] in pilot]),
                        ("heldout", [r for r in inventory if r["id"] not in pilot])):
        for rotation in range(3):
            rotated_rows = rows[rotation::3]
            config = copy.deepcopy(base)
            config.update(name=f"primock57-{split}-{rotation}", repetitions=1, output_dir="gpu-results")
            config["strategies"] = strategies[rotation:] + strategies[:rotation]
            config["dataset"] = {"name": "PriMock57 human transcripts", "version": args.revision,
                                 "cases": [{"id": row["id"], "transcript": f"transcripts/{row['id']}.json"}
                                           for row in rotated_rows]}
            # Give the actual chat prompt extra headroom for the explicit evidence-ID list.
            config["context_budget"].update(max_input_tokens=6144, max_output_tokens=1024,
                                           reserved_instruction_tokens=256)
            config["replay"]["batch_size"] = 16
            # Client timing samples requests independently of the sidecar's polling cadence.
            config["inference"].update(vllm_enable_gpu_sampling=False, vllm_gpu_telemetry_url=None)
            save_json(args.output / f"{split}-{rotation}.json", config)
            if split == "pilot":
                config["name"] += "-local-smoke"
                config["output_dir"] = "local-results"
                config["inference"] = {"note_provider": "deterministic"}
                config["tokenizer"] = {"kind": "regex"}
                save_json(args.output / f"local-{rotation}.json", config)
    print(f"Converted {len(inventory)} cases, {sum(r['utterances'] for r in inventory)} utterances. Pilot: {sorted(pilot)}")


if __name__ == "__main__":
    main()
