import subprocess
import os
import csv
import glob
from typing import List, Dict, Any

AUDIO_DIR = "audios"
OUTPUT_DIR = "result_output"

# take Huddinge location as default for better BirdNET results (since it uses location-based priors to improve accuracy)
DEFAULT_LAT = 59.23
DEFAULT_LON = 17.98


def list_audio_files(audio_dir: str = AUDIO_DIR) -> List[str]:
    """Return audio files found in the demo audio directory."""
    patterns = ["*.mp3", "*.wav", "*.flac", "*.m4a", "*.aac", "*.ogg", "*.opus"]
    files = []
    for pattern in patterns:
        files.extend(glob.glob(os.path.join(audio_dir, pattern)))
    return sorted(files)


def get_default_audio_file(audio_dir: str = AUDIO_DIR) -> str:
    """Return the first audio file from the demo audio directory."""
    audio_files = list_audio_files(audio_dir)
    if not audio_files:
        raise FileNotFoundError(f"No audio files found in '{audio_dir}'. Please add one or attach an audio file.")
    return audio_files[0]


def parse_birdnet_output(output_dir: str, top_k: int = 10) -> List[Dict[str, Any]]:
    """Parse BirdNET output files and return the top detected bird species."""
    search_pattern = os.path.join(output_dir, "*.txt")
    txt_files = glob.glob(search_pattern)
    if not txt_files:
        raise FileNotFoundError(f"No BirdNET result file found in {output_dir}")

    target_file = txt_files[0]
    bird_scores: Dict[str, float] = {}
    bird_rows: Dict[str, Dict[str, Any]] = {}

    with open(target_file, 'r', encoding='utf-8') as f:
        first_line = f.readline()
        delimiter = '\t' if '\t' in first_line else ','
        f.seek(0)
        reader = csv.DictReader(f, delimiter=delimiter)

        for row in reader:
            # Flexible Key Extraction: Try multiple variations of the header names
            # because different versions of BirdNET output slightly different headers.
            sci_name_raw = (
                row.get("Scientific name") or 
                row.get("Scientific Name") or 
                row.get("scientific_name") or 
                ""
            ).strip()

            com_name_raw = (
                row.get("Common name") or 
                row.get("Common Name") or 
                row.get("common_name") or 
                sci_name_raw or 
                "Unknown"
            ).strip()

            conf_raw = (
                row.get("Confidence") or 
                row.get("confidence") or 
                "0"
            ).strip()


            try:
                confidence = float(conf_raw)
            except ValueError:
                continue

            bird_key = sci_name_raw or com_name_raw
            if bird_key not in bird_scores or confidence > bird_scores[bird_key]:
                bird_scores[bird_key] = confidence
                bird_rows[bird_key] = {
                    "scientific_name": sci_name_raw,
                    "common_name": com_name_raw,
                    "confidence": confidence,
                }

    sorted_birds = sorted(
        bird_rows.values(),
        key=lambda row: row["confidence"],
        reverse=True,
    )

    return sorted_birds[:top_k]


def analyze_audio_with_birdnet(
    audio_file: str,
    output_dir: str,
    lat: float = DEFAULT_LAT,
    lon: float = DEFAULT_LON,
    min_conf: float = 0.1,
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """Run BirdNET analysis and return parsed top bird results."""
    os.makedirs(output_dir, exist_ok=True)
    command = (
        f"python -m birdnet_analyzer.analyze -o {output_dir}"
        f" --lat {lat} --lon {lon} --min_conf {min_conf} '{audio_file}'"
    )
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"BirdNET analysis failed with exit code {result.returncode}: {result.stderr.strip()}"
        )
    return parse_birdnet_output(output_dir, top_k)


if __name__ == "__main__":
    AUDIO_FILE = get_default_audio_file()
    print(f"🎧 BirdNET is listening to '{AUDIO_FILE}' ...")
    try:
        sorted_birds = analyze_audio_with_birdnet(
            AUDIO_FILE,
            OUTPUT_DIR,
            min_conf=0.1,
            top_k=10,
        )
        print("\n✅ Audio analysis complete!")
        print("\n🏆 Final bird sound recognition leaderboard (integrated and deduplicated):")
        for bird in sorted_birds:
            print(
                f"  - {bird['common_name']} ({bird['scientific_name']}): {bird['confidence'] * 100:.1f}%"
            )
    except Exception as exc:
        print(f"\n❌ Recognition failed: {exc}")