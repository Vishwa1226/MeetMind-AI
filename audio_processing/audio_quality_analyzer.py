
from pathlib import Path
import re
import shutil
import subprocess

from audio_processing.audio_validator import validate_audio_file


def run_ffmpeg(command):
    """Run an FFmpeg command and return its result."""

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=120
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg analysis failed:\n{result.stderr}"
        )

    return result.stderr


def analyze_audio_quality(file_path):
    # Step 1: Validate the audio file
    validate_audio_file(file_path)

    input_path = Path(file_path).resolve()

    # Step 2: Check whether FFmpeg is installed
    ffmpeg_path = shutil.which("ffmpeg")

    if ffmpeg_path is None:
        raise FileNotFoundError(
            "FFmpeg is not installed or not available in PATH."
        )

    # Step 3: Detect silence
    silence_command = [
        ffmpeg_path,
        "-hide_banner",
        "-i", str(input_path),
        "-af", "silencedetect=noise=-35dB:d=0.5",
        "-f", "null",
        "-"
    ]

    silence_output = run_ffmpeg(silence_command)

    # Step 4: Extract silence start and end timestamps
    silence_starts = re.findall(
        r"silence_start:\s*([0-9.]+)",
        silence_output
    )

    silence_ends = re.findall(
        r"silence_end:\s*([0-9.]+)",
        silence_output
    )

    silence_durations = re.findall(
        r"silence_duration:\s*([0-9.]+)",
        silence_output
    )

    # Step 5: Calculate total detected silence
    total_silence = sum(
        float(duration) for duration in silence_durations
    )

    # Step 6: Detect volume
    volume_command = [
        ffmpeg_path,
        "-hide_banner",
        "-i", str(input_path),
        "-af", "volumedetect",
        "-f", "null",
        "-"
    ]

    volume_output = run_ffmpeg(volume_command)

    # Step 7: Extract average and maximum volume
    mean_match = re.search(
        r"mean_volume:\s*(-?[0-9.]+)\s*dB",
        volume_output
    )

    max_match = re.search(
        r"max_volume:\s*(-?[0-9.]+)\s*dB",
        volume_output
    )

    mean_volume = (
        float(mean_match.group(1))
        if mean_match else None
    )

    max_volume = (
        float(max_match.group(1))
        if max_match else None
    )

    # Step 8: Get audio duration
    from audio_processing.audio_analyzer import analyze_audio

    metadata = analyze_audio(input_path)
    duration = metadata["duration_seconds"]

    # Step 9: Calculate silence percentage
    silence_percentage = (
        round((total_silence / duration) * 100, 2)
        if duration > 0 else 0
    )

    # Step 10: Prepare results
    return {
        "filename": input_path.name,
        "duration_seconds": duration,
        "silence_sections_detected": len(silence_durations),
        "total_silence_seconds": round(total_silence, 2),
        "silence_percentage": silence_percentage,
        "silence_start_times": silence_starts,
        "silence_end_times": silence_ends,
        "mean_volume_db": mean_volume if mean_volume is not None else "Unavailable",
        "max_volume_db": max_volume if max_volume is not None else "Unavailable",
    }


if __name__ == "__main__":
    user_input = input("Enter the path to an audio file: ").strip()
    user_input = user_input.strip('"').strip("'")

    try:
        result = analyze_audio_quality(user_input)

        print("\nAudio Quality Analysis Successful!")
        print("-" * 40)

        for key, value in result.items():
            print(f"{key}: {value}")

    except (
        ValueError,
        FileNotFoundError,
        RuntimeError,
        subprocess.TimeoutExpired
    ) as error:
        print("\nError:", error)
