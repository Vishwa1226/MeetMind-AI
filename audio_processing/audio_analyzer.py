
from pathlib import Path
import json
import shutil
import subprocess

from audio_processing.audio_validator import validate_audio_file


def analyze_audio(file_path):
    # Step 1: Validate the input file
    validate_audio_file(file_path)

    input_path = Path(file_path).resolve()

    # Step 2: Check whether FFprobe is installed
    ffprobe_path = shutil.which("ffprobe")

    if ffprobe_path is None:
        raise FileNotFoundError(
            "FFprobe is not installed or not available in PATH."
        )

    # Step 3: Prepare the FFprobe command
    command = [
        ffprobe_path,
        "-v", "error",
        "-show_entries",
        "stream=codec_name,sample_rate,channels,channel_layout,bit_rate:"
        "format=duration,size,bit_rate",
        "-of", "json",
        str(input_path)
    ]

    # Step 4: Execute FFprobe
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=60
    )

    # Step 5: Check whether FFprobe succeeded
    if result.returncode != 0:
        raise RuntimeError(
            f"Audio analysis failed:\n{result.stderr}"
        )

    # Step 6: Convert JSON output into Python data
    try:
        metadata = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(
            "Could not read FFprobe JSON output."
        ) from error

    # Step 7: Get the first audio stream
    audio_streams = [
        stream for stream in metadata.get("streams", [])
        if stream.get("codec_name")
    ]

    if not audio_streams:
        raise ValueError("No audio stream was found in this file.")

    audio = audio_streams[0]
    audio_format = metadata.get("format", {})

    # Step 8: Extract audio properties
    duration = float(audio_format.get("duration", 0))
    size_bytes = int(audio_format.get("size", 0))

    channels = audio.get("channels", "Unknown")

    # Step 9: Fix missing channel layout
    channel_layout = audio.get("channel_layout")

    if not channel_layout:
        if channels == 1:
            channel_layout = "mono"
        elif channels == 2:
            channel_layout = "stereo"
        else:
            channel_layout = "Unknown"

    # Step 10: Calculate bitrate
    bitrate = audio.get("bit_rate") or audio_format.get("bit_rate")

    bitrate_kbps = (
        round(int(bitrate) / 1000, 2)
        if bitrate else "Unknown"
    )

    # Step 11: Return analysis results
    return {
        "filename": input_path.name,
        "duration_seconds": round(duration, 2),
        "duration_minutes": round(duration / 60, 2),
        "sample_rate_hz": audio.get("sample_rate", "Unknown"),
        "channels": channels,
        "channel_layout": channel_layout,
        "codec": audio.get("codec_name", "Unknown"),
        "bitrate_kbps": bitrate_kbps,
        "file_size_mb": round(
            size_bytes / (1024 * 1024), 4
        ),
    }


if __name__ == "__main__":
    user_input = input("Enter the path to an audio file: ").strip()
    user_input = user_input.strip('"').strip("'")

    try:
        result = analyze_audio(user_input)

        print("\nAudio Analysis Successful!")
        print("-" * 35)

        for key, value in result.items():
            print(f"{key}: {value}")

    except (ValueError, FileNotFoundError, RuntimeError, subprocess.TimeoutExpired) as error:
        print("\nError:", error)
