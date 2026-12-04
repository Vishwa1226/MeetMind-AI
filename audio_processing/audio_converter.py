
from pathlib import Path
import subprocess
import shutil

from audio_processing.audio_validator import validate_audio_file


# Project directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Output directory
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"


def convert_audio(file_path):

    # Validate the input audio file
    validation_result = validate_audio_file(file_path)

    input_path = Path(file_path).resolve()

    # Check whether FFmpeg is installed
    ffmpeg_path = shutil.which("ffmpeg")

    if ffmpeg_path is None:
        raise FileNotFoundError(
            "FFmpeg is not installed or not available in PATH."
        )

    # Create output directory if it does not exist
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Generate output filename
    output_path = OUTPUT_DIR / f"{input_path.stem}_processed.wav"

    # FFmpeg command
    command = [
        ffmpeg_path,
        "-y",
        "-i", str(input_path),
        "-ar", "16000",
        "-ac", "1",
        "-c:a", "pcm_s16le",
        str(output_path)
    ]

    # Execute FFmpeg
    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    # Check conversion result
    if result.returncode != 0:
        raise RuntimeError(
            f"Audio conversion failed:\n{result.stderr}"
        )

    # Verify output file
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError("Converted audio file was not created correctly.")

    return {
        "input_file": input_path.name,
        "output_file": output_path.name,
        "output_path": str(output_path),
        "size_mb": round(output_path.stat().st_size / (1024 * 1024), 4),
        "sample_rate": "16000 Hz",
        "channels": "Mono",
        "status": "Conversion successful"
    }


if __name__ == "__main__":

    user_input = input("Enter the path to an audio file: ").strip()
    user_input = user_input.strip('"').strip("'")

    try:
        result = convert_audio(user_input)

        print("\nAudio Conversion Successful!")

        for key, value in result.items():
            print(f"{key}: {value}")

    except (ValueError, FileNotFoundError, RuntimeError) as error:
        print("\nError:", error)
