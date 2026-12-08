
from pathlib import Path

from faster_whisper import WhisperModel

from audio_processing.audio_validator import validate_audio_file


def transcribe_audio(file_path):
    """
    Convert an audio file into text using faster-whisper.
    """

    # Step 1: Validate the input audio
    validate_audio_file(file_path)

    input_path = Path(file_path).resolve()

    # Step 2: Load the Whisper model
    print("\nLoading Whisper model...")

    model = WhisperModel(
        "base",
        device="cpu",
        compute_type="int8"
    )

    # Step 3: Perform transcription
    print("Transcribing audio. Please wait...\n")

    segments, info = model.transcribe(
        str(input_path),
        beam_size=5,
        vad_filter=True
    )

    # Step 4: Collect recognized text
    transcript_segments = []

    for segment in segments:
        transcript_segments.append({
            "start": round(segment.start, 2),
            "end": round(segment.end, 2),
            "text": segment.text.strip()
        })

    # Step 5: Combine all segments
    full_transcript = " ".join(
        segment["text"] for segment in transcript_segments
    )

    # Step 6: Save transcript
    output_dir = Path("outputs/transcripts")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{input_path.stem}_transcript.txt"

    with open(output_file, "w", encoding="utf-8") as file:
        file.write(full_transcript)

    # Step 7: Return results
    return {
        "filename": input_path.name,
        "language": info.language,
        "language_probability": round(info.language_probability, 4),
        "transcript": full_transcript,
        "segments": transcript_segments,
        "output_file": str(output_file)
    }


if __name__ == "__main__":

    user_input = input(
        "Enter the path to an audio file: "
    ).strip().strip('"').strip("'")

    try:
        result = transcribe_audio(user_input)

        print("\nTranscription Successful!")
        print("-" * 50)

        print("Filename:", result["filename"])
        print("Language:", result["language"])
        print(
            "Language Probability:",
            result["language_probability"]
        )

        print("\nTranscript:")
        print(result["transcript"])

        print("\nTranscript saved at:")
        print(result["output_file"])

        print("\nNumber of segments:", len(result["segments"]))

    except (
        ValueError,
        FileNotFoundError,
        RuntimeError,
        OSError
    ) as error:
        print("\nTranscription Error:", error)
