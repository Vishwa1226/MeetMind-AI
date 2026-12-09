
import json
from pathlib import Path

from faster_whisper import WhisperModel

from audio_processing.audio_validator import validate_audio_file


def transcribe_audio(file_path):
    """
    Convert an audio file into text using faster-whisper.
    Save the transcript in TXT and JSON formats.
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

    # Step 4: Collect transcript segments
    transcript_segments = []

    for segment in segments:
        transcript_segments.append({
            "start": round(segment.start, 2),
            "end": round(segment.end, 2),
            "text": segment.text.strip()
        })

    # Step 5: Combine segment text into a full transcript
    full_transcript = " ".join(
        segment["text"] for segment in transcript_segments
    )

    # Step 6: Prepare structured transcription data
    transcription_data = {
        "filename": input_path.name,
        "language": info.language,
        "language_probability": round(
            info.language_probability, 4
        ),
        "model": "faster-whisper-base",
        "number_of_segments": len(transcript_segments),
        "transcript": full_transcript,
        "segments": transcript_segments
    }

    # Step 7: Create output directory
    output_dir = Path("outputs/transcripts")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 8: Generate output filenames
    output_stem = input_path.stem

    txt_file = output_dir / f"{output_stem}_transcript.txt"
    json_file = output_dir / f"{output_stem}_transcript.json"

    # Step 9: Save plain text transcript
    with open(txt_file, "w", encoding="utf-8") as file:
        file.write(full_transcript)

    # Step 10: Save structured JSON transcript
    with open(json_file, "w", encoding="utf-8") as file:
        json.dump(
            transcription_data,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Step 11: Return results
    return {
        "filename": input_path.name,
        "language": info.language,
        "language_probability": round(
            info.language_probability, 4
        ),
        "transcript": full_transcript,
        "segments": transcript_segments,
        "number_of_segments": len(transcript_segments),
        "txt_file": str(txt_file),
        "json_file": str(json_file)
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

        print("\nNumber of segments:", result["number_of_segments"])

        print("\nTranscript saved at:")
        print(result["txt_file"])

        print("\nStructured JSON saved at:")
        print(result["json_file"])

    except (
        ValueError,
        FileNotFoundError,
        RuntimeError,
        OSError
    ) as error:

        print("\nTranscription Error:", error)
