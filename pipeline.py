
import json
import re
from pathlib import Path

from audio_processing.audio_validator import validate_audio_file
from audio_processing.audio_converter import convert_audio
from audio_processing.audio_analyzer import analyze_audio
from audio_processing.audio_quality_analyzer import analyze_audio_quality
from audio_processing.audio_transcriber import transcribe_audio

from nlp.text_preprocessor import preprocess_text
from nlp.keyword_extractor import extract_keywords
from nlp.entity_extractor import extract_entities

from llm.meeting_summarizer import summarize_meeting
from llm.meeting_action_extractor import extract_meeting_actions


def save_json(data, file_path):
    """Save Python data as a JSON file."""
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False, default=str)


def get_file_path(conversion_result, original_path):
    """Find the converted audio file returned by the converter."""

    if isinstance(conversion_result, (str, Path)):
        candidate = Path(conversion_result)
        if candidate.is_file():
            return candidate

    if isinstance(conversion_result, dict):
        possible_keys = [
            "output_file",
            "output_path",
            "converted_file",
            "converted_path",
            "file_path",
            "path",
        ]

        for key in possible_keys:
            value = conversion_result.get(key)

            if value:
                candidate = Path(value)
                if candidate.is_file():
                    return candidate

    original_path = Path(original_path)

    # If the input is already WAV, use it if conversion did not
    # return a separate output path.
    if original_path.suffix.lower() == ".wav":
        return original_path

    # Check the common output names used by this project.
    possible_outputs = [
        Path("data/processed") / f"{original_path.stem}_processed.wav",
        Path("data/processed") / f"{original_path.stem}.wav",
    ]

    for candidate in possible_outputs:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Could not locate the converted WAV file. "
        "Check the output of audio_converter.py."
    )


def get_transcript(transcription_result):
    """Extract transcript text from the transcription result."""

    if isinstance(transcription_result, str):
        return transcription_result

    if isinstance(transcription_result, dict):
        for key in ["transcript", "text", "full_transcript"]:
            value = transcription_result.get(key)

            if isinstance(value, str) and value.strip():
                return value

    raise ValueError(
        "Transcript text was not found in the transcription result. "
        "Check audio_transcriber.py."
    )


def run_pipeline(audio_path):
    """Run the complete MeetMind AI meeting-processing pipeline."""

    audio_path = Path(audio_path)

    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    # Create a folder for this meeting's generated files.
    meeting_name = re.sub(r"[^a-zA-Z0-9_-]", "_", audio_path.stem)
    output_dir = Path("outputs") / "meeting_reports" / meeting_name
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {}

    print("\n" + "=" * 60)
    print("          MEETMIND AI - MEETING PROCESSING")
    print("=" * 60)

    # --------------------------------------------------
    # STEP 1: AUDIO VALIDATION
    # --------------------------------------------------
    print("\n[1/9] Validating audio file...")

    validation_result = validate_audio_file(str(audio_path))
    report["audio_validation"] = validation_result

    print("Audio validation successful!")

    # --------------------------------------------------
    # STEP 2: AUDIO CONVERSION
    # --------------------------------------------------
    print("\n[2/9] Converting audio to standard WAV format...")

    conversion_result = convert_audio(str(audio_path))
    processed_audio_path = get_file_path(
        conversion_result, audio_path
    )

    print(f"Processed audio: {processed_audio_path}")

    # --------------------------------------------------
    # STEP 3: AUDIO ANALYSIS
    # --------------------------------------------------
    print("\n[3/9] Analyzing audio metadata and quality...")

    metadata = analyze_audio(str(processed_audio_path))
    quality = analyze_audio_quality(str(processed_audio_path))

    report["audio_metadata"] = metadata
    report["audio_quality"] = quality

    print("Audio analysis completed!")

    # --------------------------------------------------
    # STEP 4: SPEECH-TO-TEXT TRANSCRIPTION
    # --------------------------------------------------
    print("\n[4/9] Transcribing meeting audio...")
    print("This may take some time...")

    transcription_result = transcribe_audio(
        str(processed_audio_path)
    )

    transcript = get_transcript(transcription_result)

    if not transcript.strip():
        raise ValueError("The generated transcript is empty.")

    # Save original transcript in TXT and JSON formats.
    transcript_file = output_dir / "transcript.txt"
    transcript_json_file = output_dir / "transcript.json"

    transcript_file.write_text(transcript, encoding="utf-8")

    save_json(transcription_result, transcript_json_file)

    report["transcript"] = transcript

    print("Transcription completed!")

    # --------------------------------------------------
    # STEP 5: NLP PREPROCESSING
    # --------------------------------------------------
    print("\n[5/9] Preprocessing transcript using NLP...")

    preprocessing_result = preprocess_text(transcript)

    save_json(
        preprocessing_result,
        output_dir / "preprocessed.json"
    )

    report["preprocessing"] = preprocessing_result

    print("Text preprocessing completed!")

    # --------------------------------------------------
    # STEP 6: KEYWORD EXTRACTION AND NER
    # --------------------------------------------------
    print("\n[6/9] Extracting keywords and named entities...")

    keyword_result = extract_keywords(transcript)
    entity_result = extract_entities(transcript)

    save_json(
        keyword_result,
        output_dir / "keywords.json"
    )

    save_json(
        entity_result,
        output_dir / "entities.json"
    )

    report["keywords"] = keyword_result
    report["entities"] = entity_result

    print("Keyword extraction and entity recognition completed!")

    # --------------------------------------------------
    # STEP 7: AI MEETING SUMMARIZATION
    # --------------------------------------------------
    print("\n[7/9] Generating AI meeting summary...")

    summary = summarize_meeting(transcript)

    (output_dir / "summary.txt").write_text(
        summary,
        encoding="utf-8"
    )

    report["summary"] = summary

    print("Meeting summary generated!")

    # --------------------------------------------------
    # STEP 8: DECISIONS AND ACTION ITEMS
    # --------------------------------------------------
    print("\n[8/9] Extracting decisions and action items...")

    actions = extract_meeting_actions(transcript)

    save_json(
        actions,
        output_dir / "decisions_actions.json"
    )

    report["decisions_and_actions"] = actions

    print("Decisions and action items extracted!")

    # --------------------------------------------------
    # STEP 9: CONSOLIDATED MEETING REPORT
    # --------------------------------------------------
    print("\n[9/9] Generating consolidated meeting report...")

    report["meeting_name"] = meeting_name
    report["original_audio_file"] = str(audio_path)
    report["processed_audio_file"] = str(processed_audio_path)

    report_file = output_dir / "meeting_report.json"
    save_json(report, report_file)

    print("\n" + "=" * 60)
    print("       MEETING PROCESSING COMPLETED SUCCESSFULLY!")
    print("=" * 60)

    print(f"\nMeeting: {meeting_name}")
    print(f"Transcript: {transcript_file}")
    print(f"Summary: {output_dir / 'summary.txt'}")
    print(f"Decisions and actions: {output_dir / 'decisions_actions.json'}")
    print(f"Complete report: {report_file}")

    print("\nAll generated files are saved in:")
    print(output_dir.resolve())

    return report


if __name__ == "__main__":
    audio_file = input(
        "\nEnter the path to your meeting audio file: "
    ).strip().strip('"')

    try:
        run_pipeline(audio_file)

    except Exception as error:
        print("\nMEETING PROCESSING FAILED!")
        print(f"Error: {error}")
        print(
            "\nCheck the error message and the relevant module "
            "before running the pipeline again."
        )
