from pathlib import Path

SUPPORTED_FORMATS = [".mp3", ".wav", ".m4a", ".flac", ".ogg"]


def validate_audio_file(file_path):
    """Validate that the given path is a non-empty, supported audio file."""
    if not file_path or not str(file_path).strip():
        raise ValueError("File path cannot be empty.")

    path = Path(file_path)

    # Check if the file exists
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    # Check if the path points to a file (and not a folder)
    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    # Check if the file extension is supported (case-insensitive)
    file_extension = path.suffix.lower()
    if file_extension not in SUPPORTED_FORMATS:
        supported = ", ".join(SUPPORTED_FORMATS)
        raise ValueError(
            f"Unsupported audio format '{file_extension}'. Supported formats: {supported}"
        )

    # Check if the file is empty
    file_size_bytes = path.stat().st_size
    if file_size_bytes == 0:
        raise ValueError(f"Audio file is empty (0 bytes): {path.name}")

    # Calculate file size in megabytes (1 MB = 1024 * 1024 bytes)
    size_mb = round(file_size_bytes / (1024 * 1024), 4)

    return {
        "filename": path.name,
        "format": file_extension,
        "size_mb": size_mb,
        "status": "valid",
    }


if __name__ == "__main__":
    user_input = input("Enter the path to an audio file: ").strip().strip('"').strip("'")

    try:
        result = validate_audio_file(user_input)
        print("\nAudio file validation successful!")
        print(f"Filename : {result['filename']}")
        print(f"Format   : {result['format']}")
        print(f"Size (MB): {result['size_mb']}")
        print(f"Status   : {result['status']}")
    except (FileNotFoundError, ValueError) as error:
        print(f"\nValidation Error: {error}")
