
import json
import sqlite3
from pathlib import Path
from datetime import datetime


DATABASE_PATH = Path("data/meetmind.db")


def get_connection():
    """Create a connection to the SQLite database."""

    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def initialize_database():
    """Create all required database tables."""

    with get_connection() as connection:

        connection.executescript("""
            CREATE TABLE IF NOT EXISTS meetings (
                meeting_id INTEGER PRIMARY KEY AUTOINCREMENT,
                meeting_name TEXT NOT NULL UNIQUE,
                original_audio_file TEXT,
                processed_audio_file TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS transcripts (
                transcript_id INTEGER PRIMARY KEY AUTOINCREMENT,
                meeting_id INTEGER NOT NULL,
                transcript_text TEXT NOT NULL,
                FOREIGN KEY (meeting_id)
                    REFERENCES meetings(meeting_id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS summaries (
                summary_id INTEGER PRIMARY KEY AUTOINCREMENT,
                meeting_id INTEGER NOT NULL,
                summary_text TEXT NOT NULL,
                FOREIGN KEY (meeting_id)
                    REFERENCES meetings(meeting_id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS audio_analysis (
                analysis_id INTEGER PRIMARY KEY AUTOINCREMENT,
                meeting_id INTEGER NOT NULL,
                metadata_json TEXT,
                quality_json TEXT,
                FOREIGN KEY (meeting_id)
                    REFERENCES meetings(meeting_id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS decisions (
                decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                meeting_id INTEGER NOT NULL,
                decision_text TEXT NOT NULL,
                FOREIGN KEY (meeting_id)
                    REFERENCES meetings(meeting_id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS action_items (
                action_id INTEGER PRIMARY KEY AUTOINCREMENT,
                meeting_id INTEGER NOT NULL,
                task TEXT NOT NULL,
                assigned_to TEXT,
                deadline TEXT,
                status TEXT DEFAULT 'Pending',
                FOREIGN KEY (meeting_id)
                    REFERENCES meetings(meeting_id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS qa_history (
                qa_id INTEGER PRIMARY KEY AUTOINCREMENT,
                meeting_id INTEGER NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                sources_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (meeting_id)
                    REFERENCES meetings(meeting_id)
                    ON DELETE CASCADE
            );
        """)

    print("Database initialized successfully!")
    print(f"Database location: {DATABASE_PATH.resolve()}")


def save_meeting_report(report):
    """Save a complete MeetMind AI report into SQLite."""

    meeting_name = report.get("meeting_name")

    if not meeting_name:
        raise ValueError("Meeting name is missing from the report.")

    transcript = report.get("transcript", "")
    summary = report.get("summary", "")
    actions_data = report.get("decisions_and_actions", {})

    if isinstance(actions_data, str):
        actions_data = json.loads(actions_data)

    if not isinstance(actions_data, dict):
        raise ValueError("Invalid decisions and actions data.")

    decisions_list = actions_data.get("decisions", [])
    action_items_list = actions_data.get("action_items", [])

    with get_connection() as connection:

        cursor = connection.cursor()

        # Check whether this meeting has already been saved.
        existing = cursor.execute(
            "SELECT meeting_id FROM meetings WHERE meeting_name = ?",
            (meeting_name,)
        ).fetchone()

        if existing:
            meeting_id = existing["meeting_id"]

            cursor.execute("""
                UPDATE meetings
                SET original_audio_file = ?,
                    processed_audio_file = ?
                WHERE meeting_id = ?
            """, (
                report.get("original_audio_file"),
                report.get("processed_audio_file"),
                meeting_id
            ))

            # Replace the previous generated data for this meeting.
            for table in [
                "transcripts",
                "summaries",
                "audio_analysis",
                "decisions",
                "action_items"
            ]:
                cursor.execute(
                    f"DELETE FROM {table} WHERE meeting_id = ?",
                    (meeting_id,)
                )

        else:
            cursor.execute("""
                INSERT INTO meetings (
                    meeting_name,
                    original_audio_file,
                    processed_audio_file,
                    created_at
                )
                VALUES (?, ?, ?, ?)
            """, (
                meeting_name,
                report.get("original_audio_file"),
                report.get("processed_audio_file"),
                datetime.now().isoformat(timespec="seconds")
            ))

            meeting_id = cursor.lastrowid

        # Save original transcript.
        if transcript:
            cursor.execute("""
                INSERT INTO transcripts (
                    meeting_id, transcript_text
                )
                VALUES (?, ?)
            """, (meeting_id, transcript))

        # Save AI summary.
        if summary:
            cursor.execute("""
                INSERT INTO summaries (
                    meeting_id, summary_text
                )
                VALUES (?, ?)
            """, (meeting_id, summary))

        # Save audio metadata and quality information.
        cursor.execute("""
            INSERT INTO audio_analysis (
                meeting_id, metadata_json, quality_json
            )
            VALUES (?, ?, ?)
        """, (
            meeting_id,
            json.dumps(report.get("audio_metadata", {}), ensure_ascii=False, default=str),
            json.dumps(report.get("audio_quality", {}), ensure_ascii=False, default=str)
        ))

        # Save meeting decisions.
        for decision in decisions_list:

            if isinstance(decision, dict):
                decision_text = decision.get("decision", "")
            else:
                decision_text = str(decision)

            if decision_text:
                cursor.execute("""
                    INSERT INTO decisions (
                        meeting_id, decision_text
                    )
                    VALUES (?, ?)
                """, (meeting_id, decision_text))

        # Save action items.
        for action in action_items_list:

            if not isinstance(action, dict):
                continue

            task = action.get("task")

            if not task:
                continue

            cursor.execute("""
                INSERT INTO action_items (
                    meeting_id, task, assigned_to, deadline, status
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                meeting_id,
                task,
                action.get("assigned_to"),
                action.get("deadline"),
                action.get("status", "Pending")
            ))

    print(f"Meeting '{meeting_name}' saved successfully!")
    return meeting_id


def save_qa_record(meeting_name, result):
    """Save a RAG question and answer in the database."""

    with get_connection() as connection:

        meeting = connection.execute("""
            SELECT meeting_id
            FROM meetings
            WHERE meeting_name = ?
        """, (meeting_name,)).fetchone()

        if not meeting:
            raise ValueError(
                f"Meeting '{meeting_name}' was not found in the database."
            )

        connection.execute("""
            INSERT INTO qa_history (
                meeting_id,
                question,
                answer,
                sources_json,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            meeting["meeting_id"],
            result["question"],
            result["answer"],
            json.dumps(result.get("sources", [])),
            result.get(
                "timestamp",
                datetime.now().isoformat(timespec="seconds")
            )
        ))

    print("Question and answer saved to the database!")


def get_all_meetings():
    """Retrieve all saved meetings."""

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT
                meeting_id,
                meeting_name,
                original_audio_file,
                created_at
            FROM meetings
            ORDER BY meeting_id DESC
        """).fetchall()

        return [dict(row) for row in rows]


def get_meeting_details(meeting_id):
    """Retrieve stored information for one meeting."""

    with get_connection() as connection:

        meeting = connection.execute("""
            SELECT * FROM meetings
            WHERE meeting_id = ?
        """, (meeting_id,)).fetchone()

        if not meeting:
            return None

        details = dict(meeting)

        table_queries = {
            "transcripts": """
                SELECT transcript_text FROM transcripts
                WHERE meeting_id = ?
            """,
            "summaries": """
                SELECT summary_text FROM summaries
                WHERE meeting_id = ?
            """,
            "audio_analysis": """
                SELECT metadata_json, quality_json FROM audio_analysis
                WHERE meeting_id = ?
            """,
            "decisions": """
                SELECT decision_text FROM decisions
                WHERE meeting_id = ?
            """,
            "action_items": """
                SELECT task, assigned_to, deadline, status
                FROM action_items WHERE meeting_id = ?
            """,
            "qa_history": """
                SELECT question, answer, sources_json, created_at
                FROM qa_history WHERE meeting_id = ?
            """
        }

        for key, query in table_queries.items():
            rows = connection.execute(
                query, (meeting_id,)
            ).fetchall()

            details[key] = [dict(row) for row in rows]

        return details


if __name__ == "__main__":

    initialize_database()

    print("\nChecking saved meetings...")

    meetings = get_all_meetings()

    if meetings:
        for meeting in meetings:
            print(
                f"ID: {meeting['meeting_id']} | "
                f"Name: {meeting['meeting_name']} | "
                f"Created: {meeting['created_at']}"
            )
    else:
        print("No meetings have been saved yet.")

