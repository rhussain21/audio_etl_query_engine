import sqlite3
import faiss
import json
from pathlib import Path
from datetime import datetime

class PodcastStorage:
    def __init__(self, db_path="Database/podcasts.db", vector_path="vectors/"):
        self.db_path = db_path
        self.vector_path = Path(vector_path)
        self.vector_path.mkdir(exist_ok=True)
        
        self.init_sql_db()
        self.faiss_index = None
        self.vector_metadata = []  # Maps vector indices to episode IDs
    
    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    def init_sql_db(self):
        """Initialize SQLite database schema."""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_title TEXT NOT NULL,
                podcast_name TEXT,
                pub_date TEXT,
                file_path TEXT UNIQUE NOT NULL,
                audio_url TEXT,
                duration_seconds REAL,
                file_size_mb REAL,
                
                -- Transcription data
                transcript TEXT,
                language TEXT,
                transcription_date TEXT,
                transcript_method TEXT,  -- 'faster-whisper', 'torch', etc.
                
                -- Processing status
                download_status TEXT DEFAULT 'pending',  -- pending, completed, failed
                transcription_status TEXT DEFAULT 'pending',
                vectorization_status TEXT DEFAULT 'pending',
                
                -- Metadata
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                
                -- JSON fields for flexibility
                segments TEXT,  -- JSON array of transcript segments
                metadata_json TEXT  -- Any extra metadata
            )
        ''')
        
        # Index for common queries
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_episodes_status ON episodes(transcription_status)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_episodes_date ON episodes(pub_date)')
        
        conn.commit()
        conn.close()
    
    def add_episode_metadata(self, episode_data):
        """Add episode to SQL database (before transcription)."""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO episodes (
                podcast_name, episode_title, pub_date, file_path, audio_url, 
                download_status, segments, metadata_json,
                duration_seconds, file_size_mb
            ) VALUES (?,?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            episode_data['podcast_name'],
            episode_data['episode_title'],
            episode_data.get('pub_date', ''),
            episode_data['file_path'],
            episode_data.get('audio_url', ''),
            'completed',
            json.dumps(episode_data.get('segments', [])),
            json.dumps(episode_data),
            episode_data.get('duration_seconds'),
            episode_data.get('file_size_mb')
        ))

        
        episode_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return episode_id
    
    def update_transcript(self, file_path, transcript_result):
        """Update episode with transcription results."""
        conn = self._get_connection()
        cursor = conn.cursor()

        # Handle both dict and string inputs
        if isinstance(transcript_result, str):
            transcript_text = transcript_result
            language = 'unknown'
            segments = '[]'
        else:
            transcript_text = transcript_result.get('transcript', '')
            language = transcript_result.get('language', 'unknown')
            segments = json.dumps(transcript_result.get('segments', []))

        cursor.execute('''
            UPDATE episodes SET 
                transcript = ?,
                language = ?,
                transcription_date = datetime('now'),
                transcription_status = 'completed',
                segments = ?
            WHERE file_path = ?
        ''', (
            transcript_text,
            language,
            segments,
            file_path
        ))

        conn.commit()
        conn.close()

    
    def get_episodes_needing_transcription(self):
        """Get episodes that need transcription."""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT file_path
            FROM episodes 
            WHERE transcription_status = 'pending' 
            AND download_status = 'completed'
        ''')
        
        results = [row["file_path"] for row in cursor.fetchall()]
        conn.close()
        return results
    
    def get_episodes_needing_vectorization(self):
        """Get episodes that need vectorization."""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, segments, episode_title, pub_date
            FROM episodes 
            WHERE transcription_status = 'completed' 
            AND vectorization_status <> 'completed'
            AND transcript IS NOT NULL
        ''')
        
        results = cursor.fetchall()
        conn.close()
        return results
    
    def episode_exists(self,file_path):

        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute('''
            SELECT EXISTS(SELECT 1 FROM episodes WHERE file_path = ?)              
            ''', (file_path,))
        
        exists = bool(cursor.fetchone()[0])
        conn.close()

        return exists
    
    def get_episode_entry_with_path(self,file_path):

        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute('''
            SELECT distinct * FROM episodes WHERE file_path = ?              
            ''', (file_path,))
        
        row = cursor.fetchone()
        conn.close()

        if row:
            return dict(row)
        return None
    

    def update_episode_entry_with_path(self, row: dict):

        file_path = row.get("file_path")
        if not file_path:
            raise ValueError("row must include 'file_path' as a key")

        # Add updated_at timestamp
        row["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Build SET clause dynamically from keys
        fields = [f"{col} = ?" for col in row.keys() if col != "file_path"]
        values = [row[col] for col in row.keys() if col != "file_path"]

        query = f"""
            UPDATE episodes
            SET {", ".join(fields)}
            WHERE file_path = ?
        """

        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(query, values + [file_path])
        conn.commit()
        conn.close()

    
    def update_vectorization_status(self,id: str, status: str):
        query = f"""
        UPDATE episodes
        SET vectorization_status = ?
        WHERE id IN ({','.join(['?']*len(id))})
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(query, (status, *id))
        conn.commit()
        conn.close()