CREATE TABLE IF NOT EXISTS annotations (
  annotator TEXT NOT NULL,
  task_id TEXT NOT NULL,
  intervals TEXT NOT NULL,
  elapsed_ms INTEGER,
  no_event INTEGER DEFAULT 0,
  note TEXT,
  user_agent TEXT,
  updated_at TEXT NOT NULL,
  PRIMARY KEY (annotator, task_id)
);
CREATE TABLE IF NOT EXISTS annotation_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  annotator TEXT NOT NULL,
  task_id TEXT NOT NULL,
  intervals TEXT NOT NULL,
  elapsed_ms INTEGER,
  created_at TEXT NOT NULL
);
