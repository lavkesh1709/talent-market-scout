"""One run at a time per server process (web UI, when deployed).

The LLM gateway and the Adzuna client are process-wide, like in the CLI, so two runs at once would
mix their call counters and caps. A plain module-level lock is shared by every browser session in
the process (Streamlit runs each session in its own thread), and tests can reach the same object.
"""

import threading

RUN_LOCK = threading.Lock()
