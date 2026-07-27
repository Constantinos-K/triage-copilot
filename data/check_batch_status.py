# data/check_batch_status.py
"""Lists the status of every Merck-extraction batch job on this project (read-only, no writes).

Doesn't rely on any local state file - queries the Gemini Batch API directly via
client.batches.list(), so it works regardless of whether extract_job_state.json exists, was
cleared, or is stale. Filters to jobs whose display_name matches this pipeline's naming
convention (see EXTRACT_MODEL / display_name usage in fetch_merck_manual_data.py and
retry_truncated_extractions.py).

Run anytime:
    PYTHONPATH=. python data/check_batch_status.py
"""
from google import genai

from src.config import Config

DISPLAY_NAME_PREFIX = "merck-condition-card-extraction"


def main():
    client = genai.Client(api_key=Config.GEMINI_KEY)

    jobs = [job for job in client.batches.list() if (job.display_name or "").startswith(DISPLAY_NAME_PREFIX)]

    if not jobs:
        print(f"No batch jobs found with display_name starting with '{DISPLAY_NAME_PREFIX}'.")
        return

    jobs.sort(key=lambda j: j.create_time or "")
    for job in jobs:
        print(f"{job.display_name:45s} {job.name:45s} {job.state}")


if __name__ == "__main__":
    main()
