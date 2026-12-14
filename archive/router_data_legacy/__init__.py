"""The router's data pipeline: fetch -> collect -> label -> build, then write_answers and eval_answers for the experts.

Optional: wildchat (real user requests for build --all-topics), score and prompts (answer prompts picked by quality).
groups.py holds the classes, files.py every file's place. Guide: docs/ROUTER_PIPELINE.md.
"""
