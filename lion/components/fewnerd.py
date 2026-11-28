"""Retained capabilities from lion.label_change.fewnerd_diagnostic; provenance and consumers: archive/2026-11-29/capabilities.json."""
from huggingface_hub import hf_hub_download
REV = '205f3e9c9f3577ea2561d43f2f62dc249ab92d5b'

def parquet(split):
    return hf_hub_download('DFKI-SLT/few-nerd', f'supervised/{split}-00000-of-00001.parquet', revision=REV, repo_type='dataset', local_files_only=True)
