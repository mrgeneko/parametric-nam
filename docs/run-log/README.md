# Run log

One row per training run in `runs.csv` (columns in `record_run.py`), plus the validation-ESR curve (every 10th epoch and the best
epoch) in `curves/<run_id>.json`. Written by `record_run.py`: `run_pipeline.py` calls it when the process exits (finished,
stopped or failed; set `PNAM_NO_RUN_RECORD=1` to turn it off), or run it by hand for runs started elsewhere:

    python record_run.py --checkpoint-dir CKPT --dataset-dir DS --log pipeline.log --kind fresh|finetune|resume|probe \
        --parent RUN_ID --hardware "RX 9070 XT (Vulkan)" --notes "..." --run-id ID
    python record_run.py --backfill-models ~/work/parametric-nam-models     # one row per published bundle

Backfilled rows (`kind=published`) come from the models repo: trainer revision and hardware are parsed from each MANIFEST.md
and are blank or coarse (MPS / CUDA / ROCm / CPU) where it did not say. Rows recorded on 2026-12-20 for the Dumble and 5150
runs carry hand-written notes. No hostnames or paths are stored.

Reading it: recipes changed over time (optimizer schedule, trainer, gates), so compare within a group of similar rows and
treat any fit with care; see `docs/training-length.md`.
