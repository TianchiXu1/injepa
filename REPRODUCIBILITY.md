# Reproducing Inertial-JEPA

The three release results are available through the [CPU commands](README.md#reproduce-in-jepa-results). Use the same In-JEPA configuration and the assets in [Data and Checkpoints](DATA.md) to rerun a benchmark. Run the commands below from the repository root after [installation](DEPENDENCIES.md).

```bash
export PYTHONPATH="$PWD:$PWD/src"
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

## CLEVRER

The release uses the interaction-aware VideoSAUR configuration: 19,058 training windows, 2,220 predictor updates, and seed 42. The retained question counts give 68,836 correct out of 76,368 on all 5,000 validation videos. The 400-epoch ALOE reader uses the 128 observed frames and 32 additional predictor frames.

Set `CLEVRER_SLOTS` to the frozen slot archive and `CLEVRER_ANNOTATIONS` to the training annotation directory.

```bash
python scripts/clevrer/fit_inertial_residual_stats.py \
  --slot-pkl "$CLEVRER_SLOTS" --output outputs/clevrer/normalization.json \
  --scratch-dir outputs/clevrer/scratch

python experiments/clevrer_interaction_sampling/src/build_window_universe.py \
  --slot-pkl "$CLEVRER_SLOTS" --output-dir outputs/clevrer/universe

python experiments/clevrer_interaction_sampling/src/select_training_windows.py \
  --universe-per-video outputs/clevrer/universe/training_videos.json \
  --annotation-root "$CLEVRER_ANNOTATIONS" --output-dir outputs/clevrer/selection

python scripts/clevrer/train_clevrer.py \
  --slot-pkl "$CLEVRER_SLOTS" --normalization-stats outputs/clevrer/normalization.json \
  --train-window-manifest outputs/clevrer/selection/training_windows.jsonl \
  --output-dir outputs/clevrer/train

python scripts/clevrer/evaluate_clevrer.py \
  --slot-pkl "$CLEVRER_SLOTS" --checkpoint "$CLEVRER_PREDICTOR" \
  --output outputs/clevrer/rollout.pkl
```

Set `CLEVRER_PREDICTOR` to `outputs/clevrer/train/checkpoints/injepa_predictor.ckpt` or the original predictor weights. Install the [SlotFormer runtime](DEPENDENCIES.md#clevrer-and-movi-c) for the question-answer stage. Set `CLEVRER_QA_ROOT` to the dataset root containing `questions/val.json`, `CLEVRER_VOCAB` to the SlotFormer vocabulary, and `CLEVRER_READER` to the seed-42 epoch-400 reader checkpoint.

```bash
python scripts/clevrer/evaluate_questions.py \
  --rollout outputs/clevrer/rollout.pkl --questions-root "$CLEVRER_QA_ROOT" \
  --vocab "$CLEVRER_VOCAB" --reader-checkpoint "$CLEVRER_READER" \
  --output outputs/clevrer/accuracy.json
```

The reader uses fixed per-question starts and answers predictive questions using the forecast-extended slots.

## Push-T

The released evaluation uses one seed-42 model and the fixed 50-trajectory manifest, with evaluation seed 1. The recorded result is **46/50 (92.00%)**.

Copy [`configs/pusht_injepa.template.json`](configs/pusht_injepa.template.json) and set its local asset paths. Set `PUSHT_CONFIG` to the copy. Place the prepared Arrow and video dataset in `$PUSHT_CACHE/pusht_expert_train` and set `PUSHT_DATASET` to that directory.

```bash
python -m src.train.train_pusht --config "$PUSHT_CONFIG" \
  --output-dir outputs/pusht/train \
  --checkpoint-dir checkpoints/pusht --cache-dir "$PUSHT_CACHE"
```

Set `PUSHT_CHECKPOINT` and `PUSHT_CHECKPOINT_SHA256` from `checkpoint.path` and `checkpoint.sha256` in `outputs/pusht/train/artifact_manifest.json`. The historical serialized weight requires migration to the released object layout.

```bash
python experiments/pusht_evaluation/evaluate.py \
  --checkpoint "$PUSHT_CHECKPOINT" --checkpoint-sha256 "$PUSHT_CHECKPOINT_SHA256" \
  --cache-dir "$PUSHT_CACHE" --dataset-path "$PUSHT_DATASET" \
  --output-dir outputs/pusht/evaluation
```

The planner recomputes visual residual tokens from three observed states at every replan.

## MOVi-C

The In-JEPA curve uses seven observed frames, a predictor trained at horizon 1, and 17 recursive rollout steps on the [fixed 125-video holdout](manifests/movic/rollout_holdout.json). Set `MOVIC_SLOTS` to the frozen MOVi-C slot pickle and `MOVIC_PREDICTOR` to `outputs/movic/train/checkpoints/predictor.ckpt` or the original predictor weights.

```bash
python experiments/movic_pipeline/scripts/fit_movic_residual_stats.py \
  --slot-pkl "$MOVIC_SLOTS" --output outputs/movic/normalization.json \
  --scratch-dir outputs/movic/scratch

python -m src.train.train_movic --slot-pkl "$MOVIC_SLOTS" \
  --normalization-stats outputs/movic/normalization.json \
  --output-dir outputs/movic/train

python -m experiments.movic_pipeline.scripts.evaluate_movic \
  --slot-pkl "$MOVIC_SLOTS" --checkpoint "$MOVIC_PREDICTOR" \
  --output-dir outputs/movic/eval
```

The evaluator writes per-video, per-step Hungarian MSE to `rollout.csv` and the curve with video-bootstrap intervals to `summary.json`.
