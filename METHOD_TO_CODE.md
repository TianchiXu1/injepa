# In-JEPA Method and Code

| Component | Implementation |
| --- | --- |
| Slot-history predictor | `src/slot_predictor.py` |
| Inertial continuation and normalization | `src/clevrer_inertial_residual.py` |
| Residual mixing and token concatenation | `src/inertial_residual_tokens.py` |
| CLEVRER interaction-aware sampling | `experiments/clevrer_interaction_sampling/src/select_training_windows.py` |
| CLEVRER predictor training and rollout | `scripts/clevrer/train_clevrer.py`, `scripts/clevrer/evaluate_clevrer.py` |
| CLEVRER question-answer evaluation | `scripts/clevrer/evaluate_questions.py` |
| Push-T action-conditioned predictor and residual tokens | `src/injepa/pusht_predictor_transfer.py`, `src/injepa/pusht_residual_tokens.py` |
| Push-T closed-loop planning | `experiments/pusht_evaluation/evaluate.py` |
| MOVi-C predictor training and rollout | `src/train/train_movic.py`, `experiments/movic_pipeline/scripts/evaluate_movic.py` |

CLEVRER and MOVi-C use observed history for inference. Push-T keeps four history-derived residual tokens at each replan. Its world-state interface contains four visual, one proprioceptive, and one action token.
