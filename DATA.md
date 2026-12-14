# Data and Checkpoints

The repository includes the selected evaluation records and fixed manifests. The original In-JEPA weights and frozen benchmark inputs are separate assets.

## CLEVRER

Download the event annotations and questions from the [CLEVRER dataset](https://clevrer.csail.mit.edu/) and use the exact [frozen seven-slot VideoSAUR archive](https://huggingface.co/HazelNam/CJEPA/blob/main/clevrer_videosaur_slots.pkl). The window builder, interaction-aware sampler, and statistics fitter create the predictor inputs. The question-answer run uses the original seed-42 predictor, the seed-42 ALOE reader at epoch 400, and the [SlotFormer vocabulary](https://github.com/pairlab/SlotFormer/blob/10a6d9b7bc05ef2397ce2586da3fc0212f8c47aa/slotformer/clevrer_vqa/datasets/cache/CLEVRER_vocab.json).

## MOVi-C

Use [Kubric MOVi-C](https://github.com/google-research/kubric/tree/main/challenges/movi), configuration `movi_c/128x128:1.0.0`. The predictor uses 9,737 training videos from the frozen VideoSAUR slot pickle. The released [holdout manifest](manifests/movic/rollout_holdout.json) fixes all 125 validation videos used for the In-JEPA curve. Running the predictor evaluation requires that slot pickle and the final seed-42 In-JEPA checkpoint. The curve can also be rendered directly from the [2,125 evaluation records](results/movic_rollout.csv).

## Push-T

[Diffusion Policy](https://diffusion-policy.cs.columbia.edu/) publishes the underlying task and demonstrations. Use the [benchmark dataset instructions](https://github.com/galilai-group/cjepa/blob/main/docs/DATASET.md#push-t) for the prepared expert dataset. The original authors distribute the exact [four-slot trajectories and action, proprioception, and state metadata](https://huggingface.co/HazelNam/CJEPA/tree/main). The local planning runtime additionally expects the recorded cache and the encoder and predictor listed below.

| Artifact | Recorded identity |
|---|---|
| four-slot trajectories | `d4c48a9754a1532337364daa007439f07a2343f671bdd1c9266fe23f5f572f85` (4,791,988,887 bytes) |
| expert action metadata | `689017a83005416336580156fb1a3a7cb4f9d54437d892a4dd1958d301dc4003` |
| expert proprioception metadata | `1c7ab0c4da9548e97823ab96a93513cccc95b17730818017a742b4f1477ca4a3` |
| expert state metadata | `69e76c0382a3a79d7631ac864cc4d9e41fda9715f037eddde19777a78467aa01` |
| planning runtime encoder | `880712703b17c97b11f55d4d65d98b07ffffd99b23a847748c3d4801fd326e22` |
| original serialized In-JEPA predictor | `d36d06e5a1ee2090d53bae0aff5ad0d975d28f3fd4a7e50cecceb7ec517ad2a2` |
| planning dataset/cache | `313a6631dde3a20f6540aca2521f5c41e49a3c5fa5bba04e76f50999bc987e10` |
| train-only residual statistics | [Included configuration](configs/pusht_residual_stats.json) |

The [evaluation manifest](manifests/pusht/evaluation.jsonl) and the [50 trajectory outcomes](results/pusht_trials.jsonl) are included.
