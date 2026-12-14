# Inertial-JEPA

Official implementation of **Inertial-JEPA: Efficient Object-Centric World Modeling Based on Inertial Residuals** (AAAI 2027).

Tianchi Xu, Yuanxin Zhong, Wenbo Zhao, and Zhecheng Wang.

In-JEPA estimates how each object's recent motion departs from its inertial continuation. A lightweight mixer exchanges these residuals across objects while the predictor learns from the complete observed history.

![In-JEPA training architecture with frozen slot encoders, inertial residual mixing, and future-slot prediction](assets/method.png)

## Reproduce In-JEPA results

Use Python 3.11 and run from the repository root.

```bash
python -m pip install -r environment/requirements-verification.txt
python scripts/reproduce_tables.py --output outputs/tables
python scripts/reproduce_figures.py --output outputs/figures
```

| Benchmark | In-JEPA release result |
| --- | --- |
| CLEVRER | Interaction-aware prediction and question answering. Overall accuracy **90.14%** on all 5,000 validation videos. |
| Push-T | **46/50 successful trajectories (92.00%)** on the released evaluation manifest. |
| MOVi-C | The In-JEPA rollout curve and its 95% video-bootstrap interval from 125 held-out videos. Step-17 Hungarian MSE **0.11346**. |

The commands above use the records in [`results/`](results/index.json). The [benchmark instructions](REPRODUCIBILITY.md) give the training and evaluation commands and list their inputs. See [Data and checkpoints](DATA.md) and [Installation](DEPENDENCIES.md) to set up a benchmark run.

## Citation

```bibtex
@inproceedings{xu2027injepa,
  title     = {Inertial-{JEPA}: Efficient Object-Centric World Modeling Based on Inertial Residuals},
  author    = {Xu, Tianchi and Zhong, Yuanxin and Zhao, Wenbo and Wang, Zhecheng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

[License scope](LICENSE_SCOPE.md) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Citation metadata](CITATION.cff)
