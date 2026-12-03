# Restore the final layer after a distillation transplant

## Hypothesis

The s3d distillation transplant raised Delta League public validation from
48.50% to 49.80% but its private leaderboard score fell from 54.90% to 53.40%
relative to s3lite. Restore s3lite's final transformer layer into s3d and
leave every other tensor unchanged. This tests whether that layer contributed
to the observed trade-off; the historical score difference alone does not
establish causation, and an official score may reflect sampling variance.

## Lineage and reproduction

- Competition: `qwen35-08b-v1`.
- Patch parent and transplant control: s3d, `721f0989-3fb7-417c-9571-75a21c32171b`, content hash `455135c6392775c8c24bf3a2d12707fbe6d8aabe5ddc6a040dadd0dd5a589602`.
- Layer donor and non-distilled comparison: s3lite, `d0120ae6-20e2-4cd8-a73e-136470311df5`, content hash `76eedd5171dfeab2ca372369ebf4d42af40f4aaeeb7c289854075f09b7fea839`.
- Evaluation: `private1000-v6-thinking8k-20261111`, public protocol `delta-public-v1`, public manifest SHA-256 `996573d687b0d0f1e088f1e918cd153fa0f80cff454a7e9a7ab5ac2eb374d4d2`.
- The edit is deterministic and uses no training or seed. The official public configuration uses seed `20261104`, thinking on, temperature `1.0`, top-p `0.95`, top-k `20`, presence penalty `1.5`, and up to `8192` generated tokens.

From a fresh Python 3.12 environment beside the edit script:

```sh
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install deltaleague==0.5.0 safetensors==0.7.0 numpy==2.4.3 packaging==26.4
delta model pull d0120ae6-20e2-4cd8-a73e-136470311df5 --output s3lite
delta model pull 721f0989-3fb7-417c-9571-75a21c32171b --output s3d
python restore_final_layer.py s3lite s3d s3d-restore-l23
delta patch build --parent s3d --modified s3d-restore-l23/model.safetensors --output patch
delta validate patch
sha256sum patch/weights.safetensors
```

The canonical patch changes seven of 11 layer-23 tensors. The patch weights
SHA-256 is `84b498fb204f1accaecf9c91894993877f6dcf232e75a3af0c2f0d8e0c3ea52e`
(46,435,178 bytes). The edit retains s3d's tokenizer and configuration.

## Evidence and limitations

| Checkpoint | Official public validation | Official private leaderboard |
| --- | ---: | ---: |
| s3lite | 48.50% | 54.90% |
| s3d | 49.80% | 53.40% |
| s3d with layer 23 restored | 50.09% | 51.50% |

The participant selected the follow-up and approved submission. The coding
agent implemented and verified the edit using the two published checkpoints,
public competition configuration and aggregate leaderboard results. No private
evaluation examples were accessed. A small synthetic checkpoint checked the
replacement logic, and the real patch built and passed `delta validate` on
Qualia CPU. On an A100, vLLM loaded the weights but did not finish startup in
the smoke-test window. A second attempt hit a Qualia filesystem error when
unpacking the pinned serving image. Neither attempt produced a local benchmark
score. The official run completed Dec 2 at 16:29 UTC and placed 36th at the
status check. Relative to s3d, the candidate gained 0.29 percentage points on
public validation but lost 1.90 points on the private leaderboard. It did not
recover the private score in this run. This is a single official result, not a
replicated effect or evidence that the layer has no influence.

## Submission

[Delta League submission 903ca5f0-dee4-443e-a5a3-8986c74b62a3](https://deltaleague.ai/submissions/903ca5f0-dee4-443e-a5a3-8986c74b62a3/)
was accepted for verification on Dec 2, 2026. No official score was available
at submission time.
Delta League assigned model version `6da1892e-d684-4740-8679-7a6735db06ef`.
