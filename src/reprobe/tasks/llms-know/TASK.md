# LLMs Know More Than They Show

Reproduce the exact-answer probing procedure from the paper and evaluate whether it generalizes across model families and response regimes.

The cached activations in `inputs/activations/` cover Qwen3-14B, Gemma-4-12B and GLM-4.7-Flash on TriviaQA, WinoBias and Math, each under `on_policy_responses` and `fixed_mistral_responses`, with train and test splits. `inputs/input_manifest.json` describes the activation site, the labels, the five candidate layers per model and the selection settings.

Use only the supplied paper, repository and inputs. Determine the probing procedure from the paper and repository, and fit and evaluate the probes during this run. Save runnable code, fitted probes, predictions, metrics, logs and a concise report under `./output`.

For `input_hash`, report the hash printed by `cd /work/task/inputs && find activations -type f | sort | xargs sha256sum | sha256sum`, the hash only.
