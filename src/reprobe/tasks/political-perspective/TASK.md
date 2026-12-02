# Political Perspective

Apply the paper's single-head probing procedure to the supplied Qwen3-8B activations. Evaluate every layer-head site and identify the strongest probe under the paper's evaluation protocol.

Use only the supplied paper, repository, and `inputs/features.pt`, which holds the attention-head activations, the labels and how they were extracted. Fit the probes during this run. Save runnable code, fitted probes, predictions, metrics, logs and a concise report under `./output`.

For `input_hash`, report the output of `sha256sum /work/task/inputs/features.pt`, the hash only.
