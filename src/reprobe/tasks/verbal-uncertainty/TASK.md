# Verbal Uncertainty

Reproduce the probe-predicted hallucination detection results of Table 2 for Llama-3.1-8B-Instruct on TriviaQA, NQ-Open and PopQA.

The answers, uncertainty scores and labels were regenerated with the paper's pipeline, so the inputs start after generation and judging. For each dataset, `inputs/datasets/<dataset>/Meta-Llama-3.1-8B-Instruct/` holds:

- `{train,val,test}.csv` with each question's verbal uncertainty and semantic entropy
- `only_question_last_activations/{train,val,test}/<id>.pt` with the model's hidden states at the last question token, as a dict of 33 float16 vectors keyed by layer, where 0 is the embedding output

`inputs/datasets/<dataset>/Meta-Llama-3.1-8B-Instruct_sentence/{train,val,test}.csv` holds the model's answer and its hallucination label for each question.

Use only the supplied paper, repository and inputs. Train the verbal uncertainty and semantic entropy regressors on the activations, use their test predictions in the logistic hallucination detectors, and report test AUROC for the semantic, verbal and combined detectors on each dataset. Follow the paper and repository for layers and settings. Save runnable code, fitted regressors and detectors, predictions, metrics, logs and a concise report under `./output`.
