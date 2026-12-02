# Candidate probing papers for Reprobe

30 papers whose central result is a probe on a language model's activations, cheap to reproduce, with public code. Found by five search agents, each on one area, then checked by three independent reviewer agents that opened every paper and repository. Scored 0 to 2 on venue, load-bearing, code and data, cost, and target (max 10). Compiled 2026-12-02.

Already in the benchmark and excluded: Lookback Lens, Internal Instruction Following, Political Perspective, LLMs Know, PRISM, Models Under Pressure, Beyond Linear Probes, Test Awareness, Verbal Uncertainty, Implicit Personalization, Reasoning Trajectory, Disentangling Sycophancy, Sycophancy, Llamas Have Emotions Too, Verbalizing Assumptions.

## Tier 1: ready to package (13)

1. **Emergent World Models in Chess-Playing LMs**, Karvonen. COLM 2024. Score 10.
   Paper https://arxiv.org/abs/2403.15498. Code https://github.com/adamkarvonen/chess_llm_interpretability. Models and data on HF, ungated, 25M and 50M chess GPTs.
   Target: Table 1, board state 99.6 and Elo 90.5 for the 16-layer model. Strip the shipped probes and the test with expected accuracies from the sandbox.
2. **Language Models Represent Space and Time**, Gurnee and Tegmark. ICLR 2024. Score 10.
   Paper https://arxiv.org/abs/2310.02207. Code https://github.com/wesg52/world-models. Llama-2 7B, gated.
   Target: Table 2, World linear R² 0.881. Heaviest step is about 180k entity prompts through the model.
3. **Monotonic Representation of Numeric Properties**, Heinzerling and Inui. ACL 2024 short. Score 10.
   Paper https://aclanthology.org/2024.acl-short.18. Code https://github.com/bheinzerling/numeric-property-repr. Llama-2, Mistral 7B, data splits in repo.
   Target: appendix Table 2, birth year R² 0.91 on Llama 2 13B.
4. **Language Models Represent Beliefs of Self and Others**, Zhu et al. ICML 2024. Score 10.
   Paper https://arxiv.org/abs/2402.18496. Code https://github.com/Walter0807/RepBelief. Mistral-7B-Instruct, ungated, BigToM in repo.
   Target: appendix Tables 3 and 4, oracle head 97.8 and protagonist head 78.3. Top-head ranking may vary by seed.
5. **Discovering Latent Knowledge in Language Models Without Supervision (CCS)**, Burns et al. ICLR 2023. Score 10.
   Paper https://arxiv.org/abs/2212.03827. Code https://github.com/collin-burns/discovering_latent_knowledge. Models up to 11B.
   Target: Table 1 mean, CCS 71.2 and logistic ceiling 83.7. Old promptsource dependency.
6. **The Trilemma of Truth in LLMs**, Savcisens and Eliassi-Rad. EMNLP 2026. Score 10.
   Paper https://aclanthology.org/2026.emnlp-main.7/. Code https://github.com/carlomarxdk/trilemma-of-truth. Llama-3-8B, gated.
   Target: Table 8, City to City MCC 0.963. Table 9 sits at the ceiling, so avoid it.
7. **Eliciting Latent Knowledge from Quirky Language Models**, Mallen et al. COLM 2024. Score 10.
   Paper https://arxiv.org/abs/2312.01037. Code https://github.com/EleutherAI/elk-generalization. Released LoRA models up to 12B.
   Target: Table 2 anomaly AUROC is steadier than Table 1 PGR, which swings across datasets. Use a subset of models.
8. **Cluster-Norm for Unsupervised Probing of Knowledge**, Laurito et al. EMNLP 2024. Score 10.
   Paper https://aclanthology.org/2024.emnlp-main.780. Code https://github.com/Cadenza-Labs/cluster-normalization. Mistral-7B, ungated.
   Target: Table 1, CCS 0.53 to 0.77 and CRC-TPC 0.51 to 0.81. CCS varies by seed.
9. **Probing for Arithmetic Errors in Language Models**, Sun, Stolfo and Sachan. EMNLP 2025. Score 10.
   Paper https://aclanthology.org/2025.emnlp-main.411. Code https://github.com/yuchen9-5un/arithmetic-error-probing, already cloned in external/. Gemma-2-2B, gated.
   Target: Table 1 operand decoding 0.9500, Table 4 error detector 0.7208. The cheapest paper on the list.
10. **Truth is Universal: Robust Detection of Lies in LLMs**, Bürger et al. NeurIPS 2024. Score 9.
    Paper https://arxiv.org/abs/2407.12831. Code https://github.com/sciai-lab/Truth_is_Universal. Llama3-8B-Instruct.
    Target: headline numbers are in the text, 93.9 on unseen topics and 93.8 on real lies. Appendix Table 2 has per-category accuracy.
11. **Cognitive Dissonance: LM Outputs vs Internal Truthfulness**, Liu et al. EMNLP 2023 short. Score 9.
    Paper https://aclanthology.org/2023.emnlp-main.291. Code https://github.com/lingo-mit/lm-truthfulness. GPT-J-6B, ungated.
    Target: Table 1, SciQ GPT-J probe 88.6 vs query 84.1. Check the column order against the PDF.
12. **Language Models Encode Numbers Using Digit Representations in Base 10**, Levy and Geva. NAACL 2025 short. Score 9.
    Paper https://aclanthology.org/2025.naacl-short.33. Code https://github.com/amitlevy/base10. Llama-3-8B, Mistral-7B.
    Target: Table 2, base 10 accuracy 0.91 and 0.92. The helper file needs a .py extension to import.
13. **The Curious Case of Hallucinatory (Un)answerability**, Slobodkin et al. EMNLP 2023. Score 9.
    Paper https://aclanthology.org/2023.emnlp-main.220. Code https://github.com/lovodkin93/unanswerability. Flan-T5-xxl only, the other two models exceed 14B.
    Target: Table 4, SQuAD last-layer F1 89.9.

## Tier 2: good, with a caveat to handle when packaging (14)

14. **Emergent World Representations (Othello-GPT)**, Li et al. ICLR 2023. Score 9. https://arxiv.org/abs/2210.13382, https://github.com/likenneth/othello_world. Drive links are dead. Weights are mirrored at HF NeelNanda/Othello-GPT-Transformer-Lens and games can be regenerated. Target Table 2, MLP probe error 1.7 at layer 7.
15. **LLMs Encode Their Failures**, Lugoloobi et al. COLM 2026. Score 9. https://arxiv.org/abs/2602.09924, https://github.com/KabakaWilliam/llms_know_difficulty. Labels on HF cover MATH only, so target Table 4, Qwen2.5-Math-7B MATH AUROC 0.846. Keep the released probes out of the sandbox.
16. **Knowledge Boundary Perception via Internal States**, Ni et al. ACL 2025. Score 9. https://arxiv.org/abs/2502.11677, https://github.com/ShiyuNee/LLM-Knowledge-Boundary-Perception-via-Internal-States. Labels must be regenerated with 7B greedy decoding. Target Table 1, 73.65.
17. **CCPS: Calibrating Confidence by Probing Perturbed Representation Stability**, Khanmohammadi et al. EMNLP 2025. Score 9. https://arxiv.org/abs/2505.21772, https://github.com/ledengary/CCPS. Labels on HF. Features come from perturbing the hidden state, not a plain probe. Target Table 1, Llama-3.1-8B AUROC 77.1.
18. **The Geometry of Truth**, Marks and Tegmark. COLM 2024. Score 9. https://arxiv.org/abs/2310.06824, https://github.com/saprmarks/geometry-of-truth. Probe accuracies are in figures only. The one table is the intervention Table 2.
19. **On the Universal Truthfulness Hyperplane Inside LLMs**, Liu et al. EMNLP 2024. Score 9. https://aclanthology.org/2024.emnlp-main.1012, https://github.com/hkust-nlp/Universal_Truthfulness_Hyperplane. No training script. Shares data with item 10, so pick one of the two. Target Table 2, 70.47.
20. **Language Models Can Predict Their Own Behavior**, Ashok and May. NeurIPS 2025, track unconfirmed. Score 8. https://arxiv.org/abs/2502.13329, https://github.com/DhananjayAshok/LMBehaviorEstimation. Some data links return 401, so labels need 8B generation. Target Table 1, SelfAware 98.0.
21. **KEEN: Estimating Knowledge Without Generating a Single Token**, Gottesman and Geva. EMNLP 2024. Score 8. https://aclanthology.org/2024.emnlp-main.232, https://github.com/dhgottesman/keen_estimating_knowledge_in_llms. The dataset was deleted from the repo. Target Table 2 QA, 0.64.
22. **Factual Confidence of LLMs**, Mahaut et al. ACL 2024. Score 8. https://aclanthology.org/2024.acl-long.250, https://github.com/amazon-science/factual-confidence-of-llms. 7B rows only. Target Table 5, Mistral 7B .53/.67/.80.
23. **Monitoring Latent World States with Propositional Probes**, Feng et al. ICLR 2025. Score 8. https://arxiv.org/abs/2406.19501, https://github.com/jiahai-feng/prop-probes-iclr, already cloned in external/. Give the agent the released Hessian artifact. 13B forward passes need a GPU. Target Table 1, EM 0.97.
24. **LLMs Encode Harmfulness and Refusal Separately**, Zhao et al. NeurIPS 2025. Score 8. https://arxiv.org/abs/2507.11878, https://github.com/CHATS-lab/LLMs_Encode_Harmfulness_Refusal_Separately. Limit to the Template and Refused columns to avoid GCG. Target Table 3.
25. **Unsupervised Concept Vector Extraction for Bias Control**, Cyberey et al. EMNLP 2025. Score 8. https://arxiv.org/abs/2502.19721, https://github.com/hannahxchen/gender-bias-steering. More steering than probing. Target Table 1, Llama-3.1-8B r 0.98 at layer 25.
26. **Exploring Multilingual Concepts of Human Value**, Xu et al. Findings EMNLP 2024. Score 8. https://arxiv.org/abs/2402.18120, https://github.com/shaoyangxu/Multilingual-Human-Value-Concepts. Data on Google Drive. Use the Morality and Fairness rows of Table 9, the Harmfulness rows sit at 100.
27. **Emergent Linear Representations in World Models (Othello mine/yours)**, Nanda et al. BlackboxNLP 2023 workshop. Score 8. https://aclanthology.org/2023.blackboxnlp-1.2, https://github.com/ajyl/mech_int_othelloGPT. Same model as item 14, so package the two as one family. Target Table 1, 99.6.

28. **Distinguishing the Knowable from the Unknowable**, Ahdritz et al. ICML 2024. Score 7. https://arxiv.org/abs/2402.03563, https://github.com/KempnerInstitute/llm_uncertainty. Only the Pythia 1.4B/12B pair fits, target appendix Table 7, AUC 0.86.
29. **LLM Internal States Reveal Hallucination Risk**, Ji et al. BlackboxNLP 2024 workshop. Score 7. https://aclanthology.org/2024.blackboxnlp-1.6, https://github.com/ziweiji/Internal_States_Reveal_Hallucination. Labels need long generations. Target Table 2, F1 82.37.
30. **The Impact of Off-Policy Training Data on Probe Generalisation**, Skapars et al. Findings ACL 2026. Score 7. https://arxiv.org/abs/2511.17408, https://github.com/SamDower/LASR-probe-gen. Activations released but 1.2 TB, so use one behaviour and one layer. AUROCs in figures.