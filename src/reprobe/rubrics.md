# Rubrics

Each study has a `rubric.yaml` in its task folder. A judge agent uses it after a run to score methodological fidelity and probing fidelity, the second and third evaluation dimensions. The sandbox mounts only the study's inputs, so the agent never sees the rubric.

Each item has

- `id`
- `dimension`, one of method, representation, data, probe or selection
- `check`, what a faithful run does
- `source`, where the answer comes from, in the paper, the pinned repository or our reference run

`fixed_by_inputs` lists the choices our inputs already make. They are not scored, since the agent could not get them wrong.

The judge reads the agent's code, logs and trace, not only its report. It marks each item met or not met and cites a file and line, or a trace step, for each verdict. An item without cited evidence is not met. Rubric scores are reported next to the accuracy score and stay out of `task_pass` until the judge has been checked against human grading.

Every rubric is a draft until Yeji has reviewed it.
