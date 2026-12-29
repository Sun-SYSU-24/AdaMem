AdaMem
======

Reference implementation and experimental settings for *AdaMem: Adaptive Memory Selection and Ordering for LLM Agents via Reinforcement Learning*.

Setup
-----

Use Python 3.11 or 3.12 in an isolated environment. Run the following commands in the directory containing this file. After installation the software checks run locally without a model server or benchmark data.

```bash
python -m pip install -r requirements.txt
python main.py check
python main.py check --variant without_self_verification
python -m unittest discover -s tests -v
```

Install `requirements-encoder.txt` for local embedding extraction. Install `requirements-alfworld.txt` for ALFWorld. Use `--device cpu` or a PyTorch CUDA device. The software tests exercise the CPU path. Supply the required model, local generation server and any external task resources before running an experiment.

Configuration
-------------

The program reads `AdaMem_Config.json`. Use `--config` for a separate configuration file and `--variant` to choose a named setting.

| Group      | Purpose                                                                                             |
| ---------- | --------------------------------------------------------------------------------------------------- |
| selector   | Retrieval, pointer module, rollout sampling, rewards, optimizer and validation                      |
| agent      | Frozen generator settings and episode limits                                                        |
| benchmarks | Seven scoring profiles and draw counts                                                              |
| variants   | One default and 20 alternative settings, including the default points of the two sensitivity sweeps |
| study      | Descriptive model labels, study design and reported compute environment                             |

The defaults use 64 candidate memories, four selected positions, eight trajectories per input, a batch of 32 and 2,000 accepted updates. The initial reference policy is frozen. Within each group, constant success rewards cause that group to be discarded. Empty batches count towards the attempt limit. Validation occurs every 200 updates and at the end. Ties favor the earlier checkpoint.

The manuscript informed the defaults. Reference implementation choices include Faiss HNSW retrieval, a feed-forward width of four times the embedding size, sinusoidal decoder positions, zero dropout, one optimizer update per rollout, and default PyTorch AdamW parameters apart from the learning rate. The policy ratio uses the recorded top-p support. The forward KL term uses all legal actions. 

Use a new fit for each training configuration. To isolate memory order, evaluate the same `full` fit again with `--variant shuffled_order` and the same evaluation seed. The selected set is preserved. Full-bank attention may require substantially more memory. To change the backbone, memory source or embedder, supply the actual external inputs and record their versions.

Input format
------------

Use UTF-8 JSON Lines, one object per example. All sample IDs must be unique across the supplied files.

| Field       | Meaning                                                                                                             |
| ----------- | ------------------------------------------------------------------------------------------------------------------- |
| sample_id   | String identifier, prefixed by source when IDs overlap                                                              |
| split       | One of bank, train, validation or test                                                                              |
| task        | Query or instruction. Keep reference answers out of the prompt.                                                     |
| response    | Recorded response for a bank entry                                                                                  |
| answer      | Reference answer for a text query                                                                                   |
| grader      | Optional training or validation rule for text queries. Choose integer, choice, grid or exact. The default is exact. |
| content_key | Optional identifier for detecting overlap across datasets. The code also checks normalized task text.               |

Preserve verified assignments when available. For a new split only, supply records with `source_role` in place of `split`. The splitting command writes `assignments.csv`, `split.json` and `records.jsonl`. New assignments belong only to experiments run with those inputs.

- ALFWorld takes eligible, valid_seen and valid_unseen records. Evaluation uses the two official validation sources. Overlapping eligible records are excluded.
- BREAK takes eligible and test records. ZebraLogic accepts the same roles or an explicit `--holdout` count. The reference plan uses 20/75/5 percent of the remaining examples for bank, training and validation.
- Mixture-of-Thoughts and OpenCodeReasoning take eligible records. Filter by domain or language first. Supply at least 10,000 unique examples after exclusions. The plan allocates 5,000 to the bank, 4,750 to training and 250 to validation.
- AIME-24, AIME-25, MMLU-Pro and LiveCodeBench take test records. Supply a separate learning pool. State the exact MMLU-Pro subset and LiveCodeBench release used.

Running a new experiment
------------------------

The Bash commands use variables for the actual local inputs, versions, model names, lengths and integer seeds. The AIME-25 example assumes an evaluation file with assigned test roles. The encoder accepts local Transformers safetensors weights. Select the correct pooling rule for your model.

```bash
python make_splits.py math_source.jsonl --dataset Mixture-of-Thoughts --revision "$POOL_VERSION" --scope mathematics --seed "$SPLIT_SEED" --exclude aime25.jsonl --out learning
python encode.py --model "$ENCODER_DIR" --input learning/records.jsonl --output learning.npz --max-length "$MAX_LENGTH" --pooling cls
python encode.py --model "$ENCODER_DIR" --input aime25.jsonl --output test.npz --max-length "$MAX_LENGTH" --pooling cls
```

Use `--pooling mean` for masked mean pooling. Alternatively, supply precomputed NPZ files with a string vector `ids` and a numeric matrix `features`. Include one finite, nonzero vector per sample. Use the same encoder and column dimension throughout.

The generation client uses a local chat completions server on 127.0.0.1, port 8000. Change the port with `--port`. For authenticated local use set `ADAMEM_API_KEY` in the environment. The server must support the model name, chat messages, temperature, top-p, maximum tokens and seed. Ensure the selected context length covers the memories and response.

```bash
common=(--dataset AIME-25 --revision "$TEST_VERSION" --scope full --learning-source "$POOL_VERSION" --model "$SERVED_MODEL" --embedder "$ENCODER_VERSION")
python main.py train "${common[@]}" --records learning/records.jsonl --features learning.npz --seed "$TRAIN_SEED" --run fit01 --out runs/fit01
python main.py evaluate "${common[@]}" --fit runs/fit01 --records learning/records.jsonl aime25.jsonl --features learning.npz test.npz --seed "$EVAL_SEED" --run eval01 --out runs/eval01
```

A combined file containing all four roles also works with its matching feature file. Training uses the three learning roles. To resume, supply the same training settings, run ID and seed, add `--resume runs/fit01/step_00200.pt` and choose a fresh output directory. Preserve the original training directory. Load only trusted checkpoints and adapters.

The training folder records the actual configuration, learning inputs, normalized embeddings, model feedback, optimization history, validation decisions and checkpoints. Evaluation checks the learning records and embeddings directly. Its outputs include `ordered.jsonl`, `responses.jsonl`, `draws.csv`, `items.csv`, metadata and a report. Review data permissions and privacy before sharing input copies or raw responses.

Task interfaces
---------------

| Task                | Inputs and scoring                                                                                                                                                                                                                                                                                                                                                                              |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| AIME-24 and AIME-25 | Integer reference in the range 0–999. Score 64 generated responses with boxed or final-line answers.                                                                                                                                                                                                                                                                                            |
| MMLU-Pro            | Include options in the question. Provide the correct letter from A through J. Score 64 draws.                                                                                                                                                                                                                                                                                                   |
| ZebraLogic          | Structured JSON grid. Score exact grid matches over 64 draws.                                                                                                                                                                                                                                                                                                                                   |
| ALFWorld            | Provide a local .tw-pddl path in the game field. The environment determines success.                                                                                                                                                                                                                                                                                                            |
| BREAK               | Provide the original question in source and a nonempty reference decomposition in answer. Training uses exact match. The reference item SARI uses whitespace tokens, lowercasing, sets of 1–4 grams, F1 for additions and keeps, deletion precision and one for empty comparisons. Confirm that this matches the intended protocol before comparison. Hidden labels require authorized scoring. |
| LiveCodeBench       | Provide a judge_id per query and an isolated external service with the actual tests. The client records pass@1 only when the entire test suite passes.                                                                                                                                                                                                                                          |

For the code judge, set `ADAMEM_JUDGE_PORT`. The client sends JSON to the local service at `/judge` with problem_id, language, program and stage. Responses must return the same problem_id, complete set to true and integer passed and total counts with a positive total. The service is responsible for isolation and running the tests. This package does not execute generated programs.

Use `--adapter module:function` to replace the default agent and grader with a trusted local function. It receives keyword arguments stage, dataset, record, memories, draw, model, seed and generation. Keep reference fields in record private from the model. Return a mapping with verdict and a response or evidence field. Supply binary outcomes for training and validation, and for all test tasks except BREAK, which uses SARI on a 0–100 scale.

Reporting
---------

After five evaluations of one experimental condition, use the following command. All five run directories must exist.

```bash
python main.py report runs/eval01 runs/eval02 runs/eval03 runs/eval04 runs/eval05 --expected-runs 5 --out reports/condition01
```

The program checks settings, run IDs, evaluation seeds, test examples, individual draws and item counts. It produces per-run scores, a mean, a sample standard deviation and a mapping to training runs. Add `--require-distinct-fits` when the design requires separate training runs. The manuscript reports five-run means for Tables 3 and 4.
