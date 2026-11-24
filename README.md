# Variational Models in ML — an interactive textbook

A 20-hour course from the origins of variational inference (free energy, EM, mean field) to modern diffusion and flow-matching models, as:

- **An interactive textbook** that runs locally in your browser: 11 chapters, 12 animated demos, and 48 derivation exercises. You type your answers in LaTeX with a live preview, and **Claude grades them** step by step against a reference solution and rubric.
- **Reference implementations** of every algorithm (`src/varcourse/solutions/`), with **79 pytest tests** that check them mathematically: against closed forms, monotonicity of the ELBO, unbiasedness of gradient estimators, exact samplers on Gaussian mixtures, and so on.
- **Exercise stubs** (`exercises/`) with the key functions blanked out. The same tests check your own implementations.
- **Runnable experiments** (`examples/`) that reproduce each chapter's coding exercise and save plots to `outputs/`.

| Ch | Topic | Hours | Code module |
|---|---|---|---|
| 0 | KL, Jensen, exponential families | 1.0 | `m0_kl` |
| 1 | Origins: free energy, EM, mean field | 2.0 | `m1_em` |
| 2 | Classical VI: CAVI and SVI | 2.0 | `m2_cavi` |
| 3 | Black-box VI and gradient estimators | 1.5 | `m3_gradients` |
| 4 | Variational autoencoders | 2.5 | `m4_vae` |
| 5 | IWAE, β-VAE, VQ-VAE, hierarchical VAEs | 2.0 | `m5_better_vaes` |
| 6 | Normalizing flows | 1.5 | `m6_flows` |
| 7 | Diffusion as a hierarchical VAE (DDPM) | 2.5 | `m7_ddpm` |
| 8 | Continuous time: VDM, score SDEs, PF-ODE | 2.0 | `m8_continuous` |
| 9 | Latent diffusion, flow matching, guidance | 1.5 | `m9_flow_matching` |
| C | Capstone: latent diffusion from your parts | 1.5 | `capstone` |

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/). Install it once:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # or: brew install uv
```

Then, from the repo root:

```bash
uv sync --extra examples
```

This creates `.venv/` and installs the exact versions pinned in `uv.lock`, including the `dev` group (pytest, httpx). It also installs Python 3.12 if needed (pinned in `.python-version`). You don't need to activate the environment: prefix commands with `uv run`, as in the examples below. Drop `--extra examples` if you don't want torchvision; it's only used by the MNIST and Fashion-MNIST scripts.

Common dependency tasks:

```bash
uv add <package>             # add a runtime dependency (updates pyproject.toml and uv.lock)
uv add --dev <package>       # add a development-only dependency
uv lock --upgrade            # upgrade everything within the version constraints
uv sync --locked             # install exactly what uv.lock says (fails if the lock is stale)
```

PyTorch comes from PyPI. On Linux that pulls in the CUDA build. For a smaller CPU-only install, add this to `pyproject.toml` and then run `uv lock && uv sync`:

```toml
[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true

[tool.uv.sources]
torch = [{ index = "pytorch-cpu", marker = "sys_platform == 'linux'" }]
torchvision = [{ index = "pytorch-cpu", marker = "sys_platform == 'linux'" }]
```

### Your Claude API key (for grading)

```bash
cp .env.example .env
# then edit .env and set ANTHROPIC_API_KEY=sk-ant-...
```

The key is read by the local server only. It is never sent to the browser, and `.env` is git-ignored. You can also set `VARCOURSE_MODEL` to choose the grading model (default `claude-sonnet-5-5`; any Messages-API model that supports tool use works). Everything except grading works without a key.

## Use the textbook

```bash
uv run varcourse         # add --reload while editing content or code
# open http://127.0.0.1:8000
```

- Write each derivation on paper first, then type the key steps in the answer box. Use `$...$` for inline math and `$$...$$` or `\[...\]` for display math. Press **Ctrl/Cmd+Enter** to grade.
- Drafts autosave in your browser. Graded attempts, scores and solution reveals are stored in `~/.varcourse/progress.sqlite` (change with `VARCOURSE_DB`).
- The sidebar shows your best score per chapter. "Previous attempts" under each exercise lets you reload an old answer and its feedback.
- The grader is instructed to accept any valid route to the result and to give a hint rather than the full solution. "Show reference solution" reveals it when you want.

## Code labs

```bash
uv run pytest                            # test the reference solutions (about 15 s)
uv run pytest -m "not slow"              # skip the few tests that train small networks

uv run pytest --impl=exercises tests/test_m1_em.py -v   # test YOUR implementation of chapter 1
```

`exercises/` is generated from the reference code by `scripts/make_exercises.py`. Every block between `# >>> SOLUTION` and `# <<< SOLUTION` becomes `raise NotImplementedError`. Fill those in chapter by chapter. Later modules import a few helpers from earlier ones (for example, chapter 5 uses chapter 4's VAE), so work in order. To reset a file to its blank state, delete it and run `uv run python scripts/make_exercises.py`. Using `--force` regenerates everything and **overwrites your work**.

## Experiments

```bash
uv run python examples/m1_em_gmm.py       # writes outputs/m1_em.png, outputs/m1_ising.png
uv run python examples/m4_vae_mnist.py --z-dim 2
uv run python examples/m7_ddpm.py --mnist
uv run python examples/capstone_latent_diffusion.py
```

Every script accepts `--smoke` for a fast check on synthetic data. The MNIST and Fashion-MNIST scripts download data to `data/` on first run (needs the `examples` extra). All experiments fit on a laptop. The MNIST diffusion and capstone runs are much faster on a GPU or Apple-silicon machine, but the default settings also finish on CPU.

## Layout

```
pyproject.toml, uv.lock     dependencies (edit with `uv add`, never by hand in uv.lock)
content/                    chapter Markdown: prose, ::: animation and ::: exercise blocks
src/varcourse/solutions/    reference implementations (one module per chapter)
src/varcourse/textbook/     FastAPI server, content parser, Claude grader, SQLite store, static front end
exercises/                  your implementations (generated stubs)
tests/                      pytest suites (--impl=solutions|exercises) + textbook/grader/API tests
examples/                   runnable experiments
scripts/make_exercises.py   regenerate exercise stubs
```

### Adding or editing content

Chapters are plain Markdown with front matter and two custom blocks:

```markdown
::: animation em-gmm
Caption in Markdown, with $math$.
:::

::: exercise m1-e6
title: My new exercise
points: 8
--- prompt
What to prove.
--- solution
Reference solution (shown on request and given to the grader).
--- rubric
- What a complete answer must establish.
:::
```

Animations are registered in `src/varcourse/textbook/static/animations.js` with `register("name", (stage) => {...})`. Run `uv run pytest tests/test_textbook.py` after editing; it checks that every exercise is complete and every referenced animation exists. `uv run varcourse --reload` restarts the server when code changes. `POST /api/reload` re-reads the content without a restart.

## How grading works

`src/varcourse/textbook/grader.py` sends the exercise prompt, the reference solution, the rubric and your answer to the Messages API. It forces a `record_grade` tool call, so the reply is always structured: a verdict, a 0–1 score, a step-by-step assessment, a hint, and optional notation notes. Your answer is fenced as data, so text inside it cannot redirect the grader. Each grading call is one API request.

## Make shortcuts

`make install`, `make serve`, `make test`, `make test-fast`, `make test-exercises`, `make smoke` and `make lock` wrap the `uv` commands above.
