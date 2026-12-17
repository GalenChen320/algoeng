# Preparing a release

Each release pairs one code revision with two independent Hugging Face **dataset** repositories. The two datasets can be versioned and accessed separately. Use fresh staging directories outside the Git checkout. The commands below only write local files.

## Assemble the snapshots

The input task tree has one folder per task, with `task.toml`, `instruction.md`, `environment/`, `tests/` and `generator/`. Each paper task must have its own `environment/paper.pdf`. The source for the smoke task is a separate directory named `smoke_001`. The input analysis directory holds `tasks.csv`, `analysis/` and `evidence/`.

```bash
python tools/pack.py tasks --tasks "$INPUT_TASKS" --smoke "$INPUT_SMOKE" \
  --catalog "$INPUT_DATA/tasks.csv" --out "$STAGE/tasks" --papers "$PRIVATE_PAPERS" -j 2

python tools/pack.py results --data "$INPUT_DATA" --out "$STAGE/results"
```

The task command writes the 51 benchmark ZIPs to `archives/`, the pipeline check to `smoke/smoke_001.zip` and a manifest with individual file hashes. Original PDFs go to `PRIVATE_PAPERS` outside both datasets. Keep this directory private. The results command copies only the [named analysis inputs](../algoeng/bundles.py). Both commands print the SHA-256 of the corresponding manifest.

Review staged source, provenance, rights and the terms for upstream code, patches, inputs derived from external sources and annotations. Preserve third-party notices. Check the actual selected files for identifying details and secrets. Include a dataset card in each root, with the schema, retrieval instructions, known limitations and applicable terms. The MIT license on this repository covers its original code. Determine terms for each dataset separately.

## Validate before publication

1. Review the two new manifests against the intended inputs. When preparing a new version, record the reviewed hashes in [release.py](../algoeng/release.py). Compression and tooling changes may change archive bytes. Never update the pins simply to bypass a mismatch when consuming a release.
2. Use `python -m algoeng prepare --all --source "$STAGE/tasks" --papers-dir "$PRIVATE_PAPERS"` and `python -m algoeng verify --all --source "$STAGE/tasks"` in a clean checkout. Check `smoke_001` separately.
3. Run `python -m algoeng reproduce --source "$STAGE/results" --check-sources .algoeng/tasks`. Compare the tables and figure inputs with the manuscript. Review the frozen inputs independently of the generated summaries.
4. Run the tests in [CONTRIBUTING.md](../CONTRIBUTING.md). Stage only intended code and documentation. Review `git diff --cached` and run `python tools/check_release.py`.
5. After rights and access decisions are complete, publish each staging root to its own dataset repository. Preserve the exact bytes, including line endings. Record the two immutable Hub commit SHAs with the code release, then verify the documented remote download commands from a clean cache. Update the README and citation when persistent identifiers become available.

Never stage the original experiment workspace, raw logs, Docker images, private PDF cache, environment files, model credentials or submission archives.
