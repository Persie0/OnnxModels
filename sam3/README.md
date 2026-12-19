# SAM 3 LiteRT graph optimization

This workflow builds unofficial LiteRT packs from pinned upstream SAM 3 exports. It rewrites the model graphs, checks their interfaces, packages the files, and evaluates a small fixed set of image and text prompts on CPU. It does not train or calibrate the models.

| Family | Modes | Changes |
| --- | --- | --- |
| Full | `native`, `balanced`, `fast` | Native retains the original weights and 1008 × 1008 processing. Balanced retains resolution and stores selected dense matrix weights as INT8. Fast also reduces the vision trunk to 672 × 672 and restores the original feature grid. |
| Compact | `native`, `fast` | Native retains the original weights and resolution. Fast reduces the vision trunk to 672 × 672 and restores the original feature grid. |

Graph rewrites also include exact reconstruction of repeated tables and operator changes where applicable. These scripts target the pinned exports and rely on their graph structure. Fast may miss small or crowded objects.

## Reproduce a pack

From the repository root, use Python 3.12 and `curl`. The fetch step downloads the selected models, license and COCO128-seg evaluation archive, then verifies their pinned SHA-256 hashes. The files are large. Select `full` or `compact` and a supported mode from the table above.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r sam3/requirements.txt
export OPENBLAS_NUM_THREADS=1
KIND=full
MODE=native
python sam3/fetch.py "$KIND"
python sam3/convert.py "$KIND" "$MODE" original "$MODE"
python sam3/package.py "$KIND" "$MODE"
python sam3/measure.py "$KIND" "$MODE" coco.zip "dist/$KIND-$MODE-results.json" 6
lscpu > "dist/$KIND-$MODE-cpu.txt"
```

Run the commands for each desired combination, fetching the corresponding family before conversion and packaging. The workflow builds each combination in a separate job. Use clean directories for separate runs to avoid mixing files. Packs and metadata are written to `dist/`. Each ZIP includes a license, notice and manifest with file hashes. The accompanying JSON also records the archive hash.

The workflow collects all five combinations and runs `python sam3/report.py` to check archive hashes and evaluation results and generate release notes. That command requires all five packs and result files in `dist/`, plus the checked-in reference JSON files. The workflow also produces `SHA256SUMS` for the release files.

## Compatibility and evaluation limits

Packaging compares each converted model with its upstream counterpart for signature lists and input/output tensor names, shapes and data types. It also checks that auxiliary files are unchanged. Keep all files in a pack together and use the loader for the same family. Update download URLs and hashes when integrating. Interface checks do not establish numerical equivalence or compatibility with every runtime or delegate.

The evaluation uses six fixed COCO128-seg photos per pack, four requested LiteRT CPU threads, class-union mask IoU at a 0.50 confidence threshold, and the prompts in `measure.py`. The report compares native results against the available checked-in reference cases and applies basic quality checks to all modes. This small exploratory sample does not establish general accuracy or performance on phones or other devices.

The workflow withholds Balanced if it loses over 5 mean IoU points and Fast if it loses over 25 points against the matching Native run. These are exploratory release thresholds. Full has eight original reference photos and Compact has two. The first six cases, or two where only two are available, are checked against Native. The original measurements used a separate Linux host with concurrent CPU work.

## Credits and license

Built with SAM. SAM Materials © Meta Platforms. The original model is [SAM 3](https://github.com/facebookresearch/sam3). The pinned upstream LiteRT exports are [full](https://huggingface.co/mlboydaisuke/SAM3-LiteRT/tree/7837484b63e70384c74906f8eda4f90f1c829a96) and [compact](https://huggingface.co/tepirale/sam3-LiteRT/tree/c1f88e93b273743513f28d1cd35379fecdaa5063). Evaluation data comes from [COCO128-seg](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128-seg.zip). The SAM License included in each pack applies.
