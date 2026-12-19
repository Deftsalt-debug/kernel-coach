# Running on a Kaggle T4

`kaggle_t4.ipynb` builds every version, checks it, times it and writes `t4.json`. It needs no edits.

1. On kaggle.com choose **Create → New Notebook**, then **File → Import Notebook** and upload
   `cloud/kaggle_t4.ipynb`.
2. In the right-hand panel, under **Session options**, set **Accelerator** to **GPU T4 x2** and
   **Internet** to **On**. Kaggle asks for a verified phone number before it allows either.
3. Choose **Run All**.
4. Download `t4.json` from the **Output** panel and put it in `results/`.
5. Rebuild the dashboard and the docs:

```bash
make report
```

The notebook clones this repo from GitHub, so the repo has to be public and up to date.

If Nsight Compute is installed and allowed to read hardware counters, `t4.json` also gets counters,
including the shared-atomic bank conflicts that Warp Lens and GPGPU-Sim disagree about. If not, it
records why and keeps the CUDA event timings.

The script refuses any GPU that isn't a T4. It has been rehearsed against GPGPU-Sim with
`sim/dry_run_t4.sh`, which covers building, parsing and the profiling fallback. It has not been run on a
real T4 yet.
