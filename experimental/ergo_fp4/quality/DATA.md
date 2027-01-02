# Amazon Ergo FP4 accuracy inputs

Prepare a private cache for the unchanged InferenceX tasks. Use a fresh directory and keep the archive, all downloaded inputs, model replies and sample logs out of source control.

* [GSM8K main](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main) supplies the 7,473 training rows for five-shot examples and all 1,319 test questions. Both Parquet files are pinned by SHA-256.
* The [GPQA authors' dataset release](https://github.com/idavidrein/gpqa/tree/56686c06f5e19865c153de0fdb11be3890014df7#dataset-download) supplies the Diamond CSV. Its 1,373,492 bytes have Git blob ID `7589e3e467d69a1dceb126a60c4108d6d4f1d166`, identical to the file in the [Hugging Face revision](https://huggingface.co/datasets/Idavidrein/gpqa/tree/83022cefff930aea54f654c0b282e74b9eeda5c6). The unmodified InferenceX utility shuffles the four options twice using seed 3407, producing 396 examples from 198 questions.

Use the paths set in [the native validation instructions](QUALITY.md) after building the evaluation environment. The first command uses public HTTPS endpoints. The second can run offline. To move between hosts, transfer the three files in the fresh raw directory privately and preserve their names.

```bash
umask 077
python3 -IB "$Q/prepare_data.py" fetch "$BUILD/raw"
"$BUILD/lm/venv/bin/python" -IB "$Q/prepare_data.py" build \
    "$BUILD/raw" "$IX_ROOT" "$QA_ROOT/data" > "$QA_ROOT/data-receipt.json"
(cd "$QA_ROOT/data" && sha256sum -c hf_home.tar.sha256)
```

The builder checks the raw bytes, both task YAMLs, the shuffle utility, ordered task fields and shuffled outputs. It stores only three Arrow files and two dataset descriptors in the archive. Each job extracts it under a private writable `HF_HOME` with both Hub and dataset network access disabled. The client still calls the original tasks by name.

For each completed task, compare `doc_sha256[task]` in `data-receipt.json` with `tasks[task].doc_sha256` in `eval_summary.json`. This is SHA-256 over the concatenated hexadecimal lm-eval document hashes in ascending document ID order, counted once per document across all extraction filters. Input checks alone do not measure model quality.
