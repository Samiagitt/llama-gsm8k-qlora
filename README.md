# Llama 3 8B QLoRA on GSM8K

Does fine-tuning help a quantized Llama model answer held-out math word problems?

## Experiment

I used Unsloth and TRL to fine-tune a 4-bit Llama 3 8B checkpoint on 500 GSM8K training examples for one epoch on a Tesla T4. LoRA updated approximately 0.52% of the model parameters. I compared the base model with the adapters disabled against the fine-tuned model on the same 100 questions sampled from the GSM8K test split. Both runs used the same prompt and greedy decoding with a 256-token generation limit. The data sampling seed was 3407.

## Results

| Metric | Base | QLoRA |
| --- | ---: | ---: |
| Exact numeric answer match after review | 15/100 | 42/100 |
| Used the requested numeric marker | 0/100 | 97/100 |

The original automatic scorer required a number after `####`, so it recorded zero correct base responses. I rescored the saved responses to also accept a clear final numeric answer in plain text or as the result of a completed calculation for the original question. Unfinished responses and intermediate values received no credit. Thirty-two questions went from incorrect to correct, and five went from correct to incorrect.

The results describe a 100-question sample and reflect judgment calls in manual rescoring. Exact numeric matches do not verify every reasoning step. The questions were held out from adapter training. Their overlap with base-model pretraining is unknown.

## Reproduce

1. Open `llama_gsm8k_qlora.ipynb` in Colab and select a GPU runtime.
2. Run the cells in order to install Unsloth, load the data and model, train the adapter, and generate predictions.
3. Compare the outputs with the archived JSON files in `results/`. The notebook prints the original marker-dependent scores. The manual scoring decisions are in `results/rescoring.csv`, where test rows are numbered from 1 in the same order as the JSON files.

## Credits

The notebook setup was adapted from the [Codebasics Unsloth fine-tuning tutorial](https://github.com/codebasics/llm-fine-tuning-crash-course/blob/main/2_unsloth_finetuning.ipynb). The experiment uses [GSM8K](https://huggingface.co/datasets/openai/gsm8k).
