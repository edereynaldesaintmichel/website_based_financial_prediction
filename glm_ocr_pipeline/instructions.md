# GLM-OCR Pipeline — Companies House HTML

Converts Companies House HTML filings to markdown via GLM-OCR (layout detection + vLLM OCR).

## Steps

### 1. Zip the raw HTML data

```bash
zip -r -9 /tmp/companies_house_html.zip training_data/raw/companies_house_html_2021/
```

### 2. Upload to remote GPU instance

```bash
# Change the SSH address as needed
SSH_ADDR="root@62.107.25.198"
SSH_PORT=41718

scp -P $SSH_PORT /tmp/companies_house_html.zip $SSH_ADDR:/workspace/companies_house_html.zip
scp -P $SSH_PORT glm_ocr_pipeline/{convert.py,ocr_tables.py,tag_numbers.py,config.yaml,setup_companies_house_ocr.sh} $SSH_ADDR:/workspace/
```

### 3. Set HuggingFace token and run

There is a partial output checkpoint on HuggingFace. The setup script will download it automatically so already-processed files are skipped.

Checkpoint: `edereynal/financial_prediction` / `companies_house_html_2021_cleaned_up.jsonl`

```bash
ssh -p $SSH_PORT $SSH_ADDR -L 8080:localhost:8080

# On the remote machine:
export HF_TOKEN="<your-hf-token>"
huggingface-cli login --token $HF_TOKEN
bash /workspace/setup_companies_house_ocr.sh
```

The pipeline will:
1. Install dependencies (glmocr, playwright, vLLM, etc.)
2. Download the partial JSONL checkpoint from HuggingFace (skips already-done files)
3. Extract the zip, convert HTML -> PDF -> layout detection -> OCR via vLLM

### 4. Output

Output lands at `/workspace/companies_house_html_cleaned_up.jsonl` (one JSON line per filing: `{"stem": "...", "markdown": "..."}`).
