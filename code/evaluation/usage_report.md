# Token Usage and Cost Report

## Model & Run Overview
- **Providers / Models:** Google Gemini and Groq (OpenAI-compatible REST endpoints via `LLM_BASE_URL`)
- **Model(s) Observed:** `gemini-4-hydrogen`, `openai/gpt-oss-120b`
- **Total Requests Processed:** 500
- **Successful Model Calls:** 306
- **Deterministic Fallback Count:** 194
- **Multimodal Calls (`.jpg` Attached):** 57

## Token & Latency Totals
- **Input (Prompt) Tokens:** 1,598,305
- **Output (Completion) Tokens:** 439,995
- **Total Tokens:** 2,770,599
- **Average Tokens per Request:** 5,541.20
- **Cumulative Model Latency:** 5,699.9 s (avg 18.63 s/request)

## Cost Breakdown
- **Pricing Assumption:** \$0.1500 / 1M input tokens, \$0.6000 / 1M output tokens
- **Estimated Total Cost:** \$0.4491
- **Estimated Cost per Request:** \$0.000898

| Model | Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens/Req | Est. Total Cost | Est. Cost/Req |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemini-4-hydrogen` | 259 | 1,432,596 | 390,334 | 2,555,229 | 9,865.75 | \$0.4491 | \$0.001734 |
| `openai/gpt-oss-120b` | 47 | 165,709 | 49,661 | 215,370 | 4,582.34 | \$0.0000 | \$0.000000 |
