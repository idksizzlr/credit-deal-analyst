# credit-deal-analyst

An AI credit analyst for private lending deals. Give it a deal record, a folder of the deal's documents and your current book, and it returns a structured investment analysis: a decision, the conditions that would close it, the risks with their mitigations, the returns modelled from the loan's own terms, and a check of every claim against what the model was actually given.

It runs on Claude through the Anthropic API.

## What makes it different from asking a chatbot

- **The model never writes a number.** It states the instrument's terms (principal, rate, term, payment frequency, fees, grace periods, amortisation, rate convention) and a deterministic calculator models the loan month by month. The IRR, MOIC, interest and DSCR in the analysis come from that run, so every figure is reproducible from its stated inputs.
- **Every claim carries its source.** Each risk, key point, market comparison and recommendation cites the document, deal record field, tool result or book position it rests on. A citation that points at nothing the model received is dropped, and a claim left with no source is listed as unsourced.
- **A verifier reads the result before you do.** It checks the decision against the mandate (an approval below the instrument's hurdle, an approval without the documents read, a HIGH risk with no mitigation, a concentration nobody addressed), lists every figure in the prose that appears in no input, and flags house-style breaks.
- **Fit is judged against your book, not a ticket range.** The analyst sees your positions, what each pays, the deals you passed on and your pipeline, and the concentration this deal would create by name and by sector.
- **The documents are read in full, once.** A fast model reads every file whole and writes a dense digest that attributes each figure to its file; the analyst reads the digest. If the reader fails, bounded raw excerpts stand in, and the analysis says so.
- **No web access, on purpose.** The analyst can cite only what it was given.

## How it works

```
documents folder ──> reader model (claude-haiku-5-5) ──> digest, every figure attributed
deal record ───────> facts + the record's own terms, modelled
                                  │
                                  ▼
             analyst model (claude-opus-5-5), one streamed turn at a time
               ├─ compute_deal_metrics   deterministic loan model
               ├─ portfolio_comparables  your book, passed deals, pipeline, concentration
               └─ submit_financial_analysis   closed schema, validated by the code
                                  │
                                  ▼
             server metrics from the submitted terms ──> verifier ──> analysis.json + memo.md
```

The loop appends to the conversation and never edits it, so the prompt cache holds and the model's thinking stays valid across turns. A turn cut off at the output limit is thrown away and sent again with more room; a refusal on a model that supports it is retried server-side on a fallback model; a submission the schema refuses is answered with the reason and the model gets one more try. A run that cannot finish raises an error and returns nothing: there is never a partial analysis.

## Quick start

Requires Python 3.10 or newer and an Anthropic API key.

```
git clone <this repository>
cd credit-deal-analyst
python -m venv .venv
.venv/Scripts/activate        # on macOS or Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

Set your key (`ANTHROPIC_API_KEY`) and run the example, a fictional refrigerated trucking company asking for a USD 2.5 million senior secured term loan:

```
deal-analyst analyze examples/deals/quillmere-freight.json \
  --docs examples/documents/quillmere-freight \
  --book examples/book.json \
  --mandate examples/mandate.json \
  --out analysis.json --memo analysis.md
```

Progress goes to the terminal; the full analysis goes to `analysis.json` and a readable memo to `analysis.md`. In this example the loan would make logistics the book's largest sector, which the analyst has to address as a risk or a sizing condition, or the verifier flags it.

The calculator also runs on its own, with no model call:

```
deal-analyst metrics --principal 2500000 --rate 13.5 --term 36 --frequency quarterly \
  --origination-fee 2 --schedule amortising
```

## Your own deals

Three JSON files, each with an example in `examples/`:

- **The mandate** (`mandate.json`): your company's name and what it does, the return floor, the approval hurdles for senior secured, mezzanine and other paper, the usual term range, preferred and avoided sectors, and the concentration rule. Every number in the system prompt is read from it, and the verifier checks the decision against the same numbers. Set `not_a_fund` if your company must never be described as a fund.
- **The book** (`book.json`): your active positions (sector, type, debt interest, blended IRR, outstanding amount, payment status), the deals you passed on and your pipeline. Only the listed fields ever reach the model.
- **The deal** (`deals/*.json`): the deal record. `rate_meaning` says whether `irr_target_pct` is the debt's interest rate or a blended IRR (debt plus equity or a kicker); a blended IRR is never modelled as a coupon. An `activity_log` is read with credentials removed. Unknown fields are refused, so a misspelt field is an error, not a silently lost fact.

Documents can be PDF, DOCX, PPTX, TXT, MD, CSV or JSON. Spreadsheets are not read: the calculator does the arithmetic.

## Configuration

| Variable or flag | Default | What it sets |
| --- | --- | --- |
| `--model`, `DEAL_ANALYST_MODEL` | `claude-opus-5-5` | The analyst model |
| `--reader-model`, `DEAL_ANALYST_READER_MODEL` | `claude-haiku-5-5` | The model that reads the documents |
| `--effort`, `DEAL_ANALYST_EFFORT` | `high` | The analyst's effort level |
| `--no-fallbacks` | off | Turns off the server-side retry of a refused request on a fallback model |

The analyst needs a model that takes adaptive thinking (Claude 4.6 and later).

## Use it from Python

```python
from deal_analyst import Book, analyze, load_deal, load_mandate

analysis = analyze(
    load_deal("examples/deals/quillmere-freight.json"),
    documents_folder="examples/documents/quillmere-freight",
    book=Book.load("examples/book.json"),
    mandate=load_mandate("examples/mandate.json"),
)
print(analysis["recommendation"]["decision"], analysis["verification"]["issues"])
```

## Tests

```
pytest
```

The tests run the whole agent loop offline against a scripted stand-in for the API: tool calls, nudges, a refused submission, a turn cut off at the output limit, a refusal, a mid-answer fallback to another model, and an unparseable tool input.

## Origin

This started as one agent of a larger internal portal for a private credit company. This repository holds the analyst alone, with every company-specific detail replaced by configuration and fictional examples. Every company, person and figure in `examples/` is invented.

The analyses it writes are a starting point for a human credit committee, not investment advice.
