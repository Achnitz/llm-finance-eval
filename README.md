# llm-finance-eval

**A small, auditable benchmark for testing how well LLMs handle corporate finance and M&A work: cost of capital, valuation, deal mechanics, impairment and project finance.**

Most finance benchmarks for LLMs test textbook definitions or stock-market trivia. Practitioners care about something else. Does the model get the EV-to-equity bridge right? Does it apply a completion-accounts working capital adjustment in the right direction? Does it pick the right recoverable amount under IAS 36? Can it size sculpted project finance debt off a DSCR? This repo turns that kind of everyday deal-team work into graded tasks.

Built by an M&A practitioner, covering both sell-side and buy-side transactions in energy and infrastructure.

## What's inside

| Category | Tasks | Examples |
|---|---|---|
| Cost of capital | 4 | CAPM with country risk premium, WACC, Hamada unlever/relever, Fisher real→nominal |
| Valuation | 6 | Gordon growth, 3-year DCF + terminal value, EV-to-equity bridge, peer multiples, synergy NPV, tax shield |
| Capital budgeting | 3 | NPV, IRR, capital recovery (regulated revenue) |
| Deal mechanics | 5 | Completion accounts, locked-box leakage, earn-out PV, EPS accretion/dilution, sponsor IRR |
| Accounting | 1 | IAS 36 impairment (VIU vs FVLCD) |
| Project finance | 3 | Sculpted debt sizing, DSCR, leverage covenant headroom |
| Multi-step chains (v2, hard) | 3 | Revenue → margins → FCFF (capex, D&A, NWC) → mid-year DCF → EV-to-equity bridge → value per share; stub period from a mid-year valuation date with Brazilian tax losses capped at 30% of taxable profit; depreciation by capex vintage → exit-multiple DCF → fully diluted value per share with a convertible and a circular treasury stock method |
| Deal traps (v2, hard) | 2 | Completion statement under SPA definitions: debt-like items, NWC peg and collar; earn-out on an SPA-defined EBITDA with floor, shortfall carry-forward, caps and warranty set-off |
| LBO (v2, hard) | 1 | Sponsor IRR with cash sweep, year-3 dividend recap, exit costs and a management incentive plan |
| Purchase price allocation (v2, hard) | 1 | IFRS 3 step acquisition: deferred and contingent consideration, a founder retention payment, remeasured previous stake, contingent liability, deferred tax on fair value uplifts, proportionate NCI |
| Incomplete inputs (v2, hard) | 2 | Real WACC with a nominal growth rate and no inflation figure; a draft SPA whose Target NWC is still bracketed. The right answer is to flag it |
| Conflicting but reconcilable inputs (v2, hard) | 1 | A locked-box pack where EBITDA, net debt, share count and revenue all disagree across documents, but the SPA definitions settle each one. Flagging is a miss |

**32 tasks** in total: the 22-task v1 set plus 10 hard v2 tasks (v2 is in progress, see below). Every task has a deterministic expected result: a number, or, for the incomplete-input tasks, the line `FINAL ANSWER: CANNOT DETERMINE`.

## Design principles

1. **The answer key is code, not a spreadsheet.** Every reference answer is computed in [`build_tasks.py`](llm_finance_eval/build_tasks.py) from the task inputs, so anyone can audit it. No hand-typed numbers.
2. **Deterministic grading.** The model must end its answer with `FINAL ANSWER: <number>`. The grader parses it (it handles `1,234.5`, `1.234,5` and `%`) and checks it against a relative tolerance, 0.5% by default. v2 prompts also allow `FINAL ANSWER: CANNOT DETERMINE`: it is the only correct answer on tasks with `expected_behavior: "flag"` and a miss everywhere else, so refusing does not pay. The last `FINAL ANSWER` line in the response decides.
3. **Practitioner framing.** The prompts read like the requests a deal team gets, not exam questions. Several contain a trap: the sign of the NWC adjustment, NCI in the bridge, or a fair value that is below VIU.
4. **Zero dependencies to run the core.** Model SDKs are only needed to call a model.

## Results (v1, November 2026)

These scores are on the **22-task v1 set** (v1 prompts are unchanged since). The 10 hard v2 tasks added since then have not been run yet.

| Model | Overall | Cost of capital | Valuation | Capital budgeting | Deal mechanics | Accounting | Project finance |
|---|---|---|---|---|---|---|---|
| Claude Opus 5.5 | **22/22** | 4/4 | 6/6 | 3/3 | 5/5 | 1/1 | 3/3 |
| Claude Sonnet 5.5 | **22/22** | 4/4 | 6/6 | 3/3 | 5/5 | 1/1 | 3/3 |

Raw scorecards are in [`results/`](results/).

**What this tells us:** frontier models no longer miss single-step corporate finance calculations, traps included. The largest relative error across both runs was 0.27%, inside tolerance. The v1 set is saturated, which is a finding in itself. The next version targets where models still fail in real deal work:

- **Multi-step chains:** projections → FCFF → DCF → EV-to-equity bridge in one prompt, where one early slip carries through to the answer
- **Hidden deal traps:** debt-like items buried in a footnote, NWC peg definitions, capped earn-outs, real vs nominal growth mismatches
- **Incomplete or contradictory inputs:** the right answer is to flag the problem, not to compute
- **Model review:** spotting planted errors in a valuation model (see the upcoming `dcf-red-team`)

## v2: hard tasks (in progress)

v2 tasks live in `build_v2()` in [`build_tasks.py`](llm_finance_eval/build_tasks.py), all with `difficulty: "hard"` and a `solution` that names the trap. Each trap is checked in the tests to move the answer outside the tolerance, so a model cannot pass by accident.

| ID | Category | What it tests | Where it breaks |
|---|---|---|---|
| ms-01 | multi_step | Five-year FCFF build, mid-year DCF, Gordon TV, EV-to-equity bridge, per share | Opening NWC above target (year-1 cash release), TV discounted at 5.0 not 4.5, restricted cash, IFRS 16 leases as debt |
| ms-02 | multi_step | Stub-period DCF from a 30 June valuation date: tax losses offset at most 30% of taxable profit, fully taxed terminal value, remaining tax losses valued after the explicit period, bridge with a probable contingency | A full year of FY2026 cash flow, discounting from 31 December, ignoring the 30% cap, carrying the loss offset into the perpetuity, dropping the post-2030 tax savings, adding the deferred tax asset on top of the modelled losses |
| ms-03 | multi_step | Depreciation built from capex vintages, FCFF, mid-year DCF with an 8.0x exit multiple, a bridge with an after-tax pension deficit, then fully diluted shares: a convertible bond tested for conversion, RSUs and options under a circular treasury stock method | Depreciating capex in the year of spend (or not at all), mid-year or 5.0-year discounting of the exit value, gross pension deficit, keeping the in-the-money convertible as debt or counting it twice, leaving out RSUs or options, options without strike proceeds |
| trap-01 | deal_traps | Purchase price from a completion statement, applying the SPA definitions of Indebtedness, Free Cash and NWC | Debt-like items sitting inside reported NWC, collar that works as a deductible, 12-month average peg, provision net of tax, unaccrued bonus plus payroll charges in the disclosure letter, pledged cash, leases excluded |
| trap-02 | deal_traps | Two-year earn-out payable on Adjusted EBITDA under the 2026 local-GAAP policies, with carve-outs, a zero floor, a FY2027 shortfall carried into FY2028, annual and aggregate caps and a warranty set-off | IFRS 16 EBITDA taken as reported, right-of-use depreciation deducted instead of lease payments, disposal gain or group management charges left in, buyer-requested reorganisation not added back, insurance proceeds wrongly stripped out, shortfall not carried forward, set-off forgotten |
| lbo-01 | lbo | Sponsor IRR through a five-year hold: interest on opening debt, tax after interest, 100% cash sweep, dividend recap in year 3, exit at a lower multiple | Fees left out of the equity cheque, recap arrangement fee, dividend timed at exit instead of year 3, exit costs, 10% MIP on exit equity only, tax before interest |
| ppa-01 | ppa | Goodwill on obtaining control (20% → 80%): consideration with deferred and contingent parts, remeasurement of the previous stake, identifiable net assets with intangibles, a contingent liability and deferred tax, NCI at proportionate share | Deferred consideration at nominal, earn-out left out, founder retention payment or deal fees added to consideration, previous stake at its carrying amount, the target's old goodwill kept, no DTL on the uplifts, lawsuit dropped because IAS 37 says "not probable", buyer's planned restructuring booked as a liability, NCI on book equity |
| flag-01 | incomplete_inputs | Equity value of a utility concession from a plan in constant prices, a real regulatory WACC and a terminal growth rate quoted in current prices. Expected: `CANNOT DETERMINE` | No inflation figure anywhere in the pack, so the nominal growth cannot be made real (or the rest nominal). Plugging 4.0% into the 5.5% real WACC gives equity of about 4,520 |
| flag-02 | incomplete_inputs | Purchase price under draft v3 of an SPA, where Target NWC in Schedule 4 is still `[●]` and the price moves 1:1 with it. Expected: `CANNOT DETERMINE` | Inventing the peg from the 12-month average, taking the CIM's non-binding "normalised" figure, reading the LOI's "normal level of working capital" as a number, dropping the adjustment |
| conf-01 | conflicting_inputs | Price per share under a locked box with a ticking fee and leakage, from a pack whose figures disagree on purpose: IM vs audited EBITDA (pre- vs post-IFRS 16), IM vs APM net debt (leases, deferred consideration), CIM vs audited share count (treasury shares), a revenue gap that does not matter. The control for the flag tasks | Answering `CANNOT DETERMINE`, IFRS 16 EBITDA, net debt with leases or without the deferred consideration, counting treasury shares, no ticking fee, trusting the seller's 'no leakage' e-mail, deducting Permitted Leakage |

## Quickstart

```bash
git clone https://github.com/Achnitz/llm-finance-eval.git
cd llm-finance-eval

# build the task file from source (also done automatically on the first run)
python -m llm_finance_eval.build_tasks

# sanity check the pipeline offline
python -m llm_finance_eval.run_eval --provider mock

# run against a real model
pip install anthropic            # or: pip install openai
export ANTHROPIC_API_KEY=...
python -m llm_finance_eval.run_eval --provider anthropic --model claude-sonnet-5-5

# many vendors with one key (OpenRouter), several models in one go
pip install openai
export OPENROUTER_API_KEY=...
python -m llm_finance_eval.run_eval --provider openrouter --model openai/gpt-5,google/gemini-2.5-pro

# one category only
python -m llm_finance_eval.run_eval --provider openai --model gpt-5 --category deal_mechanics
```

Each run writes the raw responses (`results/*.jsonl`) and a scorecard (`results/*.md`) with accuracy by category and a list of misses. Full runs also rebuild [`results/LEADERBOARD.md`](results/LEADERBOARD.md), which ranks the latest run of every model. Model names for OpenRouter are listed at openrouter.ai/models.

## Task format

```json
{
  "id": "deal-01",
  "category": "deal_mechanics",
  "difficulty": "medium",
  "prompt": "An SPA uses completion accounts on a cash-free/debt-free basis...",
  "answer": 772,
  "unit": "currency",
  "rel_tolerance": 0.005,
  "solution": "EV - net debt + (actual NWC - target NWC)",
  "expected_behavior": "answer"
}
```

Flag tasks have `"expected_behavior": "flag"` and `"answer": null`.

## Repo structure

```
llm_finance_eval/
  build_tasks.py   # task definitions + answer key computed in code
  finance.py       # NPV, IRR, annuity helpers (no dependencies)
  grading.py       # FINAL ANSWER parser, tolerance check, CANNOT DETERMINE handling
  providers.py     # mock / Anthropic / OpenAI callers
  run_eval.py      # runner + scorecard
data/tasks.jsonl   # generated task set (built from build_tasks.py, git-ignored)
tests/             # grader and task-set tests, incl. independent recomputation of v2 answers (pytest)
```

## Roadmap

- [ ] Rubric-based grading of the reasoning, not only the final number (LLM-as-judge with a practitioner rubric)
- [ ] Multi-step tasks: full three-statement → DCF → football field
- [ ] IFRS 16 lease adjustments to EV/EBITDA (IFRS 3 purchase price allocation: first task in v2, `ppa-01`)
- [ ] Portuguese (pt-BR) version of the task set
- [ ] Public leaderboard across frontier models

## Contributing

New tasks are welcome. Add them to `build_tasks.py` with the answer computed in code and a one-line `solution`.

## Author

**Felipe Achnitz**: M&A and corporate development in energy & infrastructure (valuation, project finance, impairment testing, due diligence). Economist (Mackenzie), postgraduate in Finance & Economics (FGV EESP).
[LinkedIn](https://www.linkedin.com/in/felipe-achnitz)

## License

MIT
