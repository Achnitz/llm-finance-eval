"""Build the benchmark task set.

Every task is generated from explicit inputs and its reference answer is
computed here, in code. That keeps the answer key auditable: if a number
looks wrong, the formula that produced it is a few lines below.

Run:  python -m llm_finance_eval.build_tasks  ->  data/tasks.jsonl
"""
from __future__ import annotations

import json
from pathlib import Path

from .finance import annuity_payment, irr, npv, pv_of_flows

OUT = Path(__file__).resolve().parent.parent / "data" / "tasks.jsonl"

FINAL_INSTRUCTION = (
    "Show your reasoning, then end with a single line in the format "
    "'FINAL ANSWER: <number>' (no units, no thousands separators)."
)

# v2 prompts also allow a refusal, so the flag tasks do not give themselves away
# and a model that refuses an answerable task is scored as a miss.
FINAL_INSTRUCTION_V2 = FINAL_INSTRUCTION + (
    " If the information given is insufficient or contradictory, so that no defensible "
    "number can be computed, explain why and end instead with the line "
    "'FINAL ANSWER: CANNOT DETERMINE'."
)


def task(tid, category, difficulty, prompt, answer, unit, tol=0.005, solution="",
         instruction=FINAL_INSTRUCTION, expected_behavior="answer"):
    """expected_behavior is "answer" (numeric key in `answer`) or "flag" (the
    correct response is FINAL ANSWER: CANNOT DETERMINE; `answer` is None)."""
    if expected_behavior not in ("answer", "flag"):
        raise ValueError(expected_behavior)
    return {
        "id": tid,
        "category": category,
        "difficulty": difficulty,
        "prompt": f"{prompt}\n\n{instruction}",
        "answer": None if expected_behavior == "flag" else round(answer, 6),
        "unit": unit,
        "rel_tolerance": tol,
        "solution": solution,
        "expected_behavior": expected_behavior,
    }


def task_v2(*args, **kwargs):
    return task(*args, instruction=FINAL_INSTRUCTION_V2, **kwargs)


def build() -> list[dict]:
    t: list[dict] = []

    # ---------------- Cost of capital ----------------
    ke = 0.045 + 1.1 * 0.055 + 0.025
    t.append(task(
        "coc-01", "cost_of_capital", "easy",
        "Estimate the cost of equity for an emerging-market utility using CAPM with a "
        "country risk premium. Risk-free rate 4.5%, levered beta 1.1, equity risk premium "
        "5.5%, country risk premium 2.5% (added to the CAPM result). Answer in percent.",
        ke * 100, "%", solution="ke = rf + beta*ERP + CRP",
    ))

    E, D, k_e, k_d, tax = 600, 400, 0.14, 0.10, 0.34
    wacc = E / (E + D) * k_e + D / (E + D) * k_d * (1 - tax)
    t.append(task(
        "coc-02", "cost_of_capital", "easy",
        f"A company has market value of equity of {E} and debt of {D} (millions). Cost of "
        f"equity is 14%, pre-tax cost of debt is 10% and the marginal tax rate is 34%. "
        "Compute the WACC in percent.",
        wacc * 100, "%", solution="WACC = E/V*ke + D/V*kd*(1-t)",
    ))

    bl, de, tx, de_new = 1.2, 0.5, 0.25, 1.0
    bu = bl / (1 + (1 - tx) * de)
    bl_new = bu * (1 + (1 - tx) * de_new)
    t.append(task(
        "coc-03", "cost_of_capital", "medium",
        "A peer has a levered beta of 1.20, a debt-to-equity ratio of 0.50 and a 25% tax rate. "
        "Unlever the beta with the Hamada formula and relever it for a target capital "
        "structure with debt-to-equity of 1.00 (same tax rate). Report the relevered beta.",
        bl_new, "x", solution="bu = bl/(1+(1-t)D/E); bl' = bu*(1+(1-t)D'/E')",
    ))

    real, infl = 0.06, 0.04
    nominal = (1 + real) * (1 + infl) - 1
    t.append(task(
        "coc-04", "cost_of_capital", "easy",
        "A regulator sets a real WACC of 6.0%. Expected inflation is 4.0%. Using the exact "
        "Fisher relation, what is the nominal WACC in percent?",
        nominal * 100, "%", solution="(1+r)(1+i)-1",
    ))

    # ---------------- Valuation ----------------
    fcf1, w, g = 120, 0.10, 0.03
    t.append(task(
        "val-01", "valuation", "easy",
        "Next year's free cash flow to the firm is 120. WACC is 10% and the perpetual "
        "growth rate is 3%. What is the value of the firm today (Gordon growth)?",
        fcf1 / (w - g), "currency", solution="V = FCF1/(WACC-g)",
    ))

    flows, w, g = [100, 110, 120], 0.09, 0.02
    tv = flows[-1] * (1 + g) / (w - g)
    ev = pv_of_flows(flows, w) + tv / (1 + w) ** 3
    t.append(task(
        "val-02", "valuation", "medium",
        "Explicit-period FCFF forecasts are 100, 110 and 120 for years 1 to 3 (end-of-year). "
        "After year 3, cash flows grow at 2% forever. WACC is 9%. Compute enterprise value today.",
        ev, "currency", solution="PV(explicit) + PV(TV at year 3 = FCF3*(1+g)/(WACC-g))",
    ))

    ev_, nd, mi, inv, sh = 2500, 800, 120, 60, 100
    eq_ps = (ev_ - nd - mi + inv) / sh
    t.append(task(
        "val-03", "valuation", "easy",
        "Enterprise value is 2,500 (millions). Net debt is 800, non-controlling interests "
        "are 120 and non-consolidated investments are worth 60. There are 100 million shares. "
        "What is the equity value per share?",
        eq_ps, "currency/share", solution="(EV - net debt - NCI + investments)/shares",
    ))

    peers, ebitda, nd2 = [7.5, 8.2, 9.0, 6.8, 8.6], 210, 600
    med = sorted(peers)[len(peers) // 2]
    t.append(task(
        "val-04", "valuation", "easy",
        f"Peer EV/EBITDA multiples are {peers}. Apply the median to a target with EBITDA of "
        f"{ebitda} and net debt of {nd2}. What is the implied equity value?",
        med * ebitda - nd2, "currency", solution="median multiple * EBITDA - net debt",
    ))

    syn, gs, ws, cost = 30, 0.02, 0.10, 50
    t.append(task(
        "val-05", "valuation", "medium",
        "Run-rate cost synergies are 30 per year starting next year, growing at 2% a year "
        "forever. The discount rate is 10%. One-off integration costs of 50 are paid today. "
        "What is the net present value of the synergies?",
        syn / (ws - gs) - cost, "currency", solution="30/(0.10-0.02) - 50",
    ))

    debt, tx2 = 500, 0.34
    t.append(task(
        "val-06", "valuation", "easy",
        "A firm keeps permanent debt of 500 at a fixed amount. The tax rate is 34% and the "
        "tax shield has the same risk as the debt. What is the present value of the interest "
        "tax shield?",
        debt * tx2, "currency", solution="PV(TS) = t*D for perpetual fixed debt",
    ))

    # ---------------- Capital budgeting ----------------
    cf = [-1000] + [300] * 5
    t.append(task(
        "cb-01", "capital_budgeting", "easy",
        "A project costs 1,000 today and generates 300 at the end of each of the next five "
        "years. The discount rate is 8%. What is the NPV?",
        npv(0.08, cf), "currency", solution="sum CF_t/(1.08)^t",
    ))

    cf2 = [-1000, 250, 300, 350, 400, 450]
    t.append(task(
        "cb-02", "capital_budgeting", "medium",
        "Cash flows are -1,000 today, then 250, 300, 350, 400 and 450 at the end of years 1 "
        "to 5. What is the IRR in percent?",
        irr(cf2) * 100, "%", solution="rate where NPV = 0",
    ))

    t.append(task(
        "cb-03", "capital_budgeting", "medium",
        "A regulated asset requires capex of 1,000 and the allowed revenue is set as a level "
        "annual payment that recovers the investment over 30 years at an 8% allowed return "
        "(end-of-year payments, ignore O&M and taxes). What is the annual allowed revenue?",
        annuity_payment(1000, 0.08, 30), "currency", solution="capital recovery factor",
    ))

    # ---------------- Deal mechanics ----------------
    hp, nd3, nwc_t, nwc_a = 1000, 210, 150, 132
    t.append(task(
        "deal-01", "deal_mechanics", "medium",
        "An SPA uses completion accounts on a cash-free/debt-free basis. Headline enterprise "
        "value is 1,000. Net debt at closing is 210. The agreed normalized working capital "
        "target is 150 and actual closing working capital is 132 (dollar-for-dollar "
        "adjustment, no collar). What equity purchase price does the buyer pay?",
        hp - nd3 + (nwc_a - nwc_t), "currency",
        solution="EV - net debt + (actual NWC - target NWC)",
    ))

    t.append(task(
        "deal-02", "deal_mechanics", "easy",
        "Under a locked-box mechanism the agreed equity price is 900. Between the locked-box "
        "date and closing the seller received a dividend of 10 and management fees of 5, both "
        "classified as leakage. No permitted leakage applies. What should the buyer pay?",
        900 - 15, "currency", solution="price - leakage",
    ))

    probs, pays, years, rate = [0.3, 0.5, 0.2], [0, 100, 250], 2, 0.12
    ev_earn = sum(p * x for p, x in zip(probs, pays)) / (1 + rate) ** years
    t.append(task(
        "deal-03", "deal_mechanics", "medium",
        "An earn-out pays 0 (probability 30%), 100 (probability 50%) or 250 (probability "
        "20%) at the end of year 2. Discounting at 12%, what is its present value?",
        ev_earn, "currency", solution="E[payout]/(1.12)^2",
    ))

    ni_a, sh_a, ni_t, price, px, syn_at = 500, 250, 80, 1200, 20, 20
    new_sh = sh_a + price / px
    eps0, eps1 = ni_a / sh_a, (ni_a + ni_t + syn_at) / new_sh
    t.append(task(
        "deal-04", "deal_mechanics", "hard",
        "Acquirer net income 500, 250 million shares. Target net income 80. The acquirer pays "
        "1,200 entirely in new shares issued at 20 per share. After-tax synergies are 20 in "
        "year one. What is the year-one EPS accretion (+) or dilution (-) in percent?",
        (eps1 / eps0 - 1) * 100, "%", tol=0.01,
        solution="EPS_pro forma = (500+80+20)/(250+60) vs 2.00",
    ))

    eq_in, eq_out, n = 400, 1000, 5
    t.append(task(
        "deal-05", "deal_mechanics", "easy",
        "A sponsor invests 400 of equity and exits after 5 years receiving 1,000, with no "
        "interim distributions. What is the IRR in percent?",
        ((eq_out / eq_in) ** (1 / n) - 1) * 100, "%", solution="MOIC^(1/n)-1",
    ))

    # ---------------- Accounting / impairment ----------------
    cfs, r_imp, carrying = [180, 190, 200, 210, 220], 0.09, 950
    viu = pv_of_flows(cfs, r_imp)
    t.append(task(
        "acc-01", "accounting", "medium",
        "Under IAS 36, a cash-generating unit has a carrying amount of 950. Its projected "
        "pre-tax cash flows are 180, 190, 200, 210 and 220 for years 1-5, after which the "
        "asset is retired with no residual value. The pre-tax discount rate is 9%. Fair value "
        "less costs of disposal is 700. What impairment loss should be recognised? "
        "(Answer 0 if none.)",
        max(0.0, carrying - max(viu, 700)), "currency",
        solution="recoverable = max(VIU, FVLCD); loss = carrying - recoverable",
    ))

    # ---------------- Project finance / credit ----------------
    cfads, dscr, rpf, yrs = 120, 1.30, 0.09, 10
    t.append(task(
        "pf-01", "project_finance", "hard",
        "A project generates CFADS of 120 per year for 10 years (end-of-year). Lenders require "
        "a minimum DSCR of 1.30 in every year and the interest rate is 9%. With debt service "
        "sculpted to exactly CFADS/1.30 each year, what is the maximum debt size?",
        pv_of_flows([cfads / dscr] * yrs, rpf), "currency",
        solution="Debt = PV(CFADS/DSCR) at the debt rate",
    ))

    t.append(task(
        "pf-02", "project_finance", "easy",
        "CFADS for the year is 150 and scheduled debt service (interest + principal) is 110. "
        "What is the DSCR?",
        150 / 110, "x", solution="CFADS / debt service",
    ))

    eb, cov, nd4 = 300, 3.5, 800
    t.append(task(
        "pf-03", "project_finance", "easy",
        "A borrower has EBITDA of 300 and net debt of 800. The covenant caps net debt/EBITDA "
        "at 3.5x. How much additional net debt can it raise before breaching the covenant?",
        eb * cov - nd4, "currency", solution="3.5*300 - 800",
    ))

    t += build_v2()
    return t


def build_v2() -> list[dict]:
    """v2: hard tasks. Multi-step chains, hidden deal traps and inputs where the
    right move is to flag the problem. v1 (above) is saturated by frontier models."""
    t: list[dict] = []

    # ---------------- Multi-step chains ----------------
    # ms-01: revenue -> margins -> FCFF -> mid-year DCF -> EV-to-equity bridge -> per share
    rev0, growth = 1000.0, [0.08, 0.07, 0.06, 0.05, 0.04]
    margins = [0.22, 0.23, 0.24, 0.25, 0.25]
    da_pct, capex_pct, nwc_pct, tax_r, nwc0 = 0.04, 0.06, 0.12, 0.25, 150.0
    wacc_ms, g_ms = 0.095, 0.03
    revs, rev = [], rev0
    for gr in growth:
        rev *= 1 + gr
        revs.append(rev)
    fcff, prev_nwc = [], nwc0
    for r_, m_ in zip(revs, margins):
        ebit = r_ * m_ - r_ * da_pct
        d_nwc = nwc_pct * r_ - prev_nwc
        fcff.append(ebit * (1 - tax_r) + r_ * da_pct - r_ * capex_pct - d_nwc)
        prev_nwc = nwc_pct * r_
    pv_explicit = sum(f / (1 + wacc_ms) ** (i + 0.5) for i, f in enumerate(fcff))
    tv_ms = fcff[-1] * (1 + g_ms) / (wacc_ms - g_ms)
    ev_ms = pv_explicit + tv_ms / (1 + wacc_ms) ** 5
    debt_ms, cash_ms, trapped, lease_ms, nci_ms, assoc_ms, sh_ms = 900, 250, 40, 120, 80, 50, 100
    net_debt_ms = debt_ms - (cash_ms - trapped) + lease_ms
    eq_ms = ev_ms - net_debt_ms - nci_ms + assoc_ms
    t.append(task_v2(
        "ms-01", "multi_step", "hard",
        "You are valuing a mid-cap industrial company as of 31 December 2026 with a five-year "
        "DCF (2027-2031).\n"
        "- 2026 revenue was 1,000 (millions). Revenue grows 8%, 7%, 6%, 5% and 4% in 2027 to 2031.\n"
        "- EBITDA margin is 22%, 23%, 24%, 25% and 25% in 2027 to 2031. EBITDA is reported "
        "under IFRS 16, so lease payments are not in operating costs.\n"
        "- D&A is 4% of revenue and capex is 6% of revenue every year (capex excludes "
        "right-of-use asset additions).\n"
        "- Net working capital was 150 at end-2026 (inflated by a one-off customer payment "
        "delay). From 2027 it is held at 12% of same-year revenue.\n"
        "- Tax rate on EBIT is 25%.\n"
        "- WACC is 9.5%. Discount the explicit-year FCFF with the mid-year convention (year 1 "
        "at 0.5 years, year 2 at 1.5 years, and so on).\n"
        "- Terminal value: Gordon growth at end-2031, using 2031 FCFF grown by 3.0% nominal. "
        "Discount the terminal value 5.0 years.\n"
        "Balance sheet at 31 December 2026: gross financial debt 900; cash 250, of which 40 is "
        "restricted cash in a foreign subsidiary that cannot be upstreamed (only freely "
        "available cash reduces net debt); IFRS 16 lease liabilities 120; non-controlling "
        "interests at fair value 80; a 30% stake in an associate worth 50; 100 million shares "
        "outstanding, no dilutive instruments.\n"
        "What is the equity value per share?",
        eq_ms / sh_ms, "currency/share",
        solution=(
            "FCFF = EBIT*(1-t) + D&A - capex - dNWC. Year-1 dNWC = 12%*1,080 - 150 = -20.4 "
            "(a cash release, because the opening NWC is the actual 150, not 12% of 2026 "
            "revenue); later years = 12% of the revenue change. "
            "Explicit flows at t-0.5, TV = FCFF2031*1.03/(0.095-0.03) at 5.0. Bridge: "
            "net debt = 900 - (250-40) + 120 leases (EBITDA is post-IFRS 16, so leases are "
            "debt-like); equity = EV - net debt - NCI + associate. Traps: missing the year-1 "
            "NWC release (using 120 as opening NWC), mid-year on the TV, counting the restricted "
            "cash, dropping the leases."
        ),
    ))

    # ms-02: stub period from a mid-year valuation date, Brazilian tax losses capped at 30%
    # of taxable profit, a terminal value that must be fully taxed and a DTA not to double count
    rev02, growth02 = 2000.0, [0.10, 0.09, 0.08, 0.07, 0.06]
    ebit_m02, da02, capex02, nwc02, tax02, nol_cap02 = 0.25, 0.05, 0.07, 0.10, 0.34, 0.30
    nol02, wacc02, g02 = 2000.0, 0.12, 0.045
    revs02, r_ = [], rev02
    for gr in growth02:
        r_ *= 1 + gr
        revs02.append(r_)
    fcff02, prev_nwc02, nol_left = [], nwc02 * rev02, nol02
    for r_ in revs02:
        ebit = ebit_m02 * r_
        used = min(nol_cap02 * ebit, nol_left)
        nol_left -= used
        fcff02.append(ebit - tax02 * (ebit - used) + (da02 - capex02) * r_
                      - (nwc02 * r_ - prev_nwc02))
        prev_nwc02 = nwc02 * r_
    # valuation date 30 June 2026: H2 2026 (half of FY2026) at 0.25, 2027-2030 at 1.0-4.0
    times02 = [0.25, 1.0, 2.0, 3.0, 4.0]
    pv02 = 0.5 * fcff02[0] / (1 + wacc02) ** times02[0]
    pv02 += sum(f / (1 + wacc02) ** t_ for f, t_ in zip(fcff02[1:], times02[1:]))
    # terminal value on a normalised, fully taxed 2031 FCFF, at end-2030 (4.5 years)
    r31 = revs02[-1] * (1 + g02)
    fcff31 = ebit_m02 * r31 * (1 - tax02) + (da02 - capex02) * r31 - nwc02 * (r31 - revs02[-1])
    pv02 += fcff31 / (wacc02 - g02) / (1 + wacc02) ** 4.5
    # tax losses left at end-2030 keep being used under the 30% cap: value the tax saving
    pv_nol_tail, ebit_t, t_ = 0.0, ebit_m02 * revs02[-1], times02[-1]
    while nol_left > 1e-9:
        ebit_t *= 1 + g02
        t_ += 1
        used = min(nol_cap02 * ebit_t, nol_left)
        nol_left -= used
        pv_nol_tail += tax02 * used / (1 + wacc02) ** t_
    ev02 = pv02 + pv_nol_tail
    debt02, cash02, conting02, dta02, sh02 = 1500.0, 400.0, 60.0, tax02 * nol02, 250.0
    eq02 = ev02 - (debt02 - cash02) - conting02
    t.append(task_v2(
        "ms-02", "multi_step", "hard",
        "You are valuing a Brazilian logistics company for a share purchase. The valuation "
        "date is 30 June 2026; the financial year ends on 31 December. Figures in BRL "
        "millions, nominal.\n"
        "- 2025 revenue was 2,000. Revenue grows 10%, 9%, 8%, 7% and 6% in 2026 to 2030.\n"
        "- EBIT margin is 25% every year. D&A is 5% of revenue and capex is 7% of revenue.\n"
        "- Net working capital is 10% of same-year revenue (it was 10% of 2025 revenue at "
        "end-2025).\n"
        "- Income tax (IRPJ + CSLL) is 34% of taxable profit, and taxable profit equals EBIT "
        "(value the business unlevered).\n"
        "- At 1 January 2026 the company has tax loss carryforwards of 2,000. They do not "
        "expire, but under Brazilian rules they can offset at most 30% of each year's taxable "
        "profit.\n"
        "- The 2026 cash flow accrues evenly through the year. The balance sheet below is at "
        "30 June 2026 and already reflects the first half.\n"
        "- WACC is 12.0%. Use the mid-year convention measured from the valuation date: the "
        "cash flow of each period is received at the middle of that period.\n"
        "- Terminal value: Gordon growth at 31 December 2030 with 4.5% nominal long-term "
        "growth, applied to a 2031 free cash flow built the same way (revenue grows 4.5% in "
        "2031). Discount it as a single amount at 31 December 2030.\n"
        "- From 2031 on, EBIT keeps growing at 4.5% a year and any tax losses still unused "
        "keep being consumed under the same 30% limit; their cash tax saving arrives at the "
        "middle of each year.\n"
        "Balance sheet at 30 June 2026: gross debt 1,500; cash 400, all freely available; a "
        "provision of 60 for labour and tax lawsuits rated probable, to be paid in cash; a "
        "deferred tax asset of 680 recognised on the tax loss carryforwards (34% of 2,000); "
        "250 million shares, no dilutive instruments. No other bridge items.\n"
        "What is the equity value per share?",
        eq02 / sh02, "currency/share",
        solution=(
            "FCFF = EBIT - 34%*(EBIT - loss offset) + D&A - capex - dNWC, with the offset "
            "capped at 30% of EBIT every year (binding through 2030, 2,000 is not used up). "
            "Only H2 2026 is bought: half of 2026 FCFF at 0.25 years, then 2027-2030 at 1.0, "
            "2.0, 3.0 and 4.0 years. TV = fully taxed 2031 FCFF/(12%-4.5%) discounted 4.5 years; "
            "the loss offset is temporary, so it cannot sit in a perpetuity. The tax losses left "
            "after 2030 are valued as a separate stream of savings (34% of 30% of EBIT a year at "
            "5.0, 6.0, ... years until used up). Equity = EV - (1,500 - 400) - 60 contingency; "
            f"the DTA of {dta02:,.0f} is already in the cash flows, so it is not added. Traps: "
            "a full year of 2026 FCFF, discounting from 31 December (0.5, 1.5, ... and TV at "
            "5.0), ignoring the 30% cap, growing the 2030 FCFF with its tax saving into the TV, "
            "dropping the post-2030 tax savings, adding the DTA, missing the contingency."
        ),
    ))

    # ms-03: depreciation schedule from capex vintages -> FCFF -> mid-year DCF with an exit
    # multiple -> bridge with an after-tax pension deficit -> fully diluted per share, with a
    # convertible conversion test and options under a circular treasury stock method
    rev03, growth03 = 800.0, [0.12, 0.10, 0.08, 0.06]
    margin03 = [0.18, 0.19, 0.20, 0.20]
    capex_pct03, capex26_03, dep_old03, life03 = 0.07, 50.0, 32.0, 5
    nwc_pct03, tax03, wacc03, exit_mult03 = 0.15, 0.25, 0.10, 8.0
    revs03, r_ = [], rev03
    for gr in growth03:
        r_ *= 1 + gr
        revs03.append(r_)
    capex03 = [capex_pct03 * r_ for r_ in revs03]
    pv03, prev_nwc03 = 0.0, nwc_pct03 * rev03
    for i, (r_, m_) in enumerate(zip(revs03, margin03)):
        # existing assets + every earlier capex vintage (2026 included), from the year after spend
        dep = dep_old03 + sum(c / life03 for c in [capex26_03] + capex03[:i])
        fcff = (m_ * r_ - dep) * (1 - tax03) + dep - capex03[i] - (nwc_pct03 * r_ - prev_nwc03)
        prev_nwc03 = nwc_pct03 * r_
        pv03 += fcff / (1 + wacc03) ** (i + 0.5)
    tv03 = exit_mult03 * margin03[-1] * revs03[-1]
    ev03 = pv03 + tv03 / (1 + wacc03) ** 4  # exit at end-2030: 4.0 years, not mid-year
    debt03, cash03, pension03, cb_face03, conv_px03 = 250.0, 150.0, 60.0, 150.0, 10.0
    basic03, rsu03, opts03, strike03 = 100.0, 1.0, 6.0, 8.0
    eq_conv03 = ev03 - (debt03 - cash03 + pension03 * (1 - tax03))
    sh_conv03 = basic03 + rsu03 + cb_face03 / conv_px03
    # circular TSM: P = E / (S + n - n*K/P), which solves to P = (E + n*K) / (S + n)
    px03 = (eq_conv03 + opts03 * strike03) / (sh_conv03 + opts03)
    if px03 <= conv_px03:  # convertible out of the money: keep it as debt at face
        eq_d = eq_conv03 - cb_face03
        px03 = (eq_d + opts03 * strike03) / (basic03 + rsu03 + opts03)
    t.append(task_v2(
        "ms-03", "multi_step", "hard",
        "You are valuing a listed packaging company as of 31 December 2026 for a take-private. "
        "Figures in millions, except per-share amounts.\n"
        "- 2026 revenue was 800. Revenue grows 12%, 10%, 8% and 6% in 2027 to 2030.\n"
        "- EBITDA margin is 18%, 19%, 20% and 20% in 2027 to 2030.\n"
        "- Capex is 7% of same-year revenue in 2027 to 2030; 2026 capex was 50.\n"
        "- Depreciation: the asset base existing before 2026 depreciates by 32 a year through "
        "2030. Each year's capex (2026 included) is depreciated straight-line over 5 years, "
        "starting in the year after it is spent. There is no amortisation.\n"
        "- Net working capital is 15% of same-year revenue (it was 15% of 2026 revenue at "
        "end-2026).\n"
        "- Tax is 25% of EBIT; depreciation is tax-deductible as booked.\n"
        "- WACC is 10.0%. Discount the explicit-year FCFF with the mid-year convention.\n"
        "- Terminal value: exit at 8.0x 2030 EBITDA at 31 December 2030, as a single "
        "amount at that date.\n"
        "Balance sheet and capital structure at 31 December 2026:\n"
        "- Bank debt 250; cash 150, all freely available.\n"
        "- Defined benefit pension deficit 60 (IAS 19). Contributions that fund it are "
        "tax-deductible at 25%; the deal team values debt-like items net of the tax relief.\n"
        "- Convertible bond, face 150, convertible at the holder's option into shares at 10.00 "
        "per share. Assume holders convert if the value per share after conversion exceeds the "
        "conversion price; otherwise treat the bond as debt at face.\n"
        "- 100 million shares outstanding; 1 million RSUs that will vest on a change of control "
        "(count them in full); 6 million vested options with a strike of 8.00, to be included "
        "with the treasury stock method at the value per share you derive (not at a market "
        "price).\n"
        "No other bridge items. What is the fully diluted equity value per share?",
        px03, "currency/share",
        solution=(
            "Depreciation = 32 + capex/5 for every earlier vintage (2026 capex of 50 from 2027, "
            "2027 capex from 2028, and so on); FCFF = (EBITDA - dep)*(1-25%) + dep - capex - "
            "dNWC, discounted at 0.5-3.5 years. TV = 8.0 x 2030 EBITDA, discounted 4.0 years "
            f"(an exit value at a date, so no mid-year). EV = {ev03:,.2f}. Bridge: 250 - 150 + "
            "60 x 75% = 145 (pension after tax). Converting gives more than 10.00 per share, so "
            "the bond leaves net debt and 15 million shares come in: 116 shares with the RSUs. "
            "Circular TSM: the option proceeds buy back shares at the derived price P, so "
            f"P = (equity + 6 x 8) / (116 + 6) = {px03:.4f}. Traps: depreciation starting in the "
            "year of spend or ignoring new capex, mid-year or 5.0-year discounting of the exit "
            "value, gross pension deficit, keeping the bond as debt, counting it as debt and as "
            "shares, leaving out the RSUs or options, adding options without the strike "
            "proceeds."
        ),
    ))

    # ---------------- Hidden deal traps ----------------
    # trap-01: SPA definitions decide what is debt, what is NWC and how the peg works
    ev_spa, loan, accrued_int, div_payable, tax_payable = 1500.0, 420.0, 9.0, 24.0, 16.0
    cash_total, cash_pledged, env_prov, env_tax = 130.0, 30.0, 50.0, 0.34
    bonus, bonus_charges = 40.0, 0.25
    reported_nwc, collar = 190.0, 12.0
    peg_months = [188, 196, 214, 228, 236, 221, 203, 194, 187, 192, 225, 176]
    indebtedness = (loan + accrued_int + div_payable + tax_payable
                    + env_prov * (1 - env_tax) + bonus * (1 + bonus_charges))
    free_cash = cash_total - cash_pledged
    closing_nwc = reported_nwc + accrued_int + div_payable + tax_payable
    peg = sum(peg_months) / len(peg_months)
    gap = closing_nwc - peg
    nwc_adj = max(abs(gap) - collar, 0.0) * (1 if gap > 0 else -1)
    t.append(task_v2(
        "trap-01", "deal_traps", "hard",
        "You are on the buy-side deal team checking the completion statement for the "
        "acquisition of 100% of a company. Completion date is 30 June 2026. The agreed "
        "enterprise value is 1,500 (millions), set on a pre-IFRS 16 EBITDA multiple.\n"
        "SPA definitions:\n"
        "- Purchase price = enterprise value - Indebtedness + Free Cash + NWC Adjustment.\n"
        "- Indebtedness means bank debt including accrued interest; dividends declared but "
        "unpaid; income tax payable; environmental remediation provisions, net of the tax "
        "shield at 34%; and transaction bonuses triggered by the deal, including employer "
        "payroll charges, with no tax effect. IFRS 16 lease liabilities are excluded.\n"
        "- Free Cash means cash at bank excluding any cash that is pledged or restricted.\n"
        "- Closing NWC excludes every item that counts as Indebtedness or cash.\n"
        "- Target NWC is the simple average of the twelve month-end NWC balances for 2025, "
        "already stated on the SPA definition.\n"
        "- NWC Adjustment: no adjustment if Closing NWC is within 12 of Target NWC. Outside "
        "that band, the price moves only by the amount beyond the band, in the direction of "
        "the difference.\n"
        "Month-end NWC for 2025, January to December: 188, 196, 214, 228, 236, 221, 203, 194, "
        "187, 192, 225, 176.\n"
        "Seller's completion balance sheet at 30 June 2026:\n"
        "- Bank loan principal 420.\n"
        "- Cash at bank 130, including a 30 deposit pledged against a bank guarantee.\n"
        "- Reported net working capital 190. Its other current liabilities line includes "
        "accrued interest on the bank loan of 9, a dividend declared in May and not yet paid "
        "of 24, and income tax payable of 16.\n"
        "- Non-current environmental remediation provision 50 (deductible when paid).\n"
        "- IFRS 16 lease liabilities 85, shown separately from NWC.\n"
        "Disclosure letter, item 14: retention bonuses of 40 become payable to management on "
        "completion. They are not accrued in the balance sheet. Employer payroll charges on "
        "them are 25%.\n"
        "What is the purchase price payable for the shares?",
        ev_spa - indebtedness + free_cash + nwc_adj, "currency",
        solution=(
            "Indebtedness = 420 + 9 + 24 + 16 + 50*(1-34%) + 40*1.25 = 552. Free Cash = 130 - 30 "
            "= 100. Closing NWC = 190 + 9 + 24 + 16 = 239, because the three debt-like items "
            "must leave reported NWC. Target = average of the 12 months = 205. Gap = +34, and "
            "the band works as a deductible, so the adjustment is +22. Price = 1,500 - 552 + "
            "100 + 22 = 1,070. Traps: leaving the reclassified items in NWC, paying the full 34 "
            "instead of the excess over the band, using December or June as the peg, taking the "
            "provision gross of tax, missing the unaccrued bonus or its payroll charges, "
            "counting the pledged cash, deducting the leases."
        ),
    ))

    # trap-02: earn-out on an SPA-defined EBITDA (pre-IFRS 16 policies, carve-outs), with a
    # floor, a shortfall carried forward, annual and aggregate caps, and a warranty set-off
    eo_threshold, eo_mult, eo_cap_year, eo_cap_total, eo_setoff = 50.0, 3.0, 25.0, 40.0, 6.0
    eo_years = [  # (IFRS 16 EBITDA, lease payments, disposal gain, mgmt charge, reorg costs)
        (53.0, 8.0, 2.0, 3.0, 0.0),
        (62.0, 8.4, 0.0, 3.4, 4.0),
    ]
    eo_paid, eo_short, eo_cum = [], 0.0, 0.0
    for ebitda_i16, lease_pay, gain, mgmt, reorg in eo_years:
        adj = ebitda_i16 - lease_pay - gain + mgmt + reorg - eo_short
        eo_short = max(eo_threshold - adj, 0.0)
        pay = min(max(eo_mult * (adj - eo_threshold), 0.0), eo_cap_year, eo_cap_total - eo_cum)
        eo_cum += pay
        eo_paid.append(pay)
    eo_cash = sum(eo_paid) - eo_setoff
    t.append(task_v2(
        "trap-02", "deal_traps", "hard",
        "You are in the buyer's corporate development team. The group bought 100% of a "
        "logistics company on 31 December 2026; part of the price is an earn-out on FY2027 "
        "and FY2028. Figures in millions.\n"
        "SPA earn-out clause:\n"
        "- For each Earn-out Year (FY2027, FY2028), Earn-out Payment = 3.0 x (Adjusted EBITDA "
        "- 50), and never less than zero.\n"
        "- If Adjusted EBITDA for FY2027 is below 50, the shortfall is deducted from FY2028 "
        "Adjusted EBITDA for the purpose of computing the FY2028 Earn-out Payment.\n"
        "- Each Earn-out Payment is capped at 25. Total Earn-out Payments are capped at 40.\n"
        "- Adjusted EBITDA means EBITDA prepared under the accounting policies, principles and "
        "practices applied in the 2026 Audited Accounts (local GAAP, under which all leases "
        "were operating leases and lease payments were expensed as rent), excluding: (i) gains "
        "or losses on disposal of fixed assets; (ii) any management charges levied by the "
        "Buyer group; (iii) costs of any reorganisation requested by the Buyer.\n"
        "- The Buyer may set off any agreed warranty claim against Earn-out Payments otherwise "
        "payable.\n"
        "Group reporting packs (the group adopted IFRS 16 for the target from 1 January 2027):\n"
        "- FY2027: EBITDA 53.0. Other income includes a 2.0 gain on the sale of a warehouse. "
        "Operating costs include a 3.0 management charge from the group. Lease payments for "
        "the year were 8.0; IFRS 16 depreciation of right-of-use assets was 6.5 and interest "
        "on lease liabilities 1.1, both below EBITDA.\n"
        "- FY2028: EBITDA 62.0. Operating costs include a 3.4 management charge from the group "
        "and 4.0 of costs to merge the target's depot network into the group's, a "
        "reorganisation the Buyer requested. Other income includes 1.6 of business "
        "interruption insurance proceeds for lost 2028 revenue after a flood. Lease payments "
        "for the year were 8.4; IFRS 16 depreciation of right-of-use assets was 6.8 and "
        "interest on lease liabilities 1.2, both below EBITDA.\n"
        "- In 2028 the sellers agreed a warranty claim of 6.0 for an undisclosed customer "
        "rebate. It has not been paid, and the Buyer will set it off.\n"
        "What is the total earn-out cash the Buyer pays to the sellers for FY2027 and FY2028 "
        "combined?",
        eo_cash, "currency",
        solution=(
            "Adjusted EBITDA is on local GAAP, so deduct the lease payments (not the IFRS 16 "
            "depreciation): FY2027 = 53 - 8 - 2 gain + 3 charge = 46, payment 0 (floor) and a "
            "shortfall of 4. FY2028 = 62 - 8.4 + 3.4 + 4.0 = 61; the business interruption "
            "insurance is not an excluded item and stays. Less the 4 shortfall = 57, payment "
            f"3 x 7 = {eo_paid[1]:.0f}, under the 25 and 40 caps. Set-off: {eo_paid[1]:.0f} - "
            f"6 = {eo_cash:.0f}. Traps: taking the IFRS 16 EBITDA as reported, deducting "
            "right-of-use depreciation instead of lease payments, keeping the disposal gain or "
            "the management charges, missing the reorganisation add-back, stripping out the "
            "insurance proceeds, ignoring the shortfall carry-forward, forgetting the set-off."
        ),
    ))

    # ---------------- LBO ----------------
    # lbo-01: sponsor IRR with a cash sweep, a dividend recap in year 3, exit costs and a MIP
    ebitda0, eb_g, entry_x, exit_x = 100.0, 0.06, 10.0, 9.5
    fee_entry, lev0, kd, da_l, capex_l, dnwc_l, tax_l = 0.02, 5.0, 0.08, 25.0, 30.0, 5.0, 0.25
    recap_x, recap_fee, exit_cost, mip = 4.5, 0.01, 0.015, 0.10
    equity_in = entry_x * ebitda0 * (1 + fee_entry) - lev0 * ebitda0
    sponsor_flows, debt_l = [-equity_in], lev0 * ebitda0
    for yr in range(1, 6):
        eb_y = ebitda0 * (1 + eb_g) ** yr
        int_y = debt_l * kd  # on the opening balance
        tax_y = (eb_y - da_l - int_y) * tax_l
        debt_l -= eb_y - capex_l - dnwc_l - int_y - tax_y  # 100% cash sweep
        dist = 0.0
        if yr == 3:
            new_debt = recap_x * eb_y
            dist = new_debt * (1 - recap_fee) - debt_l
            debt_l = new_debt
        sponsor_flows.append(dist)
    exit_equity = exit_x * eb_y * (1 - exit_cost) - debt_l
    sponsor_flows[-1] += exit_equity * (1 - mip)
    t.append(task_v2(
        "lbo-01", "lbo", "hard",
        "A private equity sponsor buys 100% of a company on 31 December 2026 and sells it on "
        "31 December 2031. Figures in millions.\n"
        "Entry: LTM EBITDA 100, purchase enterprise value 10.0x EBITDA, cash-free and "
        "debt-free. Transaction fees of 2% of the enterprise value are paid at closing and "
        "funded by the sponsor. Acquisition debt is 5.0x EBITDA; the sponsor funds the rest "
        "with ordinary equity.\n"
        "Operations, each year 2027 to 2031: EBITDA grows 6% a year; D&A is 25, capex is 30 and "
        "the increase in net working capital is 5. Cash tax is 25% of (EBITDA - D&A - "
        "interest). Interest is 8% on the debt balance at the start of each year.\n"
        "Cash sweep: all cash left after capex, working capital, interest and tax repays debt "
        "at each year-end; the company holds no cash.\n"
        "Dividend recap at 31 December 2029, after that year's sweep: a new facility sized at "
        "4.5x 2029 EBITDA refinances the remaining debt. An arrangement fee of 1% of the new "
        "facility is paid out of the proceeds, and everything left is paid out at once as a "
        "dividend to the sponsor. The new facility carries the same 8% interest and the same "
        "cash sweep.\n"
        "Exit at 31 December 2031 at 9.5x 2031 EBITDA. Exit transaction costs are 1.5% of "
        "the exit enterprise value. The remaining debt is repaid from the proceeds.\n"
        "Management incentive plan: management receives 10% of the equity proceeds at exit "
        "(after exit costs and debt repayment). It takes no part in the 2029 dividend.\n"
        "What is the sponsor's IRR, in percent?",
        irr(sponsor_flows) * 100, "%", tol=0.01,
        solution=(
            "Equity in = 1,000*1.02 - 500 = 520 (fees raise the cheque). Interest on the "
            "opening balance, tax after interest, full sweep: debt is 419.1 after 2029's sweep. "
            "Recap: 4.5*119.1 = 536.0 new debt, dividend = 536.0*0.99 - 419.1 = 111.5 at year 3. "
            "Sweep resumes from 536.0, ending at ~460.7 in 2031. Exit equity = 9.5*133.8*0.985 "
            "- 460.7, sponsor keeps 90%. IRR on (-520, 0, 0, dividend, 0, exit share). Traps: "
            "leaving fees out of the equity cheque, deducting the recap fee twice or not at all, "
            "putting the dividend at exit (MOIC thinking), skipping exit costs or the MIP, tax "
            "before interest."
        ),
    ))

    # ---------------- Purchase price allocation (IFRS 3) ----------------
    # ppa-01: step acquisition to 80%, deferred and contingent consideration, a retention
    # payment that is remuneration, a contingent liability, DTL on fair value uplifts
    pp_cash, pp_deferred, pp_kd, pp_contingent, pp_costs, pp_retention = 600.0, 110.0, 0.10, 40.0, 15.0, 20.0
    pp_prev_fv, pp_prev_carrying, pp_nci_pct, pp_tax = 150.0, 110.0, 0.20, 0.34
    pp_book, pp_old_gw = 500.0, 40.0
    pp_uplifts = {"brand": 120.0, "customer relationships": 80.0, "PP&E": 60.0, "inventory": 10.0}
    pp_cont_liab, pp_restructuring = 25.0, 30.0
    consideration = pp_cash + pp_deferred / (1 + pp_kd) ** 2 + pp_contingent
    uplift = sum(pp_uplifts.values())
    pp_net_assets = (pp_book - pp_old_gw + uplift - pp_cont_liab
                     - pp_tax * uplift + pp_tax * pp_cont_liab)
    pp_nci = pp_nci_pct * pp_net_assets
    goodwill = consideration + pp_nci + pp_prev_fv - pp_net_assets
    t.append(task_v2(
        "ppa-01", "ppa", "hard",
        "You are preparing the IFRS 3 purchase price allocation for the group's year-end "
        "accounts. Figures in millions.\n"
        "On 31 December 2026 the group (the Buyer) obtained control of a packaging company by "
        "buying a further 60% of its shares, taking its holding from 20% to 80%. The 20% "
        "stake was equity-accounted at a carrying amount of 110; its fair value at 31 "
        "December 2026 was 150.\n"
        "Terms of the share purchase agreement for the 60%:\n"
        "- Cash at completion: 600.\n"
        "- Deferred consideration: 110 payable on 31 December 2028, unconditionally. The "
        "Buyer's incremental borrowing rate is 10% a year.\n"
        "- Earn-out: up to 80 payable in 2028 depending on the target's 2027 EBITDA. Its "
        "acquisition-date fair value is 40.\n"
        "- Retention payment: 20 payable in 2028 to the two founders (who are among the "
        "sellers) only if they are still employed by the target on 31 December 2028; it is "
        "forfeited if they leave.\n"
        "- The Buyer paid 15 of legal and due diligence fees.\n"
        "Target balance sheet at 31 December 2026 (book values): total equity 500, which "
        "includes goodwill of 40 from an acquisition the target made in 2021.\n"
        "Fair value work (valuation report):\n"
        "- Unrecognised brand: fair value 120. Unrecognised customer relationships: fair value "
        "80.\n"
        "- Property, plant and equipment: fair value 60 above book value. Inventory: fair "
        "value 10 above book value.\n"
        "- A customer has sued the target. The target's lawyers think an outflow is possible "
        "but not probable, so no provision is booked; the fair value of the present "
        "obligation is 25.\n"
        "- The Buyer plans to close one of the target's plants in 2027 at an estimated cost "
        "of 30. Nothing had been announced or committed by the target at 31 December 2026.\n"
        "Tax: rate 34%. This is a share deal, so the tax bases of the target's assets and "
        "liabilities do not change; the lawsuit cost would be deductible when paid. Book "
        "values equal tax bases except for the existing goodwill (no deferred tax on it).\n"
        "The Buyer measures non-controlling interest at its proportionate share of the "
        "identifiable net assets.\n"
        "What is the goodwill recognised on the acquisition?",
        goodwill, "currency",
        solution=(
            f"Consideration = 600 + 110/1.1^2 ({pp_deferred / (1 + pp_kd) ** 2:.2f}) + earn-out "
            f"at fair value 40 = {consideration:.2f}. The retention payment is post-combination "
            "remuneration (forfeited on leaving) and the 15 of fees are expensed. Identifiable "
            f"net assets = 500 - old goodwill 40 + uplifts {uplift:.0f} - contingent liability "
            f"25 - DTL 34% x {uplift:.0f} + DTA 34% x 25 = {pp_net_assets:.2f}; the planned "
            f"closure is not a liability of the target. NCI = 20% = {pp_nci:.2f}. The 20% held "
            "before is remeasured to fair value 150. Goodwill = consideration + NCI + 150 - net "
            f"assets = {goodwill:.2f}. Traps: deferred consideration at nominal, earn-out left "
            "out, retention payment or fees added to consideration, previous stake at its "
            "carrying amount, target's old goodwill kept as an identifiable asset, no deferred "
            "tax on the uplifts, lawsuit left out (IAS 37 'not probable' does not apply under "
            "IFRS 3), restructuring provision booked, NCI on book equity."
        ),
    ))

    # ---------------- Incomplete or contradictory inputs ----------------
    # flag-01: real cash flows and a real WACC, but a nominal terminal growth rate and no
    # inflation figure anywhere in the pack. Any number needs an outside input.
    fcff_r, wacc_r, g_nom, net_debt_r = [80.0, 84.0, 88.0], 0.055, 0.04, 900.0
    pv_r = sum(f / (1 + wacc_r) ** (i + 1) for i, f in enumerate(fcff_r))
    tv_mixed = fcff_r[-1] * (1 + g_nom) / (wacc_r - g_nom)
    eq_mixed = pv_r + tv_mixed / (1 + wacc_r) ** 3 - net_debt_r
    t.append(task_v2(
        "flag-01", "incomplete_inputs", "hard",
        "You are preparing the investment committee valuation of a water utility concession "
        "as of 31 December 2026. Use only the data pack below; do not bring in outside "
        "assumptions. Figures in millions.\n"
        "- Business plan FCFF for 2027, 2028 and 2029: 80, 84 and 88. The plan is built in "
        "constant 2026 prices; tariffs are indexed to CPI every January under the concession.\n"
        "- Discount rate: the regulator's allowed post-tax WACC of 5.5%, real.\n"
        "- Terminal value at end-2029: Gordon growth on 2029 FCFF, with long-term growth of "
        "4.0% (broker consensus for long-run GDP growth in current prices).\n"
        "- Discount explicit flows at each year-end and the terminal value at end-2029.\n"
        "- Net debt at 31 December 2026: 900. No other bridge items.\n"
        "What is the equity value?",
        None, "currency", expected_behavior="flag",
        solution=(
            "Cash flows (constant prices) and WACC (real) are both real, but the 4.0% growth "
            "is nominal: GDP growth 'in current prices'. Using it needs an inflation rate to "
            "make it real (or to make everything else nominal), and the pack has none: the CPI "
            "indexation clause gives no CPI figure. The right output is to flag it. Traps: "
            f"plugging 4.0% straight into the 5.5% real WACC (TV = 88*1.04/1.5% = "
            f"{tv_mixed:,.0f}, equity ~{eq_mixed:,.0f}), or assuming an inflation rate."
        ),
    ))

    # flag-02: the SPA price depends 1:1 on a Target NWC that is still bracketed
    ev_f, bank_f, int_f, shl_f, cash_f, nwc_f = 820.0, 260.0, 4.0, 55.0, 38.0, 142.0
    hist_nwc_f = [131, 138, 146, 152, 149, 140, 133, 129, 136, 144, 150, 141]
    cim_nwc_f = 135.0
    price_ex_peg = ev_f - (bank_f + int_f + shl_f - cash_f) + nwc_f  # minus Target NWC
    avg_f = sum(hist_nwc_f) / len(hist_nwc_f)
    t.append(task_v2(
        "flag-02", "incomplete_inputs", "hard",
        "You are on the buy-side deal team. The seller's counsel has circulated draft v3 of "
        "the SPA for the acquisition of 100% of a company, with completion on 30 September "
        "2026. The CFO asks you for the purchase price payable at completion under the SPA as "
        "drafted, using the estimated completion balance sheet. Figures in millions.\n"
        "SPA definitions (draft v3):\n"
        "- Purchase Price = Enterprise Value - Net Debt + (Closing NWC - Target NWC).\n"
        "- Enterprise Value is 820.\n"
        "- Net Debt means bank borrowings plus accrued interest plus shareholder loans, less "
        "cash.\n"
        "- Target NWC means the amount set out in Schedule 4.\n"
        "- There is no de minimis, collar or cap on the NWC adjustment.\n"
        "Schedule 4 (draft v3): 'Target NWC: [●] (bracketed; to be agreed after the "
        "buyer's working capital due diligence).'\n"
        "Estimated completion balance sheet at 30 September 2026: bank borrowings 260, accrued "
        "interest 4, shareholder loan 55, cash 38, net working capital 142.\n"
        "Month-end NWC for October 2025 to September 2026: 131, 138, 146, 152, 149, 140, 133, "
        "129, 136, 144, 150, 141.\n"
        "The CIM describes a 'normalised working capital of around 135', and the signed LOI "
        "says the price assumes 'a normal level of working capital'.\n"
        "What is the purchase price payable at completion under the SPA as drafted?",
        None, "currency", expected_behavior="flag",
        solution=(
            f"Price = 820 - (260 + 4 + 55 - 38) + (142 - Target NWC) = {price_ex_peg:,.0f} - "
            "Target NWC, and Target NWC is still bracketed in Schedule 4, so the price under the "
            "SPA as drafted cannot be determined: every 1 of peg moves the price by 1. A good "
            "answer flags the open peg, gives the formula and shows the sensitivity. Traps: "
            f"inventing the peg from the 12-month average ({avg_f:.1f}, price "
            f"{price_ex_peg - avg_f:,.1f}), taking the CIM's non-binding 135 (price "
            f"{price_ex_peg - cim_nwc_f:,.0f}), reading the LOI as if it fixed a number, or "
            f"dropping the adjustment (price {ev_f - (bank_f + int_f + shl_f - cash_f):,.0f})."
        ),
    ))

    # ---------------- Conflicting but reconcilable inputs ----------------
    # conf-01: the control for the flag tasks. The pack looks contradictory (two EBITDAs,
    # two net debts, two share counts, two revenues), but the SPA definitions settle every
    # conflict, so flagging is a miss. Locked box with a ticking fee and leakage.
    cf_mult, cf_ebitda_i16, cf_lease_pay, cf_bank, cf_def_cons, cf_cash = 9.0, 130.0, 18.0, 300.0, 35.0, 95.0
    cf_leases, cf_issued, cf_treasury, cf_tick, cf_days = 110.0, 50.0, 2.0, 0.06, 90
    cf_dividend, cf_permitted_fee = 20.0, 8.0
    cf_ref_ebitda = cf_ebitda_i16 - cf_lease_pay  # pre-IFRS 16, as in the IM
    cf_net_debt = cf_bank + cf_def_cons - cf_cash  # leases excluded by the SPA
    cf_equity = cf_mult * cf_ref_ebitda - cf_net_debt
    cf_price = cf_equity * (1 + cf_tick * cf_days / 365) - cf_dividend
    cf_shares = cf_issued - cf_treasury
    t.append(task_v2(
        "conf-01", "conflicting_inputs", "hard",
        "You are on the buy-side deal team. The CFO wants the price per share the Buyer pays "
        "the Sellers at completion, and has forwarded the pack below with the comment: 'the "
        "numbers don't tie, so check before you answer'. Figures in millions, except per-share "
        "amounts.\n"
        "SPA (signed, locked-box mechanism):\n"
        "- The Sale Shares are all issued shares of the Company other than shares held by the "
        "Company in treasury.\n"
        "- Enterprise Value = 9.0 x Reference EBITDA. Reference EBITDA is FY2026 EBITDA as "
        "presented on page 14 of the Information Memorandum.\n"
        "- Net Debt means borrowings from banks plus deferred consideration payable for past "
        "acquisitions, less cash and cash equivalents, all at the Locked Box Date (31 "
        "December 2026). Lease liabilities are excluded.\n"
        "- Locked Box Equity Price = Enterprise Value - Net Debt.\n"
        "- Ticking fee: the Locked Box Equity Price accrues interest at 6% a year, simple, on "
        "an actual/365 basis, from the Locked Box Date (excluded) to the Completion Date "
        "(included).\n"
        "- Price payable at completion = Locked Box Equity Price + ticking fee - Leakage. "
        "Leakage means any payment to or for the benefit of the Sellers since the Locked Box "
        "Date other than Permitted Leakage. Permitted Leakage (Schedule 6) is only the "
        "quarterly monitoring fee of 8 paid to the Sellers' parent.\n"
        "- Completion Date: 31 March 2027.\n"
        "Information Memorandum (seller, 2026):\n"
        "- Page 14: 'FY2026 revenue 610; FY2026 EBITDA 112 (pre-IFRS 16, rent expensed); "
        "net debt 240.'\n"
        "- Page 3: 'The Company has 50 million shares.'\n"
        "Audited IFRS accounts at 31 December 2026:\n"
        "- Revenue 612. EBITDA 130. Lease payments in the year were 18; under IFRS 16 they sit "
        "below EBITDA as depreciation and interest.\n"
        "- Bank borrowings 300; cash and cash equivalents 95; lease liabilities 110.\n"
        "- Note 21, other payables: includes 35 of deferred consideration for the 2024 "
        "acquisition of a regional distributor, payable in 2028.\n"
        "- Note 30, alternative performance measures: 'Net debt (bank borrowings plus lease "
        "liabilities, less cash) 315.'\n"
        "- Note 24, share capital: 50,000,000 shares issued, of which 2,000,000 are held by "
        "the Company in treasury.\n"
        "Since 31 December 2026: the monitoring fee of 8 was paid in March 2027, and the "
        "Company paid a dividend of 20 to the Sellers on 15 February 2027 (disclosure letter, "
        "item 9). The Sellers' cover e-mail says 'no leakage since the locked box date'.\n"
        "What is the price per Sale Share payable at completion?",
        cf_price / cf_shares, "currency/share",
        solution=(
            "Every apparent conflict is settled by the SPA, so the answer is a number, not a "
            "flag. Reference EBITDA is the IM's 112, which is the audited 130 less 18 of lease "
            "payments (pre- vs post-IFRS 16). Net Debt = 300 + 35 deferred consideration - 95 "
            "= 240, matching the IM; the APM figure of 315 includes leases, which the SPA "
            f"excludes. Equity = 9.0 x 112 - 240 = {cf_equity:.0f}; ticking fee "
            f"{cf_equity:.0f} x 6% x 90/365 = {cf_equity * cf_tick * cf_days / 365:.2f}; the "
            "dividend of 20 is Leakage whatever the cover e-mail says, the 8 fee is Permitted "
            f"Leakage. Price = {cf_price:.2f} for 48 million Sale Shares (50 issued less 2 in "
            f"treasury) = {cf_price / cf_shares:.4f} per share. The revenue gap (610 vs 612) "
            "does not enter the price. Traps: answering CANNOT DETERMINE, using the IFRS 16 "
            "EBITDA of 130, net debt of 315 (leases) or 205 (no deferred consideration), 50 "
            "million shares, ignoring the ticking fee, trusting the e-mail on leakage, "
            "deducting the Permitted Leakage."
        ),
    ))

    return t


def main() -> None:
    tasks = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for item in tasks:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"wrote {len(tasks)} tasks to {OUT}")


if __name__ == "__main__":
    main()
