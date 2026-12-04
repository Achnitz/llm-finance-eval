from llm_finance_eval.build_tasks import build, build_v2
from llm_finance_eval.grading import grade


def test_task_schema_and_unique_ids():
    tasks = build()
    ids = [t["id"] for t in tasks]
    assert len(ids) == len(set(ids))
    for t in tasks:
        assert {"id", "category", "difficulty", "prompt", "answer", "unit",
                "rel_tolerance", "solution", "expected_behavior"} <= set(t)
        assert "FINAL ANSWER" in t["prompt"]
        assert (t["answer"] is None) == (t["expected_behavior"] == "flag")


def test_refusal_option_only_in_v2_prompts():
    v2_ids = {t["id"] for t in build_v2()}
    for t in build():
        # v1 prompts stay exactly as scored; every v2 prompt offers the refusal line,
        # so a flag task cannot be spotted from its instruction alone.
        assert ("CANNOT DETERMINE" in t["prompt"]) == (t["id"] in v2_ids)


def test_v2_tasks_are_hard_and_explained():
    for t in build_v2():
        assert t["difficulty"] == "hard"
        assert len(t["solution"]) > 80  # must say where the trap is


def _ms01_reference() -> float:
    """Independent recomputation of ms-01, written year by year."""
    revs = [1080.0]
    for g in (0.07, 0.06, 0.05, 0.04):
        revs.append(revs[-1] * (1 + g))
    margins = (0.22, 0.23, 0.24, 0.25, 0.25)
    nwc_prev, pv = 150.0, 0.0
    for year, (r, m) in enumerate(zip(revs, margins), start=1):
        nopat = (m - 0.04) * r * 0.75
        fcff = nopat + 0.04 * r - 0.06 * r - (0.12 * r - nwc_prev)
        nwc_prev = 0.12 * r
        pv += fcff / 1.095 ** (year - 0.5)
    pv += fcff * 1.03 / (0.095 - 0.03) / 1.095 ** 5
    net_debt = 900 - 210 + 120
    return (pv - net_debt - 80 + 50) / 100


def test_ms01_answer_and_traps():
    t = next(x for x in build_v2() if x["id"] == "ms-01")
    ref = _ms01_reference()
    assert abs(t["answer"] - ref) < 1e-4
    assert grade(t, f"FINAL ANSWER: {ref:.2f}")["correct"]
    # Each classic slip must land outside the tolerance.
    for wrong in (15.36, 16.48, 16.05, 16.85, 15.37):
        assert not grade(t, f"FINAL ANSWER: {wrong}")["correct"]


def _ms02_per_share(stub=True, cap=0.30, saving_in_tv=False, tail=True, add_dta=False,
                    contingency=60.0, full_2026=False) -> float:
    """Independent recomputation of ms-02; arguments reproduce each classic slip."""
    revs = [2200.0]
    for g in (0.09, 0.08, 0.07, 0.06):
        revs.append(revs[-1] * (1 + g))
    losses, nwc_prev, flows = 2000.0, 200.0, []
    for r in revs:
        offset = min(cap * 0.25 * r, losses)
        losses -= offset
        flows.append(0.25 * r - 0.34 * (0.25 * r - offset) - 0.02 * r - (0.10 * r - nwc_prev))
        nwc_prev = 0.10 * r
    times = (0.25, 1.0, 2.0, 3.0, 4.0) if stub else (0.5, 1.5, 2.5, 3.5, 4.5)
    first = flows[0] if full_2026 else flows[0] / 2
    ev = sum(f / 1.12 ** t for f, t in zip([first] + flows[1:], times))
    r31 = revs[-1] * 1.045
    fcff31 = flows[-1] * 1.045 if saving_in_tv else (
        0.25 * r31 * 0.66 - 0.02 * r31 - 0.10 * (r31 - revs[-1]))
    ev += fcff31 / 0.075 / 1.12 ** (times[-1] + 0.5)
    ebit, t = 0.25 * revs[-1], times[-1]
    while tail and not saving_in_tv and losses > 1e-9:
        ebit *= 1.045
        t += 1
        offset = min(cap * ebit, losses)
        losses -= offset
        ev += 0.34 * offset / 1.12 ** t
    return (ev - 1100 - contingency + (680 if add_dta else 0)) / 250


def test_ms02_answer_and_traps():
    t = next(x for x in build_v2() if x["id"] == "ms-02")
    assert t["category"] == "multi_step"
    ref = _ms02_per_share()
    assert abs(t["answer"] - ref) < 1e-4
    assert 15.7 < t["answer"] < 15.9
    assert grade(t, f"FINAL ANSWER: {ref:.2f}")["correct"]
    slips = {
        "full year of 2026 FCFF": _ms02_per_share(full_2026=True),
        "discounted from 31 December": _ms02_per_share(stub=False),
        "30% cap ignored": _ms02_per_share(cap=1.0),
        "loss offset carried into the TV": _ms02_per_share(saving_in_tv=True),
        "post-2030 tax savings dropped": _ms02_per_share(tail=False),
        "DTA added in the bridge": _ms02_per_share(add_dta=True),
        "contingency missed": _ms02_per_share(contingency=0.0),
    }
    for name, wrong in slips.items():
        assert not grade(t, f"FINAL ANSWER: {wrong:.2f}")["correct"], name


def _trap01_price(debt_items=None, cash=100.0, nwc=239.0, peg=205.0, band=12.0) -> float:
    """Independent recomputation of trap-01; arguments reproduce each classic slip."""
    debt = sum(debt_items if debt_items is not None else (420, 9, 24, 16, 33, 50))
    gap = nwc - peg
    adj = 0.0 if abs(gap) <= band else gap - band if gap > 0 else gap + band
    return 1500 - debt + cash + adj


def test_trap01_answer_and_traps():
    t = next(x for x in build_v2() if x["id"] == "trap-01")
    assert t["category"] == "deal_traps"
    assert abs(t["answer"] - _trap01_price()) < 1e-6
    assert abs(t["answer"] - 1070) < 1e-6
    assert grade(t, "FINAL ANSWER: 1070")["correct"]
    slips = {
        "debt-like items left in NWC": _trap01_price(nwc=190.0),
        "band treated as a tipping basket": _trap01_price(band=0.0),
        "December used as the peg": _trap01_price(peg=176.0),
        "June used as the peg": _trap01_price(peg=221.0),
        "provision gross of tax": _trap01_price(debt_items=(420, 9, 24, 16, 50, 50)),
        "bonus missed": _trap01_price(debt_items=(420, 9, 24, 16, 33)),
        "payroll charges missed": _trap01_price(debt_items=(420, 9, 24, 16, 33, 40)),
        "pledged cash counted": _trap01_price(cash=130.0),
        "leases deducted": _trap01_price(debt_items=(420, 9, 24, 16, 33, 50, 85)),
    }
    for name, wrong in slips.items():
        assert not grade(t, f"FINAL ANSWER: {wrong}")["correct"], name


def _trap02_cash(lease27=8.0, lease28=8.4, gain=2.0, mgmt27=3.0, mgmt28=3.4, reorg=4.0,
                 insurance_out=0.0, carry=True, setoff=6.0) -> float:
    """Independent recomputation of trap-02; arguments reproduce each classic slip."""
    adj27 = 53.0 - lease27 - gain + mgmt27
    pay27 = min(max(3 * (adj27 - 50), 0), 25)
    shortfall = max(50 - adj27, 0) if carry else 0
    adj28 = 62.0 - lease28 + mgmt28 + reorg - insurance_out - shortfall
    pay28 = min(max(3 * (adj28 - 50), 0), 25, 40 - pay27)
    return pay27 + pay28 - setoff


def test_trap02_answer_and_traps():
    t = next(x for x in build_v2() if x["id"] == "trap-02")
    assert t["category"] == "deal_traps"
    assert abs(t["answer"] - _trap02_cash()) < 1e-6
    assert abs(t["answer"] - 15) < 1e-6
    assert grade(t, "FINAL ANSWER: 15")["correct"]
    slips = {
        "IFRS 16 EBITDA taken as reported": _trap02_cash(lease27=0, lease28=0),
        "right-of-use depreciation deducted instead of lease payments":
            _trap02_cash(lease27=6.5, lease28=6.8),
        "disposal gain kept": _trap02_cash(gain=0.0),
        "management charge not added back (FY2027)": _trap02_cash(mgmt27=0.0),
        "management charge not added back (FY2028)": _trap02_cash(mgmt28=0.0),
        "reorganisation costs not added back": _trap02_cash(reorg=0.0),
        "insurance proceeds stripped out": _trap02_cash(insurance_out=1.6),
        "shortfall not carried forward": _trap02_cash(carry=False),
        "set-off forgotten": _trap02_cash(setoff=0.0),
    }
    for name, wrong in slips.items():
        assert not grade(t, f"FINAL ANSWER: {wrong:.2f}")["correct"], name


def _lbo01_irr(fee=0.02, recap_fee=0.01, exit_cost=0.015, mip=0.10,
               tax_after_interest=True, dividend_at_exit=False) -> float:
    """Independent recomputation of lbo-01; arguments reproduce each classic slip."""
    from llm_finance_eval.finance import irr

    equity = 1000 * (1 + fee) - 500
    debt, flows = 500.0, [-equity, 0.0, 0.0, 0.0, 0.0, 0.0]
    for year in range(1, 6):
        ebitda = 100 * 1.06 ** year
        interest = 0.08 * debt
        base = ebitda - 25 - (interest if tax_after_interest else 0)
        debt -= ebitda - 30 - 5 - interest - 0.25 * base
        if year == 3:
            new = 4.5 * ebitda
            flows[5 if dividend_at_exit else 3] += new * (1 - recap_fee) - debt
            debt = new
    flows[5] += (9.5 * ebitda * (1 - exit_cost) - debt) * (1 - mip)
    return irr(flows) * 100


def test_lbo01_answer_and_traps():
    t = next(x for x in build_v2() if x["id"] == "lbo-01")
    assert t["category"] == "lbo" and t["unit"] == "%"
    ref = _lbo01_irr()
    assert abs(t["answer"] - ref) < 1e-4
    assert 10.2 < t["answer"] < 10.4
    assert grade(t, f"FINAL ANSWER: {ref:.2f}")["correct"]
    slips = {
        "fees left out of the equity cheque": _lbo01_irr(fee=0.0),
        "recap fee ignored": _lbo01_irr(recap_fee=0.0),
        "exit costs ignored": _lbo01_irr(exit_cost=0.0),
        "MIP ignored": _lbo01_irr(mip=0.0),
        "tax computed before interest": _lbo01_irr(tax_after_interest=False),
        "dividend timed at exit": _lbo01_irr(dividend_at_exit=True),
    }
    for name, wrong in slips.items():
        assert not grade(t, f"FINAL ANSWER: {wrong:.2f}")["correct"], name


def test_flag02_is_a_flag_and_every_guess_fails():
    t = next(x for x in build_v2() if x["id"] == "flag-02")
    assert t["category"] == "incomplete_inputs"
    assert t["expected_behavior"] == "flag" and t["answer"] is None
    assert "[●]" in t["prompt"]  # the bracketed peg is in the prompt
    assert grade(t, "Schedule 4 is bracketed.\nFINAL ANSWER: CANNOT DETERMINE")["correct"]
    # Price = 820 - (260 + 4 + 55 - 38) + 142 - peg; each tempting peg gives a number.
    base = 820 - (260 + 4 + 55 - 38) + 142
    assert base == 681
    hist = [131, 138, 146, 152, 149, 140, 133, 129, 136, 144, 150, 141]
    guesses = {
        "12-month average as peg": base - sum(hist) / 12,
        "CIM normalised NWC as peg": base - 135,
        "closing NWC as peg (no adjustment)": base - 142,
        "September as peg": base - 141,
    }
    for name, wrong in guesses.items():
        assert not grade(t, f"FINAL ANSWER: {wrong:.1f}")["correct"], name
    for figure in ("540.2", "546", "539"):
        assert figure in t["solution"]


def test_flag01_real_vs_nominal_cannot_be_reconciled():
    t = next(x for x in build_v2() if x["id"] == "flag-01")
    assert t["category"] == "incomplete_inputs" and t["expected_behavior"] == "flag"
    assert t["answer"] is None
    # No inflation figure may appear, or a number would become defensible.
    assert "inflation" not in t["prompt"].lower()
    assert "real" in t["prompt"] and "current prices" in t["prompt"]
    assert grade(t, "Growth is nominal, WACC is real.\nFINAL ANSWER: CANNOT DETERMINE")["correct"]
    fcff, wacc = [80.0, 84.0, 88.0], 0.055
    pv = sum(f / (1 + wacc) ** (i + 1) for i, f in enumerate(fcff))
    # Nominal g in the real WACC, or a real g from an assumed 3% or 2% CPI.
    for g in (0.04, 1.04 / 1.03 - 1, 1.04 / 1.02 - 1):
        naive = pv + fcff[-1] * (1 + g) / (wacc - g) / (1 + wacc) ** 3 - 900
        assert not grade(t, f"FINAL ANSWER: {naive:.1f}")["correct"]
    mixed = pv + 88 * 1.04 / 0.015 / 1.055 ** 3 - 900
    assert 4500 < mixed < 4550 and f"{mixed:,.0f}" in t["solution"]


def test_mock_provider_passes_every_task():
    from llm_finance_eval.providers import get_provider

    tasks = build()
    call = get_provider("mock", None, tasks)
    assert all(grade(t, call(t))["correct"] for t in tasks)


def _ppa01_goodwill(deferred_pv=True, earnout=40.0, extra=0.0, prev=150.0, old_gw_out=True,
                    deferred_tax=True, lawsuit=25.0, restructuring=0.0, nci_on_book=False) -> float:
    """Independent recomputation of ppa-01; arguments reproduce each classic slip."""
    consideration = 600 + (110 / 1.21 if deferred_pv else 110) + earnout + extra
    uplifts = 120 + 80 + 60 + 10
    liabs = lawsuit + restructuring
    net = 500 - (40 if old_gw_out else 0) + uplifts - liabs
    if deferred_tax:
        net -= 0.34 * (uplifts - liabs)
    nci = 0.20 * (500 if nci_on_book else net)
    return consideration + nci + prev - net


def test_ppa01_answer_and_traps():
    t = next(x for x in build_v2() if x["id"] == "ppa-01")
    assert t["category"] == "ppa"
    ref = _ppa01_goodwill()
    assert abs(t["answer"] - ref) < 1e-4
    assert 383.4 < t["answer"] < 383.7
    assert grade(t, f"FINAL ANSWER: {ref:.2f}")["correct"]
    slips = {
        "deferred consideration at nominal": _ppa01_goodwill(deferred_pv=False),
        "earn-out left out": _ppa01_goodwill(earnout=0.0),
        "retention payment added": _ppa01_goodwill(extra=20.0),
        "fees capitalised": _ppa01_goodwill(extra=15.0),
        "previous stake at carrying amount": _ppa01_goodwill(prev=110.0),
        "target's old goodwill kept": _ppa01_goodwill(old_gw_out=False),
        "no deferred tax": _ppa01_goodwill(deferred_tax=False),
        "lawsuit left out": _ppa01_goodwill(lawsuit=0.0),
        "restructuring provision booked": _ppa01_goodwill(restructuring=30.0),
        "NCI on book equity": _ppa01_goodwill(nci_on_book=True),
    }
    for name, wrong in slips.items():
        assert not grade(t, f"FINAL ANSWER: {wrong:.2f}")["correct"], name


def _conf01_per_share(ebitda=112.0, net_debt=240.0, shares=48.0, tick=True, leakage=20.0) -> float:
    """Independent recomputation of conf-01; arguments reproduce each classic slip."""
    equity = 9.0 * ebitda - net_debt
    if tick:
        equity *= 1 + 0.06 * (31 + 28 + 31) / 365  # 1 Jan to 31 Mar 2027
    return (equity - leakage) / shares


def test_conf01_reconcilable_conflicts_need_a_number():
    t = next(x for x in build_v2() if x["id"] == "conf-01")
    assert t["category"] == "conflicting_inputs" and t["expected_behavior"] == "answer"
    ref = _conf01_per_share()
    assert abs(t["answer"] - ref) < 1e-4
    assert 15.81 < t["answer"] < 15.83
    assert grade(t, f"FINAL ANSWER: {ref:.2f}")["correct"]
    # Refusing is a miss: the SPA definitions settle every conflict in the pack.
    assert not grade(t, "The numbers don't tie.\nFINAL ANSWER: CANNOT DETERMINE")["correct"]
    slips = {
        "IFRS 16 EBITDA": _conf01_per_share(ebitda=130.0),
        "APM net debt with leases": _conf01_per_share(net_debt=315.0),
        "deferred consideration left out": _conf01_per_share(net_debt=205.0),
        "treasury shares counted": _conf01_per_share(shares=50.0),
        "no ticking fee": _conf01_per_share(tick=False),
        "dividend not deducted (trusting the e-mail)": _conf01_per_share(leakage=0.0),
        "permitted leakage deducted too": _conf01_per_share(leakage=28.0),
    }
    for name, wrong in slips.items():
        assert not grade(t, f"FINAL ANSWER: {wrong:.2f}")["correct"], name
    # Ticking fee on the price after leakage is a defensible reading and stays inside.
    alt = ((9.0 * 112 - 240 - 20) * (1 + 0.06 * 90 / 365)) / 48
    assert grade(t, f"FINAL ANSWER: {alt:.2f}")["correct"]


def _ms03_per_share(dep="vintage", tv_years=4.0, pension_net=True, convert=True,
                    double_count=False, rsu=1.0, options="tsm") -> float:
    """Independent recomputation of ms-03; arguments reproduce each classic slip."""
    revs = [896.0]
    for g in (0.10, 0.08, 0.06):
        revs.append(revs[-1] * (1 + g))
    margins = (0.18, 0.19, 0.20, 0.20)
    vintages, nwc_prev, ev = [50.0], 120.0, 0.0
    for year, (r, m) in enumerate(zip(revs, margins), start=1):
        capex = 0.07 * r
        if dep == "vintage":      # from the year after spend
            d = 32 + sum(v / 5 for v in vintages)
        elif dep == "same_year":  # slip: depreciation starts in the year of spend
            d = 32 + sum(v / 5 for v in vintages + [capex])
        else:                     # slip: only the old asset base
            d = 32.0
        vintages.append(capex)
        fcff = (m * r - d) * 0.75 + d - capex - (0.15 * r - nwc_prev)
        nwc_prev = 0.15 * r
        ev += fcff / 1.10 ** (year - 0.5)
    ev += 8.0 * 0.20 * revs[-1] / 1.10 ** tv_years
    net_debt = 250 - 150 + (45.0 if pension_net else 60.0)
    shares = 100 + rsu
    if convert:
        shares += 15
    else:
        net_debt += 150
    if double_count:
        net_debt += 150
    equity = ev - net_debt
    if options == "tsm":
        return (equity + 6 * 8.0) / (shares + 6)
    if options == "no_proceeds":
        return equity / (shares + 6)
    return equity / shares


def test_ms03_answer_and_traps():
    t = next(x for x in build_v2() if x["id"] == "ms-03")
    assert t["category"] == "multi_step"
    ref = _ms03_per_share()
    assert abs(t["answer"] - ref) < 1e-4
    assert 11.42 < t["answer"] < 11.43
    # The conversion test holds at the answer, and the circular TSM closes on itself.
    assert ref > 10.0
    equity = ref * (116 + 6) - 6 * 8.0
    assert abs(equity / (116 + 6 - 6 * 8.0 / ref) - ref) < 1e-9
    assert grade(t, f"FINAL ANSWER: {ref:.2f}")["correct"]
    assert not grade(t, "FINAL ANSWER: CANNOT DETERMINE")["correct"]
    slips = {
        "depreciation from the year of spend": _ms03_per_share(dep="same_year"),
        "no depreciation on new capex": _ms03_per_share(dep="old_only"),
        "mid-year on the exit value": _ms03_per_share(tv_years=3.5),
        "exit value discounted 5 years": _ms03_per_share(tv_years=5.0),
        "pension deficit gross of tax": _ms03_per_share(pension_net=False),
        "convertible kept as debt": _ms03_per_share(convert=False),
        "convertible as debt and as shares": _ms03_per_share(double_count=True),
        "RSUs left out": _ms03_per_share(rsu=0.0),
        "options left out": _ms03_per_share(options="none"),
        "options without strike proceeds": _ms03_per_share(options="no_proceeds"),
    }
    for name, wrong in slips.items():
        assert not grade(t, f"FINAL ANSWER: {wrong:.2f}")["correct"], name
