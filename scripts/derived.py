"""
derived.py

Level 4: calculations built from several figures. Each function reads the
figures it needs with structured_tools.get_metric (so every figure keeps its
source and restatement note), does the arithmetic in calculator.py, and returns
a structured_tools.Aggregate with a one-line `headline` and detail `rows`.

    total              sum of a metric over periods and/or companies
    average_companies  mean of a metric across companies in one period
    share_of_total     one company's part of the companies' combined total
    multiple_of        one period's figure as a multiple of an earlier period's
    rank_by_change     which company's figure changed the most
    count_companies    how many companies' figure rose (or fell)
    ratio_table        a ratio for each company and period, with the highest or lowest
    count_exceeding    in how many periods one metric exceeded another

The router's rules choose these shapes (router.py); the arithmetic is the same
code the agent reaches through its `calculate` tool.
"""

from decimal import Decimal

import calculator as calc
import structured_tools as st


def _label(metric):
    return st.METRICS[metric]["label"]


def _money(value, unit):
    return st.format_value(value, unit)


def _first_error(facts):
    for f in facts:
        if f.error:
            return f.error
    return None


def _notes_for(facts, agg):
    for f in facts:
        if f.restated:
            agg.notes.append(f"{f.company} {f.period} was first reported as {_money(f.original_value, f.unit)} and "
                             f"later restated; the restated value is used.")
        if f.note:
            agg.notes.append(f"{f.company}: {f.note}")
    agg.notes = list(dict.fromkeys(agg.notes))


def _fetch(companies, metric, periods, basis):
    con = st.connect()
    try:
        return [st.get_metric(c, metric, p, con, basis) for c in companies for p in periods]
    finally:
        con.close()


# ----------------------------------------------------------------------------
def total(companies, metric, periods, basis="quarter"):
    spec = st.METRICS[metric]
    facts = _fetch(companies, metric, periods, basis)
    agg = Aggregate("sum", f"total {spec['label'].lower()}", spec["unit"], facts)
    err = _first_error(facts)
    if err:
        agg.error = err
        return agg
    r = calc.add([f.value for f in facts])
    agg.value = r.value
    scope = " and ".join(dict.fromkeys(f.company for f in facts))
    span = ", ".join(dict.fromkeys(f.period for f in facts))
    agg.headline = f"{scope} total {spec['label'].lower()} over {span}: {_money(r.value, spec['unit'])}"
    agg.rows = [f"{f.company} {f.period}: {f.display()}" for f in facts]
    _notes_for(facts, agg)
    return agg


def average_companies(companies, metric, period, basis="quarter"):
    spec = st.METRICS[metric]
    facts = _fetch(companies, metric, [period], basis)
    agg = Aggregate("avg_companies", f"average {spec['label'].lower()}", spec["unit"], facts)
    err = _first_error(facts)
    if err:
        agg.error = err
        return agg
    r = calc.average([f.value for f in facts])
    agg.value = r.value
    agg.headline = (f"Average {spec['label'].lower()} of {' and '.join(f.company for f in facts)}, "
                    f"{facts[0].period}: {_money(r.value, spec['unit'])}")
    agg.rows = [f"{f.company}: {f.display()}" for f in facts]
    _notes_for(facts, agg)
    return agg


def share_of_total(target, companies, metric, period, basis="quarter"):
    spec = st.METRICS[metric]
    facts = _fetch(companies, metric, [period], basis)
    agg = Aggregate("share", f"{target} share of combined {spec['label'].lower()}", "percent", facts)
    err = _first_error(facts)
    if err:
        agg.error = err
        return agg
    mine = [f for f in facts if f.company == target]
    if not mine:
        agg.error = f"{target} is not among the companies being combined."
        return agg
    r = calc.share_percent(mine[0].value, [f.value for f in facts])
    agg.value = r.value
    total_value = sum((f.value for f in facts), Decimal(0))
    agg.headline = (f"{target} share of the combined {spec['label'].lower()} of {', '.join(f.company for f in facts)}, "
                    f"{facts[0].period}: {r.value:.2f}% ({_money(mine[0].value, spec['unit'])} of {_money(total_value, spec['unit'])})")
    agg.rows = [f"{f.company}: {f.display()}" for f in facts]
    _notes_for(facts, agg)
    return agg


def multiple_of(company, metric, from_period, to_period, basis="quarter"):
    spec = st.METRICS[metric]
    facts = _fetch([company], metric, [from_period, to_period], basis)
    agg = Aggregate("multiple", f"{spec['label'].lower()} as a multiple", "multiple", facts)
    err = _first_error(facts)
    if err:
        agg.error = err
        return agg
    old, new = facts
    r = calc.multiple(new.value, old.value)
    agg.value = r.value
    agg.headline = (f"{company} {spec['label'].lower()}, {new.period} as a multiple of {old.period}: {r.value:.2f}x "
                    f"({new.display()} over {old.display()})")
    _notes_for(facts, agg)
    return agg


def rank_by_change(companies, metric, from_period, to_period, by="dollars", highest=True, basis="quarter"):
    spec = st.METRICS[metric]
    con_changes = [st.metric_change(c, metric, from_period, to_period, basis=basis) for c in companies]
    facts = [f for ch in con_changes for f in (ch.start, ch.end)]
    agg = Aggregate("rank_change", f"largest change in {spec['label'].lower()}", "percent" if by == "percent" else spec["unit"], facts)
    err = next((ch.error for ch in con_changes if ch.error), None)
    if err:
        agg.error = err
        return agg
    values = [ch.percent if by == "percent" else ch.difference for ch in con_changes]
    if any(v is None for v in values):
        agg.error = "A percent change is not defined for one of the companies (the starting value is zero)."
        return agg
    r = calc.rank([ch.company for ch in con_changes], values, highest)
    agg.value, agg.winner_label = r.value, r.label
    word = "largest" if highest else "smallest"
    shown = (lambda v: f"{v:+.2f}%") if by == "percent" else (lambda v: ("+" if v >= 0 else "-") + _money(abs(v), spec["unit"]))
    agg.headline = (f"{word.capitalize()} {'percent ' if by == 'percent' else ''}change in {spec['label'].lower()}, "
                    f"{con_changes[0].start.period} to {con_changes[0].end.period}: {r.label} ({shown(r.value)})")
    agg.rows = [f"{ch.company}: {ch.display()}" for ch in con_changes]
    for ch in con_changes:
        agg.notes.extend(ch.notes)
    _notes_for(facts, agg)
    return agg


def count_companies(companies, metric, from_period, to_period, direction="increase", basis="quarter"):
    spec = st.METRICS[metric]
    changes = [st.metric_change(c, metric, from_period, to_period, basis=basis) for c in companies]
    facts = [f for ch in changes for f in (ch.start, ch.end)]
    agg = Aggregate("count_companies", f"companies with a {direction}", "count", facts)
    err = next((ch.error for ch in changes if ch.error), None)
    if err:
        agg.error = err
        return agg
    sign = 1 if direction == "increase" else -1
    r = calc.count_above([sign * ch.difference for ch in changes], 0)
    agg.value = r.value
    names = [ch.company for ch in changes if sign * ch.difference > 0]
    agg.headline = (f"{int(r.value)} of {len(changes)} companies had {'higher' if sign > 0 else 'lower'} "
                    f"{spec['label'].lower()} in {changes[0].end.period} than in {changes[0].start.period}"
                    + (f": {', '.join(names)}" if names else ""))
    agg.rows = [f"{ch.company}: {ch.start.display()} to {ch.end.display()}, change {ch.display()}" for ch in changes]
    _notes_for(facts, agg)
    return agg


def ratio_table(companies, numerator, denominator, periods, unit="percent", select=None, label="", basis="quarter"):
    """A ratio for every company and period. select is 'highest', 'lowest' or None."""
    con = st.connect()
    try:
        cells = []
        for c in companies:
            for p in periods:
                cells.append((c, p, st.get_metric(c, numerator, p, con, basis), st.get_metric(c, denominator, p, con, basis)))
    finally:
        con.close()
    facts = [f for _, _, n, d in cells for f in (n, d)]
    title = label or f"{_label(numerator)} as a percent of {_label(denominator).lower()}"
    agg = Aggregate("ratio_table", title, unit, facts)
    err = _first_error(facts)
    if err:
        agg.error = err
        return agg
    labels, values, rows = [], [], []
    for c, p, n, d in cells:
        try:
            r = calc.multiple(n.value, d.value) if unit == "multiple" else calc.ratio_percent(n.value, d.value)
        except calc.CalcError as e:
            agg.error = f"{c} {p}: {e}"
            return agg
        labels.append(f"{c} {n.period}" if len(periods) > 1 else c)
        values.append(r.value)
        shown = f"{r.value:.2f}x" if unit == "multiple" else f"{r.value:.2f}%"
        rows.append(f"{c} {n.period}: {shown} ({n.display()} over {d.display()})")
    agg.rows = rows
    if select:
        w = calc.rank(labels, values, select == "highest")
        agg.value, agg.winner_label = w.value, w.label
        shown = f"{w.value:.2f}x" if unit == "multiple" else f"{w.value:.2f}%"
        agg.headline = f"{select.capitalize()} {title.lower()}: {w.label}, {shown}"
    elif len(rows) == 1:
        agg.value = values[0]
        agg.headline = f"{title}: {rows[0]}"
    else:
        agg.headline = f"{title}:"
    _notes_for(facts, agg)
    return agg


def count_exceeding(company, metric_a, metric_b, periods, basis="quarter"):
    """In how many periods metric_a was above metric_b."""
    fa = _fetch([company], metric_a, periods, basis)
    fb = _fetch([company], metric_b, periods, basis)
    agg = Aggregate("count_exceeding", f"periods with {_label(metric_a).lower()} above {_label(metric_b).lower()}", "count", fa + fb)
    err = _first_error(fa + fb)
    if err:
        agg.error = err
        return agg
    r = calc.count_greater([f.value for f in fa], [f.value for f in fb])
    agg.value = r.value
    above = [a.period for a, b in zip(fa, fb) if a.value > b.value]
    agg.headline = (f"{company} {_label(metric_a).lower()} was above {_label(metric_b).lower()} in {int(r.value)} of "
                    f"{len(fa)} periods" + (f" ({', '.join(above)})" if above else ""))
    agg.rows = [f"{a.period}: {a.display()} versus {b.display()}" for a, b in zip(fa, fb)]
    _notes_for(fa + fb, agg)
    return agg


def Aggregate(kind, label, unit, facts):
    return st.Aggregate(kind=kind, label=label, unit=unit, facts=list(facts))
