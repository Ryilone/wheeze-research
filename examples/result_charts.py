"""Build an offline results page from the aggregate checks in examples.overview."""

from html import escape
from math import isclose

from examples.retained_recall import shared_detections


STYLE = """
* {box-sizing:border-box}
:root {color-scheme:light dark; --ink:#172b39; --muted:#465f70; --rule:#d1dce2;
       --paper:white; --track:#e7eef1; --blue:#1464ab; --teal:#007665; --slate:#5b688a}
@media(prefers-color-scheme:dark) {
  :root {--ink:#eef7fc; --muted:#b2c4d0; --rule:#42535f; --paper:#111e27;
         --track:#354753; --blue:#78bbff; --teal:#64d7bc; --slate:#b1bde9}
}
body {margin:0; background:var(--paper); color:var(--ink); font:16px/1.5 system-ui,sans-serif}
main {max-width:860px; padding:32px 24px 54px; margin:auto}
h1 {font-size:clamp(25px,4vw,36px); letter-spacing:-.035em; line-height:1.15; margin:0 0 12px}
p,small,thead {color:var(--muted)}
p {font-size:14px; margin:10px 0 18px; max-width:78ch}
summary {cursor:pointer; font-weight:650; font-size:17px; padding:16px 0}
summary::marker {color:var(--teal)}
summary:focus-visible {outline:3px solid var(--blue); outline-offset:3px}
small {display:block; font-weight:400; font-size:13px; margin-top:3px}
details {border-top:1px solid var(--rule)}
details details {margin-left:18px}
details details summary {font-size:15px; padding:12px 0}
details[open] {padding-bottom:10px}
table {width:100%; table-layout:fixed; border-collapse:collapse; font-variant-numeric:tabular-nums}
th,td {text-align:left; padding:10px 9px; font-size:15px; font-weight:600; line-height:1.4}
thead th {font-size:13px; padding-top:0}
th:first-child {width:42%; padding-left:0}
td:last-child,th:last-child {padding-right:0}
tbody tr {border-top:1px solid var(--rule)}
i,b {display:block; height:7px; border-radius:2px}
i {margin-top:5px; background:var(--track)}
b {background:var(--blue)}
td:nth-child(3) b {background:var(--teal)}
td:nth-child(4) b {background:var(--slate)}
footer {border-top:1px solid var(--rule); padding-top:12px; font-size:14px}
@media(max-width:600px) {
  main {padding:20px 15px}
  details details {margin-left:6px}
  table,thead,tbody {display:block}
  tr {display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:0 12px}
  thead th:first-child {position:absolute; width:1px; height:1px; padding:0;
                        overflow:hidden; clip-path:inset(50%)}
  tbody th:first-child {grid-column:1/-1; width:auto; padding:10px 0 5px}
  th,td {padding:2px 0 10px; font-size:14px}
  thead th,small {font-size:12px}
}
"""


def cell(value):
    if value is None:
        return '<td role="cell">Undefined</td>'
    if not 0 <= value <= 1:
        raise ValueError("Metric outside the unit interval")
    return (f'<td role="cell">{value:.2%}<i aria-hidden="true">'
            f'<b style="width:{100*value:.5f}%"></b></i></td>')


def row(label, counts, values):
    return (f'<tr role="row"><th role="rowheader" scope="row">{escape(label)}'
            f'<small>{escape(counts)}</small></th>'
            + "".join(cell(v) for v in values) + "</tr>")


def table(title, rows, columns=("Precision", "Recall", "Accuracy")):
    # Keep table roles explicit when narrow screens use a grid for the rows.
    header = "".join(f'<th role="columnheader" scope="col">{c}</th>'
                     for c in ("Model or rule", *columns))
    return (f'<table role="table" aria-label="{escape(title)}"><thead role="rowgroup">'
            f'<tr role="row">{header}</tr></thead><tbody role="rowgroup">{"".join(rows)}</tbody></table>')


def measurements(label, entry, total, positive):
    c, metrics = entry["confusion"], entry["metrics"]
    if sum(c.values()) != total or c["tp"] + c["fn"] != positive:
        raise ValueError("Comparison mixes different cohorts")
    hits, false = c["tp"], c["fp"]
    calls = hits + false
    rates = (hits/calls if calls else None, hits/positive, (hits+c["tn"])/total)
    for key, value in zip(("precision", "sensitivity", "accuracy"), rates, strict=True):
        stored = metrics[key]
        if stored != value and (None in (value, stored)
                                or not isclose(value, stored, rel_tol=0, abs_tol=1e-12)):
            raise ValueError("Displayed rate disagrees with the counts")
    detail = f'{hits:,} true · {false:,} false · {c["fn"]:,} missed'
    return row(label, detail, rates)


def section(title, subtitle, contents, expanded=False):
    state = " open" if expanded else ""
    return (f'<details{state}><summary>{escape(title)}<small>{escape(subtitle)}</small></summary>'
            f'{contents}</details>')


def outcomes(title, entries, total, positive, people, unit, note, *, extra="", expanded=False):
    subtitle = f"{total:,} {unit} · {people:,} patients · {positive:,} positive"
    rows = [measurements(k, v, total, positive) for k, v in entries if v is not None]
    baseline = f"Always predicting no wheeze gives {1-positive/total:.2%} accuracy with zero recall."
    return section(title, subtitle, table(title, rows) + f"<p>{baseline} {escape(note)}</p>" + extra,
                   expanded)


def patients(rows, n, affected):
    body = []
    for name, result in rows.items():
        if "diagnostics" in result:
            d = result["diagnostics"]
            found, false, mean = (d["patients_with_true_positives"],
                                  d["patients_with_false_positives"], d["mean_patient_sensitivity"])
        else:
            found, false, mean = (result["patients_with_detections"],
                                  result["patients_with_false_alarms"], result["mean_patient_recall"])
        detail = f"{found} of {affected} detected · {false} of {n} with false calls"
        body.append(row(name, detail, (found/affected, false/n, mean)))
    title = "ICBHI by patient"
    note = ("<p>Detected means at least one correct call among patients with wheezes. "
            "False alerts count anyone with a false call among all test patients. A person can "
            "appear in both groups. Mean recall gives each patient with wheezes equal weight.</p>")
    return section(title, f"{affected} of {n} patients had wheezes",
                   table(title, body, ("Detected", "False alerts", "Mean recall")) + note)


def later_events(name, study, extra="", expanded=False):
    test, models = study["test"], study["decisions"]
    entries = [(f"{label} {rule}", models[key][rule]) for rule in ("primary", "strict")
               for key, label in (("reference", "Original"), ("challenger", "New"))]
    strict = models["challenger"]["strict"]
    called = strict["patients_with_calls"]
    lost = strict["patients_with_wheeze_missed_entirely"]
    note = (f'The new strict rule made calls in {called} of {test["patients_with_events"]} children. '
            f'It missed every wheeze in {lost} of {test["patients_with_wheeze"]} affected children. ')
    if called == 0:
        note += "No calls means precision is undefined."
    else:
        note += "A few correct calls cannot establish precision for new children."
    return outcomes(name, entries, test["events"], test["positive_events"],
                    test["patients_with_events"], "events", note, extra=extra, expanded=expanded)


def context(later):
    combined = later["combined"]
    intervals = combined["decisions"]["challenger"]["primary"]["bootstrap"]["paired_change_95"]
    lo, hi = intervals["sensitivity"]
    years = [escape(y) for y, study in sorted(later["years"].items())
             if not study["decisions"]["challenger"]["strict"]["calls"]]
    no_calls = (f'The new strict rule made no calls in {", ".join(years)}. ' if years else "")
    last = later["years"]["2025"]["decisions"]
    a, b = (last[k]["primary"] for k in ("reference", "challenger"))
    return (f"<p>{no_calls}Primary and strict use separate cutoffs. In 2025 the original primary rule "
            f'made {a["confusion"]["fp"]:,} false calls and the new one made {b["confusion"]["fp"]:,}. '
            f'Accuracy went from {a["metrics"]["accuracy"]:.2%} to {b["metrics"]["accuracy"]:.2%}.</p>'
            "<p>For the change in recall from original primary to new primary, the paired 95% "
            f"interval spans {100*lo:+.2f} to {100*hi:+.2f} percentage points. "
            "The calculation resamples children within each year. We excluded recordings without "
            "patient IDs. The years below make up the combined sample.</p>")


def strict_note(study):
    strict = study["decisions"].get("strict")
    if strict is None:
        return "No strict rule was available."
    counts = strict["confusion"]
    calls = counts["tp"] + counts["fp"]
    if not calls:
        return "The strict rule made no calls. Its precision is undefined."
    people = strict["patients_with_calls"]
    return (f"The strict rule made {calls:,} {'call' if calls == 1 else 'calls'} "
            f"in {people:,} {'child' if people == 1 else 'children'}. "
            "These observations cannot establish perfect precision on new patients.")


def render(rows, events, phone, later):
    """Only names, counts and summary rates go into the file. No external resources."""
    cohort = rows["ICBHI ensemble"]["test"]
    n, cycles, positive = cohort["patients"], cohort["cycles"], cohort["positive_cycles"]
    hits = rows["Transfer"]["confusion"]["tp"]
    primary = rows["Timed primary"]
    kept = shared_detections(primary["confusion"], primary["changed_calls"])
    gain = primary["confusion"]["tp"] - kept
    note = (f"<p><strong>Keeping transfer’s recall at 100% precision</strong> requires at least "
            f"{hits} detections with zero false calls. Improving recall takes at least {hits+1}. "
            f"Timed primary kept {kept} of transfer’s detections, lost {hits-kept} and gained {gain}. "
            f"It made {primary['confusion']['fp']} false calls.</p>")
    main = outcomes("ICBHI 2017", rows.items(), cycles, positive, n, "cycles",
                    "The models share one patient split. Earlier results on these same test patients "
                    "informed later model designs.",
                    extra=note + patients(rows, n, cohort["patients_with_wheeze"]), expanded=True)
    annual = "".join(later_events(f"SPRSound {year}", data)
                     for year, data in sorted(later["years"].items()))
    recent = later_events("SPRSound 2023–2025", later["combined"], context(later) + annual,
                          expanded=True)
    test, mobile = events["test"], phone["cohort"]
    earlier = outcomes("SPRSound 2022", [(f"Original {k}", v) for k, v in events["decisions"].items()],
                       test["events"], test["positive_events"], test["patients_with_events"], "events",
                       "The original model used the same cutoffs here and in the later releases. "
                       "These children came from the same release as the training cohort. "
                       + strict_note(events))
    phones = outcomes("SMART-Ped", [(k.capitalize(), v) for k, v in phone["decisions"].items()],
                      mobile["recordings"], mobile["positives"], mobile["patients"], "recordings",
                      "The phone models used whole recordings and five patient folds. "
                      "These results apply to the recordings that passed the source's quality check. "
                      + strict_note(phone))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Wheeze detection on held-out patients</title><style>{STYLE}</style></head>
<body><main>
<h1>Which wheezes did the models find?</h1>
<p>Precision is the share of wheeze calls that were correct. Recall is the share of annotated
wheezes found. Accuracy is the share of correct answers across both classes. All bars run from 0 to 100%.</p>
<p>Expand a section to compare rules on the same patients. Keep results for cycles, events
and whole recordings separate. The results are for research and education only.</p>
{main}
{recent}
{earlier}
{phones}
<footer>Experts supplied the cycle and event boundaries. These models estimate sound labels
and cannot diagnose disease or guide patient care.</footer>
</main></body></html>
"""
