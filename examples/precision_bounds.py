"""What can a cutoff on a fixed ranking achieve? Use only aggregate results."""

from bisect import bisect_left
from math import ceil, isfinite


_SCALE = 10**12


class RankingBound:
    """Necessary conditions on a single unweighted, noninterpolated AP ranking.

    Each observed (TP, FP) places a ceiling on false calls accompanying
    the first TP positives. A tie block contributes its end precision for
    each positive in the block. For positive i with ceiling F this is at
    least i/(i+F). We round each contribution down and the AP budget up.
    """

    def __init__(self, positives, negatives, average_precision, points):
        if any(type(n) is not int or n < 1 for n in (positives, negatives)):
            raise ValueError("Expected both classes in the ranking")
        if (type(average_precision) not in (int, float)
                or not isfinite(average_precision) or not 0 <= average_precision <= 1):
            raise ValueError("Expected an unrounded average precision")
        self.positives = positives
        self.negatives = negatives
        self.limits = [negatives] * positives
        self.points = sorted(points)
        previous = (0, 0)
        for hits, false in self.points:
            if (type(hits) is not int or type(false) is not int
                    or not previous[0] <= hits <= positives
                    or not previous[1] <= false <= negatives):
                raise ValueError("Cutoff counts must be nested on the same ranking")
            for i in range(previous[0], hits):
                self.limits[i] = false
            previous = (hits, false)
        # Allow for floating-point error when the original AP was computed.
        budget = ceil((average_precision + 1e-12) * positives * _SCALE)
        self.slack = budget - sum(i * _SCALE // (i + f)
                                  for i, f in enumerate(self.limits, start=1))
        if self.slack < 0:
            raise ValueError("Average precision is too low for the decision counts")

    def detection_ceiling(self, false_budget):
        """Upper bound on detections with at most false_budget false calls."""
        if type(false_budget) is not int or false_budget < 0:
            raise ValueError("Expected a nonnegative integer false-call budget")
        # A cutoff with fewer false calls than a known point must be stricter.
        # It cannot add detections, even if AP leaves enough room for them.
        cap = next((hits for hits, false in self.points if false > false_budget),
                   self.positives)
        remaining = self.slack
        for i, limit in enumerate(self.limits[:cap], start=1):
            if limit > false_budget:
                remaining -= (i * _SCALE // (i + false_budget)
                              - i * _SCALE // (i + limit))
                if remaining < 0:
                    return i - 1
        return cap

    def false_alarm_floor(self, needed):
        """Minimum error budget the bound permits for the requested detection count."""
        if type(needed) is not int or not 0 <= needed <= self.positives:
            raise ValueError("Requested detection count outside the cohort")
        # The ceiling cannot decrease with additional false-call budget.
        return bisect_left(range(self.negatives + 1), needed, key=self.detection_ceiling)

    def ceiling_at_99(self):
        """Check every integer budget. Precision >=99% requires TP >= 99 * FP."""
        limits = []
        for false in range(min(self.positives // 99, self.negatives) + 1):
            hits = self.detection_ceiling(false)
            if hits >= 99 * false:
                limits.append(hits)
        return max(limits)


def summarize(report):
    """Descriptive limits for the fixed challenger score on the later SPRSound events."""
    test = report["test"]
    rows = report["decisions"]["challenger"]
    points = [(r["confusion"]["tp"], r["confusion"]["fp"]) for r in rows.values()]
    positives = test["positive_events"]
    bounds = RankingBound(positives, test["events"] - positives,
                          report["ranking"]["challenger"]["average_precision"], points)
    needed = report["decisions"]["reference"]["primary"]["confusion"]["tp"] + 1
    return {
        "needed": needed if needed <= positives else None,
        "false_alarm_floor": bounds.false_alarm_floor(needed) if needed <= positives else None,
        "ceiling_at_100": bounds.detection_ceiling(0),
        "ceiling_at_99": bounds.ceiling_at_99(),
    }


def explanation(report):
    values = summarize(report)
    first = ("The reference already found every wheeze." if values["needed"] is None else
             f'Finding at least {values["needed"]} wheezes requires at least '
             f'{values["false_alarm_floor"]} false calls.')
    return (f'On these events, any single cutoff on the new score is subject to these limits.\n'
            f'{first}\nAt most {values["ceiling_at_100"]} detections at 100% precision and '
            f'{values["ceiling_at_99"]} at 99% or better.\n'
            'Average precision gives these bounds. They do not establish what a cutoff achieves.')
