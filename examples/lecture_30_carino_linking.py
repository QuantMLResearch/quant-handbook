from math import expm1, fsum, isclose, log1p


def _log_slope(p, b):
    if p == b:
        return 1.0 / (1.0 + p)
    # Anchor the ratio at the smaller return to avoid rounding to log1p(-1).
    hi, lo = max(p, b), min(p, b)
    return log1p((hi - lo) / (1.0 + lo)) / (hi - lo)


def link_carino(portfolio, benchmark, effects):
    """Link aligned period effects to the difference of compounded returns."""
    if not portfolio or not (len(portfolio) == len(benchmark) == len(effects)):
        raise ValueError("收益和归因矩阵必须按子期对齐且非空")
    width = len(effects[0])
    for p, b, row in zip(portfolio, benchmark, effects):
        if not (-1 < p < float("inf") and -1 < b < float("inf")):
            raise ValueError("组合和基准收益必须有限且高于 -100%")
        if not width or len(row) != width or not isclose(
            fsum(row), p - b, rel_tol=0, abs_tol=1e-10
        ):
            raise ValueError("每期归因项必须加总到当期主动收益")
    P = expm1(fsum(log1p(p) for p in portfolio))
    B = expm1(fsum(log1p(b) for b in benchmark))
    K = _log_slope(P, B)
    weights = [_log_slope(p, b) / K for p, b in zip(portfolio, benchmark)]
    return [fsum(w * e for w, e in zip(weights, column)) for column in zip(*effects)]


if __name__ == "__main__":
    linked = link_carino([.10, -.05], [.05, .02], [[.05], [-.07]])
    assert isclose(fsum(linked), -.026, abs_tol=1e-12)
    linked = link_carino([.05, .10], [.05, .10], [[.02, -.02], [.01, -.01]])
    assert linked[0] > 0 and isclose(fsum(linked), 0., abs_tol=1e-12)
    linked = link_carino([.125, 0.], [0., .125], [[.125], [-.125]])
    assert isclose(fsum(linked), 0., abs_tol=1e-12)
    linked = link_carino([.10, -.05], [.05, .02], [[.06, -.01], [-.05, -.02]])
    assert linked[1] < 0 and isclose(fsum(linked), -.026, abs_tol=1e-12)
    try:
        link_carino([.10], [.05], [[.20]])
    except ValueError:
        pass
    else:
        raise AssertionError("未拒绝不闭合的单期归因")
    print("5 项归因回归检查通过；两期例子累计主动收益 = -260 bp")
