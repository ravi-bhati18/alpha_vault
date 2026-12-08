from vault.analysis.expr import parse


def test_simple_nested_calls_and_params():
    p = parse("rank(ts_zscore(ts_backfill(ern3_next_interval, 20), 63))")
    assert p.operators == {"rank": 1, "ts_zscore": 1, "ts_backfill": 1}
    assert p.fields == {"ern3_next_interval": 1}
    assert p.params == {("ts_backfill", "1", "20"): 1, ("ts_zscore", "1", "63"): 1}
    assert not p.errors


def test_keyword_args_negative_and_strings():
    p = parse('winsorize(ts_decay_exp_window(x_field, 126, factor=0.2), std=3.5); bucket(rank(cap), range="0,1,0.15")')
    assert p.params[("ts_decay_exp_window", "factor", "0.2")] == 1
    assert p.params[("winsorize", "std", "3.5")] == 1
    assert p.params[("bucket", "range", "0,1,0.15")] == 1
    assert set(p.fields) == {"x_field", "cap"}
    assert "factor" not in p.fields and "std" not in p.fields
    q = parse("trade_when(volume > 1, close, -1)")
    assert q.params[("trade_when", "2", "-1")] == 1


def test_local_variables_ternary_and_comments():
    code = """/* HYPOTHESIS: "Fair value" matters */
    avg_news = vec_avg(nws12_afterhsz_sl);   # average news
    rank(ts_sum(avg_news, 60)) > 0.5 ? 1 : rank(-ts_delta(close, 2))"""
    p = parse(code)
    assert p.variables == {"avg_news"}
    assert set(p.fields) == {"nws12_afterhsz_sl", "close"}
    assert p.infix["?"] == 1 and p.infix[">"] == 1
    assert p.statements == 2
    assert not p.errors


def test_combo_dotted_names_and_constants():
    p = parse("stats = generate_stats(alpha); innerCorr = self_corr(stats.returns, 500); "
              "ic = if_else(innerCorr == 1.0, nan, innerCorr); maxCorr = reduce_max(ic); 1 - maxCorr")
    assert set(p.fields) == {"alpha"}             # stats.returns is a local variable attribute
    assert p.params[("if_else", "1", "nan")] == 1
    assert p.operators["self_corr"] == 1


def test_group_fields_and_logic():
    p = parse("group_neutralize(scale(trade_when(volume>1.32*adv20&& rank(cap)<0.3, "
              "group_rank(rd_expense, subindustry), -1)), industry)")
    assert set(p.fields) == {"volume", "adv20", "cap", "rd_expense", "subindustry", "industry"}
    assert p.infix["&&"] == 1 and p.params[("trade_when", "0", "1.32")] == 1


def test_enum_keyword_values_are_params_not_fields():
    p = parse("quantile(ts_rank(eps, 60), driver=gaussian, sigma=1.0)")
    assert set(p.fields) == {"eps"}
    assert p.params[("quantile", "driver", "gaussian")] == 1


def test_errors_are_reported_not_raised():
    p = parse("rank(close")
    assert p.errors and p.fields == {"close": 1}
    assert parse(None).fields == {}
