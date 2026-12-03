"""Tests for py_tools.data.core"""

import numpy as np
import pandas as pd
import pytest
import warnings
import patsy
import statsmodels.api as sm

from py_tools.data.core import (
    lowercase,
    absorb,
    bin_data,
    winsorize,
    match_sample,
    match_xy,
    clean,
    dropna_ix,
    compute_histogram,
    get_cluster_groups,
    update_results_cov,
    formula_regression,
    regression,
    wls_formula,
    least_sq,
    standard_errors,
    to_pickle,
    read_pickle,
    demean,
    demean2,
    weight_regression_params,
    sum_regression_params,
    demean_separate,
    collapse,
    safe_sum,
    mv_ols,
    out_of_sample_fitted_value,
)


def test_mv_ols_hac_matches_statsmodels_equation_by_equation():
    rng = np.random.default_rng(10)
    n = 120
    x = rng.normal(size=n)
    innovations = rng.normal(size=(n, 2))
    errors = np.zeros_like(innovations)
    for t in range(1, n):
        errors[t] = 0.6 * errors[t - 1] + innovations[t]
    df = pd.DataFrame({"x": x, "y1": 1 + 2 * x + errors[:, 0],
                       "y2": -1 + x + errors[:, 1]})
    fit = mv_ols(df.copy(), ["y1", "y2"], ["const", "x"], nw_lags=17).results
    assert fit.cov_HAC.shape == (4, 4)
    for j, name in enumerate(("y1", "y2")):
        reference = sm.OLS(df[name], sm.add_constant(df["x"])).fit().get_robustcov_results(
            "HAC", maxlags=17, use_correction=False
        )
        np.testing.assert_allclose(fit.HAC_se[:, j], reference.bse, atol=1e-12)
        np.testing.assert_allclose(fit.HAC_tstat[:, j], reference.tvalues, atol=1e-12)
    assert mv_ols(df.copy(), ["y1", "y2"], ["const", "x"]).results.cov_HAC is None


def make_regression_df(seed=123, n=240):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "z": rng.normal(size=n),
            "g": rng.integers(0, 24, size=n),
            "w": rng.uniform(0.5, 2.0, size=n),
        }
    )
    group_effect = 0.4 * df["g"].to_numpy()
    df["y"] = 1.0 + 2.0 * df["x"] - 0.5 * df["z"] + group_effect
    df["y"] += rng.normal(scale=1.5, size=n)
    return df


# --- lowercase ---


class TestLowercase:
    def test_renames_to_lowercase(self):
        df = pd.DataFrame({"A": [1], "B_C": [2]})
        result = lowercase(df)
        assert list(result.columns) == ["a", "b_c"]

    def test_already_lowercase_unchanged(self):
        df = pd.DataFrame({"a": [1], "b": [2]})
        assert list(lowercase(df).columns) == ["a", "b"]


# --- bin_data ---


class TestBinData:
    def test_length_preserved(self):
        s = pd.Series(np.arange(50.0))
        assert len(bin_data(s, 5)) == 50

    def test_correct_number_of_bins(self):
        s = pd.Series(np.arange(100.0))
        assert bin_data(s, 5).nunique() == 5

    def test_weighted_matches_unweighted_for_uniform_weights(self):
        s = pd.Series(np.arange(20.0))
        w = pd.Series(np.ones(20))
        b_unweighted = bin_data(s, 4)
        b_weighted = bin_data(s, 4, weights=w)
        assert np.array_equal(b_unweighted, b_weighted)


# --- match_sample ---


class TestMatchSample:
    def test_inner_excludes_nan_rows(self):
        X = np.array([[1.0, 2.0], [np.nan, 3.0], [4.0, 5.0]])
        ix, Xs = match_sample(X, how="inner")
        assert np.sum(ix) == 2
        assert Xs.shape == (2, 2)

    def test_outer_keeps_partial_rows(self):
        X = np.array([[1.0, np.nan], [np.nan, np.nan], [4.0, 5.0]])
        ix, Xs = match_sample(X, how="outer")
        assert np.sum(ix) == 2  # rows 0 and 2

    def test_nan_filled_with_zero(self):
        X = np.array([[1.0, np.nan], [3.0, 4.0]])
        _, Xs = match_sample(X, how="outer")
        assert np.all(np.isfinite(Xs))

    def test_custom_ix(self):
        X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        ix_in = np.array([True, False, True])
        ix_out, Xs = match_sample(X, how="custom", ix=ix_in)
        assert np.array_equal(ix_out, ix_in)
        assert Xs.shape == (2, 2)

    def test_invalid_how_raises(self):
        with pytest.raises(Exception):
            match_sample(np.ones((3, 2)), how="invalid")


# --- match_xy ---


class TestMatchXy:
    def test_filters_nan_rows(self):
        X = np.array([[1.0], [2.0], [np.nan]])
        z = np.array([4.0, 5.0, 6.0])
        ix, Xs, zs = match_xy(X, z)
        assert np.sum(ix) == 2
        assert Xs.shape == (2, 1)
        assert zs.shape == (2, 1)

    def test_1d_inputs_promoted(self):
        X = np.array([1.0, 2.0, 3.0])
        z = np.array([4.0, 5.0, 6.0])
        _, Xs, zs = match_xy(X, z)
        assert Xs.ndim == 2
        assert zs.ndim == 2


# --- clean ---


class TestClean:
    def test_drops_nan(self):
        df = pd.DataFrame({"x": [1.0, np.nan, 3.0], "y": [4.0, 5.0, 6.0]})
        result = clean(df, ["x", "y"])
        assert len(result) == 2

    def test_replaces_inf_with_nan_then_drops(self):
        df = pd.DataFrame({"x": [1.0, np.inf, 3.0]})
        result = clean(df, ["x"])
        assert len(result) == 2

    def test_ignores_missing_vars(self):
        df = pd.DataFrame({"x": [1.0, 2.0]})
        result = clean(df, ["x", "nonexistent"])
        assert len(result) == 2


# --- dropna_ix ---


class TestDropnaIx:
    def test_returns_clean_df_and_mask(self):
        df = pd.DataFrame({"x": [1.0, np.nan, 3.0], "y": [4.0, 5.0, 6.0]})
        df_out, ix = dropna_ix(df)
        assert len(df_out) == 2
        assert np.sum(ix) == 2

    def test_mask_aligns_with_dataframe(self):
        df = pd.DataFrame({"x": [1.0, np.nan, 3.0]})
        df_out, ix = dropna_ix(df)
        assert np.array_equal(df.loc[ix].values, df_out.values)


# --- winsorize ---


class TestWinsorize:
    def test_clips_extremes(self):
        df = pd.DataFrame({"x": np.arange(100.0)})
        result = winsorize(df, ["x"], p_val=0.9)
        lb = df["x"].quantile(0.05)
        ub = df["x"].quantile(0.95)
        assert result["x"].min() >= lb - 1e-10
        assert result["x"].max() <= ub + 1e-10

    def test_does_not_modify_original(self):
        df = pd.DataFrame({"x": np.arange(10.0)})
        x_orig = df["x"].copy()
        winsorize(df, ["x"], p_val=0.8)
        assert np.array_equal(df["x"].values, x_orig.values)


# --- compute_histogram ---


class TestComputeHistogram:
    def test_length_matches_bins(self):
        result = compute_histogram(pd.Series([1, 2, 3, 4, 5]), bins=5)
        assert len(result) == 5

    def test_counts_sum_to_n(self):
        s = pd.Series(np.arange(20.0))
        result = compute_histogram(s, bins=4)
        assert result.sum() == 20

    def test_index_name(self):
        result = compute_histogram(pd.Series([1, 2, 3]), name="bucket", bins=3)
        assert result.index[0] == "bucket0"


# --- get_cluster_groups ---


class TestGetClusterGroups:
    def test_returns_integer_codes(self):
        df = pd.DataFrame({"g": ["a", "b", "a", "c"]})
        groups = get_cluster_groups(df, "g")
        assert len(groups) == 4
        assert len(np.unique(groups)) == 3

    def test_same_value_same_group(self):
        df = pd.DataFrame({"g": ["x", "y", "x"]})
        groups = get_cluster_groups(df, "g")
        assert groups[0] == groups[2]
        assert groups[0] != groups[1]


# --- regression covariance plumbing ---


class TestRegressionCovariance:
    def test_update_results_cov_defaults_to_hc3(self):
        df = make_regression_df()
        y, X = patsy.dmatrices("y ~ x + z", df, return_type="dataframe")
        actual = update_results_cov(sm.OLS(y, X).fit())

        assert actual.cov_type == "HC3"

    def test_update_results_cov_respects_cov_type(self):
        df = make_regression_df()
        y, X = patsy.dmatrices("y ~ x + z", df, return_type="dataframe")
        actual = update_results_cov(sm.OLS(y, X).fit(), cov_type="HC0")

        assert actual.cov_type == "HC0"

    def test_update_results_cov_hac_overrides_cov_type(self):
        df = make_regression_df()
        y, X = patsy.dmatrices("y ~ x + z", df, return_type="dataframe")
        actual = update_results_cov(sm.OLS(y, X).fit(), nw_lags=2, cov_type="HC0")

        assert actual.cov_type == "HAC"

    def test_update_results_cov_cluster_overrides_cov_type(self):
        df = make_regression_df()
        y, X = patsy.dmatrices("y ~ x + z", df, return_type="dataframe")
        actual = update_results_cov(
            sm.OLS(y, X).fit(), cluster_groups=df["g"], cov_type="HC0"
        )

        assert actual.cov_type == "cluster"

    def test_formula_regression_matches_statsmodels_covariance(self):
        df = make_regression_df()
        y, X = patsy.dmatrices("y ~ x + z", df, return_type="dataframe")
        expected = sm.OLS(y, X).fit().get_robustcov_results("HC0")

        actual = formula_regression(df, "y ~ x + z", cov_type="HC0").results

        assert actual.cov_type == "HC0"
        assert np.allclose(actual.params, expected.params)
        assert np.allclose(actual.bse, expected.bse)
        assert np.allclose(actual.cov_params(), expected.cov_params())

    def test_regression_passes_cov_type_to_formula_path(self):
        df = make_regression_df()
        expected = formula_regression(df, "y ~ x + z", cov_type="HC0").results

        actual = regression(df, "y", ["x", "z"], cov_type="HC0").results

        assert actual.cov_type == "HC0"
        assert np.allclose(actual.params, expected.params)
        assert np.allclose(actual.bse, expected.bse)
        assert np.allclose(actual.cov_params(), expected.cov_params())

    def test_wls_formula_matches_statsmodels_covariance(self):
        df = make_regression_df()
        y, X = patsy.dmatrices("y ~ x + z", df, return_type="dataframe")
        weights = df.loc[y.index, "w"]
        weights = weights / weights.sum()
        expected = sm.WLS(y, X, weights=weights).fit().get_robustcov_results("HC0")

        actual = wls_formula(df, "y ~ x + z", weight_var="w", cov_type="HC0").results

        assert actual.cov_type == "HC0"
        assert np.allclose(actual.params, expected.params)
        assert np.allclose(actual.bse, expected.bse)
        assert np.allclose(actual.cov_params(), expected.cov_params())

    def test_regression_weighted_path_matches_wls_formula(self):
        df = make_regression_df()
        expected = wls_formula(df, "y ~ x + z", weight_var="w").results

        actual = regression(df, "y", ["x", "z"], weight_var="w").results

        assert actual.cov_type == expected.cov_type
        assert np.allclose(actual.params, expected.params)
        assert np.allclose(actual.bse, expected.bse)
        assert np.allclose(actual.cov_params(), expected.cov_params())

    def test_wls_formula_absorb_matches_regression_absorb(self):
        df = make_regression_df()
        expected = regression(
            df, "y", ["x", "z"], weight_var="w", absorb_vars=["g"]
        ).results

        actual = wls_formula(
            df, "y ~ x + z", weight_var="w", absorb_vars=["g"]
        ).results

        assert actual.cov_type == expected.cov_type
        assert np.allclose(actual.params, expected.params)
        assert np.allclose(actual.bse, expected.bse)
        assert np.allclose(actual.cov_params(), expected.cov_params())

    def test_regression_cluster_path_with_missing_data(self):
        df = make_regression_df()
        df.loc[[0, 5, 11], "x"] = np.nan

        actual = regression(df, "y", ["x", "z"], cluster_var="g").results

        assert actual.cov_type == "cluster"
        assert np.all(np.isfinite(actual.bse))

    def test_regression_hac_path_passes_through_kwargs(self):
        df = make_regression_df()

        actual = regression(df, "y", ["x", "z"], nw_lags=2).results

        assert actual.cov_type == "HAC"
        assert np.all(np.isfinite(actual.bse))


class TestOutOfSampleFittedValue:
    def test_fits_only_within_inclusive_date_range(self):
        dates = pd.date_range("2020-01-01", periods=6)
        df = pd.DataFrame(
            {"x": np.arange(6.0), "y": [100.0, 3.0, 5.0, 7.0, 9.0, np.nan]},
            index=dates,
        )

        result = out_of_sample_fitted_value(
            df, "y", "x", startdate=dates[1], enddate=dates[4], var_name="fit"
        )

        assert result.index.equals(df.index)
        assert result.name == "fit"
        np.testing.assert_allclose(result, 1.0 + 2.0 * df["x"], atol=1e-12)

    def test_weighted_fit_predicts_without_prediction_weights(self):
        dates = pd.date_range("2020-01-01", periods=5)
        df = pd.DataFrame(
            {"x": [0.0, 1.0, 2.0, 3.0, 4.0],
             "y": [1.0, 3.0, 5.0, np.nan, np.nan],
             "w": [1.0, 2.0, 3.0, np.nan, np.nan]},
            index=dates,
        )

        result = out_of_sample_fitted_value(
            df, "y", ["x"], enddate=dates[2], weight_var="w"
        )

        np.testing.assert_allclose(result, [1.0, 3.0, 5.0, 7.0, 9.0], atol=1e-12)

    def test_categorical_fixed_effects_use_fitted_design(self):
        dates = pd.date_range("2020-01-01", periods=7)
        df = pd.DataFrame(
            {"x": np.arange(7.0),
             "g": ["a", "b", "a", "b", "a", "b", "a"]},
            index=dates,
        )
        expected = 1.0 + 2.0 * df["x"] + 10.0 * (df["g"] == "b")
        df["y"] = expected
        df.loc[dates[5]:, "y"] = np.nan

        result = out_of_sample_fitted_value(
            df, "y", "x", enddate=dates[4], fes=["g"]
        )

        np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_missing_predictors_and_duplicate_index(self):
        dates = pd.to_datetime(
            ["2020-01-01", "2020-01-02", "2020-01-02", "2020-01-02", "2020-01-03"]
        )
        df = pd.DataFrame(
            {"x": [0.0, 1.0, 2.0, np.nan, 4.0],
             "y": [1.0, 3.0, 5.0, np.nan, np.nan]},
            index=dates,
        )

        result = out_of_sample_fitted_value(df, "y", "x", enddate=dates[1])

        assert result.index.equals(df.index)
        np.testing.assert_allclose(
            result.iloc[[0, 1, 2, 4]], [1.0, 3.0, 5.0, 9.0], atol=1e-12
        )
        assert np.isnan(result.iloc[3])

    def test_empty_fit_range_raises(self):
        df = pd.DataFrame({"x": [1.0], "y": [2.0]}, index=pd.to_datetime(["2020-01-01"]))
        with pytest.raises(ValueError, match="No observations"):
            out_of_sample_fitted_value(df, "y", "x", startdate="2021-01-01")

    def test_absorbed_effects_rejected(self):
        df = pd.DataFrame({"x": [1.0], "y": [2.0], "g": ["a"]})
        with pytest.raises(NotImplementedError, match="absorb_vars"):
            out_of_sample_fitted_value(df, "y", "x", absorb_vars=["g"])


# --- least_sq ---


class TestLeastSq:
    def test_identity_design(self):
        X = np.eye(3)
        z = np.array([[1.0], [2.0], [3.0]])
        assert np.allclose(least_sq(X, z), z)

    def test_ols_known_solution(self):
        X = np.column_stack([np.ones(5), np.arange(5.0)])
        z = np.array([[1.0], [3.0], [5.0], [7.0], [9.0]])  # y = 1 + 2x
        params = least_sq(X, z)
        assert np.allclose(params, [[1.0], [2.0]], atol=1e-10)


# --- standard_errors ---


class TestStandardErrors:
    def test_diagonal_covariance(self):
        V = np.diag([4.0, 9.0])
        se = standard_errors(V, T=1)
        assert np.allclose(se, [2.0, 3.0])

    def test_scales_with_T(self):
        V = np.diag([4.0, 4.0])
        assert np.allclose(standard_errors(V, T=4), standard_errors(V, T=1) / 2.0)


# --- to_pickle / read_pickle ---


class TestPickle:
    def test_round_trip(self, tmp_path):
        data = {"key": [1, 2, 3], "val": "hello"}
        path = tmp_path / "test.pkl"
        to_pickle(data, path)
        assert read_pickle(path) == data


# --- demean ---


class TestDemean:
    def test_demeaned_values(self):
        df = pd.DataFrame({"x": [1.0, 3.0, 7.0, 9.0], "g": ["a", "a", "b", "b"]})
        result, names = demean(df, ["x"], "g")
        assert np.allclose(result["x_demeaned"].values, [-1.0, 1.0, -1.0, 1.0])

    def test_group_means(self):
        df = pd.DataFrame({"x": [1.0, 3.0, 7.0, 9.0], "g": ["a", "a", "b", "b"]})
        result, _ = demean(df, ["x"], "g")
        assert np.allclose(result["x_mean"].values, [2.0, 2.0, 8.0, 8.0])

    def test_returns_name_lists(self):
        df = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0], "g": ["a", "b"]})
        _, names = demean(df, ["x", "y"], "g")
        assert "x_mean" in names and "x_demeaned" in names
        assert "y_mean" in names and "y_demeaned" in names


# --- demean2 ---


class TestDemean2:
    def test_demeaned_in_place(self):
        df = pd.DataFrame({"x": [1.0, 3.0, 7.0, 9.0], "g": ["a", "a", "b", "b"]})
        result = demean2("g", ["x"], df.copy())
        assert np.allclose(result["x"].values, [-1.0, 1.0, -1.0, 1.0])

    def test_with_prefix(self):
        df = pd.DataFrame({"x": [1.0, 3.0, 7.0, 9.0], "g": ["a", "a", "b", "b"]})
        result = demean2("g", ["x"], df.copy(), prefix="dm")
        assert "dm_x" in result.columns
        assert np.allclose(result["dm_x"].values, [-1.0, 1.0, -1.0, 1.0])


# --- weight_regression_params ---


class TestWeightRegParams:
    def test_weighted_sum(self):
        params = np.array([1.0, 2.0, 3.0])
        cov = np.diag([1.0, 1.0, 1.0])
        weights = np.array([1.0, 1.0, 1.0])
        x, se = weight_regression_params(weights, params=params, cov=cov)
        assert np.isclose(x, 6.0)
        assert np.isclose(se, np.sqrt(3.0))

    def test_single_coefficient(self):
        params = np.array([5.0, 0.0])
        cov = np.diag([4.0, 1.0])
        weights = np.array([1.0, 0.0])
        x, se = weight_regression_params(weights, params=params, cov=cov)
        assert np.isclose(x, 5.0)
        assert np.isclose(se, 2.0)


# --- collapse (core.py) ---


class TestCollapse:
    def test_weighted_mean(self):
        df = pd.DataFrame(
            {
                "g": ["a", "a", "b", "b"],
                "x": [1.0, 3.0, 7.0, 9.0],
                "w": [1.0, 1.0, 1.0, 1.0],
            }
        )
        result = collapse(df, by=["g"], var_list=["x"], wvar="w")
        assert np.isclose(result.loc["a", "x"], 2.0)
        assert np.isclose(result.loc["b", "x"], 8.0)

    def test_weighted_sum(self):
        df = pd.DataFrame(
            {
                "g": ["a", "a"],
                "x": [2.0, 3.0],
                "w": [1.0, 1.0],
            }
        )
        result = collapse(df, method="sum", by=["g"], var_list=["x"], wvar="w")
        assert np.isclose(result.loc["a", "x"], 5.0)

    def test_missing_value_excludes_its_weight(self):
        df = pd.DataFrame({"g": ["a", "a"], "x": [1.0, np.nan], "w": [1.0, 2.0]})
        with pytest.warns(DeprecationWarning, match="data.core.collapse"):
            result = collapse(df, by=["g"], wvar="w")
        assert np.isclose(result.loc["a", "x"], 1.0)
        assert np.isclose(result.loc["a", "w"], 3.0)


# --- absorb ---


class TestAbsorb:
    def test_demeaned_within_groups(self):
        df = pd.DataFrame({"x": [1.0, 3.0, 7.0, 9.0], "g": ["a", "a", "b", "b"]})
        result = absorb(df, ["g"], "x", restore_mean=False)
        assert np.allclose(result.values, [-1.0, 1.0, -1.0, 1.0], atol=1e-10)

    def test_restore_mean(self):
        df = pd.DataFrame({"x": [1.0, 3.0, 7.0, 9.0], "g": ["a", "a", "b", "b"]})
        result = absorb(df, ["g"], "x", restore_mean=True)
        # global mean = 5.0, demeaned = [-1, 1, -1, 1], restored = [4, 6, 4, 6]
        assert np.allclose(result.values, [4.0, 6.0, 4.0, 6.0], atol=1e-10)


# --- safe_sum ---


class TestSafeSum:
    def test_sum_without_nan(self):
        assert safe_sum(pd.Series([1.0, 2.0, 3.0])) == 6.0

    def test_nan_propagates(self):
        assert np.isnan(safe_sum(pd.Series([1.0, np.nan, 3.0])))


# --- absorbed fixed effects vs. explicit dummies ---


def make_panel_df(seed=7, n=400):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "g": rng.integers(0, 30, size=n),
            "h": rng.integers(0, 8, size=n),
            "z": rng.normal(size=n),
            "w": rng.uniform(0.5, 2.0, size=n),
        }
    )
    df["x"] = rng.normal(size=n) + 0.1 * df["g"]
    df["c"] = df["g"] // 5  # cluster that nests g
    df["k"] = rng.integers(0, 15, size=n)  # cluster crossing g
    df["y"] = df["x"] + 0.5 * df["z"] + 0.3 * df["g"] + 0.2 * df["h"]
    df["y"] += rng.normal(size=n)
    return df


def _coef(fr, name="x"):
    res = fr.results
    i = res.model.exog_names.index(name)
    return res.params[i], res.bse[i], res.df_resid


def _assert_same_coef(actual, expected, name="x"):
    a, e = _coef(actual, name), _coef(expected, name)
    assert np.allclose(a, e, atol=1e-8), (a, e)


class TestAbsorbedRegression:
    @pytest.mark.parametrize("groups", [["g"], ["g", "h"], [["g", "h"]]])
    @pytest.mark.parametrize("cov_type", ["HC1", "HC0"])
    def test_absorb_matches_dummies(self, groups, cov_type):
        df = make_panel_df()
        flat = [g for item in groups for g in ([item] if isinstance(item, str) else item)]
        extra = "C(g):C(h)" if isinstance(groups[0], list) else None
        dummies = regression(
            df, "y", ["x", "z"], fes=None if extra else flat,
            formula_extra=extra, cov_type=cov_type,
        )
        absorbed = regression(
            df, "y", ["x", "z"], absorb_vars=groups, cov_type=cov_type
        )
        _assert_same_coef(absorbed, dummies)

    def test_weighted_absorb_matches_dummies(self):
        df = make_panel_df()
        dummies = regression(df, "y", ["x"], fes=["g", "h"], weight_var="w", cov_type="HC1")
        absorbed = regression(df, "y", ["x"], absorb_vars=["g", "h"], weight_var="w")
        _assert_same_coef(absorbed, dummies)

    def test_trend_is_absorbed(self):
        df = make_panel_df()
        dummies = regression(df, "y", ["x"], fes=["g"], trend="linear", cov_type="HC1")
        absorbed = regression(df, "y", ["x"], absorb_vars=["g"], trend="linear")
        _assert_same_coef(absorbed, dummies)

    def test_fes_dummies_are_absorbed(self):
        df = make_panel_df()
        dummies = regression(df, "y", ["x"], fes=["g", "h"], cov_type="HC1")
        absorbed = regression(df, "y", ["x"], fes=["h"], absorb_vars=["g"])
        _assert_same_coef(absorbed, dummies)

    def test_no_intercept_absorb_matches_dummies(self):
        df = make_panel_df()
        dummies = regression(df, "y", ["x"], fes=["g"], cov_type="HC1")
        absorbed = regression(df, "y", ["x"], absorb_vars=["g"], intercept=False)
        _assert_same_coef(absorbed, dummies)

    def test_cluster_not_nested_matches_dummies(self):
        df = make_panel_df()
        dummies = regression(df, "y", ["x"], fes=["g"], cluster_var="k")
        absorbed = regression(df, "y", ["x"], absorb_vars=["g"], cluster_var="k")
        assert np.allclose(_coef(absorbed)[:2], _coef(dummies)[:2], atol=1e-8)

    def test_cluster_nested_effects_not_counted(self):
        df = make_panel_df()
        absorbed = regression(df, "y", ["x"], absorb_vars=["g"], cluster_var="c")
        # Nested effects are excluded from K: same as clustering the
        # within-transformed data directly.
        d = df.copy()
        for v in ["y", "x"]:
            d[v] = absorb(df, ["g"], v)
        direct = regression(d, "y", ["x"], cluster_var="c")
        assert np.allclose(_coef(absorbed)[:2], _coef(direct)[:2], atol=1e-8)

    @pytest.mark.parametrize("cov_type", ["HC2", "HC3"])
    def test_leverage_cov_types_rejected(self, cov_type):
        df = make_panel_df()
        with pytest.raises(ValueError, match="absorbed"):
            regression(df, "y", ["x"], absorb_vars=["g"], cov_type=cov_type)

    def test_default_cov_type(self):
        df = make_panel_df()
        assert regression(df, "y", ["x"]).results.cov_type == "HC3"
        assert regression(df, "y", ["x"], absorb_vars=["g"]).results.cov_type == "HC1"

    def test_formula_extra_new_variable(self):
        df = make_panel_df()
        actual = regression(df, "y", ["x"], formula_extra="z + np.log(w)")
        expected = formula_regression(df, "y ~ x + z + np.log(w)")
        assert np.allclose(actual.results.params, expected.results.params)

    def test_formula_extra_missing_values_with_cluster(self):
        df = make_panel_df()
        df.loc[[1, 4, 9], "z"] = np.nan
        actual = regression(df, "y", ["x"], formula_extra="z", cluster_var="k")
        assert actual.results.nobs == len(df) - 3


class TestDemeanSeparate:
    def test_matches_dummy_residuals_unbalanced(self):
        df = make_panel_df()
        actual = demean_separate(df, ["x"], ["g", "h"])
        expected = sm.OLS(
            df["x"], patsy.dmatrix("C(g) + C(h)", df, return_type="dataframe")
        ).fit().resid
        assert np.allclose(actual["x"], expected, atol=1e-8)

    def test_prefix_keeps_original(self):
        df = make_panel_df()
        actual = demean_separate(df, ["x"], ["g"], prefix="dm")
        assert np.allclose(actual["x"], df["x"])
        assert np.allclose(actual.groupby("g")["dm_x"].mean(), 0.0, atol=1e-10)


class TestWeightRegParamsResults:
    def test_uses_attached_robust_cov(self):
        df = make_regression_df()
        res = regression(df, "y", ["x", "z"], cov_type="HC1").results
        w = np.array([0.0, 1.0, 1.0])
        x, se = weight_regression_params(w, results=res)
        assert np.isclose(x, res.params[1] + res.params[2])
        assert np.isclose(se, np.sqrt(w @ res.cov_params() @ w), atol=1e-12)

    def test_mv_ols_scaled_by_sample_size(self):
        df = make_regression_df()
        df.loc[[0, 1], "y"] = np.nan
        res = mv_ols(df.copy(), ["y", "z"], ["const", "x"]).results
        x, se = sum_regression_params([2], results=res)  # params[1, 0]: x in y-eq
        assert np.isclose(x, res.params[1, 0])
        assert np.isclose(se, res.HC0_se[1, 0], atol=1e-12)


class TestAbsorbConvergence:
    def test_large_scale_converges(self):
        df = make_panel_df()
        df["big"] = 1e8 * df["x"]
        out = absorb(df, ["g", "h"], "big", restore_mean=False)
        assert np.allclose(out / 1e8, absorb(df, ["g", "h"], "x", restore_mean=False))

    def test_tiny_weights_match_unit_scale_without_mutating_input(self):
        df = make_panel_df()
        original = df.copy(deep=True)
        expected = absorb(df, ["g", "h"], "x", weight_var="w", max_iter=100)

        df["w"] *= 1e-20
        tiny_weights = df.copy(deep=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            actual = absorb(df, ["g", "h"], "x", weight_var="w", max_iter=100)

        np.testing.assert_allclose(actual, expected, atol=1e-10)
        pd.testing.assert_frame_equal(df, tiny_weights)
        np.testing.assert_allclose(df["w"], original["w"] * 1e-20)

    def test_max_iter_warns(self):
        df = make_panel_df()
        with pytest.warns(RuntimeWarning, match="did not converge"):
            absorb(df, ["g", "h"], "x", max_iter=1)
