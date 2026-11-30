"""
Binning process testing.
"""

# Guillermo Navas-Palencia <g.navas.palencia@gmail.com>
# Copyright (C) 2020

import os

import pandas as pd
import numpy as np

from pytest import approx, fixture, mark, raises

from contextlib import redirect_stdout

from optbinning import BinningProcess
from optbinning import ContinuousOptimalBinning
from optbinning import ContinuousOptimalPWBinning
from optbinning import MulticlassOptimalBinning
from optbinning import OptimalBinning
from optbinning import OptimalPWBinning
from optbinning.binning.binning_process import _check_selection_criteria
from optbinning.binning.binning_process import resolve_target_dtype
from sklearn.base import TransformerMixin, clone
from sklearn.datasets import load_breast_cancer
from sklearn.datasets import load_diabetes
from sklearn.datasets import load_wine
from sklearn.exceptions import NotFittedError
from sklearn.utils.multiclass import type_of_target
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from tests.datasets import load_boston


data = load_breast_cancer()

variable_names = data.feature_names
X = data.data
y = data.target


def test_params():
    with raises(TypeError):
        process = BinningProcess(variable_names=1)
        process.fit(X, y)

    with raises(ValueError):
        process = BinningProcess(variable_names=[], max_n_prebins=-2)
        process.fit(X, y)

    with raises(ValueError):
        process = BinningProcess(variable_names=[], min_prebin_size=0.6)
        process.fit(X, y)

    with raises(ValueError):
        process = BinningProcess(variable_names=[], min_n_bins=-2)
        process.fit(X, y)

    with raises(ValueError):
        process = BinningProcess(variable_names=[], max_n_bins=-2.2)
        process.fit(X, y)

    with raises(ValueError):
        process = BinningProcess(variable_names=[], min_n_bins=3, max_n_bins=2)
        process.fit(X, y)

    with raises(ValueError):
        process = BinningProcess(variable_names=[], min_bin_size=0.6)
        process.fit(X, y)

    with raises(ValueError):
        process = BinningProcess(variable_names=[], max_bin_size=-0.6)
        process.fit(X, y)

    with raises(ValueError):
        process = BinningProcess(variable_names=[], min_bin_size=0.5,
                                 max_bin_size=0.3)
        process.fit(X, y)

    with raises(ValueError):
        process = BinningProcess(variable_names=[], max_pvalue=1.1)
        process.fit(X, y)

    with raises(ValueError):
        process = BinningProcess(variable_names=[],
                                 max_pvalue_policy="new_policy")
        process.fit(X, y)

    with raises(TypeError):
        process = BinningProcess(variable_names=[], selection_criteria=[])
        process.fit(X, y)

    with raises(TypeError):
        process = BinningProcess(variable_names=[],
                                 categorical_variables={})
        process.fit(X, y)

    with raises(TypeError):
        process = BinningProcess(variable_names=[],
                                 categorical_variables=[1, 2])
        process.fit(X, y)

    with raises(TypeError):
        process = BinningProcess(variable_names=[], special_codes={1, 2, 3})
        process.fit(X, y)

    with raises(ValueError):
        process = BinningProcess(variable_names=[], split_digits=9)
        process.fit(X, y)

    with raises(TypeError):
        process = BinningProcess(variable_names=[], binning_fit_params=[1, 2])
        process.fit(X, y)

    with raises(TypeError):
        process = BinningProcess(variable_names=[],
                                 binning_transform_params=[1, 2])
        process.fit(X, y)

    with raises(ValueError):
        process = BinningProcess(variable_names=[], n_jobs="all")
        process.fit(X, y)

    with raises(TypeError):
        process = BinningProcess(variable_names=[], verbose=1)
        process.fit(X, y)


def test_selection_criteria():
    with raises(ValueError):
        selection_criteria = {"new_metric": {"min": 0}}
        process = BinningProcess(variable_names=[],
                                 selection_criteria=selection_criteria)
        process.fit(X, y)

    with raises(TypeError):
        selection_criteria = {"iv": ["min", 0]}
        process = BinningProcess(variable_names=[],
                                 selection_criteria=selection_criteria)
        process.fit(X, y)

    with raises(ValueError):
        selection_criteria = {"iv": {"min": -10}}
        process = BinningProcess(variable_names=[],
                                 selection_criteria=selection_criteria)
        process.fit(X, y)

    with raises(ValueError):
        selection_criteria = {"quality_score": {"max": 10}}
        process = BinningProcess(variable_names=[],
                                 selection_criteria=selection_criteria)
        process.fit(X, y)

    with raises(ValueError):
        selection_criteria = {"iv": {"strategy": "new_strategy"}}
        process = BinningProcess(variable_names=[],
                                 selection_criteria=selection_criteria)
        process.fit(X, y)

    with raises(ValueError):
        selection_criteria = {"iv": {"top": -2}}
        process = BinningProcess(variable_names=[],
                                 selection_criteria=selection_criteria)
        process.fit(X, y)

    with raises(ValueError):
        selection_criteria = {"iv": {"top": 1.1}}
        process = BinningProcess(variable_names=[],
                                 selection_criteria=selection_criteria)
        process.fit(X, y)

    with raises(KeyError):
        selection_criteria = {"iv": {"new_threshold": 2}}
        process = BinningProcess(variable_names=[],
                                 selection_criteria=selection_criteria)
        process.fit(X, y)


def test_default():
    process = BinningProcess(variable_names)
    process.fit(X, y, check_input=True)

    with raises(TypeError):
        process.get_binned_variable(1)

    with raises(ValueError):
        process.get_binned_variable("new_variable")

    optb = process.get_binned_variable("mean radius")

    assert optb.status == "OPTIMAL"
    assert optb.splits == approx([11.42500019, 12.32999992, 13.09499979,
                                  13.70499992, 15.04500008, 16.92500019],
                                 rel=1e-6)

    optb.binning_table.build()
    assert optb.binning_table.iv == approx(5.04392547, rel=1e-6)


def test_default_pandas():
    df = pd.DataFrame(data.data, columns=data.feature_names)

    process = BinningProcess(variable_names)

    with raises(TypeError):
        process.fit(df.to_dict(), y, check_input=True)

    process.fit(df, y, check_input=True)

    optb = process.get_binned_variable("mean radius")

    assert optb.status == "OPTIMAL"
    assert optb.splits == approx([11.42500019, 12.32999992, 13.09499979,
                                  13.70499992, 15.04500008, 16.92500019],
                                 rel=1e-6)

    optb.binning_table.build()
    assert optb.binning_table.iv == approx(5.04392547, rel=1e-6)


def test_default_disk_csv():
    process = BinningProcess(variable_names, verbose=True)

    with raises(ValueError):
        process.fit_disk(input_path="tests/data/breast_cancer.txt",
                         target="target")

    with raises(TypeError):
        process.fit_disk(input_path="tests/data/breast_cancer.csv", target=0)

    process.fit_disk(input_path="tests/data/breast_cancer.csv",
                     target="target")

    optb = process.get_binned_variable("mean radius")

    assert optb.status == "OPTIMAL"
    assert optb.splits == approx([11.42500019, 12.32999992, 13.09499979,
                                  13.70499992, 15.04500008, 16.92500019],
                                 rel=1e-6)


def test_default_disk_parquet():
    process = BinningProcess(variable_names, verbose=True)
    process.fit_disk(input_path="tests/data/breast_cancer.parquet",
                     target="target")

    optb = process.get_binned_variable("mean radius")

    assert optb.status == "OPTIMAL"
    assert optb.splits == approx([11.42500019, 12.32999992, 13.09499979,
                                  13.70499992, 15.04500008, 16.92500019],
                                 rel=1e-6)


def test_default_from_dict():
    df = pd.DataFrame(data.data, columns=data.feature_names)

    dict_optb = {}
    for name in variable_names:
        optb = OptimalBinning(name=name, dtype="numerical")
        optb.fit(df[name], y)
        dict_optb[name] = optb

    process = BinningProcess(variable_names, verbose=True)

    with raises(TypeError):
        process.fit_from_dict(list(dict_optb.values()))

    with raises(ValueError):
        dict_optb2 = dict_optb.copy()
        dict_optb2.pop("mean radius")
        process.fit_from_dict(dict_optb2)

    process.fit_from_dict(dict_optb)

    optb = process.get_binned_variable("mean radius")

    assert optb.status == "OPTIMAL"
    assert optb.splits == approx([11.42500019, 12.32999992, 13.09499979,
                                  13.70499992, 15.04500008, 16.92500019],
                                 rel=1e-6)


def test_fit_from_dict_uses_inferred_dtype(capsys):
    # With dtype=None the resolved dtype lives in _dtype, not dtype.
    names = variable_names[:3]
    df = pd.DataFrame(X, columns=variable_names)

    dict_optb = {}
    for name in names:
        optb = OptimalBinning(name=name, dtype=None)
        optb.fit(df[name], y)
        dict_optb[name] = optb

    process = BinningProcess(names)
    process.fit_from_dict(dict_optb)
    process.information(print_level=1)

    out = capsys.readouterr().out
    line = next(line for line in out.splitlines()
                if "Number of numerical" in line)
    assert int(line.split()[-1]) == len(names)


def test_auto_modes():
    df = pd.DataFrame(data.data, columns=data.feature_names)

    binning_fit_params0 = {v: {"monotonic_trend": "auto", "solver": "mip"}
                           for v in data.feature_names}

    binning_fit_params1 = {v: {"monotonic_trend": "auto_heuristic",
                               "solver": "mip"}
                           for v in data.feature_names}

    binning_fit_params2 = {v: {"monotonic_trend": "auto", "solver": "cp"}
                           for v in data.feature_names}

    binning_fit_params3 = {v: {"monotonic_trend": "auto_heuristic",
                               "solver": "cp"}
                           for v in data.feature_names}

    process0 = BinningProcess(variable_names,
                              binning_fit_params=binning_fit_params0)

    process1 = BinningProcess(variable_names,
                              binning_fit_params=binning_fit_params1)

    process2 = BinningProcess(variable_names,
                              binning_fit_params=binning_fit_params2)

    process3 = BinningProcess(variable_names,
                              binning_fit_params=binning_fit_params3)

    process0.fit(df, y)
    process1.fit(df, y)
    process2.fit(df, y)
    process3.fit(df, y)

    assert process0.summary().iv.sum() == process1.summary().iv.sum()
    assert process2.summary().iv.sum() == process3.summary().iv.sum()
    assert process0.summary().iv.sum() == process2.summary().iv.sum()


def test_incorrect_target_type():
    variable_names = ["var_{}".format(i) for i in range(2)]
    X = np.zeros((2, 2))
    y = np.array([[1, 2], [3, 1]])
    process = BinningProcess(variable_names)

    with raises(ValueError):
        process.fit(X, y)


def test_categorical_variables():
    data = load_boston()

    variable_names = data.feature_names
    X = data.data
    y = data.target

    process = BinningProcess(variable_names, categorical_variables=["CHAS"])
    process.fit(X, y, check_input=True)

    df_summary = process.summary()
    assert df_summary[
        df_summary.name == "CHAS"]["dtype"].values[0] == "categorical"


def test_variable_names_none_dataframe():
    # variable_names=None infers column names from a DataFrame at fit time.
    # See GH issue #343.
    df = pd.DataFrame(data.data, columns=data.feature_names)

    process = BinningProcess(variable_names=None)
    process.fit(df, y)

    assert process._variable_names == list(data.feature_names)

    optb = process.get_binned_variable("mean radius")
    assert optb.status == "OPTIMAL"


def test_variable_names_none_array():
    # variable_names=None with a plain ndarray falls back to x0, x1, ...
    process = BinningProcess(variable_names=None)
    process.fit(X, y)

    expected = ["x{}".format(i) for i in range(X.shape[1])]
    assert process._variable_names == expected

    optb = process.get_binned_variable("x0")
    assert optb.status == "OPTIMAL"


def test_variable_names_none_disk():
    # fit_disk cannot infer variable_names from a file path.
    process = BinningProcess(variable_names=None)

    with raises(ValueError):
        process.fit_disk(input_path="tests/data/breast_cancer.csv",
                         target="target")

def test_transformer_mixin():
    # BinningProcess is a proper sklearn TransformerMixin. See GH issue #343.
    assert isinstance(BinningProcess(variable_names), TransformerMixin)

    process = BinningProcess(variable_names)

    # Preserve the existing fit_transform options, including metric and weights.
    Xt = process.fit_transform(X, y, metric="woe")
    assert Xt.shape == X.shape

    # clone/get_params/set_params still work with the mixin added.
    process2 = clone(process)
    assert list(process2.get_params()["variable_names"]) == list(
        variable_names)

    # works as a Pipeline step
    pipe = Pipeline([("bp", BinningProcess(variable_names)),
                     ("clf", LogisticRegression())])
    pipe.fit(X, y)
    assert pipe.predict(X).shape == (X.shape[0],)



def test_transformer_mixin_pandas_output():
    names = list(variable_names[:2])
    frame = pd.DataFrame(X[:, :2], columns=names,
                         index=pd.Index(range(1000, 1000 + len(y)), name="row"))
    process = BinningProcess(
        names, selection_criteria={"iv": {"strategy": "highest", "top": 1}}
    ).set_output(transform="pandas")
    transformed = process.fit_transform(frame, y, metric="event_rate")
    assert isinstance(transformed, pd.DataFrame)
    assert list(transformed.columns) == list(process.get_support(names=True))
    assert transformed.shape == (len(y), 1)
    pd.testing.assert_index_equal(transformed.index, frame.index)
    expected = BinningProcess(
        names, selection_criteria={"iv": {"strategy": "highest", "top": 1}}
    ).fit_transform(frame, y, metric="event_rate")
    pd.testing.assert_frame_equal(transformed, expected)

    pipeline = Pipeline([("binning", BinningProcess(names)),
                         ("classifier", LogisticRegression())])
    pipeline.set_output(transform="pandas")
    pipeline.fit(frame, y)
    assert list(pipeline.named_steps["classifier"].feature_names_in_) == names
    assert pipeline.predict(frame).shape == (len(y),)

@fixture
def inferred_names_sample():
    x = np.repeat([0., 1., 2.], 40)
    y = np.concatenate([np.r_[np.zeros(40-n), np.ones(n)] for n in [5, 20, 35]])
    return pd.DataFrame({'a': x, 'b': x + 1}), y


def test_inferred_names_survive_input_check_and_refit(inferred_names_sample):
    frame, target = inferred_names_sample
    process = BinningProcess().fit(frame, target, check_input=True)
    assert list(process.get_feature_names_out()) == ['a', 'b']
    assert process.variable_names is None
    assert clone(process).variable_names is None
    process.fit(frame[['a']].rename(columns={'a': 'new'}), target)
    assert list(process.summary()['name']) == ['new']
    assert list(process.get_feature_names_out()) == ['new']
    assert list(process.transform(
        frame.rename(columns={'a': 'new'})).columns) == ['new']


def test_failed_refit_does_not_reuse_old_fit(inferred_names_sample):
    frame, target = inferred_names_sample
    process = BinningProcess().fit(frame, target)
    with raises(TypeError):
        process.fit("invalid", target)
    with raises(NotFittedError):
        process.transform(frame)


def test_explicit_names_snapshot(inferred_names_sample):
    frame, target = inferred_names_sample
    names = ['a', 'b']
    process = BinningProcess(names).fit(frame, target)
    names[0] = 'changed'
    assert list(process.get_support(names=True)) == ['a', 'b']


def test_fit_params():
    binning_fit_params = {"mean radius": {"max_n_bins": 4}}

    process = BinningProcess(variable_names=variable_names,
                             binning_fit_params=binning_fit_params)
    process.fit(X, y)

    optb = process.get_binned_variable("mean radius")

    assert optb.status == "OPTIMAL"
    assert len(optb.splits) <= 4


def test_default_transform():
    process = BinningProcess(variable_names)
    with raises(NotFittedError):
        process.transform(X, metric="woe")

    process.fit(X, y)

    with raises(ValueError):
        X_transform = process.transform(X[:, :3], metric="woe")

    X_transform = process.transform(X)

    optb = OptimalBinning()
    x = X[:, 5]
    optb.fit(x, y)

    assert optb.transform(x, metric="woe") == approx(
        X_transform[:, 5], rel=1e-6)


def test_default_transform_pandas():
    df = pd.DataFrame(data.data, columns=data.feature_names)

    process = BinningProcess(variable_names)
    process.fit(df, y)

    with raises(TypeError):
        X_transform = process.transform(df.to_dict(), metric="woe")

    X_transform = process.transform(df, metric="woe")

    optb = OptimalBinning()
    x = X[:, 5]
    optb.fit(x, y)

    assert optb.transform(x, metric="woe") == approx(
        X_transform.values[:, 5], rel=1e-6)


def test_selection_criteria_iv_continuous():
    # "iv" was not accepted as a selection_criteria metric for continuous
    # targets, even though ContinuousBinningTable already exposes it via
    # its .iv property (same as the binary case). See GH issue #307.
    data = load_boston()
    variable_names = data.feature_names
    X = data.data
    y = data.target

    process = BinningProcess(variable_names)
    process.fit(X, y)

    summary = process.summary()
    assert "iv" in summary.columns

    for name in variable_names:
        optb = process.get_binned_variable(name)
        row_iv = summary.loc[summary["name"] == name, "iv"].iloc[0]
        assert row_iv == approx(optb.binning_table.iv, rel=1e-6)

    # selection_criteria on "iv" must work for continuous targets exactly
    # like it already does for binary/multiclass metrics.
    selection_criteria = {"iv": {"min": 4.0}}
    process = BinningProcess(variable_names=variable_names,
                             selection_criteria=selection_criteria)
    process.fit(X, y)

    summary = process.summary()
    assert summary.loc[summary["selected"], "iv"].min() >= 4.0
    assert summary.loc[~summary["selected"], "iv"].max() < 4.0
    assert summary["selected"].sum() > 0
    assert summary["selected"].sum() < len(summary)


def test_default_transform_continuous():
    data = load_boston()
    variable_names = data.feature_names
    X = data.data
    y = data.target

    process = BinningProcess(variable_names)
    process.fit(X, y)
    X_transform = process.transform(X, metric="mean")

    optb = process.get_binned_variable(variable_names[0])
    assert isinstance(optb, ContinuousOptimalBinning)

    optb = ContinuousOptimalBinning()
    x = X[:, 5]
    optb.fit(x, y)
    assert optb.transform(x, metric="mean") == approx(
        X_transform[:, 5], rel=1e-6)


def test_default_transform_multiclass():
    data = load_wine()
    variable_names = data.feature_names
    X = data.data
    y = data.target

    process = BinningProcess(variable_names)
    process.fit(X, y)
    X_transform = process.transform(X, metric="mean_woe")

    optb = process.get_binned_variable(variable_names[0])
    assert isinstance(optb, MulticlassOptimalBinning)

    optb = MulticlassOptimalBinning()
    x = X[:, 5]
    optb.fit(x, y)
    assert optb.transform(x, metric="mean_woe") == approx(
        X_transform[:, 5], rel=1e-6)


def test_default_transform_disk():
    input_csv = "tests/data/breast_cancer.csv"
    input_parquet = "tests/data/breast_cancer.parquet"
    output_csv = "tests/results/breast_cancer_woe.csv"

    process = BinningProcess(variable_names, verbose=True)
    process.fit_disk(input_path=input_parquet, target="target")

    with raises(ValueError):
        process.transform_disk(input_path=input_parquet,
                               output_path=output_csv, chunksize=1000)

    with raises(ValueError):
        process.transform_disk(input_path=input_csv, output_path=output_csv,
                               chunksize=0)

    if os.path.exists(output_csv):
        os.remove(output_csv)

    process.transform_disk(input_path=input_csv, output_path=output_csv,
                           chunksize=100)


def test_default_fit_transform():
    process = BinningProcess(variable_names)
    X_transform = process.fit_transform(X, y, metric="indices")

    optb = OptimalBinning()
    x = X[:, 5]
    optb.fit(x, y)

    assert optb.transform(x, metric="indices") == approx(
        X_transform[:, 5])


def test_default_fit_transform_no_selected_variables():
    selection_criteria = {"quality_score": {"min": 0.99}}
    process = BinningProcess(variable_names,
                             selection_criteria=selection_criteria)

    X_transform = process.fit_transform(X, y, metric="event_rate")
    assert X_transform == approx(np.empty(0).reshape((X.shape[0], 0)))


def test_default_fit_transform_disk():
    input_csv = "tests/data/breast_cancer.csv"
    output_csv = "tests/results/breast_cancer_woe_2.csv"

    process = BinningProcess(variable_names, verbose=True)
    process.fit_transform_disk(input_path=input_csv, output_path=output_csv,
                               target="target", chunksize=100)


def test_binning_transform_params():
    btp = {variable_names[0]: {"metric": "bins"},
           variable_names[1]: {"metric": "woe"}}

    process = BinningProcess(variable_names[:3],
                             binning_transform_params=btp)

    with raises(ValueError):
        X_transform = process.fit_transform(X[:, :3], y)


def test_binning_transform_params_indices_mix():
    # A per-variable metric override combined with a call-level
    # metric="indices" request must raise instead of silently truncating the
    # override metric (e.g. WoE) into a plausible yet incorrect bin index.
    # See GH #447.
    btp = {variable_names[0]: {"metric": "woe"}}

    process = BinningProcess(variable_names[:3],
                             binning_transform_params=btp)
    process.fit(X[:, :3], y)

    with raises(ValueError):
        process.transform(X[:, :3], metric="indices")


def test_binning_transform_params_indices_mix_disk():
    # Same incompatibility as test_binning_transform_params_indices_mix but
    # through transform_disk, whose mixed-metric check runs before any chunk
    # is read or written. See GH #447.
    input_parquet = "tests/data/breast_cancer.parquet"
    output_csv = "tests/results/breast_cancer_indices_mix.csv"

    btp = {variable_names[0]: {"metric": "woe"}}
    process = BinningProcess(variable_names, binning_transform_params=btp)
    process.fit_disk(input_path=input_parquet, target="target")

    with raises(ValueError):
        process.transform_disk(input_path=input_parquet,
                               output_path=output_csv, chunksize=1000,
                               metric="indices")

    assert not os.path.exists(output_csv)


def test_binning_transform_params_no_leak():
    # A per-variable override in binning_transform_params must not leak
    # into the next variable's default. See GH #355.
    X3 = X[:, :3].copy()
    X3[:5, 1] = np.nan  # only variable_names[1] has missing values

    btp = {variable_names[0]: {"metric_missing": 99.0}}

    process = BinningProcess(variable_names[:3],
                             binning_transform_params=btp)
    process.fit(X3, y)
    x_transform = process.transform(X3, metric="woe")

    baseline = BinningProcess(variable_names[:3])
    baseline.fit(X3, y)
    x_transform_baseline = baseline.transform(X3, metric="woe")

    # variable_names[1]'s missing rows must use the global default
    # (metric_missing=0), not variable_names[0]'s 99.0 override.
    assert x_transform[:5, 1] == approx(x_transform_baseline[:5, 1])
    assert (x_transform[:5, 1] == 0).all()


def test_update_binned_variable():
    process = BinningProcess(variable_names)
    process.fit(X, y, check_input=True)

    optb = OptimalPWBinning()
    x = X[:, 5]
    optb.fit(x, y)

    with raises(TypeError):
        process.update_binned_variable(1, optb)

    with raises(ValueError):
        process.update_binned_variable('new_variable', optb)

    with raises(TypeError):
        process.update_binned_variable('mean compactness', None)

    with raises(TypeError):
        coptb = ContinuousOptimalPWBinning()
        coptb.fit(x, y)
        process.update_binned_variable('mean compactness', coptb)

    with raises(ValueError):
        optb = OptimalPWBinning(name="new_name")
        optb.fit(x, y)
        process.update_binned_variable('mean compactness', optb)

    with raises(ValueError):
        optb = OptimalPWBinning(name='mean compactness')
        optb.fit(x, y)
        process.update_binned_variable('mean radius', optb)


def test_information():
    data = load_breast_cancer()

    variable_names = data.feature_names
    X = data.data
    y = data.target

    process = BinningProcess(variable_names)
    process.fit(X, y, check_input=True)

    with raises(ValueError):
        process.information(print_level=-1)

    with open("tests/results/test_binning_process_information.txt", "w") as f:
        with redirect_stdout(f):
            process.information(print_level=0)
            process.information(print_level=1)
            process.information(print_level=2)


def test_summary_get_support():
    data = load_breast_cancer()

    variable_names = data.feature_names
    X = data.data
    y = data.target

    selection_criteria = {"iv": {"min": 0.1, "max": 0.6,
                                 "strategy": "highest", "top": 10}}

    process = BinningProcess(variable_names=variable_names,
                             selection_criteria=selection_criteria)

    with raises(ValueError):
        process.summary()

    with raises(ValueError):
        process.get_support()

    process.fit(X, y, check_input=True)

    assert isinstance(process.summary(), pd.DataFrame)

    with raises(ValueError):
        process.get_support(indices=True, names=True)

    assert all(process.get_support() == [
        False, False, False, False, False, False, False, False, False, True,
        False,  True, False, False,  True, False, False, False, True,  True,
        False, False, False, False, False, False, False, False, False,  True])
    assert process.get_support(indices=True) == approx([9, 11, 14, 18, 19, 29])
    assert all(process.get_support(names=True) == [
        'mean fractal dimension', 'texture error', 'smoothness error',
        'symmetry error', 'fractal dimension error',
        'worst fractal dimension'])


def test_verbose():
    process = BinningProcess(variable_names, verbose=True)

    with open("tests/results/test_binning_process_verbose.txt", "w") as f:
        with redirect_stdout(f):
            process.fit(X, y, check_input=True)


def test_dataframe_index():
    process = BinningProcess(variable_names)
    X_train = pd.DataFrame(X, columns=variable_names, index=[2 * i for i in range(len(X))])
    X_transform = process.fit_transform(X_train, y, metric="indices")
    pd.testing.assert_index_equal(X_train.index, X_transform.index)


def test_get_feature_names_out():
    """Test get_feature_names_out method for sklearn compatibility (issue #382)."""
    process = BinningProcess(variable_names)

    # Should raise NotFittedError before fitting
    with raises(NotFittedError):
        process.get_feature_names_out()

    process.fit(X, y)

    # Test basic functionality
    feature_names_out = process.get_feature_names_out()
    assert isinstance(feature_names_out, np.ndarray)
    assert feature_names_out.dtype.kind in ('U', 'O')  # string or object dtype

    # Should return same result as get_support(names=True)
    assert all(feature_names_out == process.get_support(names=True))

    # With no selection criteria, all variables should be selected
    assert len(feature_names_out) == len(variable_names)


def test_get_feature_names_out_with_selection():
    """Test get_feature_names_out with selection_criteria."""
    selection_criteria = {"iv": {"min": 0.1, "max": 0.6,
                                 "strategy": "highest", "top": 10}}

    process = BinningProcess(variable_names=variable_names,
                             selection_criteria=selection_criteria)
    process.fit(X, y)

    feature_names_out = process.get_feature_names_out()

    # Should match get_support(names=True)
    assert all(feature_names_out == process.get_support(names=True))

    # Number of features should match selection criteria
    assert len(feature_names_out) == np.count_nonzero(process.get_support())

    # Verify specific selected features
    expected_names = [
        'mean fractal dimension', 'texture error', 'smoothness error',
        'symmetry error', 'fractal dimension error',
        'worst fractal dimension']
    assert all(feature_names_out == expected_names)


def test_get_feature_names_out_input_features_ignored():
    """Test that input_features parameter is ignored (sklearn API consistency)."""
    process = BinningProcess(variable_names)
    process.fit(X, y)

    # input_features should be ignored
    result_none = process.get_feature_names_out(input_features=None)
    result_with_input = process.get_feature_names_out(
        input_features=["a", "b", "c"])

    assert all(result_none == result_with_input)


def test_target_dtype_autodetect_unchanged():
    # type_of_target classifies an integer-valued continuous target
    # (e.g. load_diabetes().target) as "multiclass". Auto-detection
    # (target_dtype=None) must stay exactly as sklearn provides it. See
    # GH issue #296.
    data = load_diabetes()
    y = data.target

    assert type_of_target(y) == "multiclass"
    assert resolve_target_dtype(y) == "multiclass"

    with raises(ValueError):
        _check_selection_criteria({"woe": {"min": 0.01}}, "multiclass")


def test_target_dtype_explicit_override():
    # target_dtype overrides auto-detection entirely. See GH issue #296.
    data = load_diabetes()
    variable_names = data.feature_names
    X = data.data
    y = data.target

    assert resolve_target_dtype(y, "continuous") == "continuous"

    selection_criteria = {"woe": {"min": 0.01}}
    process = BinningProcess(variable_names=variable_names,
                             selection_criteria=selection_criteria,
                             target_dtype="continuous")
    process.fit(X, y)

    assert process._target_dtype == "continuous"
    summary = process.summary()
    assert "woe" in summary.columns

    # An integer-dtype target (e.g. load_wine()) is unaffected.
    y_wine = load_wine().target
    assert y_wine.dtype.kind == "i"
    assert resolve_target_dtype(y_wine) == "multiclass"


def test_target_dtype_invalid():
    with raises(ValueError):
        process = BinningProcess(variable_names=[], target_dtype="bad_value")
        process.fit(X, y)


@mark.parametrize('target', [[1, np.nan], [1, np.inf], [[1], [2]],
                             [], ['a', 'b'], [1+1j, 2+1j]])
def test_invalid_continuous_override(target):
    with raises((ValueError, TypeError)):
        resolve_target_dtype(target, 'continuous')


@mark.parametrize('target', [[0, 1, 2], [0.1, 0.7], [0, 0]])
def test_invalid_binary_override(target):
    with raises(ValueError):
        resolve_target_dtype(target, 'binary')


def test_reject_multiclass_sample_weight():
    X = pd.DataFrame({'x': np.tile(np.arange(3), 40)})
    y = np.tile(np.arange(3), 40)

    with raises(ValueError, match="does not support sample weight"):
        BinningProcess(['x']).fit(X, y, sample_weight=np.ones(y.size))
