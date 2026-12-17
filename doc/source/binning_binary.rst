Optimal binning with binary target
==================================

.. autoclass:: optbinning.OptimalBinning
   :members:
   :inherited-members:
   :show-inheritance:

Custom numerical prebinning
--------------------------

Pass a scikit-learn cloneable estimator as ``prebinning_estimator`` to
propose numerical cuts. With the default ``None``, OptBinning uses
``prebinning_method`` as usual. The same interface is available on
``ContinuousOptimalBinning``.

The provider implements ``fit(x, y, sample_weight=None)`` and exposes
``splits_`` after fitting. It receives copies of the clean one-dimensional
training arrays and their effective sample weights. The fitted clone is
available as ``prebinning_estimator_``.

Cuts must be finite, strictly increasing and inside the training range.
Return at most ``max_n_prebins - 1`` cuts. An empty array proposes one bin.
The provider controls candidate sizes. OptBinning refines the cuts and checks
the final-bin constraints. Custom providers require numerical inputs and
cannot be combined with user splits or additional prebinning keyword arguments.

For a runnable k-means example, see:

.. literalinclude:: ../../examples/kmeans_prebinning.py
   :language: python

In a ``BinningProcess``, pass the provider through the variable's
``binning_fit_params``. Pickle preserves the fitted provider when its class
is importable. The JSON export preserves the fitted binning table.
