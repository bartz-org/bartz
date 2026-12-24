# bartz/docs/examples/modal_higgs.py
#
# Copyright (c) 2026, The Bartz Contributors
#
# This file is part of bartz.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# /// script
# requires-python = ">=3.11"
# dependencies = ["bartz", "modal", "polars"]
# ///
"""Classify 1M HIGGS collision events with BART, on a cloud GPU with Modal.

Setup: install uv, then log in to Modal once with `uvx modal setup`.
Data: https://data.openml.org/datasets/0004/42769/dataset_42769.pq (82 MB)
Usage: uv run modal_higgs.py dataset_42769.pq
"""

import sys

import modal
import polars as pl

import bartz

app = modal.App('higgs-bart')
# same package versions as here, to exchange dataframes and arrays
image = modal.Image.debian_slim().uv_pip_install(
    f'bartz[cuda13]=={bartz.__version__}', f'polars=={pl.__version__}'
)
# storage in the cloud, which keeps the data for the next runs
volume = modal.Volume.from_name('higgs-bart', create_if_missing=True, version=2)


@app.function(image=image, gpu='L4', timeout=3600, volumes={'/data': volume})
def fit_and_predict():
    """Fit BART in the cloud; return predictions and truth on the test set."""
    # get data, shuffled because the file is sorted by class
    df = pl.read_parquet('/data/higgs.parquet')
    df = df.sample(fraction=1, shuffle=True, seed=0)
    x = df.drop('target')
    y = df['target'] == '1'

    # split into train/test sets
    n_test = 50_000
    n_train = len(df) - n_test
    x_train = x[:n_train]
    y_train = y[:n_train]
    x_test = x[n_train:]
    y_test = y[n_train:]

    # train BART and predict
    bart = bartz.Bart(x_train, y_train, outcome_type='binary', num_trees=500)
    y_pred = bart.predict(x_test)
    return y_pred, y_test.to_numpy()


def main():
    with modal.enable_output(), app.run():
        print('uploading the data, unless already there...')
        with volume.batch_upload(force=True) as batch:
            batch.put_file(sys.argv[1], 'higgs.parquet')
        y_pred, y_test = fit_and_predict.remote()

    print(f'test accuracy {((y_pred > 0.5) == y_test).mean():.1%}')
    print('to delete the data from the cloud: uvx modal volume delete higgs-bart')


if __name__ == '__main__':
    main()
