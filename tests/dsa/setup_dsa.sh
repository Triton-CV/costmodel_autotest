#!/bin/bash

DOWNLOAD_REPO="$1"
BRANCH=master
REPO_DIR="./triton_ascend_kernels"

TEST_TO_COPY="./test_wrappers/test_dsa_lightning_indexer.py"

if [[ -z "${PATH_TO_SET_ENV:-}" ]]; then
    echo "PATH_TO_SET_ENV is not set" >&2
    exit 1
fi

source "$PATH_TO_SET_ENV"
source /data/set_proxy.bash

if [[ "$DOWNLOAD_REPO" == "true" ]]; then
    rm -rf "$REPO_DIR"
    git clone -b "$BRANCH" https://gitcode.com/Ascend/triton-ascend-kernels.git "$REPO_DIR"

    cp -r $TEST_TO_COPY $REPO_DIR/tests/attention/
else
    cd "$REPO_DIR"

    git fetch origin "$BRANCH"
    git checkout "$BRANCH"
    git reset --hard "origin/$BRANCH"
    git clean -fdx

    cp -r ../$TEST_TO_COPY ./tests/attention/
fi