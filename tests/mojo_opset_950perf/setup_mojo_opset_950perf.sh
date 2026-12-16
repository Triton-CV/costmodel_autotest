#!/bin/bash

DOWNLOAD_REPO="$1"
BRANCH=hw/950-perf
REPO_DIR="./mojo_opset_test"

if [[ -z "${PATH_TO_SET_ENV:-}" ]]; then
    echo "PATH_TO_SET_ENV is not set" >&2
    exit 1
fi

source "$PATH_TO_SET_ENV"
source /data/set_proxy.bash

if [[ "$DOWNLOAD_REPO" == "true" ]]; then
    if [[ -z "${MOJO_OPSET_TEST_URL:-}" ]]; then
        echo "MOJO_OPSET_TEST_URL is not set" >&2
        exit 1
    fi

    rm -rf "$REPO_DIR"  
    git clone -b "$BRANCH" "$MOJO_OPSET_TEST_URL" "$REPO_DIR"

    cp -r /data/PytorchFile/Mojo_opset/dllm \
        "$REPO_DIR/mojo_opset/tests/specific_shape_perf_acc/test_data/"
else
    cd "$REPO_DIR"

    git fetch origin "$BRANCH"
    git checkout "$BRANCH"
    git reset --hard "origin/$BRANCH"
    git clean -fdx

    cp -r /data/PytorchFile/Mojo_opset/dllm ./mojo_opset/tests/specific_shape_perf_acc/test_data/
fi