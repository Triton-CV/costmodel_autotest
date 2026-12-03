#!/bin/bash
source /data/b60119460/set_env.sh
source /data/set_proxy.bash

DOWNLOAD_REPO="$1"
BRANCH=hw/950-perf
REPO_DIR="./mojo_opset_test"

if [[ "$DOWNLOAD_REPO" == "true" ]]; then
    rm -rf "$REPO_DIR"
    git clone -b "$BRANCH" https://... "$REPO_DIR"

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