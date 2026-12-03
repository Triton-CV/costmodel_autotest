#!/bin/bash
source /data/b60119460/set_env.sh
source /data/set_proxy.bash

DOWNLOAD_REPO="$1"
BRANCH=hw/950-perf
REPO_DIR="./mojo_opset"

if [[ "$DOWNLOAD_REPO" == "true" ]]; then
    rm -rf "$REPO_DIR"
    git clone -b "$BRANCH" https://github.com/XPU-Forces/mojo_opset.git "$REPO_DIR"

    cp -r ./resources/test_flex_attention_mfu_ext.py $REPO_DIR/mojo_opset/tests/perf/
else
    cd "$REPO_DIR"

    git fetch origin "$BRANCH"
    git checkout "$BRANCH"
    git reset --hard "origin/$BRANCH"
    git clean -fdx

    cp -r ../resources/test_flex_attention_mfu_ext.py ./mojo_opset/tests/perf/
fi