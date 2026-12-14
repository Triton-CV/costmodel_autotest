#!/bin/bash

DOWNLOAD_REPO="$1"
BRANCH=hw/950-perf
REPO_DIR="./mojo_opset"

if [[ -z "${EXT_TEST_SCRIPT_PATH:-}" ]]; then
    echo "EXT_TEST_SCRIPT_PATH is not set" >&2
    exit 1
fi

if [[ -z "${PATH_TO_SET_ENV:-}" ]]; then
    echo "PATH_TO_SET_ENV is not set" >&2
    exit 1
fi

source "$PATH_TO_SET_ENV"
source /data/set_proxy.bash

if [[ "$DOWNLOAD_REPO" == "true" ]]; then
    rm -rf "$REPO_DIR"
    git clone -b "$BRANCH" https://github.com/XPU-Forces/mojo_opset.git "$REPO_DIR"

    cp -r $EXT_TEST_SCRIPT_PATH $REPO_DIR/mojo_opset/tests/perf/
else
    cd "$REPO_DIR"

    git fetch origin "$BRANCH"
    git checkout "$BRANCH"
    git reset --hard "origin/$BRANCH"
    git clean -fdx

    cp -r $EXT_TEST_SCRIPT_PATH ./mojo_opset/tests/perf/
fi