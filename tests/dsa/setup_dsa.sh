#!/bin/bash

DOWNLOAD_REPO="$1"
BRANCH=master
REPO_DIR="./triton-ascend-kernels"

if [[ -z "${PATH_TO_SET_ENV:-}" ]]; then
    echo "PATH_TO_SET_ENV is not set" >&2
    exit 1
fi

source "$PATH_TO_SET_ENV"
source /data/set_proxy.bash

if [[ "$DOWNLOAD_REPO" == "true" ]]; then
    rm -rf "$REPO_DIR"
    git clone -b "$BRANCH" https://gitcode.com/Ascend/triton-ascend-kernels.git "$REPO_DIR"
else
    cd "$REPO_DIR"

    git fetch origin "$BRANCH"
    git checkout "$BRANCH"
    git reset --hard "origin/$BRANCH"
    git clean -fdx
fi