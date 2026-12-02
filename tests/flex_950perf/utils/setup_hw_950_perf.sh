#!/bin/bash
source /data/set_proxy.bash

REPO_DIR="./mojo_opset"

rm -rf "$REPO_DIR"

git clone -b hw/950-perf https://github.com/XPU-Forces/mojo_opset.git "$REPO_DIR"

cp ./resources/test_flex_attention_mfu_ext.py ./mojo_opset/mojo_opset/tests/perf/

rm -rf "$REPO_DIR"