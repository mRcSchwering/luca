#!/usr/bin/env bash
#
# Start tensorboard
#
uv run --no-sync tensorboard --logdir ./runs --bind_all "$@"