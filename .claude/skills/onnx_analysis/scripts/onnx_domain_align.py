#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# /**************************************************************
#  * @Author: ljw
#  * @Date: 2026-04-19 10:14:11
#  * @Last Modified by: ljw
#  * @Last Modified time: 2026-04-21 14:34:02
#  **************************************************************/
import os
import sys
import json
import shutil
import argparse

import onnx
from onnx import checker
from loguru import logger

# Route log records to stdout so they interleave with the printed report in
# order. loguru's default sink is stderr, which would reorder the two streams
# relative to each other when both go to a terminal or a pipe.
logger.remove()
logger.add(sys.stdout,
           level="INFO",
           format="<green>{time:HH:mm:ss}</green> |"
                  "<cyan>{file}:{line}</cyan> | <level>{level: <7}</level> | <level>{message}</level>")

DEFAULT_CUSTOM_VERSION = 1
DEFAULT_CUSTOM_DOMAIN = "custom"

ALIGN_ONNX = "sim_align.onnx"

# sim.onnx -> sim_raw.onnx
RAW_SUFFIX = "_raw"

# Protobuf cannot serialize a message above 2 GiB, so anything close to it is
# written with the weights in a side file instead.
PROTOBUF_LIMIT = 2 * 1024 * 1024 * 1024


class AlignError(Exception):
    """Fatal error whose message is already fit to show the user."""


def load_node_list(meta_file):
    """Read the node names to rewrite out of the --meta json.

    An empty list is an error rather than a no-op: the caller asked for an
    alignment, and silently writing an unchanged copy would look like success
    while onnxruntime still cannot register a kernel.
    """
    try:
        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except json.JSONDecodeError as e:
        raise AlignError(f"--meta {meta_file} is not valid json: {e}") from e
    except OSError as e:
        raise AlignError(f"--meta {meta_file} could not be read: {e}") from e

    if not isinstance(meta, dict):
        raise AlignError(f"--meta {meta_file} must hold a json object, got {type(meta).__name__}")
    node_list = meta.get("name")
    if node_list is None:
        raise AlignError(f'--meta {meta_file} has no "name" key')
    if not isinstance(node_list, list):
        raise AlignError(f'--meta {meta_file} "name" must be a list, got {type(node_list).__name__}')
    if not node_list:
        raise AlignError(f'--meta {meta_file} "name" is empty, nothing to align')
    bad = [n for n in node_list if not isinstance(n, str) or not n]
    if bad:
        raise AlignError(f'--meta {meta_file} "name" holds {len(bad)} entry(ies) that are not a non-empty string')
    return node_list


def iter_all_nodes(graph):
    """Yield every node in `graph`, descending into attribute subgraphs.

    A custom op can sit inside an If / Loop / Scan body, and a flat pass over
    graph.node would leave it on the old domain while reporting success.
    """
    for node in graph.node:
        yield node
        for attr in node.attribute:
            if attr.HasField("g"):
                yield from iter_all_nodes(attr.g)
            for sub in attr.graphs:
                yield from iter_all_nodes(sub)


def save_model(model, output):
    """Save a model, falling back to external data past the protobuf limit."""
    out_dir = os.path.dirname(os.path.abspath(output))
    os.makedirs(out_dir, exist_ok=True)
    try:
        if model.ByteSize() >= PROTOBUF_LIMIT:
            raise ValueError("model exceeds the 2 GiB protobuf limit")
        onnx.save(model, output)
        return
    except Exception as e:  # noqa: BLE001
        logger.warning(f"inline save failed ({e}), retrying with external data")
    data_name = os.path.basename(output) + ".data"
    stale = os.path.join(out_dir, data_name)
    if os.path.exists(stale):
        # onnx appends to an existing data file, so a leftover from an earlier
        # run would silently inflate this one.
        os.remove(stale)
    onnx.save(model, output, save_as_external_data=True, all_tensors_to_one_file=True, location=data_name, size_threshold=1024)
    logger.info(f"weights written to external data file {data_name}")


def promote_align_onnx(onnxfile, align_path):
    """sim.onnx -> sim_raw.onnx, then sim_align.onnx -> sim.onnx.

    Downstream steps hardcode the original name, so the aligned model has to
    take it over. The original is kept under RAW_SUFFIX rather than deleted --
    it is the only copy of what the exporter actually produced.
    """
    raw_path = os.path.join(os.path.dirname(os.path.abspath(onnxfile)),
                            os.path.splitext(os.path.basename(onnxfile))[0] + RAW_SUFFIX + ".onnx")
    if os.path.exists(raw_path):
        # Second run: the original was already moved aside. Overwriting it with
        # the now-aligned sim.onnx would destroy the only untouched copy.
        raise AlignError(f"{raw_path} already exists, refusing to overwrite the original; "
                            f"the aligned model is at {align_path}")
    os.replace(onnxfile, raw_path)
    logger.info(f"original kept as {raw_path}")
    try:
        shutil.move(align_path, onnxfile)
    except OSError as e:
        # Put the original back rather than leave the pipeline with no sim.onnx.
        os.replace(raw_path, onnxfile)
        raise AlignError(f"could not move {align_path} to {onnxfile} ({e}), original restored") from e
    logger.info(f"aligned model promoted to {onnxfile}")
    return raw_path


def change_domain(onnxfile, out, node_list):
    """Rewrite the domain of every node named in `node_list` to "custom".

    Returns the path the aligned model ended up at. Raises AlignError if any
    requested node was not found -- a name that matches nothing means the meta
    and the model disagree, and saving a partially-aligned copy under the
    original's name would hide that.
    """
    model = onnx.load(onnxfile)

    wanted = set(node_list)
    seen = set()
    modified_count = 0
    for node in iter_all_nodes(model.graph):
        if node.name not in wanted:
            continue
        seen.add(node.name)
        if node.domain == DEFAULT_CUSTOM_DOMAIN:
            logger.info(f"node {node.name} is already on domain '{DEFAULT_CUSTOM_DOMAIN}', left alone")
            continue
        logger.info(f"Found node: {node.name}, old domain='{node.domain}' -> new domain='{DEFAULT_CUSTOM_DOMAIN}'")
        node.domain = DEFAULT_CUSTOM_DOMAIN
        modified_count += 1

    missing = sorted(wanted - seen)
    if missing:
        raise AlignError(f"{len(missing)} node(s) from the meta are not in {onnxfile}: {', '.join(missing[:5])}"
                            f"{' ...' if len(missing) > 5 else ''}")

    logger.info(f"Total modified nodes: {modified_count}")

    if DEFAULT_CUSTOM_DOMAIN != "":
        has_import = any(x.domain == DEFAULT_CUSTOM_DOMAIN for x in model.opset_import)
        if not has_import:
            model.opset_import.append(onnx.helper.make_opsetid(DEFAULT_CUSTOM_DOMAIN, DEFAULT_CUSTOM_VERSION))
            logger.info(f"Add opset import: domain={DEFAULT_CUSTOM_DOMAIN}, version={DEFAULT_CUSTOM_VERSION}")

    os.makedirs(out, exist_ok=True)
    align_path = os.path.join(out, ALIGN_ONNX)
    save_model(model, align_path)
    logger.info(f"Saved modified onnx to {align_path}")

    # Check the file, not the in-memory proto: check_model raises on a
    # ModelProto past 2 GiB, and only the path form follows external data.
    try:
        checker.check_model(align_path)
    except Exception as e:  # noqa: BLE001
        raise AlignError(f"the aligned model does not pass onnx checker: {e}") from e
    logger.info("ONNX model check passed!")

    return align_path


def main():
    parser = argparse.ArgumentParser(
        description="force the domain of the custom-op nodes listed in --meta to "
                    f'"{DEFAULT_CUSTOM_DOMAIN}", then take over the original name'
    )
    parser.add_argument("--onnx", type=str, required=True, help="onnx file to align")
    parser.add_argument("--meta", type=str, required=True, help="json holding the node names to rewrite, as written by onnx_op_stats.py")
    parser.add_argument("--out", type=str, required=True, help=f"output directory for {ALIGN_ONNX}")
    args = parser.parse_args()

    if not os.path.isfile(args.onnx):
        parser.error(f"--onnx {args.onnx} is not a file")
    if not os.path.isfile(args.meta):
        parser.error(f"--meta {args.meta} is not a file")

    try:
        node_list = load_node_list(args.meta)
        logger.info(f"{len(node_list)} node(s) to align from {args.meta}")
        if len(node_list) == 0:
            logger.error(f"{args.meta} is invalid")
            return 1
        align_path = change_domain(args.onnx, args.out, node_list)
        promote_align_onnx(args.onnx, align_path)
    except AlignError as e:
        logger.error(str(e))
        return 1

    logger.success(f"domain aligned ok: {args.onnx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
