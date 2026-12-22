#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# /**************************************************************
#  * @Author: ljw
#  * @Date: 2026-04-19 10:14:11
#  * @Last Modified by: ljw
#  * @Last Modified time: 2026-04-21 14:34:02
#  **************************************************************/
"""
ONNX constant/weight tensor statistics, with CSV export.

Requirements:
  1. Report onnx_name (plus opset / ir_version for context).
  2. For every constant tensor in the model -- graph initializers and Constant
     node outputs -- report shape, dtype, max/min/std and a NaN/Inf check.
     Tensors consumed as weight/bias by an op (Conv, MatMul, Gemm,
     BatchNormalization, ...) are attributed to that op by name; the rest are
     reported as "global_initializer".
  3. Float tensors (fp16/bf16/fp32/fp64) whose max/min is NaN/Inf, or whose
     absolute value exceeds the threshold (default 15.0, override with
     --abs-threshold) are the fp16 overflow / conversion risks worth
     reviewing. They are the only ones printed and saved.

Every constant tensor is still analysed -- that is how the abnormal ones are
found, and the logged counts cover the full set. Only the listing is narrowed:
a healthy model holds thousands of perfectly ordinary weights, and printing
them all buried the handful that need attention.

Output:
  * PrettyTable on stdout: the abnormal float tensors.
  * One CSV per run, always "<out>/onnx_weight_stats.csv". It opens with a
    metadata row (onnx_name= / opset= / ir_version= / constants= / abnormal=)
    followed by the abnormal rows -- a model with none keeps its metadata row,
    so "checked, nothing found" stays distinguishable from "not checked".
    onnx_name is the model's full path: the bare name would not tell apart the
    many models called sim.onnx in sibling directories.

Exit code is 1 if the model failed to parse, else 0.

Usage:
  python3 onnx_weight_stats.py --onnx model.onnx --out ./
  python3 onnx_weight_stats.py --onnx model.onnx --out ./ --abs-threshold 65504
"""

import os
import csv
import sys
import argparse

import numpy as np
import onnx
import prettytable as pt
from onnx import TensorProto
from loguru import logger

# Route log records to stdout so they interleave with the printed report in
# order. loguru's default sink is stderr, which would reorder the two streams
# relative to each other when both go to a terminal or a pipe.
logger.remove()
logger.add(sys.stdout,
           level="INFO",
           format="<green>{time:HH:mm:ss}</green> |"
                  "<cyan>{file}:{line}</cyan> | <level>{level: <7}</level> | <level>{message}</level>")

# Ops that consume weight/bias tensors from initializers. Used only to attribute
# a tensor to a readable op name in the report.
WEIGHT_OP_TYPES = {
    "Conv", "ConvTranspose", "MatMul", "Gemm", "MatMulInteger", "ConvInteger",
    "BatchNormalization", "InstanceNormalization", "LayerNormalization",
    "GroupNormalization", "PRelu", "GRU", "LSTM", "RNN", "Einsum",
    "QuantizeLinear", "DequantizeLinear",
}
# Skip the value statistics for tensors above this element count, to bound
# memory: a decoded fp32 tensor of this size is ~1 GiB.
MAX_ELEM_STAT = 256 * 1024 * 1024
# Float dtypes: only these get the NaN/Inf check and the overflow check.
FLOAT_DTYPES = {
    TensorProto.FLOAT16,
    TensorProto.FLOAT,
    TensorProto.DOUBLE,
    TensorProto.BFLOAT16,
}
# Float dtype names, for selecting the lite-CSV rows.
FLOAT_DTYPE_NAMES = {TensorProto.DataType.Name(d) for d in FLOAT_DTYPES}
# Default abnormal-value threshold: |max| or |min| above this is flagged.
# Tuned for fp16 deployment, where large magnitudes are the usual overflow
# source. Overridable per run via --abs-threshold.
DEFAULT_ABS_THRESHOLD = 20.0

# Fixed name: the whole run writes one CSV, so downstream steps can hardcode
# the path instead of deriving it from whichever model was scanned.
CSV_NAME = "onnx_weight_stats.csv"

FIELD_NAMES = [
    "op name", "tensor_name", "source", "shape", "dtype",
    "max", "min", "std", "has_nan", "has_inf", "is_overflow",
]


def build_initializer_dict(graph):
    """Map initializer name -> onnx.TensorProto."""
    return {init.name: init for init in graph.initializer}


def elem_count(dims):
    """Element count for a shape. A rank-0 shape is one scalar element, not zero."""
    n = 1
    for d in dims:
        n *= int(d)
    return n


def calc_tensor_stats(tensor_proto, abs_threshold):
    """Compute (shape, dtype, max, min, std, has_nan, has_inf, is_overflow).

    Float tensors get a NaN/Inf check; when either is present the min/max/std
    are reported as N/A because they would be meaningless, but is_overflow is
    still set so the row is never silently dropped from the lite CSV.
    Integer tensors get plain min/max/std and no NaN/Inf check.
    All values are returned as strings, ready for both table and CSV.
    """
    dims = list(tensor_proto.dims)
    shape_str = str(dims)
    dtype_proto = tensor_proto.data_type
    dtype_str = TensorProto.DataType.Name(dtype_proto)

    n_elem = elem_count(dims)
    if n_elem == 0:
        # A genuinely empty tensor, e.g. shape [0].
        return shape_str, dtype_str, "EMPTY", "EMPTY", "EMPTY", "False", "False", "False"
    if n_elem > MAX_ELEM_STAT:
        return (shape_str, dtype_str, "SKIP(large)", "SKIP(large)", "SKIP(large)", "SKIP", "SKIP", "SKIP")

    try:
        arr = onnx.numpy_helper.to_array(tensor_proto)
    except Exception as e:  # noqa: BLE001
        # Most often external data that was not loaded, or an exotic dtype numpy
        # cannot represent. Report it instead of aborting the whole model.
        logger.warning(f"cannot decode tensor {tensor_proto.name!r}: {e}")
        return (shape_str, dtype_str, "UNREADABLE", "UNREADABLE", "UNREADABLE", "UNKNOWN", "UNKNOWN", "UNKNOWN")

    is_float = dtype_proto in FLOAT_DTYPES
    # Promote reduced-precision floats to fp32 for the statistics; the reported
    # dtype stays the original one. bfloat16 arrives as a numpy uint16/void
    # view, so route anything non-native through a float cast.
    if is_float and arr.dtype not in (np.float32, np.float64):
        arr = arr.astype(np.float32)

    if is_float:
        has_nan = bool(np.any(np.isnan(arr)))
        has_inf = bool(np.any(np.isinf(arr)))
        if has_nan or has_inf:
            logger.error(f"NaN/Inf found in tensor {tensor_proto.name!r} (nan={has_nan}, inf={has_inf})")
            # NaN/Inf is itself the abnormality: flag it so the lite CSV keeps
            # the row even though min/max are not computable.
            return (shape_str, dtype_str, "N/A", "N/A", "N/A",
                    str(has_nan), str(has_inf), "True")
        max_v = float(np.max(arr))
        min_v = float(np.min(arr))
        std_v = float(np.std(arr))
        is_overflow = abs(max_v) > abs_threshold or abs(min_v) > abs_threshold
        return (shape_str, dtype_str, f"{max_v:.6g}", f"{min_v:.6g}",
                f"{std_v:.6g}", "False", "False", str(is_overflow))

    # Integer / bool: no NaN/Inf concept, and the fp16 overflow threshold does
    # not apply, so is_overflow stays False.
    if arr.dtype == np.bool_:
        arr = arr.astype(np.uint8)
    max_v = float(np.max(arr))
    min_v = float(np.min(arr))
    std_v = float(np.std(arr))
    return (shape_str, dtype_str, f"{max_v:.6g}", f"{min_v:.6g}", f"{std_v:.6g}", "False", "False", "False")


def get_node_attr(node, attr_name):
    """Look up an AttributeProto by name; None if absent."""
    for attr in node.attribute:
        if attr.name == attr_name:
            return attr
    return None


def iter_all_nodes(graph):
    """Yield every node in `graph`, descending into attribute subgraphs.

    If / Loop / Scan bodies hold real constants that a flat pass would miss.
    """
    for node in graph.node:
        yield node
        for attr in node.attribute:
            if attr.HasField("g"):
                yield from iter_all_nodes(attr.g)
            for sub in attr.graphs:
                yield from iter_all_nodes(sub)


def collect_subgraph_initializers(graph):
    """Collect initializers declared inside subgraphs: name -> TensorProto."""
    found = {}
    for node in graph.node:
        for attr in node.attribute:
            subs = list(attr.graphs)
            if attr.HasField("g"):
                subs.append(attr.g)
            for sub in subs:
                found.update({i.name: i for i in sub.initializer})
                found.update(collect_subgraph_initializers(sub))
    return found


def make_row(op_name, tensor_name, source, stats):
    """Assemble one report row from a calc_tensor_stats tuple."""
    shp, dt, maxv, minv, stdv, isnan, isinf, overflow = stats
    return {
        "op name": op_name,
        "tensor_name": tensor_name,
        "source": source,
        "shape": shp,
        "dtype": dt,
        "max": maxv,
        "min": minv,
        "std": stdv,
        "has_nan": isnan,
        "has_inf": isinf,
        "is_overflow": overflow,
    }


def collect_all_const_stats(graph, init_dict, abs_threshold):
    """Collect stats for every constant tensor in the model.

    Sources:
      1. graph initializers (including subgraph ones) -> source="Initializer"
      2. Constant node outputs                        -> source="ConstantNode"

    An initializer consumed by a weight op is attributed to that op's name;
    otherwise it is reported as "global_initializer". Each tensor appears once.
    """
    all_nodes = list(iter_all_nodes(graph))

    # Pass 1: tensor name -> consuming weight-op name. A tensor may feed several
    # ops; the first consumer wins, which is enough to make the row readable.
    tensor_consumer = {}
    for node in all_nodes:
        if node.op_type not in WEIGHT_OP_TYPES:
            continue
        op_name = node.name if node.name else node.op_type
        for inp_name in node.input:
            if inp_name in init_dict and inp_name not in tensor_consumer:
                tensor_consumer[inp_name] = op_name

    rows = []
    visited = set()

    # Pass 2: initializers. Sorted for output stability across runs.
    for init_name in sorted(init_dict):
        if init_name in visited:
            continue
        visited.add(init_name)
        rows.append(make_row(
            tensor_consumer.get(init_name, "global_initializer"),
            init_name,
            "Initializer",
            calc_tensor_stats(init_dict[init_name], abs_threshold),
        ))

    # Pass 3: Constant node outputs.
    for node in all_nodes:
        if node.op_type != "Constant":
            continue
        op_name = node.name if node.name else "Constant"
        attr_val = get_node_attr(node, "value")
        if attr_val is None:
            # Constant can also carry value_float / value_ints / sparse_value;
            # those variants hold no dense tensor to analyse.
            continue
        for out_name in node.output:
            if out_name in visited:
                continue
            visited.add(out_name)
            rows.append(make_row(op_name, out_name, "ConstantNode", calc_tensor_stats(attr_val.t, abs_threshold)))
    return rows


def select_lite_rows(rows):
    """Pick the float rows worth reviewing: NaN, Inf, or |value| > threshold."""
    lite = []
    for row in rows:
        if row["dtype"] not in FLOAT_DTYPE_NAMES:
            continue
        if (row["has_nan"] == "True" or row["has_inf"] == "True" or row["is_overflow"] == "True"):
            lite.append(row)
    return lite


def dump_onnx(onnx_file, writer=None, abs_threshold=DEFAULT_ABS_THRESHOLD):
    """Analyse one model: print the abnormal tensors and append them to `writer`.

    Only the lite rows -- float tensors holding NaN/Inf or a value past
    `abs_threshold` -- are printed and saved. Every constant is still analysed
    to find them, and the counts below report on the full set; it is the
    listing that is narrowed, because a healthy model has thousands of
    perfectly ordinary weights and none of them need reviewing.

    Takes an open csv.DictWriter rather than a directory: every model in a run
    shares one file, and the caller owns it so a model that fails midway
    cannot leave a half-written block behind a valid one.
    """
    # External data must be loaded, otherwise every weight stored outside the
    # .onnx file would be unreadable and the whole report empty.
    onnx_model = onnx.load(onnx_file, load_external_data=True)
    graph = onnx_model.graph

    # Full path, not the basename. One CSV now holds every model in the run,
    # and two of them are routinely called sim.onnx in sibling directories --
    # the bare name would make those blocks indistinguishable.
    onnx_name = os.path.abspath(onnx_file)
    opset_str = "; ".join(f"{imp.domain if imp.domain else 'default'}:{imp.version}" for imp in onnx_model.opset_import)

    init_dict = build_initializer_dict(graph)
    init_dict.update(collect_subgraph_initializers(graph))

    print("=" * 140)
    print(f"onnx_name  = {onnx_name}")
    print(f"opset      = {opset_str}")
    print(f"ir_version = {onnx_model.ir_version}")
    print("=" * 140)

    all_const_rows = collect_all_const_stats(graph, init_dict, abs_threshold)
    lite_rows = select_lite_rows(all_const_rows)
    unreadable = [r for r in all_const_rows if r["max"] == "UNREADABLE"]
    skipped = [r for r in all_const_rows if r["max"] == "SKIP(large)"]

    tb_const = pt.PrettyTable()
    tb_const.field_names = FIELD_NAMES
    tb_const.align = "l"
    for r in lite_rows:
        tb_const.add_row([r[h] for h in FIELD_NAMES])
    print(f"\n[Abnormal Float Tensors: NaN/Inf or |value| > {abs_threshold:g}]")
    if lite_rows:
        print(tb_const)
    else:
        # An empty PrettyTable is just a header with nothing under it, which
        # reads as "the check did not run" rather than "the check passed".
        print(f"none, of {len(all_const_rows)} constant tensor(s) analysed")

    # Counts and findings are diagnostics, not report content: they say whether
    # the model needs attention, so they go through the logger.
    logger.info(f"{len(all_const_rows)} constant tensors analysed")
    if lite_rows:
        logger.warning(f"{len(lite_rows)} abnormal float tensor(s) (NaN/Inf or |value| > {abs_threshold:g})")
    else:
        logger.info(f"no abnormal float tensor (NaN/Inf or |value| > {abs_threshold:g})")
    if unreadable:
        logger.error(f"{len(unreadable)} tensor(s) UNREADABLE, external data "
                     f"missing? e.g. {unreadable[0]['tensor_name']}")
    if skipped:
        logger.warning(f"{len(skipped)} tensor(s) too large, value stats skipped (> {MAX_ELEM_STAT} elements)")

    if writer is not None:
        # The metadata line acts as the file's header, so a reader finds the
        # model's identity and totals even when there are no abnormal tensors --
        # the absence of rows is itself the result worth recording.
        writer.writerow({FIELD_NAMES[0]: f"onnx_name={onnx_name}",
                         FIELD_NAMES[1]: f"opset={opset_str}",
                         FIELD_NAMES[2]: f"ir_version={onnx_model.ir_version}",
                         FIELD_NAMES[3]: f"constants={len(all_const_rows)}",
                         FIELD_NAMES[4]: f"abnormal={len(lite_rows)}"})
        writer.writerows(lite_rows)


def main():
    parser = argparse.ArgumentParser(
        description="ONNX inspector: analyse Initializer & ConstantNode "
                    "tensors, report the abnormal float ones (NaN/Inf or "
                    "past --abs-threshold)"
    )
    parser.add_argument("--onnx", type=str, required=True, help="onnx file to analyse")
    parser.add_argument("--out", type=str, required=True, help=f"directory to save {CSV_NAME} (default: current dir)")
    parser.add_argument("--abs-threshold", type=float, default=DEFAULT_ABS_THRESHOLD,
                        help="flag float tensors whose |max| or |min| exceeds "
                            f"this value (default: {DEFAULT_ABS_THRESHOLD:g}; "
                            "use 65504 for the fp16 max normal)")
    args = parser.parse_args()
    if not args.onnx:
        parser.error("no onnx file given: pass --onnx")
    if not os.path.isfile(args.onnx):
        parser.error(f"--onnx {args.onnx} is not a file")
    if args.abs_threshold <= 0:
        parser.error("--abs-threshold must be positive")

    if not args.out:
        parser.error("no out dir given: pass --out")
        
    csv_out_dir = args.out 
    os.makedirs(csv_out_dir, exist_ok=True)
    csv_path = os.path.join(csv_out_dir, CSV_NAME)

    failed = False
    written = False
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELD_NAMES, extrasaction="ignore")
        writer.writeheader()
        try:
            dump_onnx(args.onnx, writer=writer, abs_threshold=args.abs_threshold)
            written = True
        except Exception as e:  # noqa: BLE001
            logger.error(f"failed to process {args.onnx}: {e}")
            failed = True
    if written:
        logger.info(f"CSV saved: {csv_path}")
    else:
        os.remove(csv_path)
        logger.error(f"no model could be read, {CSV_NAME} not written")
    if failed:
        return 1

    logger.success(f"onnx processed ok: {args.onnx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
