#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# /**************************************************************
#  * @Author: ljw
#  * @Date: 2026-04-19 10:14:11
#  * @Last Modified by: ljw
#  * @Last Modified time: 2026-04-21 14:34:02
#  **************************************************************/
"""
ONNX activation (runtime) statistics via onnxruntime, with CSV export.

Requirements:
  1. Input data is read from disk, one group per subdirectory.
  2. For every node output, report max/min/mean/std and a NaN/Inf check; when
     abnormal tensors exist they are written to a CSV.
  3. For each input group, save the graph outputs (never the intermediate node
     outputs) as raw .bin files.

Input layout (--data DIR), one subdirectory per group:
  DIR/0/<input_tensorname>.bin
  DIR/1/<input_tensorname>.bin
  ...
Output layout (--ref-out DIR), mirroring the input groups:
  DIR/0/<output_tensorname>.bin
  DIR/1/<output_tensorname>.bin
  ...
A tensor name that is not a legal file name (e.g. "gpu_0/data_0") has its
unsafe characters replaced by "_"; a name_map.csv in the group directory records
the mapping whenever that happened.

Output, per model:
  * PrettyTable of the abnormal tensors on stdout.
  * "onnx_act_stats.csv" under --out: a metadata row (onnx_name= with the full
    path, groups=, analysed=, abnormal=, abs_threshold=, scope=) followed by
    the abnormal rows (NaN, Inf, or |value| above the fp16 overflow threshold).
    onnx_name is the full path: the bare name would not tell apart the several
    models called sim.onnx in sibling directories. A model with nothing
    abnormal still writes its metadata row, so "checked, clean" and "never
    checked" do not look alike. scope= is "node output" for a full scan and
    "graph output" under --no-each-layer-stats, so a fast-mode block is not read as
    a clean per-layer scan. The file is not the whole activation dump.

A model onnxruntime cannot run at all -- unsupported IR version, an opset it
does not implement, or a custom-domain op with no kernel -- is an error, logged
and never written to a CSV. The exit code is 1.

--data and --ref-out are both required. Random input is deliberately not
offered: a model whose input carries a meaning (an attention mask, a normalized
image, index coordinates) produces activations that a real input never would. A
BERT graph fed a random attention_mask computes (1 - mask) * -3.4e38 and
overflows to Inf, then NaN through the softmax. Every abnormal tensor such a run
reports has to be re-checked against real data before it means anything, so the
run is worth nothing on its own. Requiring --ref-out follows from the same
reasoning: these activations exist to be compared against the deployed engine's,
and a run that keeps no reference data cannot be compared against anything.

Dumping every intermediate tensor can need far more memory than the model
itself (20+ GB for a large detector), so the node outputs are fetched in
chunks sized by --mem-budget-gb, and the statistics are computed and the
buffers released chunk by chunk. The graph is re-run once per chunk.

A custom op is resolved through an onnxruntime custom op library passed with
--custom-lib, which registers it on the session. It applies to every
--provider, since the op is registered on the session rather than inside one
execution provider. The .so has to export RegisterCustomOps; a bare TensorRT
plugin library does not export it and cannot be used here.

Fetching an intermediate tensor means marking it as a graph output, which cuts
the graph at that point. Two consequences, both avoided by --no-each-layer-stats,
which runs the graph exactly as loaded and stats only its outputs:
  * With the TensorRT EP the partitioning into TRT subgraphs changes, and a
    node left outside every subgraph falls back to CPU. The numbers then come
    from a mix of backends that the deployed engine never uses.
  * A session build and a run per chunk per group is slow, and wasted when
    only the --ref-out reference data is wanted.

Exit code is 1 if the model could not be processed.

Usage:
  python3 onnx_act_stats.py --onnx model.onnx --data ./data --ref-out ./onnx_kout --out ./
  python3 onnx_act_stats.py --onnx model.onnx --data ./data --ref-out ./onnx_kout --out ./ --provider cpu
  python3 onnx_act_stats.py --onnx model.onnx --data ./data --ref-out ./onnx_kout --out ./ --custom-lib libcustom_op.so
  python3 onnx_act_stats.py --onnx model.onnx --data ./data --ref-out ./onnx_kout --out ./ --mem-budget-gb 8
"""

import os
import re
import csv
import sys
import argparse
import tempfile
import json

import numpy as np
import onnx
import prettytable as pt
import onnxruntime as ort
from onnx import TensorProto, defs
from loguru import logger

# Route log records to stdout so they interleave with the printed report in
# order. loguru's default sink is stderr, which would reorder the two streams
# relative to each other when both go to a terminal or a pipe.
logger.remove()
logger.add(sys.stdout,
           level="INFO",
           format="<green>{time:HH:mm:ss}</green> |"
                  "<cyan>{file}:{line}</cyan> | <level>{level: <7}</level> | <level>{message}</level>")

# Skip the value statistics above this element count, to bound the cost of the
# numpy reduction itself. The buffer is already materialised at that point.
MAX_ELEM_STAT = 1024 * 1024 * 1024
# Default per-chunk budget for the fetched intermediate tensors, in GiB.
DEFAULT_MEM_BUDGET_GB = 4.0
# Assumed size of a tensor whose shape inference gave no static shape. Only used
# to plan the chunks, so a rough guess is enough.
UNKNOWN_TENSOR_BYTES = 64 * 1024 * 1024
# Default abnormal-value threshold: the fp16 max normal. An activation above it
# overflows to Inf once the engine runs that layer in fp16.
DEFAULT_ABS_THRESHOLD = 65504.0

CSV_NAME = "onnx_act_stats.csv"

DEFAULT_MAX_TABLE_ROWS = 64

# Numpy dtype per ONNX element type, for generating and for reading .bin files.
ONNX_TO_NUMPY = {
    TensorProto.FLOAT: np.float32,
    TensorProto.FLOAT16: np.float16,
    TensorProto.DOUBLE: np.float64,
    TensorProto.INT8: np.int8,
    TensorProto.INT16: np.int16,
    TensorProto.INT32: np.int32,
    TensorProto.INT64: np.int64,
    TensorProto.UINT8: np.uint8,
    TensorProto.UINT16: np.uint16,
    TensorProto.UINT32: np.uint32,
    TensorProto.UINT64: np.uint64,
    TensorProto.BOOL: np.bool_,
}

FIELD_NAMES = [
    "group", "node_name", "op_type", "output_tensor", "shape", "dtype",
    "max", "min", "mean", "std", "has_nan", "has_inf", "is_overflow",
]

# Error texts that mean "onnxruntime cannot run this model", as opposed to a bug
# in this script. Matched case-insensitively against the exception message.
UNSUPPORTED_PATTERNS = [
    ("unsupported model ir version", "ir_version too new for onnxruntime"),
    ("is under development", "opset not released yet"),
    ("only *guarantees* support", "opset not released yet"),
    ("no opset import for domain", "custom domain, no onnxruntime kernel"),
    ("is not a registered function/op", "custom op with no kernel: pass --custom-lib LIB"),
    ("no op registered for", "custom op with no kernel: pass --custom-lib LIB"),
    ("not_implemented", "op not implemented by this onnxruntime build"),
    ("could not find an implementation for", "no kernel for this op/dtype"),
    ("type error: type .* of input parameter", "op schema type not supported"),
]

class OnnxRunError(Exception):
    """Anything that stops this engine from being run over this data."""


class UnsupportedModel(Exception):
    """onnxruntime cannot run the model. Fatal: the run stops here."""

    def __init__(self, reason, detail):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def classify_error(exc):
    """Return (reason, detail) if `exc` means "not supported", else None."""
    msg = str(exc)
    low = msg.lower()
    for pattern, reason in UNSUPPORTED_PATTERNS:
        if re.search(pattern, low):
            return reason, " ".join(msg.split())[:300]
    return None


def sanitize_tensor_name(name):
    """Make a tensor name usable as a file name."""
    return re.sub(r'[^0-9A-Za-z._\-]', "_", name)


def numpy_dtype_of(elem_type):
    """Numpy dtype for an ONNX element type; None when unsupported."""
    return ONNX_TO_NUMPY.get(elem_type)


def real_graph_inputs(graph):
    """Graph inputs that must actually be fed.

    Legacy exporters (IR < 4, e.g. the caffe2 ResNet50) list every initializer
    in graph.input. Feeding those is what onnxruntime rejects with
    "Invalid input name", so they are filtered out here.
    """
    init_names = {init.name for init in graph.initializer}
    return [vi for vi in graph.input if vi.name not in init_names]


def static_shape_of(value_info, dynamic_dim):
    """Shape of a ValueInfoProto, with every dynamic dimension set to `dynamic_dim`."""
    t = value_info.type.tensor_type
    shape = []
    for d in t.shape.dim:
        shape.append(d.dim_value if d.HasField("dim_value") else dynamic_dim)
    return shape


def find_bin_file(group_dir, tensor_name):
    """Locate the .bin of `tensor_name`, accepting the sanitized name too."""
    for candidate in (tensor_name, sanitize_tensor_name(tensor_name)):
        path = os.path.join(group_dir, candidate + ".bin")
        if os.path.isfile(path):
            return path
    return None


def load_input_group(graph, group_dir, dynamic_dim):
    """Read one input group from `group_dir` into a feed dict.

    The .bin holds raw little-endian values with no header, so the dtype comes
    from the model. A single dynamic dimension is solved from the file size,
    which is what makes a variable batch size usable; with more than one
    dynamic dimension the declared fallback `dynamic_dim` is used and the size is
    then verified.
    """
    feed = {}
    for vi in real_graph_inputs(graph):
        name = vi.name
        path = find_bin_file(group_dir, name)
        if path is None:
            raise RuntimeError(f"missing input bin for {name!r} in {group_dir}")
        elem_type = vi.type.tensor_type.elem_type
        np_dtype = numpy_dtype_of(elem_type)
        if np_dtype is None:
            raise RuntimeError(f"input {name!r} has unsupported dtype {TensorProto.DataType.Name(elem_type)}")
        itemsize = np.dtype(np_dtype).itemsize
        n_bytes = os.path.getsize(path)
        if n_bytes % itemsize:
            raise RuntimeError(f"{path}: {n_bytes} bytes is not a multiple of {itemsize} ({np.dtype(np_dtype).name})")
        n_elem_file = n_bytes // itemsize

        dims = vi.type.tensor_type.shape.dim
        dyn_idx = [i for i, d in enumerate(dims) if not d.HasField("dim_value")]
        shape = static_shape_of(vi, dynamic_dim)
        if len(dyn_idx) == 1:
            known = 1
            for i, v in enumerate(shape):
                if i != dyn_idx[0]:
                    known *= v
            if known <= 0 or n_elem_file % known:
                raise RuntimeError(
                    f"{path}: {n_elem_file} elements do not divide into "
                    f"shape {shape} with one free dimension")
            shape[dyn_idx[0]] = n_elem_file // known

        arr = np.fromfile(path, dtype=np_dtype)
        expected = int(np.prod(shape)) if shape else 1
        if arr.size != expected:
            raise RuntimeError(f"{path}: got {arr.size} elements, model wants {expected} for shape {shape}")
        feed[name] = arr.reshape(shape)
    return feed


def save_output_group(out_dir, tensor_map):
    """Write each graph output of one group as a raw .bin under `out_dir`."""
    os.makedirs(out_dir, exist_ok=True)
    renamed = []
    for name, arr in tensor_map.items():
        safe = sanitize_tensor_name(name)
        if safe != name:
            renamed.append((name, safe))
        np.ascontiguousarray(arr).tofile(os.path.join(out_dir, safe + ".bin"))
    if renamed:
        # Without this the caller cannot map a .bin back to its tensor.
        with open(os.path.join(out_dir, "name_map.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["tensor_name", "file_stem"])
            w.writerows(renamed)


def calc_ndarray_stats(arr, abs_threshold):
    """Compute (shape, dtype, max, min, mean, std, has_nan, has_inf, overflow).

    Float tensors get a NaN/Inf check; when either is present the reductions are
    reported as N/A because they would be meaningless, but is_overflow is still
    set so the row is never silently dropped from the lite CSV.
    All values are returned as strings, ready for both table and CSV.
    """
    shape_str = str(list(arr.shape))
    dtype_str = str(arr.dtype)
    if arr.size == 0:
        return (shape_str, dtype_str, "EMPTY", "EMPTY", "EMPTY", "EMPTY", "False", "False", "False")
    if arr.size > MAX_ELEM_STAT:
        return (shape_str, dtype_str, "SKIP(large)", "SKIP(large)",
                "SKIP(large)", "SKIP(large)", "SKIP", "SKIP", "SKIP")

    is_float = np.issubdtype(arr.dtype, np.floating)
    # Promote reduced precision to fp32 so the reductions do not themselves
    # overflow, and cast bool/int to a numeric type numpy can reduce.
    work = arr.astype(np.float32) if arr.dtype in (np.float16, np.bool_) else arr

    if is_float:
        has_nan = bool(np.isnan(work).any())
        has_inf = bool(np.isinf(work).any())
        if has_nan or has_inf:
            return (shape_str, dtype_str, "N/A", "N/A", "N/A", "N/A", str(has_nan), str(has_inf), "True")
    max_v = float(work.max())
    min_v = float(work.min())
    # float64 accumulation: a mean over millions of fp32 values otherwise loses
    # precision, and for fp16 it would overflow outright.
    mean_v = float(work.mean(dtype=np.float64))
    std_v = float(work.std(dtype=np.float64))
    overflow = is_float and (abs(max_v) > abs_threshold or abs(min_v) > abs_threshold)
    return (shape_str, dtype_str, f"{max_v:.6g}", f"{min_v:.6g}",
            f"{mean_v:.6g}", f"{std_v:.6g}", "False", "False", str(overflow))


def build_tensor_bytes_map(model):
    """Estimate the byte size of every intermediate tensor.

    Shape inference is best effort: it is only used to plan the chunks, so a
    failure just falls back to UNKNOWN_TENSOR_BYTES per tensor.
    """
    size_map = {}
    try:
        inferred = onnx.shape_inference.infer_shapes(model, strict_mode=False, data_prop=True)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"shape inference failed, chunk sizes are a guess: {e}")
        return size_map

    for vi in list(inferred.graph.value_info) + list(inferred.graph.output):
        t = vi.type.tensor_type
        np_dtype = numpy_dtype_of(t.elem_type)
        if np_dtype is None or not t.HasField("shape"):
            continue
        n_elem = 1
        static = True
        for d in t.shape.dim:
            if d.HasField("dim_value"):
                n_elem *= d.dim_value
            else:
                static = False
                break
        if static:
            size_map[vi.name] = n_elem * np.dtype(np_dtype).itemsize
    return size_map


def plan_chunks(names, size_map, budget_bytes):
    """Split `names` into groups whose estimated total size fits the budget.

    A single tensor larger than the budget gets a chunk of its own; there is no
    way to fetch it in pieces.
    """
    chunks = []
    current = []
    current_bytes = 0
    for name in names:
        n_bytes = size_map.get(name, UNKNOWN_TENSOR_BYTES)
        if current and current_bytes + n_bytes > budget_bytes:
            chunks.append(current)
            current = []
            current_bytes = 0
        current.append(name)
        current_bytes += n_bytes
    if current:
        chunks.append(current)
    return chunks


def collect_node_outputs(graph):
    """List every node output name, skipping graph outputs and omitted ones.

    Returns (names, tensor_owner) where tensor_owner maps a tensor name to
    (node_name, op_type). Only the top level graph is walked: a tensor produced
    inside an If / Loop body is not addressable as a graph output.
    """
    graph_out = {o.name for o in graph.output}
    names = []
    owner = {}
    for node in graph.node:
        node_name = node.name if node.name else f"{node.op_type}_anon"
        for out_name in node.output:
            # An optional output can be skipped by passing an empty name.
            if not out_name or out_name in owner:
                continue
            owner[out_name] = (node_name, node.op_type)
            if out_name not in graph_out:
                names.append(out_name)
    return names, owner


def set_graph_outputs(graph, base_outputs, extra_names):
    """Replace graph.output with `base_outputs` plus bare `extra_names`.

    A ValueInfoProto carrying only a name is enough for onnxruntime to fetch the
    tensor, and it avoids having to describe types this script does not know.
    """
    del graph.output[:]
    graph.output.extend(base_outputs)
    for name in extra_names:
        graph.output.add(name=name)


def build_session(model, providers, tmp_dir, custom_ops=()):
    """Create an InferenceSession for `model`.

    Serializing to bytes is the fast path, but it fails above the 2 GiB protobuf
    limit, so large models fall back to a temporary file with external data.
    """
    try:
        sess = ort.InferenceSession(model.SerializeToString(), sess_options=_session_options(providers, custom_ops),
                                    providers=providers)
    except (ValueError, MemoryError) as e:
        logger.warning(f"in-memory model too large ({e}), using a temp file")
        tmp_path = os.path.join(tmp_dir, "model.onnx")
        onnx.save(model, tmp_path, save_as_external_data=True, all_tensors_to_one_file=True, location="model.weights")
        sess = ort.InferenceSession(tmp_path, sess_options=_session_options(providers, custom_ops), providers=providers)
    check_provider_applied(sess, providers)
    return sess


def check_provider_applied(sess, requested):
    """Fail when onnxruntime silently dropped the provider that was asked for.

    An execution provider that cannot be constructed -- a bad option, a driver
    mismatch, a TensorRT build failure -- does not raise. onnxruntime prints
    "Falling back to ['CPUExecutionProvider'] and retrying" and hands back a
    working CPU session, so the run produces a full set of plausible numbers
    from the wrong backend. That is the one failure mode worth being loud
    about: these activations are the reference the engine is later compared
    against, and CPU numbers silently standing in for TensorRT ones would make
    that comparison meaningless in a way nothing downstream can detect.
    """
    wanted = provider_name(requested[0])
    actual = sess.get_providers()
    if wanted not in actual:
        raise RuntimeError(f"onnxruntime fell back to {actual} instead of using {wanted}. The provider could not be "
                           f"created -- look for an 'EP Error' above. With a custom-op model, check --custom-lib. "
                           f"Re-run with --provider cpu to accept CPU numbers deliberately.")


def _session_options(providers=(), custom_ops=()):
    """Session options for one session.

    log_severity_level: keep onnxruntime quiet, this script does the reporting.

    register_custom_ops_library: how onnxruntime learns about a custom op. The
    library is loaded into the session, and the ops it registers resolve for
    every provider, CPU included -- unlike a TensorRT plugin, which only exists
    inside the TRT EP. The .so must export RegisterCustomOps; a bare TensorRT
    plugin library does not, and is rejected with a clear message rather than
    the raw "Failed to get symbol RegisterCustomOps" from onnxruntime.

    graph_optimization_level: disabled whenever a real accelerator EP is in
    play. This script reports one row per node output, so onnxruntime's own
    fusions would be reporting on a graph the user never wrote -- and with the
    TensorRT EP they are wasted work besides, since TensorRT re-optimizes the
    subgraph it takes anyway. CPU keeps the default level: there the fusions
    are what makes a large model finish in reasonable time, and CPU runs are
    for looking at values rather than at which node produced them.
    """
    opt = ort.SessionOptions()
    # opt.log_severity_level = 3
    for lib in custom_ops:
        try:
            opt.register_custom_ops_library(os.path.abspath(lib))
        except Exception as e:  # noqa: BLE001
            raise UnsupportedModel("custom op library cannot be registered",
                                   f"{lib}: {' '.join(str(e).split())}") from e
    if any(provider_name(p) != "CPUExecutionProvider" for p in providers):
        opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return opt


def run_one_group(model, base_outputs, chunks, feed, providers, owner, group_idx, abs_threshold, ref_out_dir, tmp_dir,
                  custom_ops=()):
    """Run every chunk for one input group; returns (abnormal_rows, counts).

    The graph outputs ride along in chunk 0 only, so they are computed once and
    the later chunks carry nothing extra.

    `chunks` empty means fast mode: see run_one_group_fast().

    Only the abnormal rows are kept: they are all the CSV records, and holding a
    row per tensor would mean tens of thousands of dicts for a large model.
    `counts` is (analysed, skipped_large) so the caller can still report totals.
    """
    if not chunks:
        return run_one_group_fast(model, base_outputs, feed, providers, owner, group_idx, abs_threshold, ref_out_dir,
                                  tmp_dir, custom_ops)

    graph = model.graph
    base_output_names = [o.name for o in base_outputs]
    rows = []
    n_analysed = 0
    n_skipped = 0

    for chunk_idx, chunk in enumerate(chunks):
        if chunk_idx == 0:
            set_graph_outputs(graph, base_outputs, chunk)
            fetch = base_output_names + list(chunk)
        else:
            # Dropping the real outputs lets onnxruntime prune everything this
            # chunk does not need, which is exactly the memory saving wanted.
            set_graph_outputs(graph, [], chunk)
            fetch = list(chunk)
        
        logger.warning(f"build_session ...")

        sess = build_session(model, providers, tmp_dir, custom_ops)
        
        logger.warning(f"sess.run ...")
        outputs = sess.run(fetch, feed)
        tensor_map = dict(zip(fetch, outputs))

        if chunk_idx == 0:
            save_output_group(os.path.join(ref_out_dir, str(group_idx)),
                              {name: tensor_map[name] for name in base_output_names})

        for name in chunk:
            node_name, op_type = owner.get(name, ("-", "-"))
            stats = calc_ndarray_stats(tensor_map[name], abs_threshold)
            row = dict(zip(FIELD_NAMES, [group_idx, node_name, op_type, name] + list(stats)))
            n_analysed += 1
            if row["max"] == "SKIP(large)":
                n_skipped += 1
            if is_abnormal(row):
                rows.append(row)

        # Release the buffers before the next chunk allocates its own.
        del outputs, sess
        sess = None

    # Leave the model as it was found, so the next group starts from a clean
    # graph instead of accumulating the previous chunk's outputs.
    set_graph_outputs(graph, base_outputs, [])
    return rows, (n_analysed, n_skipped), tensor_map


def run_one_group_fast(model, base_outputs, feed, providers, owner, group_idx, abs_threshold, ref_out_dir, tmp_dir,
                       custom_ops=()):
    """Run the graph once as it is, and stat only the graph outputs.

    The point is what this does *not* do: it never calls set_graph_outputs(), so
    onnxruntime sees the graph exactly as it was loaded. The chunked path marks
    intermediate tensors as graph outputs, which cuts the graph at those points
    -- with the TensorRT EP that changes how the graph is partitioned into TRT
    subgraphs, and a node left outside every subgraph falls back to CPU. Keeping
    the graph whole leaves the partitioning identical to the deployed engine's.

    One session and one run per group instead of one per chunk, so this is also
    the fast way to produce --ref-out reference data for a model whose per-layer
    statistics are not wanted.

    The graph outputs are still checked for NaN/Inf/overflow: they are already
    in hand, and it keeps a fast-mode CSV block meaningful rather than empty.
    """
    base_output_names = [o.name for o in base_outputs]
    sess = build_session(model, providers, tmp_dir, custom_ops)# ljw
    outputs = sess.run(base_output_names, feed)
    tensor_map = dict(zip(base_output_names, outputs))

    save_output_group(os.path.join(ref_out_dir, str(group_idx)), tensor_map)

    rows = []
    n_skipped = 0
    for name in base_output_names:
        node_name, op_type = owner.get(name, ("-", "-"))
        stats = calc_ndarray_stats(tensor_map[name], abs_threshold)
        row = dict(zip(FIELD_NAMES, [group_idx, node_name, op_type, name] + list(stats)))
        if row["max"] == "SKIP(large)":
            n_skipped += 1
        if is_abnormal(row):
            rows.append(row)

    del outputs, sess
    sess = None
    return rows, (len(base_output_names), n_skipped), tensor_map


def is_abnormal(row):
    """True when a row is worth reporting: NaN, Inf, or |value| over threshold."""
    return (row["has_nan"] == "True" or row["has_inf"] == "True" or row["is_overflow"] == "True")


def collect_input_groups(data_dir):
    """List the numbered group subdirectories of `data_dir`, in numeric order."""
    groups = []
    for entry in os.scandir(data_dir):
        if entry.is_dir() and entry.name.isdigit():
            groups.append(int(entry.name))
    if not groups:
        raise RuntimeError(f"{data_dir} holds no numbered group subdirectory")
    return sorted(groups)

TYPE_MAP_PROVIDER_TYPE = {
    "cpu": "CPUExecutionProvider",
    "gpu": "CUDAExecutionProvider",
    "trt": "TensorrtExecutionProvider",
}


def find_custom_ops(model):
    """List the "domain:op_type" of every node with no ONNX operator schema.

    A custom op is identified by the absence of a schema, not by its domain.
    Exporters are inconsistent about this: the dmt model carries
    custom:ms_deform_attn_plugin and PPScatterPlugin in the *default* domain, so
    a domain-based rule would miss the second one. Checking the schema registry
    also means a graph of ordinary ops is reported as clean, whatever domains it
    happens to declare.

    Read-only: the node domains are what the custom-op library registered
    against, so rewriting them would break the very lookup they exist for.
    """
    known = {(s.domain, s.name) for s in defs.get_all_schemas_with_history()}
    found = []
    for node in model.graph.node:
        if (node.domain, node.op_type) not in known:
            found.append(f"{node.domain or 'ai.onnx'}:{node.op_type}")
    return found


def resolve_providers(name, cache_dir=""):
    """Return the onnxruntime provider list for one --provider choice.

    CPUExecutionProvider is always the last entry: a node the accelerator has no
    kernel for falls back to it, and onnxruntime appends it anyway. Naming it
    here only makes the list match what actually runs.

    A provider missing from this onnxruntime build is a warning, not an error,
    so the same command still works on a machine without the GPU. It has to be
    logged though -- onnxruntime falls back silently, and the report would
    otherwise claim numbers came from a provider that never ran.

    The TensorRT EP takes the engine and timing cache options, which matter far
    more here than in a one-shot script: build_session() is called once per
    chunk per group, so a model fetched in 8 chunks over 4 groups builds 32
    sessions; on the fixture used to develop this a cold TRT build was 3.57 s
    against 0.02 s cached. The cache lives in the per-model temp dir and is
    discarded with it, which also keeps one model's engines from ever being
    handed to another.
    """
    wanted = TYPE_MAP_PROVIDER_TYPE[name]
    available = ort.get_available_providers()
    if wanted not in available:
        logger.warning(f"--provider {name} ({wanted}) is not available in this onnxruntime build "
                       f"({', '.join(available)}); falling back to CPU")
        return ["CPUExecutionProvider"]
    if wanted == "CPUExecutionProvider":
        return [wanted]
    if wanted != "TensorrtExecutionProvider":
        return [wanted, "CPUExecutionProvider"]

    trt_options = {}
    if cache_dir:
        trt_options["trt_engine_cache_enable"] = True
        trt_options["trt_engine_cache_path"] = cache_dir
        trt_options["trt_timing_cache_enable"] = True
    return [(wanted, trt_options), "CPUExecutionProvider"]


def provider_name(entry):
    """The provider name of a providers[] entry, which may be a (name, opts) pair."""
    return entry[0] if isinstance(entry, tuple) else entry

def resolve_cache_pairs(graph, cache_meta_path):
    """Return {temporal_input: temporal_output}.
    """
    in_names = []
    out_names = []

    for vi in graph.input:
        in_names.append(vi.name)
    
    for vi in graph.output:
        out_names.append(vi.name)
    out_set = set(out_names)
    pairs = {}

    if cache_meta_path:
        with open(cache_meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        if not isinstance(meta, dict) or "in" not in meta or "out" not in meta:
            raise OnnxRunError(
                f"{cache_meta_path}: expected an object with 'in' and 'out' lists")
        ins, outs = meta["in"], meta["out"]
        if not isinstance(ins, list) or not isinstance(outs, list):
            raise OnnxRunError(f"{cache_meta_path}: 'in' and 'out' must be lists")
        if len(ins) != len(outs):
            raise OnnxRunError(
                f"{cache_meta_path}: 'in' has {len(ins)} entries but 'out' has "
                f"{len(outs)}; they pair up positionally")
        in_set = set(in_names)
        for src, dst in zip(ins, outs):
            # A typo in the meta must not silently disable the feedback: a
            # temporal model run without feedback still produces plausible
            # numbers, so this has to be an error rather than a warning.
            if src not in in_set:
                raise OnnxRunError(
                    f"{cache_meta_path}: {src!r} is not an input of this engine; "
                    f"inputs are {sorted(in_set)}")
            if dst not in out_set:
                raise OnnxRunError(
                    f"{cache_meta_path}: {dst!r} is not an output of this engine; "
                    f"outputs are {sorted(out_set)}")
            pairs[src] = dst
        logger.info(f"temporal pairs from {cache_meta_path}: {len(pairs)} -- "
                    + ", ".join(f"{k} <- {v}" for k, v in pairs.items()))
        return pairs

    logger.info("no temporal cache_meta_path found, running as a stateless model")
    return pairs

def update(feed, tensor_map, cache_pairs):
    for k, v in cache_pairs.items():
        # Same reasoning as resolve_cache_pairs: a missing key would silently
        # run this group stateless (or crash later with an opaque KeyError),
        # and the numbers would still look plausible, so it must raise.
        if k not in feed:
            raise OnnxRunError(
                f"temporal input {k!r} missing from the feed; the input bins "
                f"for this group are incomplete")
        if v not in tensor_map:
            raise OnnxRunError(
                f"temporal output {v!r} missing from the previous group's "
                f"results; the feedback chain is broken")
        logger.info(f"{v} -> {k} ")
        feed[k] = tensor_map[v]
                
        
def dump_onnx_runtime_stat(onnx_file, args, writer=None):
    """Analyse one model: run it, print the abnormal table, write its CSV block.

    `writer` is an open csv.DictWriter owned by main(): every model in the run
    shares one file, so a model failing partway cannot truncate the blocks
    already written.
    """
    # External data must be loaded: the session needs the real weights, and a
    # weight kept outside the .onnx file would otherwise be missing.
    model = onnx.load(onnx_file, load_external_data=True)
    graph = model.graph
    cache_pairs = resolve_cache_pairs(graph, args.cache_meta)
    # resolve_cache_pairs only validates names; the flag is what actually gates
    # the feedback, so it belongs in the banner to make the run mode obvious.
    if args.no_temporal_update and cache_pairs:
        logger.info("--no-temporal-update: every group runs on its own input bins; "
                    "the temporal outputs of a group are NOT fed to the next group")
        cache_pairs_active = False
    else:
        cache_pairs_active = bool(cache_pairs)

    print("=" * 140)
    print(f"onnx_name  = {os.path.basename(onnx_file)}")
    print(f"ir_version = {model.ir_version}")
    print(f"provider   = {TYPE_MAP_PROVIDER_TYPE[args.provider]}")
    print(f"temporal   = {cache_pairs if cache_pairs_active else 'none (stateless)'}")

    print("=" * 140)

    # Reported for every provider: a custom op resolves through the registered
    # library, not through the EP, so a missing --custom-lib is equally fatal
    # on cpu, gpu and trt.
    custom = find_custom_ops(model)
    if custom:
        logger.info(f"{len(custom)} custom op(s) in the graph: {', '.join(sorted(set(custom)))}")
        if not args.custom_lib:
            logger.warning("the model has custom ops but no --custom-lib was given; the session will fail to load")

    node_output_names, owner = collect_node_outputs(graph)
    base_outputs = [onnx.ValueInfoProto() for _ in graph.output]
    for dst, src in zip(base_outputs, graph.output):
        dst.CopyFrom(src)

    size_map = build_tensor_bytes_map(model)
    if args.no_each_layer_stats:
        # Empty chunks selects the fast path. Nothing is planned because no
        # intermediate tensor is fetched at all.
        chunks = []
        logger.info(f"fast mode: {len(node_output_names)} intermediate tensor(s) "
                    f"not fetched, only the {len(graph.output)} graph output(s); "
                    f"the graph is left untouched")
    else:
        budget_bytes = int(args.mem_budget_gb * (1024 ** 3))
        chunks = plan_chunks(node_output_names, size_map, budget_bytes)
        planned_gb = sum(size_map.get(n, UNKNOWN_TENSOR_BYTES) for n in node_output_names) / (1024 ** 3)
        logger.info(f"{len(node_output_names)} intermediate tensor(s), "
                    f"~{planned_gb:.2f} GiB, fetched in {len(chunks)} chunk(s) "
                    f"of up to {args.mem_budget_gb:g} GiB")

    group_ids = collect_input_groups(args.data)
    logger.info(f"{len(group_ids)} input group(s) from {args.data}")

    bad_rows = []
    n_analysed = 0
    n_skipped = 0
    tensor_map = []
    with tempfile.TemporaryDirectory(prefix="act_stats_") as tmp_dir:
        # The TensorRT engine cache goes in the per-model temp dir: build_session
        # runs once per chunk per group, and rebuilding the engine every time
        # dominates the runtime. Scoping it to this model (and deleting it with
        # the temp dir) keeps one model's engines from being reused for another.
        cache_dir = os.path.join(tmp_dir, "trt_cache")
        os.makedirs(cache_dir, exist_ok=True)
        providers = resolve_providers(args.provider, cache_dir)
        for group_idx in group_ids:
            feed = load_input_group(graph, os.path.join(args.data, str(group_idx)), args.dynamic_dim)
            if tensor_map and cache_pairs_active:
                update(feed, tensor_map, cache_pairs)
            try:
                rows, (analysed, skipped), tensor_map = run_one_group(model, base_outputs, chunks, feed, providers, owner,
                                                          group_idx, args.abs_threshold, args.ref_out, tmp_dir,
                                                          args.custom_lib)
                
            except Exception as e:  # noqa: BLE001
                # An unsupported model only shows up once inference is attempted,
                # so the classification has to happen here.
                verdict = classify_error(e)
                if verdict:
                    raise UnsupportedModel(*verdict) from e
                raise
            bad_rows += rows
            n_analysed += analysed
            n_skipped += skipped

    scope = "graph output" if args.no_each_layer_stats else "node output"
    logger.info(f"{n_analysed} {scope} tensor(s) analysed over {len(group_ids)} group(s)")
    if bad_rows:
        logger.warning(f"{len(bad_rows)} abnormal tensor(s) (NaN/Inf or |value| > {args.abs_threshold:g})")
        tb = pt.PrettyTable()
        tb.field_names = FIELD_NAMES
        tb.align = "l"
        for r in bad_rows[:args.max_table_rows]:
            tb.add_row([r[h] for h in FIELD_NAMES])
        print("\n[Abnormal Activation Tensors: NaN / Inf / overflow]")
        print(tb)
        if len(bad_rows) > args.max_table_rows:
            logger.info(f"table truncated to {args.max_table_rows} row(s), see the csv for all {len(bad_rows)}")
    else:
        logger.info(f"no abnormal tensor (NaN/Inf or |value| > {args.abs_threshold:g})")
    if n_skipped:
        logger.warning(f"{n_skipped} tensor(s) too large, value stats skipped (> {MAX_ELEM_STAT} elements)")
    logger.info(f"graph outputs saved under {args.ref_out}/<group>/")

    # The CSV records abnormalities only, so a clean model contributes just its
    # metadata row: "checked, nothing wrong" and "never checked" must not look
    # the same.
    if writer is not None:
        # scope= says which tensors the file covers. A fast-mode run has
        # seen only the graph outputs, and reading it as a clean per-layer scan
        # would be wrong in the direction that matters.
        writer.writerow({FIELD_NAMES[0]: f"onnx_name={os.path.abspath(onnx_file)}",
                         FIELD_NAMES[1]: f"groups={len(group_ids)}",
                         FIELD_NAMES[2]: f"analysed={n_analysed}",
                         FIELD_NAMES[3]: f"abnormal={len(bad_rows)}",
                         FIELD_NAMES[4]: f"abs_threshold={args.abs_threshold:g}",
                         FIELD_NAMES[5]: f"scope={scope}"})
        writer.writerows(bad_rows)


def log_model_error(onnx_file, headline, reason, detail):
    """Log one model's error. Errors go to the log only, never to a CSV."""
    logger.error(f"{headline}: {onnx_file}")
    logger.error(f"  reason: {reason}")
    logger.error(f"  detail: {detail}")


def main():
    parser = argparse.ArgumentParser(
        description="ONNX runtime stat: run onnxruntime inference and collect each node output max/min/mean/std plus a NaN/Inf check")
    parser.add_argument("--onnx", type=str, required=True, help="onnx file to analyse")
    parser.add_argument("--out", type=str, required=True, help=f"directory to save {CSV_NAME}")
    parser.add_argument("--data", type=str, required=True, help="user input data dir, layout <data>/<idx>/<input_tensorname>.bin")
    parser.add_argument("--ref-out", type=str, required=True, help="save the graph outputs of each group to <ref-out>/<idx>/<output_tensorname>.bin")
    parser.add_argument("--cache-meta", type=str, default="", help="json with the temporal in/out pairing; without it the '<name>' / '<name>_out' convention is used")
    parser.add_argument("--no-temporal-update", action="store_true",
                        help="run every group with its own input bins only: the outputs of one group "
                             "are NOT fed into the next group's temporal inputs. Use this when the "
                             "groups are not consecutive frames of one sequence (e.g. mixed datasets "
                             "or standalone frames), otherwise the feedback chain silently carries "
                             "one group's state into the next")
    parser.add_argument("--provider", type=str, default="gpu", choices=sorted(TYPE_MAP_PROVIDER_TYPE),
                        help="onnxruntime execution provider to run with (default: gpu); falls back to cpu with a warning when the provider is missing from this build")
    parser.add_argument("--custom-lib", type=str, action="append", default=[], metavar="LIB",
                        help="onnxruntime custom op shared library; repeat for several. Required by a model with "
                            "custom ort ops, which has no kernel without it.")
    parser.add_argument("--no-each-layer-stats", action="store_true",
                        help="only run the graph and stat its outputs, skipping the per-layer statistics.")
    parser.add_argument("--dynamic-dim", type=int, default=1, help="value used for dynamic dimensions (default: 1)")
    parser.add_argument("--abs-threshold", type=float, default=DEFAULT_ABS_THRESHOLD,
                        help="flag activations whose |max| or |min| exceeds "
                            f"this value (default: {DEFAULT_ABS_THRESHOLD:g}, the fp16 max normal)")
    parser.add_argument("--mem-budget-gb", type=float, default=DEFAULT_MEM_BUDGET_GB,
                        help="memory budget for the intermediate tensors of one "
                            f"chunk (default: {DEFAULT_MEM_BUDGET_GB:g} GiB); the graph is re-run once per chunk")
    parser.add_argument("--max-table-rows", type=int, default=DEFAULT_MAX_TABLE_ROWS,
                        help="max abnormal rows printed as a table "
                            f"(default: {DEFAULT_MAX_TABLE_ROWS}); the csv always holds them all")
    args = parser.parse_args()

    if args.cache_meta and not os.path.isfile(args.cache_meta):
        parser.error(f"--cache-meta {args.cache_meta} is not a file")
    if args.abs_threshold <= 0:
        parser.error("--abs-threshold must be positive")
    if args.mem_budget_gb <= 0:
        parser.error("--mem-budget-gb must be positive")
    if not os.path.isfile(args.onnx):
        parser.error(f"--onnx {args.onnx} is not a file")
    if not os.path.isdir(args.data):
        parser.error(f"--data {args.data} is not a directory")
    for lib in args.custom_lib:
        if not os.path.isfile(lib):
            parser.error(f"--custom-lib {lib} is not a file")

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.ref_out, exist_ok=True)

    csv_path = os.path.join(args.out, CSV_NAME)
    failed = False
    written = False
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELD_NAMES, extrasaction="ignore")
        writer.writeheader()
        try:
            dump_onnx_runtime_stat(args.onnx, args, writer)
            written = True
        except UnsupportedModel as e:
            log_model_error(args.onnx, "NOT SUPPORTED by onnxruntime", e.reason, e.detail)
            failed = True
        except Exception as e:  # noqa: BLE001
            log_model_error(args.onnx, "FAILED to process", type(e).__name__, " ".join(str(e).split()))
            failed = True

    if written:
        logger.info(f"CSV saved: {csv_path}")
    else:
        os.remove(csv_path)
        logger.error(f"no model could be analysed, {CSV_NAME} not written")
    if failed:
        return 1

    logger.success(f"onnx inferred ok: {args.onnx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
