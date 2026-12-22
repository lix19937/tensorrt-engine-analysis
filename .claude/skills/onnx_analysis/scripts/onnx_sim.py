#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# /**************************************************************
#  * @Author: ljw
#  * @Date: 2026-04-19 10:14:11
#  * @Last Modified by: ljw
#  * @Last Modified time: 2026-04-21 14:34:02
#  **************************************************************/
"""
ONNX graph optimization with three interchangeable back ends.

  onnxsim has register (onnxsim/model_checking.py:137-141):
  sess_options = rt.SessionOptions()
  if custom_lib is not None:
      if os.path.exists(custom_lib):
          sess_options.register_custom_ops_library(custom_lib)

  onnxslim has NOT (onnxslim/utils.py:198),NO SessionOptions:
  sess = rt.InferenceSession(onnx_model, providers=["CPUExecutionProvider"])


Requirements:
  1. Optimize one onnx file (--onnx) into the directory --out names, as
     <out>/sim.onnx. The output name is derived, never passed in, so every
     downstream step knows where the model landed without being told.
  2. Back ends, selected with --pattern:
       onnxslim    (default) fuses/folds and rewrites, keeps custom domains
       onnxsim     constant folding + shape inference, validates via onnxruntime
       polygraphy  "surgeon sanitize --fold-constants", the most conservative
  3. On ANY failure the error is logged and the ORIGINAL model is copied to the
     output path, so a downstream step always has a usable model to consume.
     External data files referenced by the model are copied along with it.
  4. The produced file is verified before being called a success: it must exist,
     parse as onnx, hold at least one node, and keep the graph input/output
     names -- neither onnxslim nor polygraphy reports every failure through its
     return value, so trusting them blindly would let a broken file through.
  5. --check additionally verifies NUMERICAL alignment: the original and the
     optimized model are run on the same random onnx and their outputs
     compared. A mismatch is treated as a failure, so it falls back to the
     original. None of the three back ends does this by default -- onnxslim's
     model_check is off unless asked for, and polygraphy does not check at all.

Exit code is 1 if the model fell back to the original copy, else 0. The output
file exists in both cases; the exit code is what distinguishes them.

Two tables are produced: a before/after breakdown, one row per op_type with its
count on each side, then TOTAL nodes and model size; and the one-row summary
table. Both are printed and both go into <out>/onnx_sim.md, which is written on
every run, including one that fell back -- that is the run worth keeping.
Failing to write it is logged but does not change the exit code.

Two counting rules differ between the tables, deliberately:
  * The breakdown counts nodes inside If / Loop / Scan bodies; the summary's
    nodes_in/nodes_out count the top-level graph only. A model whose work
    lives in a Loop body therefore shows a larger TOTAL than nodes_out.
  * Model size includes external .data sidecars. A model past the 2 GiB
    protobuf limit keeps its weights beside the .onnx, and measuring only the
    .onnx would report it as a few hundred KB.
Size and node count move independently -- constant folding turns computation
into weights, which can grow the file while shrinking the graph -- so size is
its own row rather than something implied by the node delta.

Notes:
  * --custom_op takes an op_type (e.g. VFEScatterPlugin), not a node name, and
    needs --domain plus a --version >= 1 to produce a loadable model. It only
    applies to --pattern onnxsim.
  * --custom_lib points at an onnxruntime custom-op shared library; when it is
    given the ops already resolve, so no domain rewrite is done. It is also
    registered on the --check sessions, so a custom-op model can be alignment
    checked instead of reporting SKIP.
  * --check cannot measure a model onnxruntime refuses to load: a custom op
    whose library was not passed via --custom_lib, and ir_version 11/12 or
    opset 23 beyond what the installed onnxruntime accepts. Those report
    align=SKIP rather than passing, so SKIP must not be read as "aligned".
  * --check runs on random input, which exercises the graph but proves nothing
    about accuracy on real data. It catches structural breakage, not
    distribution-dependent overflow.

Usage:
  python3 onnx_sim.py --onnx model.onnx --out ./sim          # -> ./sim/sim.onnx
  python3 onnx_sim.py --onnx model.onnx --out ./sim --check
  python3 onnx_sim.py --onnx model.onnx --out ./sim --check --custom_lib libcustom_ort_op.so
  python3 onnx_sim.py --onnx m3in1.onnx --out ./sim --pattern onnxsim \
      --custom_op VFEScatterPlugin --domain trt.plugins --version 1
"""

import os
import sys
import time
import shutil
import argparse
import subprocess

from datetime import datetime
from collections import Counter

import numpy as np
import onnx
import onnxslim
import prettytable as pt
from onnx import OperatorSetIdProto, TensorProto
from onnxsim import simplify, model_info
from loguru import logger

# Route log records to stdout so they interleave with the printed report in
# order. loguru's default sink is stderr, which would reorder the two streams
# relative to each other when both go to a terminal or a pipe.
logger.remove()
logger.add(sys.stdout,
           level="INFO",
           format="<green>{time:HH:mm:ss}</green> |"
                  "<cyan>{file}:{line}</cyan> | <level>{level: <7}</level> | <level>{message}</level>")

PATTERNS = ("onnxslim", "onnxsim", "polygraphy")
# polygraphy is an external CLI; a hung invocation would stall a whole batch.
POLYGRAPHY_TIMEOUT_S = 1800
# Protobuf cannot serialize a message above 2 GiB, so anything close to it is
# written with the weights in a side file instead.
PROTOBUF_LIMIT = 2 * 1024 * 1024 * 1024

# The output name is derived, never passed in: the model always lands on
# <out>/sim.onnx so the downstream steps can hardcode one path.
SINGLE_OUT_NAME = "sim.onnx"
SUMMARY_MD_NAME = "onnx_sim.md"

SUMMARY_FIELDS = ["model", "pattern", "status", "nodes_in", "nodes_out", "delta", "align", "sec", "detail"]
# Per-model before/after breakdown. Node counts here include subgraph bodies,
# unlike the summary's nodes_in/nodes_out, which are the top-level graph only.
COMPARE_FIELDS = ["item", "before", "after", "delta"]
# numpy.allclose-style tolerances for the --check alignment run. Loose enough to
# absorb the reassociation a fusion causes, tight enough that a real functional
# change still trips it.
DEFAULT_ATOL = 1e-3
DEFAULT_RTOL = 1e-2


class OptimizeError(Exception):
    """An optimizer failed, or produced a file we refuse to trust."""


# --------------------------------------------------------------------------- #
# model helpers
# --------------------------------------------------------------------------- #
def iter_all_graphs(graph):
    """Yield `graph` and every subgraph nested in a node attribute.

    If / Loop / Scan bodies carry their own initializers and external-data
    references, which a flat pass over graph.initializer would miss.
    """
    yield graph
    for node in graph.node:
        for attr in node.attribute:
            if attr.HasField("g"):
                yield from iter_all_graphs(attr.g)
            for sub in attr.graphs:
                yield from iter_all_graphs(sub)


def iter_all_tensors(graph):
    """Yield every TensorProto reachable from `graph`, subgraphs included."""
    for sub in iter_all_graphs(graph):
        for init in sub.initializer:
            yield init
        for node in sub.node:
            for attr in node.attribute:
                if attr.HasField("t"):
                    yield attr.t
                for t in attr.tensors:
                    yield t


def external_data_files(onnx_file):
    """Relative locations of the external data files a model depends on.

    Loaded with load_external_data=False on purpose: we want the recorded
    locations, not the decoded weights.
    """
    model = onnx.load(onnx_file, load_external_data=False)
    locations = []
    for tensor in iter_all_tensors(model.graph):
        if tensor.data_location != TensorProto.EXTERNAL:
            continue
        for kv in tensor.external_data:
            if kv.key == "location":
                locations.append(kv.value)
    return sorted(set(locations))


def graph_signature(onnx_file_or_model):
    """Return (input_names, output_names, node_count) for a model.

    The names are the model's contract with the code that feeds and reads it,
    so an optimizer that renames them has broken the model for its caller even
    if the file itself is valid onnx.
    """
    if isinstance(onnx_file_or_model, str):
        model = onnx.load(onnx_file_or_model, load_external_data=False)
    else:
        model = onnx_file_or_model
    graph = model.graph
    initializers = {init.name for init in graph.initializer}
    # Legacy models (IR < 4) list their weights in graph.input as well; those
    # are not real feeds and must not count as part of the signature.
    inputs = [i.name for i in graph.input if i.name not in initializers]
    outputs = [o.name for o in graph.output]
    return inputs, outputs, len(graph.node)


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
    onnx.save(model, output, save_as_external_data=True,
                all_tensors_to_one_file=True, location=data_name,
                size_threshold=1024)
    logger.info(f"weights written to external data file {data_name}")


def copy_original(src, dst):
    """Copy the original model to `dst`, external data files included."""
    if os.path.abspath(src) == os.path.abspath(dst):
        logger.warning("output path is the input path, nothing to copy")
        return
    dst_dir = os.path.dirname(os.path.abspath(dst))
    os.makedirs(dst_dir, exist_ok=True)
    shutil.copyfile(src, dst)
    logger.warning(f"fallback: original model copied to {dst}")

    src_dir = os.path.dirname(os.path.abspath(src))
    if src_dir == dst_dir:
        # Same directory: the relative locations already resolve.
        return
    for loc in external_data_files(src):
        src_data = os.path.join(src_dir, loc)
        dst_data = os.path.join(dst_dir, loc)
        if not os.path.isfile(src_data):
            logger.error(f"external data file missing: {src_data}, the copied model will not load")
            continue
        os.makedirs(os.path.dirname(dst_data), exist_ok=True)
        shutil.copyfile(src_data, dst_data)
        logger.warning(f"fallback: external data copied to {dst_data}")


def verify_output(output, ref_signature):
    """Check that `output` is a model we can hand downstream; return node count.

    onnxslim returns a ModelProto even for a graph it could not process, and
    polygraphy can exit non-zero without writing anything, so the file itself
    is the only trustworthy evidence that the run succeeded.
    """
    if not os.path.isfile(output):
        raise OptimizeError("no output file was produced")
    if os.path.getsize(output) == 0:
        raise OptimizeError("output file is empty")
    try:
        model = onnx.load(output, load_external_data=False)
    except Exception as e:  # noqa: BLE001
        raise OptimizeError(f"output file does not parse as onnx: {e}") from e
    inputs, outputs, n_node = graph_signature(model)
    if n_node == 0:
        raise OptimizeError("output graph has no node left")
    ref_in, ref_out, _ = ref_signature
    if inputs != ref_in:
        raise OptimizeError(f"graph inputs changed: {ref_in} -> {inputs}")
    if outputs != ref_out:
        raise OptimizeError(f"graph outputs changed: {ref_out} -> {outputs}")
    return n_node


# --------------------------------------------------------------------------- #
# optimizers
# --------------------------------------------------------------------------- #
def patch_custom_ops(model, custom_ops, custom_op_domain, version):
    """Move custom ops into their own domain and register that domain.

    Ops are matched on op_type, which is what identifies an operator; a node
    name is also accepted because it costs nothing and older invocations used
    it. Without the matching opset_import entry the model does not load, so the
    import is added when absent.
    """
    n_patched = 0
    for node in model.graph.node:
        if node.op_type in custom_ops or (node.name and node.name in custom_ops):
            node.domain = custom_op_domain
            n_patched += 1
            logger.info(f"set node[{node.name or node.op_type}] op_type={node.op_type} domain={node.domain}")
    if not n_patched:
        logger.warning(f"none of {custom_ops} matched an op_type or node name")

    if any(imp.domain == custom_op_domain for imp in model.opset_import):
        return
    new_imp = OperatorSetIdProto()
    new_imp.domain = custom_op_domain
    new_imp.version = version
    model.opset_import.append(new_imp)
    logger.info(f"added opset_import {custom_op_domain}:{version}")


def run_onnxsim(model, custom_lib, custom_ops, custom_op_domain, version):
    """onnxsim: constant folding plus shape inference. Returns the new model."""
    # With a custom-op library the ops already resolve in onnxruntime, so the
    # domain rewrite is only needed when no library is supplied.
    if not custom_lib and custom_ops:
        patch_custom_ops(model, custom_ops, custom_op_domain, version)

    try:
        model_simp, check_ok = simplify(model, custom_lib=custom_lib)
    except Exception as e:  # noqa: BLE001
        # Typically "No Op registered for <plugin> with domain_version of N":
        # onnxsim validates through onnxruntime, which has no kernel for a
        # plugin. Pass --custom_lib, or use onnxslim instead.
        raise OptimizeError(f"{type(e).__name__}: {e}") from e

    if not check_ok:
        # The simplified graph disagrees with the original on some output, so
        # it is not equivalent. Report the diff, then let the caller fall back.
        logger.error("onnxsim check failed: the simplified model is not "
                     "equivalent to the original")
        logger.error("try --pattern onnxslim, or onnxsim's --skip-fuse-bn / --skip-optimization")
        model_info.print_simplifying_info(model, model_simp)
        raise OptimizeError("onnxsim validation reported a mismatch")

    logger.info("onnxsim finished, here is the difference:")
    model_info.print_simplifying_info(model, model_simp)
    return model_simp


def run_onnxslim(model):
    """onnxslim: fuse/fold/eliminate. Returns the new model.

    model_check is deliberately left off here: it would run onnxruntime twice
    over the graph, and it cannot run at all on the plugin models. Numerical
    equivalence is checked separately by check_alignment(), which compares the
    saved file against the original and works the same way for all three
    back ends.
    """
    try:
        slimmed = onnxslim.slim(model)
    except Exception as e:  # noqa: BLE001
        raise OptimizeError(f"{type(e).__name__}: {e}") from e
    # slim() hands back a ModelProto even when it could not do anything useful,
    # so a truthiness test proves nothing; the real gate is verify_output().
    if slimmed is None:
        # slim() returns None when its own model_check found a mismatch.
        raise OptimizeError("onnxslim returned None")
    return slimmed


def run_polygraphy(onnx_file, output):
    """polygraphy surgeon sanitize --fold-constants. Writes `output` itself."""
    cmd = ["polygraphy", "surgeon", "sanitize", "--fold-constants", onnx_file, "-o", output]
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    try:
        # A list argv, not a shell string: paths with spaces would otherwise be
        # split into separate arguments.
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=POLYGRAPHY_TIMEOUT_S)
    except FileNotFoundError as e:
        raise OptimizeError("polygraphy CLI not found on PATH") from e
    except subprocess.TimeoutExpired as e:
        raise OptimizeError(f"polygraphy timed out after {POLYGRAPHY_TIMEOUT_S}s") from e
    out = (proc.stdout or "") + (proc.stderr or "")
    logger.info(f"polygraphy returncode={proc.returncode}\n{out.strip()}")
    if proc.returncode != 0:
        # The original code logged the return code and carried on, which turned
        # a failed run into a silent "success" with no output file.
        raise OptimizeError(f"polygraphy exited with {proc.returncode}: "
                            f"{polygraphy_error_line(out)}")


def polygraphy_error_line(output):
    """Pick the most informative line out of polygraphy's output.

    The full output ends in a Python traceback whose last frames are library
    internals, so a blind tail slice reports the wrong thing. Prefer the
    exception line, then polygraphy's own [E] lines.
    """
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    for line in reversed(lines):
        # "SomeError: message" at column 0 is the exception that ended the run.
        if not line.startswith(("[", "File ", "  ")) and ": " in line:
            return line[:200]
    for line in reversed(lines):
        if line.startswith("[E]"):
            return line[:200]
    return lines[-1][:200] if lines else "no output"


def optimize(pattern, onnx_file, output, args):
    """Run the selected optimizer, leaving the result at `output`."""
    if pattern == "polygraphy":
        # polygraphy takes a path and writes the file itself, so it also keeps
        # external data working without us loading the weights into memory.
        run_polygraphy(onnx_file, output)
        return

    # External data must be loaded, otherwise the optimizer would fold against
    # weights it cannot see and the saved model would lose them.
    model = onnx.load(onnx_file, load_external_data=True)
    if pattern == "onnxsim":
        result = run_onnxsim(model, args.custom_lib, args.custom_op, args.domain, args.version)
    else:
        result = run_onnxslim(model)
    save_model(result, output)


# --------------------------------------------------------------------------- #
# numerical alignment
# --------------------------------------------------------------------------- #
class AlignmentSkipped(Exception):
    """Alignment could not be measured, e.g. onnxruntime cannot load the model."""


def gen_check_feed(model, seed=0):
    """Random-ish inputs for an alignment run, one entry per real graph input.

    Integer inputs are filled with zeros rather than random values: they are
    almost always shape/index tensors, and a random index would make the graph
    fail to run for reasons that have nothing to do with the optimization.
    """
    rng = np.random.RandomState(seed)
    initializers = {init.name for init in model.graph.initializer}
    feed = {}
    for vi in model.graph.input:
        if vi.name in initializers:
            continue
        tensor_type = vi.type.tensor_type
        shape = []
        for dim in tensor_type.shape.dim:
            # A dynamic dim (dim_param, or 0/-1) is pinned to 1: the smallest
            # shape that still exercises every node.
            shape.append(dim.dim_value if dim.dim_value > 0 else 1)
        np_dtype = np.dtype(onnx.helper.tensor_dtype_to_np_dtype(tensor_type.elem_type))
        shape = shape or [1]
        if np_dtype == np.bool_:
            feed[vi.name] = np.ones(shape, dtype=np_dtype)
        elif np.issubdtype(np_dtype, np.integer):
            feed[vi.name] = np.zeros(shape, dtype=np_dtype)
        else:
            feed[vi.name] = rng.rand(*shape).astype(np_dtype)
    return feed


def run_for_check(onnx_file, feed, custom_lib=None):
    """Run a model on CPU with ort's own optimizer disabled.

    Disabling ORT_ENABLE_ALL matters: with it on, onnxruntime would optimize
    both graphs before running them and could paper over exactly the difference
    we are trying to measure.

    --custom_lib is registered here too, not only on the onnxsim path. A custom
    op resolves through the library on the session, CPU included, so without it
    a custom-op model is unloadable and the whole alignment check degrades to
    SKIP -- exactly the model that most needs checking. A library that cannot be
    registered (a TensorRT plugin .so exports no RegisterCustomOps) is reported
    as skipped rather than crashing the run: the optimization itself succeeded,
    only its verification did not.
    """
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if custom_lib:
        try:
            opts.register_custom_ops_library(os.path.abspath(custom_lib))
        except Exception as e:  # noqa: BLE001
            # Head of the message, not the tail: the useful part ("Failed to get
            # symbol RegisterCustomOps") comes first, and a tail slice would cut
            # it mid-word.
            raise AlignmentSkipped(f"--custom_lib {custom_lib} cannot be registered: "
                                   f"{' '.join(str(e).split())[:160]}") from e
    try:
        sess = ort.InferenceSession(onnx_file, opts, providers=["CPUExecutionProvider"])
    except Exception as e:  # noqa: BLE001
        # Unsupported ir_version, an opset onnxruntime does not implement yet,
        # or a custom op whose library was not supplied via --custom_lib.
        raise AlignmentSkipped(" ".join(str(e).split())[-160:]) from e
    names = [o.name for o in sess.get_outputs()]
    return dict(zip(names, sess.run(names, feed)))


def check_alignment(src, dst, atol, rtol, custom_lib=None):
    """Compare original vs optimized outputs on the same inputs.

    Returns (max_abs_diff, max_rel_diff). Raises OptimizeError when the two
    disagree beyond the tolerance, so the caller falls back to the original,
    and AlignmentSkipped when onnxruntime cannot run the model at all.
    """
    try:
        import onnxruntime  # noqa: F401
    except ImportError as e:
        raise AlignmentSkipped("onnxruntime is not installed") from e

    feed = gen_check_feed(onnx.load(src, load_external_data=False))
    if not feed:
        raise AlignmentSkipped("model has no real graph input to feed")
    ref = run_for_check(src, feed, custom_lib)
    got = run_for_check(dst, feed, custom_lib)

    if set(ref) != set(got):
        raise OptimizeError(f"output names changed: {sorted(ref)} -> {sorted(got)}")

    worst_abs = worst_rel = 0.0
    for name in ref:
        a = np.asarray(ref[name], dtype=np.float64)
        b = np.asarray(got[name], dtype=np.float64)
        if a.shape != b.shape:
            raise OptimizeError(f"output {name!r} shape changed: {a.shape} -> {b.shape}")
        if a.size == 0:
            continue
        diff = np.abs(a - b)
        # NaN in the same place on both sides is agreement, not a mismatch.
        both_nan = np.isnan(a) & np.isnan(b)
        diff = np.where(both_nan, 0.0, diff)
        worst_abs = max(worst_abs, float(np.nanmax(diff)))
        worst_rel = max(worst_rel, float(np.nanmax(diff / np.maximum(np.abs(a), 1e-12))))

    # Mirrors numpy.allclose: an absolute floor plus a relative term, so both
    # tiny and large activations are judged sensibly.
    if worst_abs > atol and worst_rel > rtol:
        raise OptimizeError(f"outputs diverged: max_abs={worst_abs:.3e} "
                            f"(atol={atol:g}), max_rel={worst_rel:.3e} "
                            f"(rtol={rtol:g})")
    return worst_abs, worst_rel


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def process_one_model(onnx_file, output, args):
    """Optimize one model; on any failure copy the original to `output`.

    Always leaves a usable model at `output`. Returns a summary row whose
    status is "OK" or "FALLBACK".
    """
    print("=" * 100)
    print(f"onnx    = {onnx_file}")
    print(f"output  = {output}")
    print(f"pattern = {args.pattern}")
    print("=" * 100)

    signature = graph_signature(onnx_file)
    n_in = signature[2]
    # Taken before the run: on the fallback path `output` is a copy of the
    # original, and reading the histogram back from it would be circular.
    ops_in = op_histogram(onnx_file)
    size_in = model_size_bytes(onnx_file)
    align = "-"
    t0 = time.perf_counter()
    try:
        optimize(args.pattern, onnx_file, output, args)
        n_out = verify_output(output, signature)
        if args.check:
            # Runs after verify_output so we only feed a file that parses.
            try:
                max_abs, max_rel = check_alignment(onnx_file, output, args.atol, args.rtol, args.custom_lib)
                align = f"{max_abs:.1e}"
                logger.success(f"alignment ok: max_abs={max_abs:.3e} max_rel={max_rel:.3e}")
            except AlignmentSkipped as e:
                align = "SKIP"
                logger.warning(f"alignment not measurable: {e}")
        status, detail = "OK", ""
        logger.success(f"{args.pattern} done: {n_in} -> {n_out} nodes")
        if n_out > n_in:
            # Not a failure: onnxslim's MatMul+Add -> Gemm fusion adds
            # rank-adapting Reshapes, trading node count for better kernels.
            logger.info(f"node count grew by {n_out - n_in}, expected when a "
                        f"fusion inserts shape-adapting nodes")
    except Exception as e:  # noqa: BLE001
        detail = " ".join(str(e).split())[:200]
        logger.error(f"{args.pattern} failed on {onnx_file}: {type(e).__name__}: {detail}")
        copy_original(onnx_file, output)
        # The fallback copy is the original, so it trivially agrees with itself.
        status, n_out, align = "FALLBACK", n_in, "-"
    sec = time.perf_counter() - t0

    # Read back from what was actually written, so a FALLBACK reports the
    # copy's real numbers rather than an assumption about it.
    ops_out = op_histogram(output)
    size_out = model_size_bytes(output)
    print_comparison(make_stem(onnx_file), ops_in, ops_out, size_in, size_out)

    delta = n_out - n_in
    return {"model": make_stem(onnx_file), "pattern": args.pattern,
            "status": status, "nodes_in": n_in, "nodes_out": n_out,
            "delta": f"{delta:+d}", "align": align, "sec": f"{sec:.1f}",
            "detail": detail,
            # Not summary columns; carried for the per-model comparison table
            # in the markdown report.
            "_ops_in": ops_in, "_ops_out": ops_out,
            "_size_in": size_in, "_size_out": size_out}


def iter_all_nodes(graph):
    """Yield every node in `graph`, descending into attribute subgraphs.

    If / Loop / Scan bodies hold real work. Counting only graph.node would
    report a fusion inside a Loop body as "no change", and would let an
    optimizer that flattened a subgraph look like it had deleted the work.
    """
    for node in graph.node:
        yield node
        for attr in node.attribute:
            if attr.HasField("g"):
                yield from iter_all_nodes(attr.g)
            for sub in attr.graphs:
                yield from iter_all_nodes(sub)


def op_histogram(onnx_file):
    """Map op_type -> node count for a model, subgraphs included.

    Returns an empty Counter if the model cannot be read: the per-op table is
    a diagnostic, and failing to build it must not turn a successful
    optimization into a failed run.
    """
    try:
        model = onnx.load(onnx_file, load_external_data=False)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"cannot read {onnx_file} for the op breakdown: {e}")
        return Counter()
    return Counter(n.op_type for n in iter_all_nodes(model.graph))


def model_size_bytes(onnx_file):
    """On-disk size of a model, counting its external data files.

    A model saved past the 2 GiB protobuf limit keeps its weights in a
    sidecar; measuring only the .onnx would report a multi-GiB model as a few
    hundred KB and make every such optimization look like a huge win.
    """
    path = os.path.abspath(onnx_file)
    if not os.path.isfile(path):
        return 0
    total = os.path.getsize(path)
    try:
        model = onnx.load(path, load_external_data=False)
    except Exception:  # noqa: BLE001
        return total
    seen = set()
    base = os.path.dirname(path)
    for init in model.graph.initializer:
        if init.data_location != onnx.TensorProto.EXTERNAL:
            continue
        for kv in init.external_data:
            if kv.key != "location":
                continue
            ext = os.path.join(base, kv.value)
            # One data file backs many initializers; count it once.
            if ext in seen or not os.path.isfile(ext):
                continue
            seen.add(ext)
            total += os.path.getsize(ext)
    return total


def human_size(num_bytes):
    """Format a byte count for the comparison table."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1024


def comparison_rows(ops_in, ops_out, size_in, size_out):
    """Build the before/after rows: one per op_type, then the totals.

    Every op_type appearing on either side gets a row, so an op the optimizer
    removed entirely (count 0 after) and one it introduced (0 before) are both
    visible. Rows are ordered by how much the count moved, largest first: what
    the optimizer actually did is the point of the table, and an alphabetical
    listing buries it under whatever unchanged ops happen to sort early.
    """
    rows = []
    for op in set(ops_in) | set(ops_out):
        before, after = ops_in.get(op, 0), ops_out.get(op, 0)
        rows.append({"item": op, "before": str(before), "after": str(after),
                     "delta": f"{after - before:+d}",
                     "_sort": abs(after - before)})
    rows.sort(key=lambda r: (-r["_sort"], r["item"]))
    for row in rows:
        del row["_sort"]

    total_in, total_out = sum(ops_in.values()), sum(ops_out.values())
    rows.append({"item": "TOTAL nodes", "before": str(total_in),
                 "after": str(total_out),
                 "delta": f"{total_out - total_in:+d}"})
    # Size shrinks for a different reason than node count (folded constants
    # become weights, which can grow the file while shrinking the graph), so
    # it is reported as its own row rather than implied by the node delta.
    pct = ""
    if size_in:
        pct = f" ({(size_out - size_in) / size_in * 100:+.1f}%)"
    rows.append({"item": "model size", "before": human_size(size_in),
                 "after": human_size(size_out),
                 "delta": f"{'+' if size_out >= size_in else '-'}"
                          f"{human_size(abs(size_out - size_in))}{pct}"})
    return rows


def print_comparison(model, ops_in, ops_out, size_in, size_out):
    """Print the per-op before/after table for one model."""
    rows = comparison_rows(ops_in, ops_out, size_in, size_out)
    table = pt.PrettyTable()
    table.field_names = COMPARE_FIELDS
    table.align = "l"
    for row in rows:
        table.add_row([row[h] for h in COMPARE_FIELDS])
    print(f"\n[Before/after breakdown: {model}]")
    print(table)


def make_stem(onnx_file):
    """Build a collision-free stem: '<parent>_<file_stem>'.

    Many models are called sim.onnx in sibling directories, so the parent
    directory is part of the label to keep the summary table unambiguous about
    which of them a row describes.
    """
    abs_path = os.path.abspath(onnx_file)
    stem = os.path.splitext(os.path.basename(abs_path))[0]
    parent = os.path.basename(os.path.dirname(abs_path))
    return f"{parent}_{stem}" if parent else stem


def write_markdown(path, rows, args):
    """Write the summary table as a markdown report.

    The same rows the console table is built from, so the two cannot drift.
    Cell text is escaped for '|': a detail line is an exception message and has
    already contained one, which silently splits the row into extra columns.
    """
    bad = [r for r in rows if r["status"] != "OK"]

    def cell(value):
        return str(value).replace("|", "\\|")

    lines = [
        "# onnx graph optimization summary",
        "",
        f"- generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- pattern: `{args.pattern}`",
        f"- alignment check: {'on' if args.check else 'off'}"
        + (f" (atol={args.atol:g}, rtol={args.rtol:g})" if args.check else ""),
        "",
        "## results",
        "",
        "| " + " | ".join(SUMMARY_FIELDS) + " |",
        "|" + "|".join(["---"] * len(SUMMARY_FIELDS)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(cell(row[h]) for h in SUMMARY_FIELDS) + " |")

    lines += ["", "## before / after breakdown", ""]
    # Node counts here include subgraph bodies, so they can exceed the
    # nodes_in/nodes_out above, which are the top-level graph only.
    lines.append("Node counts below include If / Loop / Scan subgraph bodies, "
                 "so they may exceed the `nodes_in` / `nodes_out` columns "
                 "above, which count the top-level graph only.")
    detailed = [r for r in rows if "_ops_in" in r]
    if not detailed:
        # The model failed before it could be read; there is nothing to
        # compare, and an empty table would just look broken.
        lines += ["", "The model could not be read, so there is nothing to "
                      "compare."]
    for row in detailed:
        lines += ["", f"### {row['model']}", "",
                  "| " + " | ".join(COMPARE_FIELDS) + " |",
                  "|" + "|".join(["---"] * len(COMPARE_FIELDS)) + "|"]
        for item in comparison_rows(row["_ops_in"], row["_ops_out"], row["_size_in"], row["_size_out"]):
            lines.append("| " + " | ".join(cell(item[h]) for h in COMPARE_FIELDS) + " |")

    lines += ["", "## verdict", ""]
    if bad:
        # The detail column is truncated to keep the table readable, so the
        # failure is repeated here where a long message has room.
        for row in bad:
            lines.append(f"- **{row['status']}** `{row['model']}` -- {cell(row['detail']) or 'no detail'}")
    else:
        lines.append("Optimized ok.")
    if args.check:
        lines += ["",
                  "> `align` is the max absolute output difference on random "
                  "input. `SKIP` means onnxruntime could not load the model "
                  "(plugin op, or an ir_version/opset it does not accept) -- "
                  "it is not a pass.",
                  ""]
    else:
        lines += ["",
                  "> Numerical alignment was NOT verified; pass `--check` to "
                  "compare the optimized model against the original.",
                  "⚠️ WARNING: random input check only verifies graph structural correctness, NOT numerical accuracy. "
                  "Must use real data in `onnx_act_stats.py` for precision validation.",
                  ""]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


def main():
    parser = argparse.ArgumentParser(
        description="ONNX graph optimization via onnxslim / onnxsim / "
                    "polygraphy; on failure the original model is copied to "
                    "the output path"
    )
    parser.add_argument("--onnx", type=str, required=True, help="onnx file to optimize")
    parser.add_argument("--out", type=str, required=True,
                        help=f"output directory for the optimized model and "
                             f"{SUMMARY_MD_NAME}; the result is <out>/{SINGLE_OUT_NAME}")
    parser.add_argument("--custom_lib", type=str, default=None,
                        help="ort custom op shared library, used by --pattern onnxsim and by --check; without it a "
                             "custom-op model cannot be loaded and --check reports SKIP")
    parser.add_argument("--custom_op", action="append", default=[],
                        help="ort custom op_type, repeatable: --custom_op  nms_plugin --custom_op msda_plugin")
    parser.add_argument("--domain", type=str, default="", help="domain to move --custom_op into, e.g. trt.plugins")
    parser.add_argument("--version", type=int, default=1, help="opset version of --domain (must be >= 1)")
    parser.add_argument("--pattern", type=str, default="onnxslim", choices=PATTERNS,
                        help="optimizer to use (default: onnxslim), onnxslim and "
                             "polygraphy will skip custom op, when onnx with custom op, onnxslim infer not support")
    parser.add_argument("--check", action="store_true",
                        help="verify numerical alignment: run the original and the optimized model on the same random "
                             "input and compare outputs; a mismatch falls back to the original. Needs onnxruntime, "
                             "and reports SKIP for models it cannot load (a custom op with no --custom_lib, "
                             "ir_version too new)")
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL,
                        help=f"absolute tolerance for --check (default: {DEFAULT_ATOL:g})")
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL,
                        help=f"relative tolerance for --check (default: {DEFAULT_RTOL:g})")
    args = parser.parse_args()

    # An opset_import with version 0 makes the model unloadable: the checker
    # reports "No Op registered for <op> with domain_version of 0".
    if args.custom_op and not args.domain:
        parser.error("--custom_op needs --domain to move the ops into")
    if args.domain and args.version < 1:
        parser.error("--version must be >= 1 for a valid opset_import")
    if (args.atol != DEFAULT_ATOL or args.rtol != DEFAULT_RTOL) and not args.check:
        parser.error("--atol/--rtol only apply together with --check")
    if args.check and (args.atol <= 0 or args.rtol <= 0):
        parser.error("--atol and --rtol must be positive")
    if args.custom_op and args.pattern != "onnxsim":
        parser.error(f"--custom_op only applies to --pattern onnxsim, not {args.pattern}")
    # onnxsim's simplify() silently ignores a custom_lib that does not exist, so
    # a mistyped path would look like it worked. Caught here instead.
    if args.custom_lib and not os.path.isfile(args.custom_lib):
        parser.error(f"--custom_lib {args.custom_lib} is not a file")

    if not args.onnx:
        parser.error("no onnx file given: pass --onnx")
        
    if not args.out:
        parser.error("no out dir given: pass --out")
        
    out_dir = os.path.abspath(args.out)
    if not os.path.isfile(args.onnx):
        parser.error(f"--onnx {args.onnx} is not a file")
    dst = os.path.join(out_dir, SINGLE_OUT_NAME)
    if os.path.abspath(args.onnx) == dst:
        parser.error(f"--out would overwrite the onnx {args.onnx}")
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    try:
        rows.append(process_one_model(args.onnx, dst, args))
    except Exception as e:  # noqa: BLE001
        # process_one_model handles optimizer failures itself; reaching here
        # means the onnx could not even be parsed, so there is nothing to
        # copy and no output. The row is still built so the run gets a report
        # saying why -- that is the run worth having one for.
        logger.error(f"cannot process {args.onnx}: {type(e).__name__}: "
                     f"{' '.join(str(e).split())}")
        rows.append({"model": make_stem(args.onnx),
                     "pattern": args.pattern, "status": "ERROR",
                     "nodes_in": "-", "nodes_out": "-", "delta": "-",
                     "align": "-", "sec": "-",
                     "detail": f"{type(e).__name__}: {e}"[:200]})

    table = pt.PrettyTable()
    table.field_names = SUMMARY_FIELDS
    table.align = "l"
    for row in rows:
        table.add_row([row[h] for h in SUMMARY_FIELDS])
    print("\n[Graph optimization summary]")
    print(table)

    # The report is the same rows the table is built from, so it is written even
    # when the model fell back: a run that ended in FALLBACK is exactly the one
    # worth having on disk.
    try:
        report_path = write_markdown(os.path.join(out_dir, SUMMARY_MD_NAME), rows, args)
        logger.info(f"summary report: {report_path}")
    except OSError as e:
        # A missing report must not change the exit code: the model is
        # already written and the table is already on stdout.
        logger.error(f"could not write the summary report: {e}")

    row = rows[0]
    if row["status"] != "OK":
        logger.error(f"{row['status']}: {row['model']} -- {row['detail']}")
        return 1
    logger.success(f"optimized ok: {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
