#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# /**************************************************************
#  * @Author: ljw
#  * @Date: 2026-04-19 10:14:11
#  * @Last Modified by: ljw
#  * @Last Modified time: 2026-04-21 14:34:02
#  **************************************************************/
"""
ONNX op inspector with CSV export.

What it reports, per model:
  1. onnx_name, opset (all imported domains) and ir_version. A domain imported
     more than once violates the spec and is reported as a warning: it is an
     exporter bug, and with conflicting versions the schemas the model resolves
     against depend on the loader.
  2. Real graph inputs / outputs (name, shape, dtype). Initializers listed in
     graph.input by legacy exporters (IR < 4) are excluded, so weights are not
     mistaken for model inputs.
  3. Per-op-type aggregated node stats:
       - num       : node count of that op type
       - location  : backbone / neck / head / -, guessed from node.name
       - dds       : whether the op has a data-dependent output shape
       - domain    : node domains the op type appears under
       - standard  : "std" for official ONNX ops, "CUSTOM" for ops that need a
                     TensorRT plugin at deploy time
     Nodes inside subgraphs (If / Loop / Scan bodies) are walked recursively.

Output:
  * PrettyTable on stdout (falls back to plain rows if prettytable is absent).
  * One CSV per run, always "<out>/onnx_op_stats.csv". Layout:
      onnx_name=... , opset=... , ir_version=...      (metadata line)
      tensor direction,name,shape,dtype               (graph inputs / outputs)
      op type,num,location,dds,domain,standard        (aggregated node stats)
    onnx_name is the model's full path: the bare name would not tell apart the
    many models called sim.onnx in sibling directories.
  * "<out>/onnx_align_domain.json", only when at least one custom
    op sits outside the "custom" domain: {"name": [<node name>, ...]}. Those are
    the nodes change_domain.py has to rewrite before onnxruntime can register a
    kernel for them. No such node means no file, so its presence alone is the
    signal.

Exit code is 1 if the model failed to parse, else 0.

Usage:
  python3 onnx_op_stats.py --onnx model.onnx --out ./
"""

import os
import csv
import sys
import json
import argparse

import onnx
from onnx import TensorProto
from onnx.defs import get_all_schemas
from loguru import logger

# Route log records to stdout so they interleave with the printed report in
# order. loguru's default sink is stderr, which would reorder the two streams
# relative to each other when both go to a terminal or a pipe.
logger.remove()
logger.add(sys.stdout,
           level="INFO",
           format="<green>{time:HH:mm:ss}</green> |"
                  "<cyan>{file}:{line}</cyan> | <level>{level: <7}</level> | <level>{message}</level>")

# Ops whose output shape can only be known at runtime (data-dependent shape).
# TensorRT must fall back to dynamic-shape handling for these.
DDS_OP_SET = {
    "NonZero",
    "Compress",
    "Unique",
    "NonMaxSuppression",
}
# Ops that are data-dependent only when a specific input is not a constant:
# op_type -> (input index that decides it, name of that input for reporting).
DDS_CANDIDATE = {
    "TopK": (1, "K"),
    "Range": (1, "limit"),
    "Reshape": (1, "shape"),
    "Expand": (1, "shape"),
    "Tile": (1, "repeats"),
    "Resize": (3, "sizes"),
    "Slice": (2, "ends"),
    "Pad": (1, "pads"),
    "ConstantOfShape": (0, "input"),
}
# Control-flow ops: their body subgraphs are walked, and the op itself is
# reported as data-dependent because trip count / branch taken is a runtime value.
SUBGRAPH_OP_SET = {"If", "Loop", "Scan"}

CAREFUL_OP_SET = {"ScatterND", "RandomNormal"}

# Fixed name: the whole run writes one CSV, so downstream steps can hardcode
# the path instead of deriving it from whichever model was scanned.
CSV_NAME = "onnx_op_stats.csv"

JSON_NAME = "onnx_align_domain.json"

# custom op use default("") as domain, onnxruntime can see kernel, so use this domain
DEFAULT_CUSTOM_DOMAIN = "custom"

# Header shared by the console table and the CSV node section.
NODE_HEADER = [
    "op type", "num", "location",
    "dds(data-dependent output shape)", "domain", "standard(schemas)", "align_domain"
]

# Official ONNX operator schemas, as (domain, op_name) pairs.
# "" and "ai.onnx" are two spellings of the same default domain, so both are
# registered; otherwise a model that spells it out would be flagged CUSTOM.
STANDARD_OPS = set()
for _schema in get_all_schemas():
    STANDARD_OPS.add((_schema.domain, _schema.name))
    if _schema.domain == "":
        STANDARD_OPS.add(("ai.onnx", _schema.name))


def parse_tensor_type(type_proto):
    """Return (shape_str, dtype_str) for a ValueInfoProto's type.

    Handles tensor, sequence, map and optional types; a rank-less tensor is
    reported as "[?]" rather than the empty "[]" used for a true scalar.
    """
    kind = type_proto.WhichOneof("value")

    if kind == "sequence_type":
        inner_shape, inner_dtype = parse_tensor_type(type_proto.sequence_type.elem_type)
        return f"seq{inner_shape}", inner_dtype
    if kind == "optional_type":
        inner_shape, inner_dtype = parse_tensor_type(type_proto.optional_type.elem_type)
        return f"opt{inner_shape}", inner_dtype
    if kind == "map_type":
        key_dtype = TensorProto.DataType.Name(type_proto.map_type.key_type)
        _, val_dtype = parse_tensor_type(type_proto.map_type.value_type)
        return "map", f"{key_dtype}->{val_dtype}"
    if kind != "tensor_type":
        return "[?]", "UNKNOWN"

    t = type_proto.tensor_type
    dtype = TensorProto.DataType.Name(t.elem_type)
    if not t.HasField("shape"):
        # Rank is unknown, which is different from a 0-d scalar.
        return "[?]", dtype

    dims = []
    for d in t.shape.dim:
        if d.HasField("dim_value"):
            dims.append(str(d.dim_value))
        elif d.HasField("dim_param"):
            dims.append(d.dim_param)
        else:
            dims.append("?")
    return "[" + ",".join(dims) + "]", dtype


def iter_all_nodes(graph):
    """Yield every node in `graph`, descending into attribute subgraphs.

    If / Loop / Scan bodies hold real work that a flat pass over graph.node
    would miss entirely.
    """
    for node in graph.node:
        yield node
        for attr in node.attribute:
            if attr.HasField("g"):
                yield from iter_all_nodes(attr.g)
            for sub in attr.graphs:
                yield from iter_all_nodes(sub)


def build_producer_map(nodes):
    """Map each tensor name to the node that produces it."""
    prod_map = {}
    for n in nodes:
        for out_name in n.output:
            prod_map[out_name] = n
    return prod_map


def build_initializer_set(graph):
    """Collect initializer names, including those of nested subgraphs.

    A subgraph node may reference a constant declared in an outer scope, so the
    set has to span the whole model to classify such inputs as constant.
    """
    names = {init.name for init in graph.initializer}
    for node in graph.node:
        for attr in node.attribute:
            if attr.HasField("g"):
                names |= build_initializer_set(attr.g)
            for sub in attr.graphs:
                names |= build_initializer_set(sub)
    return names


def judge_dds(node, producer_map, init_set):
    """Classify whether `node` produces a data-dependent output shape.

    Unconditional cases: ops in DDS_OP_SET always are; control-flow ops always
    are (trip count / taken branch is a runtime value).

    For DDS_CANDIDATE ops the verdict depends on how the shape-deciding input
    is fed:
      1. present in an initializer          -> NO (<arg>_initializer_const)
      2. produced by a Constant node        -> NO (<arg>_const_tensor)
      3. produced by any other node         -> YES (<arg>_dynamic_tensor)
      4. no producer, i.e. a graph input    -> YES (<arg>_graph_input)
      5. omitted (empty name / too short)   -> NO (<arg>_absent), the op falls
         back to an attribute or a default, e.g. legacy TopK's `k` attribute
         or Resize driven by `scales` instead of `sizes`
    """
    op = node.op_type
    if op in DDS_OP_SET or op in SUBGRAPH_OP_SET:
        return "YES"

    if op not in DDS_CANDIDATE:
        return "NO"

    idx, arg = DDS_CANDIDATE[op]
    # An optional input can be absent either by being omitted entirely or by
    # being passed as an empty name.
    if len(node.input) <= idx or node.input[idx].strip() == "":
        return f"NO ({arg}_absent)"

    tensor_name = node.input[idx]
    if tensor_name in init_set:
        return f"NO ({arg}_initializer_const)"

    prod_node = producer_map.get(tensor_name)
    if prod_node is None:
        # No producer in this model: it comes from a graph input or an outer scope.
        return f"YES ({arg}_graph_input)"
    if prod_node.op_type == "Constant":
        return f"NO ({arg}_const_tensor)"
    return f"YES ({arg}_dynamic_tensor)"


def guess_location(node):
    """Guess backbone / neck / head from node.name, case-insensitively.

    Falls back to the output tensor names, since some exporters leave node.name
    empty but keep the scope in the tensor names. Returns "-" when unknown.
    """
    haystack = " ".join([node.name] + list(node.output)).lower()
    for key in ("backbone", "neck", "head"):
        if key in haystack:
            return key
    return "-"


def judge_standard(node):
    """Return "std" for official ONNX ops, "CUSTOM" for plugin / custom ops.

    A CUSTOM op needs a matching TensorRT plugin to build the engine. Note the
    domain alone is not a reliable signal: some exporters emit custom ops under
    the default (empty) domain.
    """
    return "std" if (node.domain, node.op_type) in STANDARD_OPS else "CUSTOM"


def align_domain(std_stats, node, align_domain_node_name):
    """Report the domain a custom op would need, without touching the model.

    A custom-op kernel cannot be registered against the default (empty) domain,
    so an exporter that emitted one there has to be rewritten before onnxruntime
    can load it. This only *reports* that -- rewriting is `change_domain.py`'s
    job, and this script is a read-only inspector (it never calls onnx.save).
    """
    if std_stats == "std":
        return ""
    if node.domain == DEFAULT_CUSTOM_DOMAIN:
        return ""
    if "name" not in align_domain_node_name:
        align_domain_node_name["name"] = []
    align_domain_node_name["name"].append(node.name)
    return f"{node.domain or '<default>'} -> {DEFAULT_CUSTOM_DOMAIN}"


def collect_io_rows(graph, init_set):
    """Return [(direction, name, shape, dtype), ...] for real graph inputs/outputs.

    Legacy exporters (IR < 4, e.g. the caffe2 ResNet50) list every initializer
    in graph.input; those are skipped so weights are not reported as inputs.
    """
    rows = []
    num_in = 0
    num_out = 0
    for vi in graph.input:
        if vi.name in init_set:
            continue
        shape, dtype = parse_tensor_type(vi.type)
        rows.append(("in", vi.name, shape, dtype))
        num_in+=1
    for vi in graph.output:
        shape, dtype = parse_tensor_type(vi.type)
        rows.append(("out", vi.name, shape, dtype))
        num_out+=1
    return rows, num_in, num_out


def collect_node_rows(graph):
    """Aggregate nodes by op_type; returns rows sorted by descending count."""
    nodes = list(iter_all_nodes(graph))
    producer_map = build_producer_map(nodes)
    init_set = build_initializer_set(graph)

    align_domain_node_name = dict()   
    
    agg_map = {}
    for node in nodes:
        agg = agg_map.setdefault(node.op_type, {
            "count": 0,
            "locations": set(),
            "dds_flags": set(),
            "domains": set(),
            "std_flags": set(),
            "align_domain": set(),
        })
        agg["count"] += 1
        agg["locations"].add(guess_location(node))
        agg["dds_flags"].add(judge_dds(node, producer_map, init_set))
        agg["domains"].add(node.domain)
        std_stats = judge_standard(node)
        agg["std_flags"].add(std_stats)
        agg["align_domain"].add(align_domain(std_stats, node, align_domain_node_name))

    rows = []
    # Hottest op types first; ties broken by name so the order stays stable.
    for op in sorted(agg_map, key=lambda k: (-agg_map[k]["count"], k)):
        item = agg_map[op]
        rows.append([
            op,
            item["count"],
            ",".join(sorted(item["locations"])),
            ",".join(sorted(item["dds_flags"])),
            ",".join(sorted(item["domains"])),
            ",".join(sorted(item["std_flags"])),
            ",".join(sorted(item["align_domain"])),
        ])
    return rows, align_domain_node_name


def get_opset_str(model):
    """Join imported opsets, e.g. 'default:13; com.microsoft:1'."""
    opset_list = []
    for imp in model.opset_import:
        domain = imp.domain if imp.domain else "default"
        opset_list.append(f"{domain}:{imp.version}")
    return "; ".join(opset_list)


def check_opset_imports(model):
    """Find domains imported more than once; returns a list of message strings.

    The ONNX spec allows at most one opset_import per domain, so a repeat is an
    exporter bug. Two flavours, both worth reporting:
      * same version twice -> redundant, and some parsers reject it outright
      * different versions  -> which one applies is undefined, so the op schemas
        the model resolves against depend on the loader
    """
    versions = {}
    for imp in model.opset_import:
        versions.setdefault(imp.domain, []).append(imp.version)

    messages = []
    for domain, vers in versions.items():
        if len(vers) < 2:
            continue
        shown = domain if domain else "default"
        if len(set(vers)) == 1:
            messages.append(f"domain {shown!r} imported {len(vers)} times, all at version {vers[0]} (redundant)")
        else:
            messages.append(f"domain {shown!r} imported {len(vers)} times with "
                            f"conflicting versions {sorted(set(vers))} "
                            f"(which one applies is undefined)")
    return messages


def dump_onnx(onnx_file, writer):
    """Parse one model, print the tables and append its block to `writer`.

    Takes an open csv.writer rather than a directory: every model in a run
    shares one file, and the caller owns it so a model that fails midway
    cannot leave a half-written block behind a valid one.

    Returns the dict of node names that still need their domain aligned; the
    caller owns the JSON for the same reason it owns the CSV.
    """
    onnx_model = onnx.load(onnx_file, load_external_data=False)
    graph = onnx_model.graph
    # Full path, not the basename. One CSV now holds every model in the run,
    # and two of them are routinely called sim.onnx in sibling directories --
    # the bare name would make those blocks indistinguishable.
    onnx_name = os.path.abspath(onnx_file)
    opset_str = get_opset_str(onnx_model)
    ir_version = onnx_model.ir_version

    init_set = build_initializer_set(graph)
    io_rows, num_in, num_out = collect_io_rows(graph, init_set)
    node_rows, align_domain_node_name = collect_node_rows(graph)
    total_nodes = sum(r[1] for r in node_rows)

    # ---------- section 1: metadata ----------
    print("=" * 90)
    print(f"onnx_name = {onnx_name}")
    print(f"opset = {opset_str}")
    print(f"ir_version = {ir_version}")
    print(f"total_nodes = {total_nodes} ({len(node_rows)} distinct op types)")
    print(f"num_tensor_in = {num_in}")
    print(f"num_tensor_out = {num_out}")

    print("=" * 90)

    # ---------- sections 2 & 3: console tables ----------
    try:
        from prettytable import PrettyTable
        tb_io = PrettyTable()
        tb_io.field_names = ["tensor direction", "name", "shape", "dtype"]
        # Left-align every column. PrettyTable centres by default, which ragged
        # the tensor names and shapes and made them hard to scan down.
        tb_io.align = "l"
        for r in io_rows:
            tb_io.add_row(list(r))
        print("\n[Graph Input / Output]")
        print(tb_io)

        tb_agg = PrettyTable()
        tb_agg.field_names = NODE_HEADER
        tb_agg.align = "l"
        for r in node_rows:
            tb_agg.add_row(r)
        print("\n[Aggregated Node Detail (same op merged)]")
        print(tb_agg)
    except ImportError:
        logger.warning("prettytable not installed, falling back to plain rows")
        print("\n[Graph Input / Output]")
        for r in io_rows:
            print(r)
        print("\n[Aggregated Node Detail]")
        for r in node_rows:
            print(r)

    # Surface the deploy blockers instead of burying them in a wide table.
    # These are warnings, not report content: a CUSTOM op means the engine will
    # not build without a plugin, and a DDS op forces dynamic-shape handling.
    for msg in check_opset_imports(onnx_model):
        logger.warning(f"invalid opset_import: {msg}")
    custom_ops = [r[0] for r in node_rows if "CUSTOM" in r[5]]
    dds_ops = [r[0] for r in node_rows if "YES" in r[3]]
    if custom_ops:
        logger.warning(f"{len(custom_ops)} CUSTOM op type(s) need a TRT plugin: {', '.join(custom_ops)}")
    else:
        logger.info("no CUSTOM op, all ops are standard ONNX")
    if dds_ops:
        logger.warning(f"{len(dds_ops)} op type(s) have data-dependent output shape (DDS): {', '.join(dds_ops)}")
    else:
        logger.info("no DDS op, output shapes are fully static")

    # ---------- CSV export ----------
    # One block per model, appended to the shared file. The metadata line acts
    # as the block's header, so a reader scanning for "onnx_name=" finds every
    # model's section.
    writer.writerow([
        "onnx_name=" + onnx_name,
        "opset=" + opset_str,
        "ir_version=" + str(ir_version),
        "total_nodes=" + str(total_nodes),
        "num_tensor_in=" + str(num_in), 
        "num_tensor_out=" + str(num_out), 
    ])
    writer.writerow([])
    # Graph inputs / outputs.
    writer.writerow(["tensor direction", "name", "shape", "dtype"])
    for r in io_rows:
        writer.writerow(r)
    writer.writerow([])
    # Aggregated node stats.
    writer.writerow(NODE_HEADER)
    for r in node_rows:
        writer.writerow(r)
    # Blank line between blocks so consecutive models stay visually separate.
    writer.writerow([])

    return align_domain_node_name


def main():
    parser = argparse.ArgumentParser(
        description="ONNX inspector: opset, graph io, aggregated node stats, "
                    "location, dds, domain, custom-op flag (with CSV export)"
    )
    parser.add_argument("--onnx", type=str, required=True, help="onnx file to analyse")
    parser.add_argument("--out", type=str, required=True,
                        help=f"output directory for {CSV_NAME} and {JSON_NAME}")
    args = parser.parse_args()

    if not args.onnx:
        parser.error("no onnx file given: pass --onnx")        
    if not os.path.isfile(args.onnx):
        parser.error(f"--onnx {args.onnx} is not a file")
    if not args.out:
        parser.error("no out dir given: pass --out")
        
    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, CSV_NAME)
    json_path = os.path.join(args.out, JSON_NAME)
    failed = False
    written = False
    align_domain_node_name = {}
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        try:
            align_domain_node_name = dump_onnx(args.onnx, writer)
            written = True
        except Exception as e:  # noqa: BLE001
            logger.error(f"failed to process {args.onnx}: {e}")
            failed = True
    if written:
        logger.info(f"CSV saved: {csv_path}")
    else:
        os.remove(csv_path)
        logger.error(f"no model could be read, {CSV_NAME} not written")

    # Only ever write the JSON when there is something to align. A stale file
    # from an earlier model would read as "these nodes still need fixing", so
    # an empty result has to remove it rather than leave it or write "{}".
    if written and align_domain_node_name.get("name"):
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(align_domain_node_name, f, indent=2, ensure_ascii=False)
        names = align_domain_node_name["name"]
        logger.warning(f"{len(names)} node(s) need domain -> {DEFAULT_CUSTOM_DOMAIN}, saved: {json_path}")
    else:
        if os.path.exists(json_path):
            os.remove(json_path)
        if written:
            logger.info(f"no node needs domain alignment, {JSON_NAME} not written")

    if failed:
        return 1

    logger.success(f"onnx processed ok: {args.onnx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

