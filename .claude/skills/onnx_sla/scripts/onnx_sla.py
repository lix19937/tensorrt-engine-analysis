#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""onnx_sla: 对带量化节点的 onnx 做逐层量化余弦相似度统计 (host 端).

工作流 (SKILL.md):
  1. 解析用户配置 cfg.json: {"onnx", "data", "ort_plugin", 可选 "float_onnx"}
  2. 获取浮点 onnx 和浮点输出:
     * 若未提供浮点 onnx: 从量化 onnx 移除全部 Q-DQ 节点 (含悬空 DQ: 上游不是 Q 的单独 DQ),
       并将 float16 全部转换为 float32, 得到纯 float32 浮点 onnx (无 Q/DQ 节点)
     * onnxruntime 推理浮点 onnx -> 浮点输出
     * 统计相邻 Q-DQ 组数 N:
         - 悬空 DQ: 人为在其上游补一个 Q (上游数据类型适配到 float32/float16, 依据图输入浮点类型)
         - Conv/ConvTranspose: 输入 Q-DQ 与权重 Q-DQ 合并为一组
  3. 逐层量化: 共 N 轮, 每轮只把输入 onnx 的 1 组 Q-DQ 按拓扑顺序插入浮点 onnx ->
     exp<i>_onnx, 推理后与浮点输出计算各输出余弦相似度、最大绝对值误差, 记录 <dst_out>/stat.md

约束:
  * 输入 onnx / calib 数据只读 (运行前后 md5 校验)
  * 浮点 onnx (生成的 float.onnx / float_ref.onnx / float.data) 只读 (前后 md5 校验)

用法:
  python3 onnx_sla.py --cfg /workspaces/thoru/mt4/ptq/cfg.json
"""

import os
import sys
import json
import time
import hashlib
import argparse
import contextlib
from collections import defaultdict

import numpy as np
import onnx
from onnx import TensorProto, helper, AttributeProto

NP = {
    TensorProto.FLOAT: np.float32, TensorProto.FLOAT16: np.float16, TensorProto.DOUBLE: np.float64,
    TensorProto.INT8: np.int8, TensorProto.UINT8: np.uint8, TensorProto.INT16: np.int16,
    TensorProto.UINT16: np.uint16, TensorProto.INT32: np.int32, TensorProto.UINT32: np.uint32,
    TensorProto.INT64: np.int64, TensorProto.UINT64: np.uint64, TensorProto.BOOL: np.bool_,
}
EXTERNAL_THRESHOLD = 1024
DTYPE_NAME = {v: k for k, v in TensorProto.DataType.items()}


def log(msg):
    print(msg, flush=True)


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cfg(cfg_path):
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    for k in ("onnx", "data"):
        if not cfg.get(k):
            raise SystemExit(f"{cfg_path}: missing key {k!r}")
    cfg.setdefault("ort_plugin", "")
    fp = ""
    for k in ("float_onnx", "fp_onnx", "float"):
        if cfg.get(k):
            fp = cfg[k]
            break
    cfg["float_onnx"] = fp
    for k in ("onnx", "data", "ort_plugin", "float_onnx"):
        v = cfg.get(k) or ""
        if v and not os.path.exists(v):
            raise SystemExit(f"{cfg_path}: {k}={v} does not exist")
    return cfg


# ---------------------------------------------------------------- graph helpers
def build_maps(graph):
    producers, consumers = {}, defaultdict(list)
    for n in graph.node:
        for o in n.output:
            if o:
                producers[o] = n
        for i in n.input:
            if i:
                consumers[i].append(n)
    return producers, consumers


def find_qdq(model):
    """返回 (pairs, dangling_dqs).

    pairs: [(q, dq), ...] Q 输出仅被该 DQ 消费且 DQ 首个输入是 Q 输出 (相邻 Q-DQ)
    dangling_dqs: 上游不是 Q 的单独 DQ 节点
    """
    g = model.graph
    producers, consumers = build_maps(g)
    pairs, paired_dq = [], set()
    for n in g.node:
        if n.op_type != "QuantizeLinear":
            continue
        cs = consumers.get(n.output[0], [])
        if len(cs) == 1 and cs[0].op_type == "DequantizeLinear" and cs[0].input[0] == n.output[0]:
            pairs.append((n, cs[0]))
            paired_dq.add(id(cs[0]))
    dangling = []
    for d in g.node:
        if d.op_type != "DequantizeLinear" or id(d) in paired_dq:
            continue
        p = producers.get(d.input[0])
        if p is not None and p.op_type == "QuantizeLinear":
            raise RuntimeError(f"DQ {d.name!r} consumes Q {p.name!r} which has multiple consumers; unsupported")
        dangling.append(d)
    return pairs, dangling


def _convert_graph_fp16_to_fp32(graph):
    for t in graph.initializer:
        if t.data_type == TensorProto.FLOAT16:
            arr = onnx.numpy_helper.to_array(t).astype(np.float32)
            t.CopyFrom(onnx.numpy_helper.from_array(arr, t.name))
    for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
        tt = vi.type.tensor_type
        if tt.elem_type == TensorProto.FLOAT16:
            tt.elem_type = TensorProto.FLOAT
    for n in graph.node:
        for a in n.attribute:
            if a.type == AttributeProto.TENSOR:
                if a.t.data_type == TensorProto.FLOAT16:
                    arr = onnx.numpy_helper.to_array(a.t).astype(np.float32)
                    a.t.CopyFrom(onnx.numpy_helper.from_array(arr, a.t.name))
            elif a.type == AttributeProto.TENSORS:
                for i, t in enumerate(a.tensors):
                    if t.data_type == TensorProto.FLOAT16:
                        arr = onnx.numpy_helper.to_array(t).astype(np.float32)
                        a.tensors[i].CopyFrom(onnx.numpy_helper.from_array(arr, t.name))
            elif a.type == AttributeProto.GRAPH:
                _convert_graph_fp16_to_fp32(a.g)
            elif a.type == AttributeProto.GRAPHS:
                for sub in a.graphs:
                    _convert_graph_fp16_to_fp32(sub)
            elif a.type == AttributeProto.INT:
                if a.i == TensorProto.FLOAT16 and (
                        (n.op_type == "Cast" and a.name == "to") or a.name == "dtype"):
                    a.i = TensorProto.FLOAT


def recover_float_model(src_model):
    """从量化 onnx 恢复纯 float32 浮点 onnx (无 Q/DQ 节点).

    * 移除全部 Q-DQ (含悬空 DQ); DQ 输出消费者改接回 Q 输入 (悬空 DQ 接回其输入)
    * 悬空 DQ 的上游节点数据类型适配为 float32/float16 (依据当前图输入的浮点类型)
    * 所有 float16 -> float32
    """
    g = src_model.graph
    producers, consumers = build_maps(g)
    init_by_name = {t.name: t for t in g.initializer}
    input_by_name = {v.name: v for v in g.input}
    pairs, dangling = find_qdq(src_model)
    init_names = set(init_by_name)

    float_in = [v.type.tensor_type.elem_type for v in g.input
                if v.type.tensor_type.elem_type in (TensorProto.FLOAT, TensorProto.FLOAT16)]
    target = TensorProto.FLOAT16 if (float_in and all(t == TensorProto.FLOAT16 for t in float_in)) else TensorProto.FLOAT

    removed = set()
    y2x = {}
    for q, dq in pairs:
        removed.add(id(q)); removed.add(id(dq))
        y2x[dq.output[0]] = q.input[0]
    for dq in dangling:
        removed.add(id(dq))
        x = dq.input[0]
        if x in init_names:
            t = init_by_name[x]
            if t.data_type != target:
                arr = onnx.numpy_helper.to_array(t).astype(NP[target])
                t.CopyFrom(onnx.numpy_helper.from_array(arr, t.name))
        elif x in input_by_name:
            input_by_name[x].type.tensor_type.elem_type = target
        else:
            p = producers.get(x)
            if p is None:
                raise RuntimeError(f"dangling DQ {dq.name!r}: input {x!r} has no producer")
            if p.op_type != "Cast":
                raise RuntimeError(f"dangling DQ {dq.name!r}: cannot adapt upstream {p.op_type} {p.name!r} dtype")
        y2x[dq.output[0]] = x

    out_names = {o.name for o in g.output}
    out_y = [y for y in y2x if y in out_names]
    new_nodes = []
    for n in g.node:
        if id(n) in removed:
            continue
        for k, inp in enumerate(n.input):
            if inp in y2x:
                n.input[k] = y2x[inp]
        new_nodes.append(n)
    del g.node[:]
    g.node.extend(new_nodes)
    for y in out_y:
        g.node.append(helper.make_node("Identity", [y2x[y]], [y], name=f"__sla_identity__{y}"))

    defined = set(input_by_name) | init_names | out_names
    for n in g.node:
        for o in n.output:
            if o:
                defined.add(o)
    keep_vi = [v for v in g.value_info if v.name in defined]
    del g.value_info[:]
    g.value_info.extend(keep_vi)

    _convert_graph_fp16_to_fp32(g)
    _assert_no_qdq_no_fp16(src_model)
    return len(pairs), [d.name for d in dangling]


def _assert_no_qdq_no_fp16(model):
    g = model.graph
    qdq = [n.name for n in g.node if n.op_type in ("QuantizeLinear", "DequantizeLinear")]
    if qdq:
        raise RuntimeError(f"float model still has Q/DQ nodes: {qdq[:5]}")
    fp16 = [t.name for t in g.initializer if t.data_type == TensorProto.FLOAT16]
    fp16 += [v.name for v in list(g.input) + list(g.output) + list(g.value_info)
             if v.type.tensor_type.elem_type == TensorProto.FLOAT16]
    fp16 += [n.name for n in g.node for a in n.attribute
             if (a.type == AttributeProto.TENSOR and a.t.data_type == TensorProto.FLOAT16)
             or (a.type == AttributeProto.INT and a.i == TensorProto.FLOAT16
                 and ((n.op_type == "Cast" and a.name == "to") or a.name == "dtype"))]
    if fp16:
        raise RuntimeError(f"float model still has float16 entries: {fp16[:5]}")


def make_ort_compatible(model):
    """trt.plugins -> custom domain; PillarVFE 单元素 list 属性 -> scalar."""
    g = model.graph
    has_custom = any(n.domain not in ("", "ai.onnx") for n in g.node)
    if not has_custom:
        return 0
    n_custom = 0
    for n in g.node:
        for a in n.attribute:
            if a.name == "maxp" and a.type == AttributeProto.INTS and len(a.ints) == 1:
                a.type = AttributeProto.INT
                a.i = a.ints[0]
                del a.ints[:]
            if a.name in ("cluster_z_div", "center_z_div") and a.type == AttributeProto.FLOATS and len(a.floats) == 1:
                a.type = AttributeProto.FLOAT
                a.f = a.floats[0]
                del a.floats[:]
        if n.domain in ("trt.plugins", "custom"):
            n.domain = "custom"
            n_custom += 1
    keep, have = [], False
    for o in model.opset_import:
        if o.domain == "trt.plugins":
            continue
        if o.domain == "custom":
            if not have:
                keep.append(o)
                have = True
            continue
        keep.append(o)
    if not have:
        keep.append(helper.make_opsetid("custom", 1))
    del model.opset_import[:]
    model.opset_import.extend(keep)
    return n_custom


def extract_group_info(src_model):
    """提取所有 Q-DQ 对 (含悬空 DQ 补 Q) 及分组, 返回 (pair_infos, groups)."""
    g = src_model.graph
    producers, consumers = build_maps(g)
    node_idx = {id(n): i for i, n in enumerate(g.node)}
    pairs, dangling = find_qdq(src_model)
    init_names = {t.name for t in g.initializer}
    out_names = {o.name for o in g.output}
    infos = []

    def slots_of(y, skip):
        res = []
        for c in consumers.get(y, []):
            if c is skip:
                continue
            for k, inp in enumerate(c.input):
                if inp == y:
                    res.append((c.name, k))
        return res

    for q, dq in pairs:
        y = dq.output[0]
        infos.append({
            "q_name": q.name, "dq_name": dq.name,
            "x": q.input[0], "y": y,
            "consumer_slots": slots_of(y, q),
            "y_is_graph_output": y in out_names,
            "q_proto": onnx.NodeProto.FromString(q.SerializeToString()),
            "dq_proto": onnx.NodeProto.FromString(dq.SerializeToString()),
            "inits": [i for i in list(q.input[1:]) + list(dq.input[1:]) if i],
            "is_artificial": False,
            "order": node_idx[id(q)],
        })
    for dq in dangling:
        x, y = dq.input[0], dq.output[0]
        q_name = f"{dq.name}__artificial_Q"
        q_out = f"{dq.name}__artificial_Q_output"
        q = helper.make_node("QuantizeLinear", [x, dq.input[1], dq.input[2]], [q_out], name=q_name)
        for a in dq.attribute:
            if a.name == "axis":
                q.attribute.append(onnx.AttributeProto.FromString(a.SerializeToString()))
        dq_clone = onnx.NodeProto.FromString(dq.SerializeToString())
        dq_clone.input[0] = q_out
        infos.append({
            "q_name": q_name, "dq_name": dq.name,
            "x": x, "y": y,
            "consumer_slots": slots_of(y, dq),
            "y_is_graph_output": y in out_names,
            "q_proto": q, "dq_proto": dq_clone,
            "inits": [i for i in list(q.input[1:]) + list(dq_clone.input[1:]) if i],
            "is_artificial": True,
            "order": node_idx[id(dq)],
        })

    y_to_idx = {inf["y"]: i for i, inf in enumerate(infos)}
    covered = set()
    groups = []
    conv_ops = ("Conv", "ConvTranspose")
    for n in g.node:
        if n.op_type not in conv_ops:
            continue
        weight_pairs, act_pairs = [], []
        for k, inp in enumerate(n.input):
            if inp in y_to_idx:
                pidx = y_to_idx[inp]
                if infos[pidx]["x"] in init_names:
                    weight_pairs.append(pidx)
                else:
                    act_pairs.append(pidx)
        if not (weight_pairs or act_pairs):
            continue
        grp = []
        for pidx in weight_pairs + act_pairs:
            if pidx not in grp:
                grp.append(pidx)
        groups.append(grp)
        covered.update(grp)
    for i in range(len(infos)):
        if i not in covered:
            groups.append([i])
    groups.sort(key=lambda grp: min(infos[i]["order"] for i in grp))
    return infos, groups


def insert_group(template_model, infos, grp):
    """把一组 Q-DQ 插回浮点 onnx 副本 (template_model)."""
    g = template_model.graph
    init_names = {t.name for t in g.initializer}
    for pidx in grp:
        info = infos[pidx]
        x, y = info["x"], info["y"]
        node_by_name = {n.name: n for n in g.node}

        id_name = f"__sla_identity__{y}"
        id_idx = next((i for i, n in enumerate(g.node) if n.name == id_name), None)
        if id_idx is not None:
            del g.node[id_idx]
            node_by_name = {n.name: n for n in g.node}

        for cname, cidx in info["consumer_slots"]:
            cnode = node_by_name.get(cname)
            if cnode is None:
                raise RuntimeError(f"consumer node {cname!r} not found in float model")
            if cnode.input[cidx] == x:
                cnode.input[cidx] = y
            else:
                raise RuntimeError(f"unexpected input for consumer {cname}[{cidx}]: "
                                   f"{cnode.input[cidx]!r} (expected {x!r})")

        for nm in info["inits"]:
            if nm not in init_names:
                raise RuntimeError(f"missing initializer {nm!r} in float model")

        pos = None
        for i, n in enumerate(g.node):
            if x in n.output:
                pos = i + 1
                break
        if pos is None:
            if x in init_names or x in {v.name for v in g.input}:
                pos = 0
            else:
                raise RuntimeError(f"cannot find producer of Q input {x!r}")

        q_node = onnx.NodeProto.FromString(info["q_proto"].SerializeToString())
        dq_node = onnx.NodeProto.FromString(info["dq_proto"].SerializeToString())
        g.node.insert(pos, q_node)
        g.node.insert(pos + 1, dq_node)
    return template_model


# ---------------------------------------------------------------- io helpers
def data_groups(cfg_data):
    """返回 [(group_id, dir), ...]: 有数字子目录用子目录, 否则整个目录作为单组 0."""
    subs = sorted(int(d) for d in os.listdir(cfg_data)
                  if d.isdigit() and os.path.isdir(os.path.join(cfg_data, d)))
    if subs:
        return [(g, os.path.join(cfg_data, str(g))) for g in subs]
    return [(0, cfg_data)]


def load_input_feed(model_proto, group_dir):
    g = model_proto.graph
    init_names = {i.name for i in g.initializer}
    feed = {}
    for vi in g.input:
        if vi.name in init_names:
            continue
        dt = NP[vi.type.tensor_type.elem_type]
        shape = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        path = os.path.join(group_dir, vi.name + ".bin")
        if not os.path.isfile(path):
            raise RuntimeError(f"missing input bin {path}")
        arr = np.fromfile(path, dtype=dt)
        expected = int(np.prod(shape)) if shape else 1
        if arr.size != expected:
            raise RuntimeError(f"{path}: {arr.size} elems, expected {expected} for {shape}")
        feed[vi.name] = arr.reshape(shape)
    return feed


def save_outputs(out_dir, model_proto, outs):
    os.makedirs(out_dir, exist_ok=True)
    for o in model_proto.graph.output:
        np.ascontiguousarray(outs[o.name]).tofile(os.path.join(out_dir, o.name + ".bin"))


def load_outputs(out_dir, model_proto):
    res = {}
    for o in model_proto.graph.output:
        dt = NP[o.type.tensor_type.elem_type]
        shape = [d.dim_value for d in o.type.tensor_type.shape.dim]
        path = os.path.join(out_dir, o.name + ".bin")
        if not os.path.isfile(path):
            raise RuntimeError(f"missing ref output {path}")
        arr = np.fromfile(path, dtype=dt).reshape(shape)
        res[o.name] = arr
    return res


def ref_stats(refs):
    """{name: {'arr_f64','shape','is_float','nan','inf','norm'}}"""
    out = {}
    for name, arr in refs.items():
        fa = arr.astype(np.float64)
        is_float = arr.dtype.kind == "f"
        nan = int(np.isnan(fa).sum()) if is_float else 0
        inf = int(np.isinf(fa).sum()) if is_float else 0
        norm = float(np.linalg.norm(fa)) if (nan == 0 and inf == 0) else 0.0
        out[name] = {"arr": fa, "shape": tuple(arr.shape), "is_float": is_float,
                     "nan": nan, "inf": inf, "norm": norm}
    return out


def compare_outputs(ref, cur):
    out = {}
    for name, info in ref.items():
        b = cur[name]
        if tuple(b.shape) != info["shape"]:
            raise RuntimeError(f"shape mismatch on {name}: ref {info['shape']} vs exp {b.shape}")
        fb = b.astype(np.float64)
        if b.dtype.kind == "f":
            nan_b = int(np.isnan(fb).sum())
            inf_b = int(np.isinf(fb).sum())
        else:
            nan_b = inf_b = 0
        rec = {"nan_ref": info["nan"], "nan_exp": nan_b, "inf_ref": info["inf"], "inf_exp": inf_b}
        if info["nan"] or nan_b or info["inf"] or inf_b:
            rec["cosine"] = None
            rec["max_abs_diff"] = None
            out[name] = rec
            continue
        fa = info["arr"]
        nb = float(np.linalg.norm(fb))
        if info["norm"] == 0.0 and nb == 0.0:
            cos = 1.0
        elif info["norm"] == 0.0 or nb == 0.0:
            cos = 0.0
        else:
            cos = float(np.dot(fa.ravel(), fb.ravel()) / (info["norm"] * nb))
        mad = float(np.max(np.abs(fa - fb))) if fa.size else 0.0
        rec["cosine"] = cos
        rec["max_abs_diff"] = mad
        out[name] = rec
    return out


@contextlib.contextmanager
def quiet_c_stdout():
    sys.stdout.flush()
    saved = os.dup(1)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1)
        yield
    finally:
        os.dup2(saved, 1)
        os.close(devnull)
        os.close(saved)


def build_session(onnx_path, ort_plugin):
    import onnxruntime as ort
    opt = ort.SessionOptions()
    opt.log_severity_level = 3
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if ort_plugin:
        opt.register_custom_ops_library(os.path.abspath(ort_plugin))
    with quiet_c_stdout():
        sess = ort.InferenceSession(onnx_path, sess_options=opt,
                                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    if "CUDAExecutionProvider" not in sess.get_providers():
        raise RuntimeError(f"onnxruntime fell back to {sess.get_providers()}; CUDAExecutionProvider not applied")
    return sess


# ---------------------------------------------------------------- stat.md
def fmt_cos(v):
    return "N/A" if v is None else f"{v:.6f}"


def fmt_mad(v):
    return "N/A" if v is None else f"{v:.6g}"


def group_label(infos, grp):
    return " + ".join(f"{infos[i]['q_name']} -> {infos[i]['dq_name']}" for i in grp)


def round_section(idx, N, infos, grp, results):
    lines = [f"## 轮次 {idx}/{N}", ""]
    lines.append(f"- Q-DQ 节点 name: {group_label(infos, grp)}")
    lines.append(f"- 组内 Q-DQ 对数: {len(grp)}")
    for i in grp:
        info = infos[i]
        tag = " (悬空 DQ 补 Q)" if info["is_artificial"] else ""
        lines.append(f"  - `{info['q_name']}` -> `{info['dq_name']}`{tag} (X=`{info['x']}`, Y=`{info['y']}`)")
    cos_vals = [(t, r["cosine"]) for t, r in results.items() if r["cosine"] is not None]
    mad_vals = [(t, r["max_abs_diff"]) for t, r in results.items() if r["max_abs_diff"] is not None]
    if cos_vals:
        wt, wv = min(cos_vals, key=lambda kv: kv[1])
        mt, mv = max(mad_vals, key=lambda kv: kv[1])
        lines.append(f"- 汇总: min_cosine = {fmt_cos(wv)} (`{wt}`), max_abs_diff = {fmt_mad(mv)} (`{mt}`)")
    else:
        lines.append("- 汇总: min_cosine = N/A, max_abs_diff = N/A")
    n_na = sum(1 for r in results.values() if r["cosine"] is None)
    if n_na:
        lines.append(f"- 注: {n_na} 个输出含 NaN/Inf, 无法计算余弦/最大绝对值误差, 记 N/A")
    lines += ["", "| output | cosine | max_abs_diff | note |", "|---|---|---|---|"]
    for t, r in results.items():
        note = ""
        if r["cosine"] is None:
            note = (f"nan_ref={r['nan_ref']} nan_exp={r['nan_exp']} "
                    f"inf_ref={r['inf_ref']} inf_exp={r['inf_exp']}")
        lines.append(f"| {t} | {fmt_cos(r['cosine'])} | {fmt_mad(r['max_abs_diff'])} | {note} |")
    lines.append("")
    return "\n".join(lines)


def stat_header(cfg, onnx_path, data_src, ort_plugin, float_src, float_onnx, float_ref,
                N, n_pairs, n_dangling, dangling_names, n_groups_conv, nan_outputs):
    lines = [
        "# onnx_sla stat", "",
        f"- 输入 onnx (量化, 只读): `{onnx_path}`",
        f"- calib 数据 (只读): `{data_src}`",
        f"- onnxruntime 插件: `{ort_plugin or '无'}`",
        f"- 浮点 onnx 来源: {float_src}",
        f"- 浮点 onnx (float32): `{float_onnx}` (+ `float.data`)",
        f"- ORT 运行浮点 onnx (兼容改写): `{float_ref}`",
        f"- 相邻 Q-DQ 对数: {n_pairs}; 悬空 DQ: {n_dangling} ({', '.join(dangling_names) or '无'})",
        f"- Q-DQ 组数 N = {N} (Conv/ConvTranspose 输入与权重 Q-DQ 合并组数: {n_groups_conv})",
        "- 分组规则: 非 conv 节点每个相邻 Q-DQ 对一组; Conv/ConvTranspose 将输入 Q-DQ 与权重 Q-DQ 合并为一组;"
        " 悬空 DQ 人为在其上游补一个 Q 后作为一个 Q-DQ (作为 conv 输入时并入该 conv 组)",
        "- 推理: onnxruntime CUDAExecutionProvider, graph_optimization_level=ORT_DISABLE_ALL",
        "- 每一轮仅插入 1 组 Q-DQ 到浮点 onnx, 生成 `exp/exp_XXXX.onnx`; 与浮点输出逐输出比较",
        "",
        "## 说明",
        "- 浮点 onnx = 量化 onnx 移除全部 Q/DQ 节点 (含悬空 DQ), float16 全部转换为 float32, 无 Q/DQ 节点。",
        "- 悬空 DQ 的上游节点数据类型适配为 float32 (与浮点 onnx 图输入浮点类型一致)。",
        "- 插入的 Q/DQ 使用浮点 onnx 中已转换为 float32 的 scale/zero_point, Q 输入/DQ 输出为 float32。",
    ]
    if nan_outputs:
        lines.append(f"- 浮点输出中存在 NaN/Inf 的输出 ({len(nan_outputs)} 个): "
                     + ", ".join(f"`{t}`" for t in nan_outputs) + " —— 余弦/最大绝对值误差记 N/A")
    lines += ["", "## 逐轮记录", ""]
    return "\n".join(lines)


def write_summary(stat_path, records, infos):
    with open(stat_path, encoding="utf-8") as f:
        txt = f.read()
    marker = "\n## 汇总\n"
    if marker in txt:
        txt = txt[:txt.index(marker)]
    lines = ["", "## 汇总", "",
             "| 轮次 | Q-DQ 节点 name | min_cosine | max_abs_diff |", "|---|---|---|---|"]
    for r in sorted(records, key=lambda x: x["round"]):
        label = " + ".join(r.get("q_names") or [r["q_name"]])
        if r.get("status") != "ok":
            lines.append(f"| {r['round']} | {label} | N/A | N/A |")
            continue
        lines.append(f"| {r['round']} | {label} | {fmt_cos(r.get('min_cosine'))} | {fmt_mad(r.get('max_abs_diff'))} |")
    lines.append("")
    with open(stat_path, "w", encoding="utf-8") as f:
        f.write(txt + "\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description="onnx_sla: per-QDQ-group cosine similarity / max abs diff on host")
    ap.add_argument("--cfg", required=True, help="user config json: {onnx, data, ort_plugin, [float_onnx]}")
    ap.add_argument("--out", default="", help="output dir, default <onnx dir>/out")
    ap.add_argument("--limit", type=int, default=0, help="调试: 只跑前 N 轮 (0=全部)")
    a = ap.parse_args()

    cfg = load_cfg(a.cfg)
    onnx_path = os.path.abspath(cfg["onnx"])
    data_src = os.path.abspath(cfg["data"])
    ort_plugin = os.path.abspath(cfg["ort_plugin"]) if cfg.get("ort_plugin") else ""
    float_src_cfg = os.path.abspath(cfg["float_onnx"]) if cfg.get("float_onnx") else ""
    out_dir = a.out or os.path.join(os.path.dirname(onnx_path), "out")
    exp_dir = os.path.join(out_dir, "exp")
    os.makedirs(exp_dir, exist_ok=True)
    stat_path = os.path.join(out_dir, "stat.md")
    records_path = os.path.join(out_dir, "rounds.jsonl")
    float_onnx = os.path.join(out_dir, "float.onnx")
    float_ref = os.path.join(out_dir, "float_ref.onnx")
    float_data = os.path.join(out_dir, "float.data")
    float_out = os.path.join(out_dir, "float_out")

    ro_before = {p: (os.path.getsize(p), md5_file(p)) for p in [onnx_path] + ([ort_plugin] if ort_plugin else [])}
    data_files = []
    for root, _, files in os.walk(data_src):
        for fn in files:
            if fn.endswith(".bin"):
                data_files.append(os.path.join(root, fn))
    data_before = {p: md5_file(p) for p in data_files}

    log(f"[cfg] onnx={onnx_path}")
    log(f"[cfg] data={data_src}  ort_plugin={ort_plugin}  float_onnx={float_src_cfg or '(未配置, 从量化 onnx 恢复)'}")
    log(f"[cfg] dst_out={out_dir}")

    # ---- 1. 浮点 onnx ----
    src_model = onnx.load(onnx_path, load_external_data=False)
    infos, groups = extract_group_info(src_model)   # 必须在恢复浮点 onnx (原地删 Q-DQ) 之前
    if float_src_cfg:
        float_src = f"用户提供 `{float_src_cfg}`"
        if not os.path.isfile(float_ref):
            fm = onnx.load(float_src_cfg, load_external_data=True)
            onnx.save_model(fm, float_onnx, save_as_external_data=True, all_tensors_to_one_file=True,
                            location="float.data", size_threshold=EXTERNAL_THRESHOLD)
            del fm
            fm = onnx.load(float_onnx, load_external_data=False)
            make_ort_compatible(fm)
            onnx.save(fm, float_ref)
            del fm
    else:
        float_src = "从量化 onnx 恢复 (移除 Q-DQ + fp16->fp32)"
        if not (os.path.isfile(float_onnx) and os.path.isfile(float_ref) and os.path.isfile(float_data)):
            n_pairs, dangling = recover_float_model(src_model)
            log(f"[float] 移除相邻 Q-DQ {n_pairs} 对 + 悬空 DQ {len(dangling)} 个: {dangling}; fp16 -> fp32")
            onnx.save_model(src_model, float_onnx, save_as_external_data=True, all_tensors_to_one_file=True,
                            location="float.data", size_threshold=EXTERNAL_THRESHOLD)
            log(f"[float] saved {float_onnx} ({os.path.getsize(float_onnx)} B) + float.data ({os.path.getsize(float_data)} B)")
            fm = onnx.load(float_onnx, load_external_data=False)
            n_custom = make_ort_compatible(fm)
            log(f"[float] ORT 兼容改写: custom 节点 {n_custom} 个 (domain->custom, scalar 属性)")
            onnx.save(fm, float_ref)
            del fm

    del src_model
    N = len(groups)
    dangling_names = [inf["dq_name"] for inf in infos if inf["is_artificial"]]
    n_pairs = sum(1 for inf in infos if not inf["is_artificial"])
    n_groups_conv = sum(1 for grp in groups if len(grp) > 1)
    log(f"[group] 相邻 Q-DQ 对 {n_pairs}, 悬空 DQ {len(dangling_names)} {dangling_names}, 组数 N = {N} "
        f"(多成员 conv 组 {n_groups_conv})")

    # 浮点 onnx 只读指纹
    float_before = {p: (os.path.getsize(p), md5_file(p)) for p in (float_onnx, float_ref, float_data)}

    # ---- 2. 浮点输出 ----
    float_proto = onnx.load(float_ref, load_external_data=False)
    out_names = [o.name for o in float_proto.graph.output]
    groups_data = data_groups(data_src)
    feeds = [load_input_feed(float_proto, d) for _, d in groups_data]
    need_float_infer = not all(
        all(os.path.isfile(os.path.join(float_out, str(g), n + ".bin")) for n in out_names)
        for g, _ in groups_data
    )
    if need_float_infer:
        log("[float] 推理浮点 onnx ...")
        t0 = time.time()
        sess = build_session(float_ref, ort_plugin)
        for (g, _), feed in zip(groups_data, feeds):
            outs = dict(zip(out_names, sess.run(out_names, feed)))
            save_outputs(os.path.join(float_out, str(g)), float_proto, outs)
        del sess
        log(f"[float] 浮点输出完成 ({time.time()-t0:.1f}s)")
    else:
        log(f"[float] 复用已有浮点输出 {float_out}")

    refs = []
    for g, _ in groups_data:
        refs.append(ref_stats(load_outputs(os.path.join(float_out, str(g)), float_proto)))
    nan_outputs = [n for n in out_names if refs[0][n]["nan"] or refs[0][n]["inf"]]
    log(f"[float] 输出 {len(out_names)} 个, 含 NaN/Inf 输出 {len(nan_outputs)} 个: {nan_outputs}")

    # exp 模型与 float_ref.onnx 同目录才能解析 external_data location="float.data"
    link = os.path.join(exp_dir, "float.data")
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(os.path.abspath(float_data), link)

    # ---- resume ----
    done_records = {}
    if os.path.isfile(records_path):
        with open(records_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    done_records[r["round"]] = r
    log(f"[resume] 已完成轮次 {len(done_records)}")

    with open(stat_path, "w", encoding="utf-8") as f:
        f.write(stat_header(cfg, onnx_path, data_src, ort_plugin, float_src, float_onnx, float_ref,
                            N, n_pairs, len(dangling_names), dangling_names, n_groups_conv, nan_outputs))
        for i in sorted(done_records):
            r = done_records[i]
            if r.get("status") != "ok":
                f.write(f"## 轮次 {i}/{N}\n\n- Q-DQ 节点 name: {r.get('q_name', '')}\n"
                        f"- 状态: FAIL: {r.get('error', '')}\n\n")
            else:
                f.write(round_section(i, N, infos, r.get("group_indices", []), r["outputs"]))

    # ---- 3. 逐层量化 ----
    t_all = time.time()
    n_fail = 0
    limit = a.limit if a.limit > 0 else N
    for idx in range(1, limit + 1):
        if idx in done_records:
            continue
        grp = groups[idx - 1]
        t0 = time.time()
        exp_path = os.path.join(exp_dir, f"exp_{idx:04d}.onnx")
        try:
            m = onnx.load(float_ref, load_external_data=False)
            insert_group(m, infos, grp)
            onnx.save(m, exp_path)
            onnx.checker.check_model(exp_path)
            sess = build_session(exp_path, ort_plugin)
            outs = []
            for feed in feeds:
                outs.append(dict(zip(out_names, sess.run(out_names, feed))))
            del sess
            results = []
            for ref, cur in zip(refs, outs):
                results.append(compare_outputs(ref, cur))
            merged = {}
            for name in out_names:
                recs = [r[name] for r in results]
                if any(x["cosine"] is None for x in recs):
                    merged[name] = {
                        "cosine": None, "max_abs_diff": None,
                        "nan_ref": sum(x["nan_ref"] for x in recs), "nan_exp": sum(x["nan_exp"] for x in recs),
                        "inf_ref": sum(x["inf_ref"] for x in recs), "inf_exp": sum(x["inf_exp"] for x in recs),
                    }
                else:
                    merged[name] = {
                        "cosine": float(np.mean([x["cosine"] for x in recs])),
                        "max_abs_diff": float(np.mean([x["max_abs_diff"] for x in recs])),
                        "nan_ref": 0, "nan_exp": 0, "inf_ref": 0, "inf_exp": 0,
                    }
            valid_cos = [r["cosine"] for r in merged.values() if r["cosine"] is not None]
            valid_mad = [r["max_abs_diff"] for r in merged.values() if r["max_abs_diff"] is not None]
            min_cos = min(valid_cos) if valid_cos else None
            max_mad = max(valid_mad) if valid_mad else None
            q_names = [infos[i]["q_name"] for i in grp]
            record = {"round": idx, "q_name": q_names[0], "q_names": q_names, "group_indices": grp,
                      "status": "ok", "min_cosine": min_cos, "max_abs_diff": max_mad, "outputs": merged,
                      "elapsed_s": round(time.time() - t0, 2)}
            with open(records_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            with open(stat_path, "a", encoding="utf-8") as f:
                f.write(round_section(idx, N, infos, grp, merged))
            done_records[idx] = record
            log(f"[{idx}/{N}] {' + '.join(q_names)}  min_cos={fmt_cos(min_cos)}  max_mad={fmt_mad(max_mad)}  "
                f"({time.time()-t0:.1f}s)")
        except Exception as e:
            err = " ".join(str(e).split())[:400]
            q_names = [infos[i]["q_name"] for i in grp]
            log(f"[{idx}/{N}] FAIL {' + '.join(q_names)}: {err}")
            record = {"round": idx, "q_name": q_names[0], "q_names": q_names, "group_indices": grp,
                      "status": "fail", "error": err}
            with open(records_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            with open(stat_path, "a", encoding="utf-8") as f:
                f.write(f"## 轮次 {idx}/{N}\n\n- Q-DQ 节点 name: {group_label(infos, grp)}\n- 状态: FAIL: {err}\n\n")
            done_records[idx] = record
            n_fail += 1

    write_summary(stat_path, list(done_records.values()), infos)
    log(f"[done] 轮次 {len(done_records)}/{N}, 失败 {n_fail}, 总耗时 {time.time()-t_all:.1f}s")
    log(f"[done] stat: {stat_path}")

    # ---- 只读校验 ----
    changed = []
    for p, (sz, h) in ro_before.items():
        if not os.path.isfile(p) or os.path.getsize(p) != sz or md5_file(p) != h:
            changed.append(p)
    for p, h in data_before.items():
        if not os.path.isfile(p) or md5_file(p) != h:
            changed.append(p)
    for p, (sz, h) in float_before.items():
        if not os.path.isfile(p) or os.path.getsize(p) != sz or md5_file(p) != h:
            changed.append(p)
    if changed:
        log(f"[ERROR] 只读文件被改动: {changed[:5]}")
        return 1
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
