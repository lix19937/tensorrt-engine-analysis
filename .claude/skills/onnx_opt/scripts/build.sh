#
# lix19937@github 
# build shell of onnx compiler 
#

#!/bin/bash
set -e

show_help() {
    echo "Usage: $0 <onnx> <pattern(build|perf|query)> <precision1,precision2,... (int4|fp8|fp16|stronglyTyped)> <arch (x86_64|aarch64)> <plugin> <level> <auxstream> [iostr]"
    echo ""
    echo "  -h, --help"
echo "level: two-digit number, e.g. 30 means bo=3,to=0; 53 means bo=5,to=3"
echo "iostr(optional): --inputIOFormats=xxx --outputIOFormats=xxx"
echo "iostr(optional): a text file of bindings, auto convert to iostr by to_fp16"
echo "Example:"
echo "  $0 test.onnx build stronglyTyped x86_64 ./libnvinfer_llm_plugin.so 53 -1"
echo "  $0 test.onnx build stronglyTyped x86_64 ./libnvinfer_llm_plugin.so 53 -1 \"--inputIOFormats=fp16:chw,int32:chw --outputIOFormats=fp16:chw\""
echo "  $0 test.onnx build stronglyTyped x86_64 ./libnvinfer_llm_plugin.so 53 -1 io.txt"
}

# ========== io formats parser ==========
# 在 aicompiler/trtexec 日志里定位绑定表行，再拼成 iostr。
# 绑定表行长这样（前面是索引，紧跟 input:/output:）:
#   "  12  input:coors,    shape:[40000,4],  type:int32_t,  Row major linear ..."
#   "  60 output:tlr4d_topk_idx,  shape:[64],  type:int32_t, ..."
# 只认带索引的表格行，日志里 "Inputs:" / "Dump output: Disabled" 之类不会误入；
# 行序保持原样，所以 formats 顺序与网络绑定顺序一致。
# Usage:
#   to_fp16 io.txt
#   cat io.txt | to_fp16
# Output:
#   iostr="--inputIOFormats=fp16:chw,int32:chw \
#   --outputIOFormats=fp16:chw"
to_fp16() {
    local src="${1:-/dev/stdin}"
    local line tok dir typ fmt
    local inputs="" outputs=""
    local rows=0

    if [ -n "${1:-}" ] && [ ! -r "${src}" ]; then
        echo "to_fp16: cannot read file: ${src}" >&2
        return 1
    fi

    while IFS= read -r line || [ -n "${line}" ]; do
        line="${line%$'\r'}"

        # ---- step 1: 先找出绑定行（行首索引 + input:/output:）----
        if [[ "${line}" =~ ^[[:space:]]*[0-9]+[[:space:]]+(input|output)[[:space:]]*: ]]; then
            dir="${BASH_REMATCH[1]}"
        else
            continue
        fi

        # ---- step 2: 在该行里取 type 字段 ----
        typ=""
        for tok in ${line}; do
            tok="${tok%,}"
            case "${tok}" in
                type:*) typ="${tok#type:}"; typ="${typ%,}"; break ;;
            esac
        done
        if [ -z "${typ}" ]; then
            continue
        fi

        case "${typ}" in
            float)   fmt=fp16 ;;
            half)    fmt=fp16 ;;
            int32_t) fmt=int32 ;;
            int64_t) fmt=int64 ;;
            bool)    fmt=bool ;;
            int8_t)  fmt=int8 ;;
            uint8_t) fmt=uint8 ;;
            *)       fmt="${typ}" ;;
        esac

        # ---- step 3: 按方向顺序拼接 ----
        if [ "${dir}" = "input" ]; then
            inputs="${inputs:+${inputs},}${fmt}:chw"
        else
            outputs="${outputs:+${outputs},}${fmt}:chw"
        fi
        rows=$((rows + 1))
    done < "${src}"

    if [ "${rows}" -eq 0 ]; then
        echo "to_fp16: no binding row (\"<idx> input:|output: ... type:...\") found in '${src}'" >&2
        return 1
    fi

    printf 'iostr="--inputIOFormats=%s \\\n--outputIOFormats=%s "\n' "${inputs}" "${outputs}"
}
# ======================================

if [ $# -eq 0 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
    show_help
    exit 0
fi

SHELL_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "Script root path: ${SHELL_PATH}"
echo "Received args count: $#"

if [ $# -ne 7 ] && [ $# -ne 8 ]; then
    show_help
    exit 1
fi

onnx_file="$1"
PATTERN_TYPE="$2"
prec_raw="$3"
arch_type="$4"
plugin="$5"
level="$6"  # must two-number, like 30 or 53, mean bo=3,to=0 or bo=5,to=3
maxauxstreams="$7"

# if has 7 para
iostr="${8:-}"   #  either literal iostr, or a text file of bindings

# 7th arg may be a text file: convert its bindings into iostr via to_fp16
if [ -n "${iostr}" ] && [ -f "${iostr}" ]; then
    io_txt_file="${iostr}"
    iostr=""
    if ! io_conv="$(to_fp16 "${io_txt_file}")"; then
        echo "ERROR: failed to parse IO text file '${io_txt_file}'"
        exit 1
    fi
    eval "${io_conv}"   # sets iostr="..."
    echo "IO text file    : ${io_txt_file}"
    echo "iostr from file : ${iostr}"
fi

# $6 parser level
if ! [[ "${level}" =~ ^[0-9]{2}$ ]]; then
    echo "ERROR: level '${level}' invalid! Must be two digits, e.g. 30 / 53"
    exit 1
fi
bo="${level:0:1}"
to="${level:1:1}"
echo "builderOptimizationLevel = ${bo}"
echo "tilingOptimizationLevel  = ${to}"

# ========== precision parser ==========
OLD_IFS="$IFS"
IFS=","
prec_array=($prec_raw)
IFS="$OLD_IFS"

flag_str="${prec_array[0]}"
prec_args=("--${prec_array[0]}")
if [ ${#prec_array[@]} -gt 1 ]; then
    for item in "${prec_array[@]:1}"; do
        prec_args+=("--${item}")
        flag_str="${flag_str}-${item}"
    done
fi

prec_str="${prec_args[*]}"

echo "flag_str : ${flag_str}"
echo "prec_args: ${prec_args[*]}"
echo "prec_str : ${prec_str}"
# ==================================================

result=$(ps -ef | grep -E '[t]rtexec|[a]icompiler' || true)

if [ -n "$result" ]; then
    echo "WARNING: gpu is busying"
    echo "$result"
    echo "Waiting ..."

    sleep 365d
else
    echo " *********** gpu is idle *********** "
    sleep 1
fi

if sudo -n true 2>/dev/null; then
    sudo sync
    echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null
else
    echo "WARN: no sudo privilege, skip drop_caches"
fi

if [[ ! ${arch_type} =~ ^(x86_64|aarch64)$ ]]; then
    echo "ERROR: Invalid arch_type! Support: x86_64 / aarch64"
    exit 1
fi

dir_name=$(dirname "${onnx_file}")
base_name=$(basename "${onnx_file}" .onnx)
maxAuxStreams=${maxauxstreams}
prefix="${dir_name}/${base_name}_${flag_str}_${arch_type}_${level}_s${maxAuxStreams}"

if [ ! -d "${prefix}" ]; then
    echo "Create output dir: ${prefix}"
    mkdir -p "${prefix}"
fi

plan_file="${prefix}/model.plan"
profile_file="${prefix}/profile.json"
layer_info_file="${prefix}/layers.json"
log_file="${prefix}/${PATTERN_TYPE}.log"
out_file="${prefix}/out.json"

if [ ! -f "${onnx_file}" ]; then
    echo "ERROR: not found onnx file '${onnx_file}'"
    exit 1
fi
if [ ! -f "${plugin}" ]; then
    echo "ERROR: not found plugin '${plugin}'"
    exit 1
fi

ENGINE_DIR=""
ext_flag=""

if [ "${PATTERN_TYPE}" == "build" ]; then
    echo "onnx build, '${PATTERN_TYPE}'"
    ENGINE_DIR=saveEngine
elif [ "${PATTERN_TYPE}" == "perf" ]; then
    echo "plan perf, '${PATTERN_TYPE}'"
    ENGINE_DIR=loadEngine
elif [ "${PATTERN_TYPE}" == "query" ]; then
    echo "plan query, '${PATTERN_TYPE}'"
    ENGINE_DIR=loadEngine
    ext_flag="--skipInference"
else  
    echo "ERR: PATTERN_TYPE only support build/perf/query, got '${PATTERN_TYPE}'"
    exit 1
fi

if [[ "${arch_type}" == "aarch64" ]]; then
    aitool=~/tool/aicompiler
else
    aitool=/usr/src/tensorrt/bin/aicompiler.260623
fi

if [ ! -x "${aitool}" ]; then
    echo "ERROR: aicompiler not executable: ${aitool}"
    exit 1
fi


io_part=""
if [ -n "${iostr}" ]; then
    io_part="${iostr}"
    echo "IO Formats args: ${io_part}"
fi

cmd="${aitool} \
${prec_str}   \
${ext_flag}   \
${io_part}    \
--dumpProfile \
--separateProfileRun \
--onnx=${onnx_file} \
--${ENGINE_DIR}=${plan_file} \
--exportProfile=${profile_file} \
--exportLayerInfo=${layer_info_file} \
--exportOutput=${out_file} \
--profilingVerbosity=detailed \
--useCudaGraph \
--dumpLayerInfo \
--warmUp=50 --iterations=500 --avgRuns=500 \
--builderOptimizationLevel=${bo} \
--tilingOptimizationLevel=${to} \
--maxAuxStreams=${maxAuxStreams} \
--useSpinWait \
--noDataTransfers \
--plugins=${plugin}        \
--verbose 2>&1 |tee  ${log_file}"

echo "Executing command:"
echo "$cmd"

eval $cmd


