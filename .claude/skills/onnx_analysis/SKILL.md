---
name: onnx_analysis   
description: 对单个 onnx 做离线图优化, 离线静态/动态检查, 基于 AI 的图优化。具体为离线工具优化(onnxslim/onnxsim/polygraphy)并校验数值对齐、op 与 opset 统计、权重分布与 NaN/Inf 排查、onnxruntime 推理 onnx 逐层激活统计。 
---

## 用途

输入一个 onnx, 输出"这个模型能不能上线部署" 所需的**host 端**证据。不涉及目标设备、不涉及量化、不涉及 engine 推理、不涉及制品发布。

被 `nn_deploy` 主流程的 host 阶段调用,也可以单独使用。

## 输入约束   

调用方必须给到：

| 参数                | 说明                |
|--- |--- |
| `model_name`       | 模型名              |  

路径相对 repo 根目录       

EVAL_DATA=samples/<model_name>/data/eval_data

ORT_PLUGINS=samples/<model_name>/plugin/libcustom_ort_plugin_x86_64.so

VERSION_JSON=samples/<model_name>/version.json
RAW_ONNX=samples/<model_name>/onnx/<model_name>.onnx

COMMON_KIT=.claude/common/scripts

SIM_ONNX=out/<model_name>/steps/onnx_analysis/sim.onnx
ONNX_ANALYSIS_OUT=out/<model_name>/steps/onnx_analysis
ORT_EVAL_OUT=out/<model_name>/steps/onnx_analysis/ort_eval_out

### 必需确认   

+ `$RAW_ONNX` 需存在   
+ $VERSION_JSON 需存在   
+ `$VERSION_JSON 中的 include_custom_op=true 情况下, $ORT_PLUGINS 需存在`
+ $EVAL_DATA/<group_idx>/ 下每个输入张量的 bin 文件都需存在, <group_idx> 为 group 编号  

> 如果前置校验失败, 直接返回明确错误信息, 不执行工作流  
> 如果 `$ONNX_ANALYSIS_OUT` 目录下不为空,**仅在前置校验全部通过之后，才执行目录清空操作**;前置校验失败,不碰输出目录    

## 脚本清单

| 脚本  | 作用  | 产物 |
|---|---|---|
| `onnx_sim.py`          | 图优化 + 数值对齐校验 | `sim.onnx`、`onnx_sim.md` |
| `onnx_op_stats.py`     | opset/ir_version、op 类型分布、输入输出 shape、DDS(Dynamic Shape)、CUSTOM 算子标记 | `onnx_op_stats.csv` |
| `onnx_weight_stats.py` | 权重 max/min/std、NaN/Inf、超阈值张量 | `onnx_weight_stats.csv` |
| `onnx_act_stats.py`    | onnxruntime 推理,逐层激活分布与 NaN/Inf; 也用于收集图输出 bin | `onnx_act_stats.csv`、`<ref-out>/<idx>/*.bin` |   
| *(无脚本,AI)*          | 读 `sim.onnx` 找脚本识别不了的算子融合,见第 5 节 | `sim_by_ai.md`、`sim_by_ai.onnx`(可选) |


## 运行环境  

HOST 端运行 

## 工作流   

工作流执行规则：  
+ 串行执行;前一步失败,记录错误信息,**继续执行下一步**,最后仍然生成报告(包括每一步执行的成功/失败信息)       
+ 整体返回码标记流程内是否存在失败步骤,返回0表示成功,返回非0表示失败

### 1 图优化 onnx_sim.py   

使用下面脚本     

```sh
python3 onnx_sim.py --onnx $RAW_ONNX --out $ONNX_ANALYSIS_OUT
```

汇总表格在终端打印的同时写入 `<out>/onnx_sim.md`。失败回退的那次运行同样会写 —— 那正是最需要留档的一次;写不出来只记录错误,不改变返回码。

每个模型还会打印一张**优化前后对比表**(写入到 `<out>/onnx_sim.md`):每种 op_type 优化前后的数目及增减、节点总数、模型尺寸,按变动幅度排序(优化前后节点数量变化绝对值最大的排最前),同样写入 md。两处计数口径不同,是有意的:

+ 对比表的节点数**含 If / Loop / Scan 子图内的节点**,汇总表的 `nodes_in`/`nodes_out` 只数顶层图 —— 所以主体在 Loop 里的模型,对比表的 TOTAL 会大于汇总表的 `nodes_out`
+ 模型尺寸**含 external data 的 `.data` 旁文件**,否则超 2 GiB 的模型只量 `.onnx` 会显示成几百 KB,每次优化都像是巨大收益
+ 尺寸和节点数是两个独立方向:常量折叠把计算变成权重,可能节点数降了而文件反而变大,所以尺寸单独一行,不由节点数推断

优化失败时打印错误并把**原始模型拷贝为输出模型**(含 external data),保证后续步骤总有模型可用;此时返回码 1,成功为 0。输出会先过校验才算成功:能解析、节点数非 0、输入输出名不变 —— onnxslim 和 polygraphy 都可能失败而不报错,只看返回值会放过坏文件。

> 脚本到此为止。读 `sim.onnx` 找进一步的算子融合、产出 `sim_by_ai.md` 与 `sim_by_ai.onnx`,是接下来由 AI 做的一步 —— 见 [第 5 节](#5-基于ai的onnx图优化)。

#### 后端选择

**默认用 onnxslim**    

#### 节点数变多是正常的     

+ onnxslim 在未融合过的图上会让节点数**增加**，这是**用节点数换 kernel 质量**   
+ Reshape 是纯元信息操作,无计算开销。**节点数不是推理开销的代理指标**,判断快没快只能看 engine。

### 2 op 统计 onnx_op_stats.py   

使用下面脚本    
```sh
python3 onnx_op_stats.py --onnx $SIM_ONNX --out $ONNX_ANALYSIS_OUT
```

产出 `<out>/onnx_op_stats.csv`(固定文件名):类型-数目表(含子图内节点)、opset/ir_version/总节点数(带 opset 重复检查)、输入输出 shape(已剔除 initializer)、op 分布(backbone/neck/head/-, -表示未知)、DDS 动态 shape 判定、需要 plugin 的 CUSTOM 算子标记。

一次只处理一个模型。csv 段首的 `onnx_name=` 元数据行用**完整路径**。模型解析失败则不留下空 csv,返回码 1。

### 3 权重统计 onnx_weight_stats.py

使用下面脚本   
```sh

# 默认 (权重异常阈值20),优先使用
python3 onnx_weight_stats.py --onnx $SIM_ONNX --out $ONNX_ANALYSIS_OUT

# 如需检查fp16溢出风险,追加参数
python3 onnx_weight_stats.py --onnx $SIM_ONNX --out $ONNX_ANALYSIS_OUT --abs-threshold 65504
```

产出 `<out>/onnx_weight_stats.csv`(固定文件名),**只打印和保存浮点异常张量**(NaN/Inf 或绝对值超阈值)。查 fp16 溢出风险时把 `--abs-threshold` 设成 65504(fp16 最大正规数)。

全部常量张量仍然会被分析 —— 异常张量正是这样找出来的,日志里的计数也是全量口径;收窄的只是列表本身:正常模型有成千上万个普通权重,全打出来只会把该看的那几个埋掉。

一次只处理一个模型。csv 段首元数据行(`onnx_name=` / `opset=` / `ir_version=` / `constants=` / `abnormal=`)用**完整路径** —— 多个目录下同名的 `sim.onnx`,只有路径能区分。没有异常张量的模型也保留元数据行,所以"查过、没问题"和"没查"不会混淆。解析失败则不留下空 csv。

### 4 激活统计 onnx_act_stats.py

使用下面脚本   

```sh
# 如果 $VERSION_JSON 中的include_custom_op=false 统计每一层(node)激活
python3 onnx_act_stats.py --onnx $SIM_ONNX --data $EVAL_DATA --ref-out $ORT_EVAL_OUT --out $ONNX_ANALYSIS_OUT

# 如果 $VERSION_JSON 中的include_custom_op=true 使用--custom-lib, 统计每一层(node)激活
python3 onnx_act_stats.py --onnx $SIM_ONNX --data $EVAL_DATA --ref-out $ORT_EVAL_OUT --out $ONNX_ANALYSIS_OUT \
    --custom-lib $ORT_PLUGINS 
```

`--onnx` / `--data` / `--ref-out` / `--out` 四个都是必填,**没有随机数据模式**。带含义的输入(attention mask、归一化图像、索引坐标)喂随机数就会算出真实输入永远不会出现的激活 —— 如BERT 模型拿到随机 attention_mask 会算 `(1 - mask) * -3.4e38` 溢出成 Inf,再经 softmax 变 NaN。这样跑出来的异常张量,每一个都得拿真实数据重查一遍才作数,那这趟本身就没有价值。`--ref-out` 必填同理:这份激活的用途就是和板端 engine 比对,不留参考数据就无从比起。

`--provider` 取 `cpu|gpu|trt`(默认 `gpu`)
provider 在当前 ort build 里不存在时降级到 CPU 并告警;**EP 构造失败时 ort 不报错**而是静默回落 CPU, 脚本会核对 `get_providers()` 并直接报错 —— 否则这份被当作参考基准的数据来自错误后端,下游无从察觉     
`provider=trt` 时:ONNX Runtime TensorRT Execution Provider,不是最终部署的 TensorRT Engine, **开启逐层中间张量统计会修改 TRT 子图划分，该激活分布仅用于 NaN/Inf 检查，不能代表部署时真实子图推理结果与性能表现**      

`--custom-lib` 传 onnxruntime custom op 动态库    

`--no-each-layer-stats` 快速模式:只跑图、只统计 graph output,不取中间张量。`快速模式`下 csv 元数据行的 `scope=graph output`(全量扫描是 `node output`),避免把"只看了图输出"误读成"逐层扫过且干净"    

csv **只记录异常数据**(NaN/Inf 或绝对值超阈值,默认 65504)   

产出 `<out>/onnx_act_stats.csv`(固定文件名)  
一次只处理一个模型,段首元数据行(`onnx_name=` / `groups=` / `analysed=` / `abnormal=` / `abs_threshold=` / `scope=`)用**完整路径** —— 多个目录下同名的 `sim.onnx`,只有路径能区分;  
没有异常张量的模型也保留元数据行,所以"查过、没问题"和"没查"不会混淆;  
失败则不留下只有表头的空 csv。表格超过 `--max-table-rows`只截断屏幕输出,csv 始终是全量。

出错处理:ort 跑不了的模型(op/opset 不支持、ir_version 过新)只记 log 不写 csv,直接报错退出,返回码 1。

中间张量总量可能远超模型本身(大模型 20+ GB),按 `--mem-budget-gb` 分块取,每块重跑一次图。逐层采集激活会反复重跑模型，`mem-budget-gb` 用来限制单次加载中间张量占用内存上限。

`--ref-out` 只存 graph output(不含中间节点),布局 `<ref-out>/<idx>/<output_tensorname>.bin`。

## 5 基于AI的onnx图优化      

AI的onnx图优化包含：   
+ 算子融合  
+ 算子替换(高效算子替换低效算子)  
+ 图结构搜索  

分析理解 **步骤1** 产生的`<out>/sim.onnx`，进一步探索优化的可能性，生成`<out>/sim_by_ai.md` 探索报告，只有候选优化点通过**等价性验证**则生成`<out>/sim_by_ai.onnx`，并且确保优化前后对onnx 推理结果无影响（可以基于涉及到的子图进行优化前后对比）

这一节**没有脚本**,是 AI 读图后改图。`onnx_sim.py` 的三个后端只做通用规则(如模板匹配)重写,识别不了"这三个 op 合起来其实是一个 LayerNorm"这类需要理解语义的改写 —— 那正是这一步要补的。

### 输入与产物

| | |
|---|---|
| 输入 | `<out>/sim.onnx`(步骤 1 的产物,不是原始 onnx) |
| 报告 | `<out>/sim_by_ai.md` —— 无论是否动手改图都要写 |
| 改图 | `<out>/sim_by_ai.onnx` —— **只在真的优化了才生成**|

**`sim.onnx`只读**。步骤 1 的产物是后续所有步骤的基线,禁止改动。没找到可优化点时只写报告、不产出 onnx,下游继续用 `sim.onnx`。

### 从哪里找线索

先看步骤 1 和步骤 2 已经产出的东西,不要从零读图:

+ `<out>/onnx_sim.md` 的**优化前后对比表** —— 优化后仍然大量存在的 op_type 就是候选。`Reshape`/`Transpose` 扎堆通常意味着布局在反复来回转,`Mul`+`Add`+`Sqrt`+`ReduceMean` 聚在一起多半是没被识别的 LayerNorm      
+ **能交给 TensorRT 的不要在 onnx 里做** TensorRT build 本身会做 conv+bn+relu、gemm+bias 这类标准融合 
+ 寻找 TensorRT **认不出来**的结构或优化不佳的结构        
+ AI 最多选取**收益最高 10 个候选优化点**进入等价性验证, 识别出的其余候选仅写入报告, 不执行验证

### 报告 sim_by_ai.md 写什么

+ 全图找出了多少个优化候选点    

+ 每个优化候选点至少写清:涉及的节点名与 op_type、打算改成什么、**为什么等价**(数学上的推导或前提条件,例如"该 Reshape 前后 layout 不变因为 batch 固定为 1")、预计收益、以及**放弃的原因**(如果没做)    

+ 如果融合过程中涉及到需要定义算子,此时不用去开发算子插件,仅说明哪些子图/算子可以融合以及原因,onnx 也不需要生成

+ 放弃的优化候选点同样要写原因       

### 等价性验证是硬要求

如果优化过程中无需新建自定义算子,并且graph的 input output (name,shape,dtype)都没有发生改变,则改完必须验证, 而且用**已有的两个脚本**就能做,不要另写比对代码:

```sh
# 1. 同一份真实数据, 分别 dump 两个模型的图输出
python3 onnx_act_stats.py --onnx sim.onnx        --no-each-layer-stats --data $EVAL_DATA --ref-out $ONNX_ANALYSIS_OUT/base --out /tmp/base
python3 onnx_act_stats.py --onnx sim_by_ai.onnx  --no-each-layer-stats --data $EVAL_DATA --ref-out $ONNX_ANALYSIS_OUT/exp  --out /tmp/exp

# 2. 逐 tensor 比对(注意这里两侧都是 onnx,不传 --engine_meta)
# `act_compare.py` 读取已导出的张量 bin 文件，完成 onnx 推理结果与其他后端推理结果的张量比对；**本脚本不执行模型推理**  
python3 $COMMON_KIT/act_compare.py \
    --ref-path $ONNX_ANALYSIS_OUT/base --target-path $ONNX_ANALYSIS_OUT/exp --onnx sim.onnx --out $ONNX_ANALYSIS_OUT/ai_fuse_compare.csv --cos-threshold 0.999
```

第 2 步会告警"这一步验证不了 engine",属预期 —— 这里比的就是两个 onnx。

几个必须守住的点:    

+ **`--data` 用 真实数据,不要用随机数**。随机输入下含语义的张量(mask、index、归一化图像)会走到真实数据永远不会走的分支,融合是否等价根本没被测到
+ **`--cos-threshold` 要收紧到 0.999 以上**    
+ **整图跑不起来时,退化到子图比对**:把改动涉及的子图单独切出来(原版和融合版各一份),用同样的两步流程比对。子图对齐不等于整图对齐,但比完全不验证强,报告里要写明只验到了子图
+ AI 图优化**不新增自定义算子**:仅对现有 onnx 算子做等价变换、算子融合、算子替换。如果优化方案需要新增自定义算子,仅写入报告,不生成`sim_by_ai.onnx`   

验证不通过就**丢弃 `sim_by_ai.onnx`**, 在报告里记下失败的原因。   

## 约束

+ 依赖:`onnx onnxruntime onnxslim onnxsim polygraphy numpy prettytable loguru`
+ 2 GiB 以上的模型走 external data,`onnx_sim.py` 回退拷贝时会连 `.data` 一起拷贝  
