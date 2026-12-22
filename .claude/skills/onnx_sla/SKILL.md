---
name: onnx_sla   
description: 对带量化节点的 onnx 做逐层量化余弦相似度统计。 
---

## 用户输入    

咨询用户配置文件（量化 onnx、calib 数据、onnxruntime 插件、浮点 onnx）    
浮点 onnx 可选，如果没有配置，则从量化 onnx 中恢复 

用户配置文件示例，必须使用用户输入的配置，下面示例仅供参考，不可直接使用        
```json
{
  "onnx": "/workspaces/thoru/mt4/ptq/20261218_144133_int8_entropy_fp16_addvfe_sim_gsfoldq.onnx",
  "data": "/workspaces/thoru/mt4/ptq/data/fp32",
  "ort_plugin": "/workspaces/thoru/libcustom_ort_plugin_x86_64.so"
}
```

## 约定  

+ 输出产物目录 dst_out：<输入 onnx 所在目录>/out
+ calib 数据是 numpy bin 数据，数据类型/shape 和 onnx 中 input 一致  

## 工作流  

### 1 解析用户配置文件     

获取输入 onnx、calib 数据、onnxruntime 插件

### 2 获取浮点 onnx 和浮点输出 

+ 如果用户没有提供浮点 onnx，将量化 onnx 移除 Q-DQ 节点（如果 DQ 的上游邻接的不是 Q，即单独的 DQ 节点——**悬空 DQ**，也进行移除），得到浮点 float32 onnx（float16 类型的节点全部转换到 float32，没有任何 Q、DQ 节点了）    
+ 使用 onnxruntime 推理浮点 onnx 得到浮点输出    
+ 统计**相邻的 Q-DQ 节点**组数，组数目记为 N    
  + **悬空 DQ** 情形下，人为在 DQ 上游补一个 Q，同时上游节点数据类型适配到 float32 或 float16 (基于当前 onnx graph input 的浮点类型)   
  + 对于 Conv/ConvTranspose，则将其输入和权重各自的 Q-DQ 合并为一组  

### 3 逐层量化       

总共迭代 N 轮    

每一轮：   
基于输入 onnx 的 Q-DQ 一组节点按拓扑顺序插入到**浮点 onnx**，生成 exp<i>_onnx       
  + 使用 onnxruntime 推理 exp<i>_onnx 得到 exp<i> 输出        
  + 计算 exp<i> 输出与浮点输出的余弦相似度，最大绝对值误差    

注意：       
+ 每一次只插入 1 组 Q-DQ 节点   
+ 每一轮信息进行记录<dst_out>/stat.md，包含轮次计数，Q-DQ 节点 name、各输出的余弦相似度、最大绝对值误差   
+ 量化 onnx 只读   
+ 浮点 onnx 只读 
+ calib 数据只读   
+ 列出前 30 个敏感层  

onnxruntime 推理脚本参考     
```bash
python3 .claude/skills/onnx_analysis/scripts/onnx_act_stats.py --onnx <onnx> --data <data> --ref-out <infer_out> --out /tmp --custom-lib <ort_plugin> --no-each-layer-stats
```




