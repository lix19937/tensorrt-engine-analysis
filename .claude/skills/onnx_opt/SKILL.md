---
name: onnx_opt   
description: 对单个 onnx 做图优化, 以板端推理 latency 降低作为优化目标，自动迭代指定轮次。 
---

## 用户输入    

咨询用户配置文件（onnx、calib 数据、板端信息username@ip、板端 trt 插件、本地与板端挂载映射、迭代轮次 N）    
板端插件可选      

用户配置文件示例，必须使用用户输入的配置，下面示例仅供参考，不可直接使用        
```json
{
  "onnx": "/home/ljw/workspaces/thoru/2in1/step4/d1_cand.onnx",
  "data": "/home/ljw/workspaces/thoru/mt4/ptq/data/fp32",
  //本地与板端挂载映射：本地目录，板端目录
  "mount_map":["/home/ljw/workspaces", "/data/nfs/ljw"],
  "board_meta":["nvidia@10.49.18.115"],
  "trt_plugin": "/data/ljw/nfs/thoru/libcustom_trt_plugin_aarch64.so",
  // 迭代轮次 N
  "N": 20
}
```

## 约定  

+ ssh 免密登录板端 

+ 板端环境 thor-u，ubuntu、aarch64 cuda-12.8 已安装 

+ 本地与板端进行了目录映射，因此**无需跨机器拷贝scp**   

+ 输出产物目录 dst_out：<输入 onnx 所在目录>/out

+ 基准 onnx 初始为输入 onnx，后续会被更新   

+ 基准 onnx 的板端编译产物一般会提前提供   

### 优化有效判断       

保证 onnx 在 onnxruntime 上推理结果对齐（优先子图推理结果对齐，最大绝对误差<=1.e-5；全图推理结果对齐，最大绝对误差<=1.e-3），新的 onnx 都必须在**板端进行编译**，编译通过且板端耗时比基准 latency 有降低（>=0.2ms），则认为判断通过；否则其他情况一律判定为不通过     

## 工作流  

### 1 判断板端设备是否空闲    
+ 查看是否有 aicompiler /trtexec 关键字段的进程在执行    
+ 执行 'tegrastats --interval 10'，查看 GR3D_FREQ 字段对应的值是否大于 0 （大于0，则认为有gpu 进程在执行）   

如果板端 gpu 不空闲，则退出工作流，输出退出原因    

### 2 获取板端基准耗时 

从编译产物 build.log/perf.log 中寻找 "GPU Compute Time: "行，其中 median 对应的时间即 latency 

### 3 循环体    

迭代 N 轮  

每一轮：   
基于基准 onnx 板端编译产物进行分析，得到一组优化方向（互斥）       
  + 基于基准 onnx 依次尝试每一种优化方向生成新的 onnx，执行**优化有效判断**，如果判断通过，认为正向收益        
  + 等待上一步执行完毕，选取所有**有正向收益的方向**再次基于基准 onnx 生成当前轮最后一个 onnx，执行**优化有效判断**，如果判断通过，认为正向收益 
  + 选取正向收益最大的 onnx 为下一轮的基准 onnx   

注意：       
+ 不涉及改写插件   
+ 如果用户提供了多个板端设备，可以将每一轮中的多个方向派发到不同的板端设备上    
+ 如果用户提供了输入数据，则执行全图推理结果对齐；否则只使用子图推理结果           
+ 每一次优化方向的信息进行记录<dst_out>/opt.md，包含收益情况，对齐情况，板端耗时
+ 每一次优化方向中有正向收益（板端 latency 比基准降低）的复现脚本进行落盘<dst_out>/       
+ 每一轮的基准 onnx 进行落盘<dst_out>/<iteration_idx>/        
+ 建议开发插件的分析记录到 <dst_out>/opt.md  
+ 基准 onnx 和基准 latency 会依据板端测时情况进行动态更新   
+ 每一轮有多个方向，在同一个轮次内基准 onnx 是不变的     

+ 板端编译脚本      

```bash
bash scripts/build.sh <model.onnx>  build fp16  aarch64  <trt_plugin>  30  -1

# 编译产物在 与<model.onnx>处于同一目录，可通过分析 build.sh 中逻辑得到  
```





