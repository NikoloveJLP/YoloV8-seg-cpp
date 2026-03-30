# YoloX-cpp

这是基于 `YoloX-csharp` 迁移的 C++ 推理工程，当前版本已支持：

- ONNX Runtime C++ 推理（Windows）
- OpenCV 图像读取、框绘制、掩码可视化
- YAML 配置加载（输入尺寸/类别数）
- 滑窗切片 + 批处理推理流程
- YOLOv8-seg 输出解析（检测 + 实例分割 mask）
- NMS 后处理

## 目录结构

- `CMakeLists.txt`：构建配置
- `src/main.cpp`：主流程 + 推理实现
- `infer.yaml`：推理配置示例

## 依赖

- CMake >= 3.16
- Visual Studio 2022（MSVC，C++17）
- OpenCV（带 `OpenCVConfig.cmake`）
- yaml-cpp
- ONNX Runtime C++ package（推荐与编译/运行保持同版本）

## 推荐目录布局（相对路径构建）

将依赖放在项目根目录下：

- `./onnxruntime-win-x64-gpu-1.24.4`
- `./opencv`

即类似：

```text
YoloX-cpp/
  CMakeLists.txt
  src/
  onnxruntime-win-x64-gpu-1.24.4/
  opencv/
```

## 构建（PowerShell）

```powershell
Set-Location "D:\Git\YoloX-cpp"

cmake -S . -B build -A x64 `
  -DONNXRUNTIME_DIR="./onnxruntime-win-x64-gpu-1.24.4" `
  -DOpenCV_DIR="./opencv/build"

cmake --build build --config Release
```

生成文件：`build/Release/yolox_cpp.exe`

## 运行前准备（稳定方式，避免 DLL 串版本）

建议把运行所需 DLL 复制到 exe 同目录，避免系统路径里旧版 `onnxruntime.dll` 被优先加载。

```powershell
Copy-Item "D:\Git\YoloX-cpp\onnxruntime-win-x64-gpu-1.24.4\lib\onnxruntime*.dll" "D:\Git\YoloX-cpp\build\Release\" -Force
Copy-Item "D:\Git\YoloX-cpp\opencv\build\x64\vc16\bin\opencv_world*.dll" "D:\Git\YoloX-cpp\build\Release\" -Force
```

## 推理配置文件（infer.yaml）

示例：

```yaml
model:
  input_shape: [1, 3, 1280, 1280]
  num_classes: 1
```

说明：

- `input_shape`：用于预处理尺寸
- `num_classes`：建议与模型一致；当前程序也可从模型输出自动推断类别维

## 运行（YOLOv8-seg 示例）

```powershell
& "D:\Git\YoloX-cpp\build\Release\yolox_cpp.exe" `
  --model=D:/Git/YoloX-cpp/Model/seg_hole20260326.onnx `
  --img_dir=D:/Git/YoloX-cpp/input_Image `
  --save_dir=D:/Git/YoloX-cpp/output_Image `
  --yaml=D:/Git/YoloX-cpp/infer.yaml `
  --device=gpu `
  --patch=2160 `
  --overlap=200 `
  --batch=1 `
  --score=0.7 `
  --iou=0.7
```
& "D:\Git\YoloX-cpp\build\Release\yolox_cpp.exe" `
  --model=D:/Git/YoloX-cpp/Model/seg_hole20260326.onnx `
  --img_dir=D:/Git/YoloX-cpp/input_Image `
  --save_dir=D:/Git/YoloX-cpp/output_Image `
  --yaml=D:/Git/YoloX-cpp/infer.yaml `
  --device=gpu `
  --warmup=3 `
  --retina_masks=1 `
  --mask_thr=0.5 `
  --mask_refine=0 `
  --patch=2160 `
  --overlap=200 `
  --batch=1 `
  --score=0.7 `
  --iou=0.45
  ...
结果会输出到 `--save_dir`，包含检测框和分割掩码可视化。

## 参数说明

- `--model`：ONNX 模型路径
- `--img_dir`：输入图片目录
- `--save_dir`：结果输出目录
- `--yaml`：推理配置路径
- `--device`：推理设备，`cpu` 或 `gpu`（默认 `cpu`）
- `--warmup`：正式推理前的预热次数（默认 `0`）。使用与真实推理相同的 `batch` 与输入分辨率跑 `PredictBatch`，**不计入**后面的 `timing summary`
- `--retina_masks`：掩码后处理模式开关（默认 `0`）。`1`=高质量路径（先上采样整图再裁剪，边界更好，略慢）；`0`=快速路径（先在原型尺度裁剪再上采样 ROI）
- `--mask_thr`：掩码二值化阈值（默认 `0.5`）。边缘不够完整可尝试 `0.35~0.45`
- `--mask_refine`：掩码边缘细化（默认 `1`）。`1`=轻量平滑+形态学去毛刺，`0`=关闭
- `--patch`：滑窗切片大小（默认 2160）
- `--overlap`：切片重叠像素（默认 200）
- `--batch`：批大小（默认 6）
- `--score`：置信度阈值（默认 0.4）
- `--iou`：NMS IoU 阈值（默认 0.45）

## 注意事项 / 常见问题

1. **模型输入 batch 不匹配**
   - 若模型是固定 `batch=1`，运行时请使用 `--batch=1`。
2. **ONNX Runtime API 版本不匹配**
   - 例如报错 only API versions `[1, 17]`，通常是加载到了系统中的旧版 `onnxruntime.dll`。
   - 优先使用“复制 DLL 到 exe 同目录”的方式解决。
3. **PowerShell 命令分隔符**
   - Windows PowerShell 下不要使用 `&&`，请用分号 `;` 或分多行执行。
