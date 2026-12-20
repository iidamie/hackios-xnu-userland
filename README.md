# Ace 6 HakiOS 用户态

本分支从 [HakiOS 官方用户态仓库](https://github.com/oosexgang/hackios-xnu-userland) 建立。官方基础用户态已迁入 HakiOS 内核仓库，本组件维护 PLQ110 的设备用户态以及 Direct Metal 和 AIR。构建时通过顶层 Ace 6 项目的子模块使用两者。

| 目录 | 内容 |
| --- | --- |
| userland/src/metal | Metal 设备、命令缓冲区、资源和显示接口 |
| userland/src/ace6 | UFS init、触控与截图桥、Wi-Fi 配置及诊断 |
| userland/src/shader-registration | 带 Ace 6 着色器缓存配置的设备注册 |
| tools/mesa/air | AIR 前端、Metal 反射和 NIR 转换 |
| tools/mesa/rebase-26 | Mesa 26.2.5 的外部依赖补丁 |

用 tools/build-air.sh 和 tools/build-metal.sh 构建 arm64e 库。顶层 tools/build-direct-metal.sh 负责调用这两个入口并打包。

Metal 参考 K90 内核项目的 7a5f113838d48cbfb7b39284238eff1dfbd7651c。AIR 参考 K90 用户态项目的 3b33f37545ece83102a58a774d26643a8dde10ba，Mesa 构建补丁取自 51595b4ae0d0dd581d6006370e5013ff966d9711。原许可证与归属见 [licenses](licenses/)。

触控事件读取位于 `userland/src/ace6/InputThread.inc`，由 `inject26.c` 包含。批量读取及同一手指移动事件合并沿用内核组件公共用户态的实现。宿主回归可在安装 Clang 或 GCC 的环境运行 `CXX=clang++ python3 tools/test-input.py` 或 `CXX=g++ python3 tools/test-input.py`，需要同级内核组件中的公共输入头文件。测试覆盖事件边界、多指、按键、唤醒与读取恢复。真机验证状态见内核组件的 [PERFORMANCE.md](../hackios-xnu-kernel/devices/ace6/gpu/direct-metal/PERFORMANCE.md#follow-up-using-interactive-08-logs)。

线程栈采样使用 SDK 的 ptrauth_strip 规范化代码地址后再查找所属映像，重复采样过滤器与实际加载的 libannibaleair.dylib 保持一致。宿主回归入口为 tools/test-sample.py，覆盖映像偏移、无映射地址及库名过滤。宿主测试使用调试指针 API 模型，实际 arm64e API 已通过 SDK 编译及链接，真机采样验证待综合进行。[本轮源码与验证记录](../hackios-xnu-kernel/devices/ace6/gpu/direct-metal/PERFORMANCE.md#display-worker-batching-after-interactive-10)
