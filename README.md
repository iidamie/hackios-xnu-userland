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
