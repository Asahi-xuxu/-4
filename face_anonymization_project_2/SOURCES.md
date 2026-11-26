# 源码来源

下列地址和提交号读取自本机上游 Git 仓库，未联网检查更新。源码快照包含本地修改，并排除了 Git 历史、模型权重、演示媒体和编译产物。保留各上游已有的许可文件；未为整个项目额外授予统一许可证。

- `GANonymization/upstream`
  - 来源：https://github.com/hcmlab/GANonymization.git
  - 提交：`7dbe45e3b172670ff59be982c662749165ab5ced`
  - 状态：保留源码快照（位置位于 methods 下）

- `GANonymization/upstream-head-segmentation`
  - 来源：https://github.com/wiktorlazarski/head-segmentation.git
  - 提交：`78121bdf40752754179c53bf28b785a671c5aecc`
  - 状态：保留源码快照（位置位于 methods 下）

- `GANonymization/evaluation/models/POSTER`
  - 来源：https://github.com/zczcwh/POSTER.git
  - 提交：`ba2e3e9868fc8a4023e947ab0d2875269d55b5e0`
  - 状态：保留源码快照（位置位于 methods 下）

- `GANonymization-1/assets/3DDFA_V2`
  - 来源：https://github.com/cleardusk/3DDFA_V2.git
  - 提交：`1b6c67601abffc1e9f248b291708aef0e43b55ae`
  - 状态：保留源码快照（位置位于 methods 下）

- `GANonymization-1/assets/emoca`
  - 来源：https://github.com/radekd91/emoca.git
  - 提交：`e0be0dbc2d32629ae384ae10c0b7974948c994fd`
  - 状态：仅记录来源；未采用的 EMOCA 源码不打包

AdaFace 网络定义和模型来源见 `methods/GANonymization/evaluation/README.md`。数据来源与版本见 `methods/CelebA-HQ/dataset_info.json`。

整理时对 3DDFA_V2 的两份 .gitignore 增加例外，以便配置 YAML 和已打包的目录元数据可以提交；运行源码未改动。
