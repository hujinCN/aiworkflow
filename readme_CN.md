# Overview
本项目是一个以面向【数据与模型存储与交互】的AI实验框架，主要用于对抗机器学习、视觉生成与感知基础模型协同等研究场景。主要功能包括：  
1. 配置解析。支持Yaml与command line args协同配置。
2. 实验数据管理。支持当前代码、实验目录的自动缓存，并与tensorboard等框架交互。
3. 标准化实验ID管理，采用Project-Config-ID三级管理。同一ID下Log自动覆盖，同一Config下自动采用同一个Yaml配置文件，每一个Project对应一个子项目代码库和配置库。
4. 标准化文件路径管理。面向多项目集成，提供Config文件、Log文件、数据存储文件的标准化路径获取接口。
5. 基于递归搜索的实验数据csv汇集


# 目录概述：
* [sources_root](sources_root)下面存放当前项目代码。可使用git submodule管理，或使用ln -s 链接外部仓库。
* [configs](configs) 存储实验配置.
* [logs](logs) 存储实验数据.
* logs和dataset目录位置可通过[path_cfg.yml](workflow/path_cfg.yml)配置

* 采用三层目录结构定义实验数据结构，以便于进行审查和增量实验：
  * 第一层：项目层，定义*project_name*。
  * 第二层：config层，定义*config_name*。实验时读取 ``configs/{project_name}/{config_name}(.yml)``
  * 第三层：实验编号层，定义*experiment_name*。实验记录存放在 ``logs/{project_name}/{config_name}/{experiment_name}``下，同一个编号的实验应支持checkpoint重启。
* [workflow](workflow)包中定义了路径规范和自动配置保存脚本([standarization.py](workflow/standarization.py))，主要包括：
  * 自动读取configs目录下的定义的配置
  * 自动转存``sources_root/{project_name}/*``和``sources_root/{project_name}/*``文件夹下的相应文件，到实验记录目录下
  * 提供访问实验记录路径的快捷方法
  * 提供了自动初始化函数，读取python启动命令中的参数。启动命令样例如下，具体参数说明见[standarization.py](workflow/standarization.py)
  * ```shell
    python script.py (-n project_name) -c config_name -i experiment_name ( -d experiment_notes)  (... config args)
    ```
  * ``script.py`` 需要在``sources_root/{project_name}``目录下。启动前，将框架根目录、``sources_root/``目录、``sources_root/{project_name}``目录加入到PYTHON PATH环境变量中。
  
* 在远程开发情景下，如果使用文件自动同步，将dataset和log文件夹取消同步（如Pycharm Pro Tools->Deployment->Configuration->Excluded Paths中配置）

# Demo

cifar_adv_test是一个简单的对抗攻击Demo，全部由大模型生成。

## 实验介绍

该实验基于CIFAR-10数据集，使用一个简单的CNN模型进行图像分类，并评估模型在FGSM(Fast Gradient Sign Method)对抗攻击下的鲁棒性。实验会生成不同扰动强度(epsilon)的对抗样本，并测试模型在这些样本上的准确率。

## 目录结构

```
sources_root/cifar_adv_test/
├── __init__.py
├── main.py              # 主程序
├── run.sh               # 运行脚本
└── README.md            # 实验说明文档

configs/cifar_adv_test/
└── base.yaml            # 基础配置文件
```

## 配置说明

基础配置文件 [base.yaml](file:///home/user/dev/workflow_minimal/configs/cifar_adv_test/base.yaml) 包含以下参数：

- `batch_size`: 训练批次大小
- `learning_rate`: 学习率
- `epochs`: 训练轮数
- `epsilons`: FGSM攻击的扰动强度列表

## 运行方法

1. 确保已在conda环境中安装所需依赖：
   ```bash
   pip install omegaconf easydict torch torchvision
   ```

2. 运行实验：
   ```bash
   PYTHONPATH=./:./sources_root:./sources_root/cifar_adv_test python sources_root/cifar_adv_test/main.py -c base -i experiment_id -d "实验说明"
   ```

   或者使用脚本运行：
   ```bash
   cd sources_root/cifar_adv_test
   ./run.sh
   ```

## 输出结果

实验结果将以CSV格式保存在日志目录中，包含以下字段：
- `project_id`: 项目标识(cifar_adv_test)
- `config_id`: 配置标识(base)
- `experiment_id`: 实验标识
- `metric`: 指标名称(clean_accuracy 或 fgsm_epsilon_x)
- `value`: 指标值

此外还会保存：
- 模型权重文件(model.pth)
- 配置文件副本(config.yaml)
- 源代码副本(source_code/)
- 实验说明(exp_notes.txt)

# 项目发布

使用[publish_compiler.py](workflow/publish_compiler.py)脚本可以将特定子项目及其相关资源打包发布。

## 使用方法

1. 创建发布配置文件：
   ```bash
   python workflow/publish_compiler.py --create-config
   ```

2. 编辑生成的[publish_config.yaml](publish_config.yaml)文件，设置要发布的项目和相关选项

3. 运行发布脚本：
   ```bash
   python workflow/publish_compiler.py
   ```

发布包将包含源代码、配置文件、实验结果和许可证文件，适合用于论文发表。