# MultiStation-MultiExog-MultiToken

基于 [AutoTimes](https://arxiv.org/abs/2402.02370) 的多站点负荷预测实验。训练入口将各站点数据对齐到共同时间轴，可为 GPT-2 预测模型加入时间与天气嵌入、日历或社会特征，以及多尺度时间序列 token。

## 当前实验入口

- [`run.py`](run.py) 启动训练或测试。多站点 CSV 使用 `--data custom_ms`，预先切好的 NumPy 数组使用 `--data npy`。
- [`data_provider/data_loader.py`](data_provider/data_loader.py) 定义 CSV 数据契约和时间切分，[创建数据集的代码](data_provider/data_factory.py)负责选择加载方式。
- [`models/AutoTimes_Gpt2.py`](models/AutoTimes_Gpt2.py) 实现 GPT-2 适配、时间与天气融合及多尺度分支。
- [`data_filter/`](data_filter)、[数据集构建](数据集构建)和 [embedding 构建](embedding构建)包含数据清理、特征准备和嵌入生成的实验脚本。运行其中的脚本前请核对其输入与输出路径。

## 准备数据并启动训练

使用带 CUDA 的训练环境和 Python 3.10。在仓库根目录安装依赖，并准备本地 Hugging Face 格式的 GPT-2 权重和站点 CSV。CSV 需包含 `datetime`、`station`、`target` 三列，训练、验证、测试按排序后的全局时间轴切分。下面示例使用时间嵌入，路径可按本地环境调整。

```bash
python -m pip install -r requirements.txt tensorboard

python preprocess.py --gpu 0 \
  --llm_ckp_dir ./gpt2 --data_path ./dataset/merged.csv \
  --save_path ./dataset/time_only.pt

python run.py --task_name long_term_forecast --is_training 1 \
  --model_id station_time --model AutoTimes_Gpt2 --data custom_ms \
  --root_path ./dataset --data_path merged.csv \
  --time_pt_path ./dataset/time_only.pt --llm_ckp_dir ./gpt2 \
  --seq_len 672 --label_len 576 --token_len 96 --test_pred_len 96 \
  --checkpoints ./checkpoints --gpu 0
```

清理 CSV 时请保留有效时间戳、站点和目标值，并用同一份数据生成时间嵌入。加载器会检查嵌入行数与训练使用的全局时间轴是否一致。

| 需要的实验配置 | 入口 |
| --- | --- |
| 天气嵌入 | `--weather_pt_path`，或 `--weather_read_mode shard --weather_shard_dir`。天气张量的站点索引和时间顺序须与加载器一致。GPT-2 融合时间和天气时使用 `--mix_embeds --mark_input_dim 1536`。 |
| 日历、节假日和社会特征 | `--use_prefix --holiday_csv_path`；社会特征见 `--use_social_prefix --social_csv_path`。 |
| 多尺度 token | `--use_multiscale`，可通过 `--ms_components` 和 `--ms_fusion` 选择分支和融合方式。 |
| 评估与导出 | 使用 `--is_training 0` 指定测试流程，通过 `--checkpoints`、`--test_dir` 和 `--test_file_name` 指定 checkpoint。使用 `--export_xgb_ready` 或 `--export_all_xgb_ready` 导出供 XGBoost 使用的 Parquet，需要另装 PyArrow。 |

[XGBoost 外存训练入口](train_xgb_external_memory_V2.py)接收各数据切分的导出目录。通过 `python train_xgb_external_memory_V2.py --help` 查看参数，运行该脚本需要安装支持 `ExtMemQuantileDMatrix` 的 XGBoost（3.0 或更新版本）。仓库里的原版 [AutoTimes 脚本](scripts)可供对照，当前数据加载入口只接受 `custom_ms` 和 `npy`。

## 相关论文

- [基于提示词工程和 RAG 的多模态大语言模型在有限空间作业安全监测中的应用分析](papers/基于提示词工程和RAG的多模态大模型在有限空间作业安全监测中的应用分析.pdf)（马敏涵、李琼、付利华、许萌）

## 上游与引用

本项目基于 Liu 等人的 *AutoTimes: Autoregressive Time Series Forecasters via Large Language Models*。论文、幻灯片和海报记录上游方法及其基准结果。[论文](https://arxiv.org/abs/2402.02370) · [幻灯片](https://cloud.tsinghua.edu.cn/f/7689d30f92594ded84f0/) · [海报](https://cloud.tsinghua.edu.cn/f/f2c18ae34fef4e74ad46/)

```bibtex
@article{liu2024autotimes,
  title={AutoTimes: Autoregressive Time Series Forecasters via Large Language Models},
  author={Liu, Yong and Qin, Guo and Huang, Xiangdong and Wang, Jianmin and Long, Mingsheng},
  journal={arXiv preprint arXiv:2402.02370},
  year={2024}
}
```

上游实现也参考了 [Time-Series-Library](https://github.com/thuml/Time-Series-Library) 和 [FPT](https://github.com/DAMO-DI-ML/NeurIPS2023-One-Fits-All)。许可证见 [LICENSE](LICENSE)。
