# 加密货币波动率预测研究项目

本项目是一个基于 Binance K 线数据的加密货币波动率预测实验项目。项目当前主要围绕 `CELOUSDT`，使用历史 K 线数据构造特征，并训练深度学习模型预测未来短周期波动率。

项目目标不是直接预测价格涨跌，也不是自动交易系统，而是研究如何使用历史行情数据估计未来一段时间的市场波动强弱。

## 重要声明

本项目仅用于个人学习、量化研究和代码实验，不构成任何投资建议、交易建议或收益承诺。

加密货币市场波动剧烈，模型预测结果可能失效、滞后或产生严重误差。任何基于本项目代码、模型输出或相关思路做出的交易决策，风险均由使用者自行承担。

请勿将本项目的预测结果直接作为买入、卖出、加仓、减仓、开杠杆或自动交易的唯一依据。

## 项目结构

```text
.
├── datas/
│   └── celousdt_15m_full.csv
├── volatility/
│   ├── checkpoints/
│   │   └── best.pt
│   └── configs/
│       └── scaler.joblib
├── full_spider.py
├── volatility.py
├── infer.py
└── README.md
```

主要文件说明：

- `full_spider.py`：从 Binance 拉取历史 K 线数据并保存为 CSV。
- `volatility.py`：进行特征工程、模型训练和验证。
- `infer.py`：对接 Binance U 本位合约 K 线接口，加载训练好的模型进行实时波动率预测。
- `datas/`：保存历史 K 线数据。
- `volatility/checkpoints/best.pt`：训练得到的模型权重。
- `volatility/configs/scaler.joblib`：训练时保存的特征标准化器。

## 模型思路

项目使用 OHLCV 行情数据构造特征，包括：

- 对数收益率
- EMA 差值
- 滚动波动率
- Garman-Klass 方差
- K 线实体与振幅相关特征
- 成交量和平滑后的波动特征

训练目标是未来一段时间的平均 Garman-Klass 方差。模型输出的是未来方差的对数值，再转换为波动率。

当前训练脚本默认参数大致表示：

- 输入窗口：最近 `32` 根 K 线
- 预测目标：未来 `8` 根 K 线的平均波动方差
- 默认主周期：`15m`
- 损失函数：`QLIKE Loss`
- 模型结构：Transformer Encoder + Attention Pooling

如果使用 15 分钟 K 线，则大致相当于用过去约 8 小时的数据，预测未来约 2 小时的波动率。

## 安装依赖

建议使用 Python 虚拟环境，并安装以下依赖：

```powershell
pip install numpy pandas requests torch scikit-learn scipy joblib
```

如果需要使用 GPU，请根据自己的 CUDA 版本安装对应的 PyTorch。

## 抓取历史数据

抓取 `CELOUSDT` 的 15 分钟 K 线：

```powershell
python full_spider.py --symbol CELOUSDT --interval 15m
```

也可以抓取其他周期：

```powershell
python full_spider.py --symbol CELOUSDT --interval 5m
python full_spider.py --symbol CELOUSDT --interval 1h
```

数据会保存到 `datas/` 目录，例如：

```text
datas/celousdt_15m_full.csv
datas/celousdt_5m_full.csv
datas/celousdt_1h_full.csv
```

## 训练模型

单周期训练：

```powershell
python volatility.py --csv datas/celousdt_15m_full.csv
```

多周期特征训练：

```powershell
python volatility.py --csv datas/celousdt_15m_full.csv --aux-csv 5m=datas/celousdt_5m_full.csv --aux-csv 1h=datas/celousdt_1h_full.csv
```

训练完成后，模型权重和标准化器会保存到：

```text
volatility/checkpoints/best.pt
volatility/configs/scaler.joblib
```

## 实时推理

使用训练好的模型，对 Binance U 本位合约 K 线进行实时波动率预测：

```powershell
python infer.py --symbol CELOUSDT
```

如果需要代理：

```powershell
python infer.py --symbol CELOUSDT --proxy http://127.0.0.1:7890
```

循环预测：

```powershell
python infer.py --symbol CELOUSDT --loop --sleep 60
```

如果模型训练时使用了多周期特征，推理时也需要按相同顺序传入辅助周期：

```powershell
python infer.py --symbol CELOUSDT --aux-interval 5m --aux-interval 1h
```

## 推理输出说明

`infer.py` 会输出 JSON 格式结果，常见字段包括：

- `symbol`：交易对
- `interval`：主 K 线周期
- `close_time_utc`：最近一根已收盘 K 线的 UTC 时间
- `last_close`：最近收盘价
- `pred_variance_per_bar`：预测的单根 K 线方差
- `pred_volatility_per_bar_pct`：预测的单根 K 线波动率百分比
- `pred_horizon_volatility_pct`：预测未来若干根 K 线合计波动率百分比
- `pred_annualized_volatility_pct`：年化后的预测波动率百分比

这些结果只表示模型对未来波动强弱的估计，不表示价格方向。

## 注意事项

- 训练数据和实时推理数据应尽量来自同一市场类型。当前 `infer.py` 使用 Binance U 本位合约接口，而历史数据脚本默认使用 Binance 现货接口。如果用于严肃研究，建议统一数据源。
- 如果重新训练时加入了多周期特征，推理时也必须传入相同的辅助周期，否则特征维度会不匹配。
- `best.pt` 和 `scaler.joblib` 必须来自同一次训练，否则标准化参数和模型输入维度可能不一致。
- 模型预测的是波动率，不是涨跌方向。
- 当前项目没有完整回测、交易执行、仓位管理和风控模块。

## 后续改进方向

- 增加独立测试集评估。
- 与滚动波动率、EWMA、GARCH 等基准模型对比。
- 增加回测模块，验证预测结果是否能改善仓位控制或风险过滤。
- 统一现货和合约数据源。
- 增加实时日志、异常重试和告警机制。
- 增加模型版本管理，记录训练参数和评估结果。
