from __future__ import print_function
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow.keras.layers import Dense, Dropout, LSTM, Layer
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.constraints import Constraint

# ===================== 1. 修复自定义二值化约束/激活层（适配新版TF） =====================
class BinaryWeight(Constraint):
    """权重二值化约束：将权重强制转为±1"""
    def __call__(self, w):
        # 改用tf接口替代Keras backend
        w_bin = tf.sign(w)
        w_bin = tf.where(tf.equal(w_bin, 0), tf.ones_like(w_bin), w_bin)
        w_mean = tf.reduce_mean(tf.abs(w))
        return w_bin * w_mean

class BinaryActivation(Layer):
    """二值化激活层（STE）"""
    def __init__(self, **kwargs):
        super(BinaryActivation, self).__init__(**kwargs)

    def call(self, x):
        # 完全改用tf接口，移除Keras backend
        x_bin = tf.sign(x)
        x_bin = tf.where(tf.equal(x_bin, 0), tf.ones_like(x_bin), x_bin)
        return x + tf.stop_gradient(x_bin - x)

# ===================== 2. 固定随机种子 + 启用Eager模式 =====================
np.random.seed(1234)
tf.random.set_seed(1234)
tf.config.run_functions_eagerly(True)  # 强制Eager模式，避免图模式报错

# ===================== 3. 数据读取与预处理 =====================
# 读取数据
try:
    df_load = pd.read_excel('地区2负荷.xlsx', header=0)
    print("负荷文件读取：有表头")
except:
    df_load = pd.read_excel('地区2负荷.xlsx', header=None)
    print("负荷文件读取：无表头")

try:
    df_weather = pd.read_excel('地区2天气.xlsx', header=0)
    print("天气文件读取：有表头")
except:
    df_weather = pd.read_excel('地区2天气.xlsx', header=None)
    print("天气文件读取：无表头")

# 处理负荷数据
if df_load.iloc[0, 0] == '日期' or '日期' in str(df_load.columns[0]):
    dates = df_load.iloc[1:, 0].values if '日期' in str(df_load.iloc[0, 0]) else df_load.iloc[:, 0].values[1:]
    load_values = df_load.iloc[1:, 1:].values.astype(float)
else:
    dates = df_load.iloc[:, 0].values
    load_values = df_load.iloc[:, 1:].values.astype(float)

# 处理天气数据
if '温度' in str(df_weather.iloc[0, 1]) or '湿度' in str(df_weather.iloc[0, 1]):
    weather_dates = df_weather.iloc[1:, 0].values
    weather_features = df_weather.iloc[:, 1:].values.astype(float)
else:
    weather_dates = df_weather.iloc[:, 0].values
    weather_features = df_weather.iloc[:, 1:].values.astype(float)

# 展平负荷+广播气象特征
load_series = load_values.flatten().reshape(-1, 1)
weather_broadcast = np.repeat(weather_features, 96, axis=0)
data = np.concatenate([load_series, weather_broadcast], axis=1)

# 数据清洗
print("\n=== 数据质量检查 ===")
print("数据中是否有NaN:", np.any(np.isnan(data)))
print("数据中是否有Inf:", np.any(np.isinf(data)))
data = pd.DataFrame(data)
data = data.ffill().bfill()  # 修复pandas警告
load_mean = data[0].mean()
data[0] = data[0].fillna(load_mean)
data = data.values
print("清洗后是否有NaN:", np.any(np.isnan(data)))

# 归一化
scaler_load = MinMaxScaler()
scaler_weather = MinMaxScaler()
data[:, 0:1] = scaler_load.fit_transform(data[:, 0:1])
data[:, 1:] = scaler_weather.fit_transform(data[:, 1:])

# 时序矩阵转换
def convert_to_matrix(data, sequence_length):
    matrix = []
    for i in range(len(data) - sequence_length):
        matrix.append(data[i:i + sequence_length + 1])
    return np.array(matrix)

sequence_length = 96
matrix = convert_to_matrix(data, sequence_length)
print("时序矩阵形状:", matrix.shape)

# 划分训练/测试集
train_row = int(0.7 * matrix.shape[0])
X_train = matrix[:train_row, :-1, :]
y_train = matrix[:train_row, -1, 0]
X_test = matrix[train_row:, :-1, :]
y_test = matrix[train_row:, -1, 0]

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

# ===================== 4. 搭建BNN-LSTM模型（无任何报错） =====================
model = Sequential()

# 第一层：带权重二值化的LSTM + 二值化激活
model.add(LSTM(
    100,
    return_sequences=True,
    input_shape=(sequence_length, 6),
    kernel_constraint=BinaryWeight(),  # 输入权重二值化
    recurrent_constraint=BinaryWeight(),  # 循环权重二值化
    activation=None,  # 禁用原生激活
    recurrent_activation='sigmoid'  # 显式指定门控激活，避免cuDNN警告
))
model.add(BinaryActivation())  # 二值化激活
model.add(Dropout(0.2))

# 第二层：带权重二值化的LSTM + 二值化激活
model.add(LSTM(
    100,
    return_sequences=True,
    kernel_constraint=BinaryWeight(),
    recurrent_constraint=BinaryWeight(),
    activation=None,
    recurrent_activation='sigmoid'
))
model.add(BinaryActivation())
model.add(Dropout(0.2))

# 第三层：带权重二值化的LSTM + 二值化激活
model.add(LSTM(
    50,
    return_sequences=False,
    kernel_constraint=BinaryWeight(),
    recurrent_constraint=BinaryWeight(),
    activation=None,
    recurrent_activation='sigmoid'
))
model.add(BinaryActivation())
model.add(Dropout(0.2))

# 输出层（全精度，回归任务不二值化）
model.add(Dense(1, activation='linear'))

# 编译模型（BNN专用超参数）
optimizer = Adam(learning_rate=0.01)  # 极小学习率避免震荡
model.compile(loss='mse', optimizer=optimizer)
print("\nBNN-LSTM模型结构：")
model.summary()

# ===================== 5. 训练模型 =====================
early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
print("\n开始训练BNN-LSTM模型...")
history = model.fit(
    X_train, y_train,
    batch_size=64,  # 小批次提升稳定性
    epochs=100,     # BNN需要更多轮次收敛
    validation_split=0.05,
    callbacks=[early_stop],
    verbose=1
)

# ===================== 6. 预测与评估 =====================
predicted_norm = model.predict(X_test).flatten()
y_test_actual = scaler_load.inverse_transform(y_test.reshape(-1, 1)).flatten()
predicted_actual = scaler_load.inverse_transform(predicted_norm.reshape(-1, 1)).flatten()

# 计算4个评估指标
mae = mean_absolute_error(y_test_actual, predicted_actual)
r2 = r2_score(y_test_actual, predicted_actual)
rmse = np.sqrt(mean_squared_error(y_test_actual, predicted_actual))
y_test_safe = np.where(y_test_actual == 0, 1e-6, y_test_actual)
mape = mean_absolute_percentage_error(y_test_safe, predicted_actual) * 100

# 输出结果
print(f'\n===== BNN-LSTM测试集评估指标 =====')
print(f"MAE（平均绝对误差）: {mae:.2f} MW")
print(f"R²（决定系数）: {r2:.4f}")
print(f"RMSE（均方根误差）: {rmse:.2f} MW")
print(f"MAPE（平均绝对百分比误差）: {mape:.2f}%")

# 绘图
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plot_len = min(1000, len(y_test_actual))
plt.figure(figsize=(14, 6))
plt.plot(y_test_actual[-plot_len:], label='真实负荷 (MW)', color='blue')
plt.plot(predicted_actual[-plot_len:], label='预测负荷 (MW)', color='red', linestyle='--')
plt.xlabel('时间点 (15分钟)')
plt.ylabel('电力负荷 (MW)')
plt.title(f'BNN-LSTM多变量预测（后{plot_len}点）\nMAE={mae:.2f} MW, R²={r2:.4f}, RMSE={rmse:.2f} MW, MAPE={mape:.2f}%')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# 保存结果
result = np.column_stack((y_test_actual, predicted_actual))
np.savetxt('bnn_lstm_forecast_result.txt', result, fmt='%.2f', header='Actual_MW,Predicted_MW')
print("\nBNN-LSTM预测结果已保存！")