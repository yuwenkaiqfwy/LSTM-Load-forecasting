from __future__ import print_function
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score  # 新增R²
from tensorflow.keras.layers import Dense, Dropout, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
import tensorflow as tf

# 固定随机种子
np.random.seed(1234)
tf.random.set_seed(1234)

# 读取数据（尝试有表头，如果失败则无表头）
try:
    df_load = pd.read_excel('地区2负荷.xlsx', header=0)  # 第一行作为列名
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

print("负荷数据形状:", df_load.shape)
print("天气数据形状:", df_weather.shape)

# 处理负荷数据：提取日期（第一列）和负荷值（从第二列开始的96列）
if df_load.iloc[0, 0] == '日期' or '日期' in str(df_load.columns[0]):
    dates = df_load.iloc[1:, 0].values if '日期' in str(df_load.iloc[0, 0]) else df_load.iloc[:, 0].values[1:]
    load_values = df_load.iloc[1:, 1:].values.astype(float)  # 确保为float
else:
    dates = df_load.iloc[:, 0].values
    load_values = df_load.iloc[:, 1:].values.astype(float)

# 处理天气数据
if '温度' in str(df_weather.iloc[0, 1]) or '湿度' in str(df_weather.iloc[0, 1]):
    weather_dates = df_weather.iloc[1:, 0].values
    weather_features = df_weather.iloc[1:, 1:].values.astype(float)
else:
    weather_dates = df_weather.iloc[:, 0].values
    weather_features = df_weather.iloc[:, 1:].values.astype(float)

print("处理后负荷数据形状:", load_values.shape)  # 应为 (1106, 96)
print("处理后天气特征形状:", weather_features.shape)  # 应为 (1106, 5)

# 展平负荷为时间序列
load_series = load_values.flatten().reshape(-1, 1)  # (1106*96, 1)

# 广播气象特征到每15分钟
weather_broadcast = np.repeat(weather_features, 96, axis=0)  # (1106*96, 5)

# 合并多变量数据
data = np.concatenate([load_series, weather_broadcast], axis=1)  # (N, 6)
print("合并后多变量数据形状:", data.shape)

# 数据质量检查
print("\n=== 数据质量检查 ===")
print("数据中是否有NaN:", np.any(np.isnan(data)))
print("数据中是否有Inf:", np.any(np.isinf(data)))
print("负荷列统计:", data[:, 0].min(), data[:, 0].max(), data[:, 0].mean())
for i in range(1, 6):
    col = data[:, i]
    print(f"  特征{i}: min={col.min():.2f}, max={col.max():.2f}, mean={col.mean():.2f}, std={col.std():.2f}")

# 清洗NaN
data = pd.DataFrame(data)
data = data.fillna(method='ffill').fillna(method='bfill')
load_mean = data[0].mean()
data[0] = data[0].fillna(load_mean)
data = data.values

print("清洗后是否有NaN:", np.any(np.isnan(data)))

# 归一化
scaler_load = MinMaxScaler()
scaler_weather = MinMaxScaler()
data[:, 0:1] = scaler_load.fit_transform(data[:, 0:1])
data[:, 1:] = scaler_weather.fit_transform(data[:, 1:])

# 时序矩阵转换函数
def convert_to_matrix(data, sequence_length):
    matrix = []
    for i in range(len(data) - sequence_length):
        matrix.append(data[i:i + sequence_length + 1])
    return np.array(matrix)

sequence_length = 96  # 过去1天预测下一个点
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

# 构建模型
model = Sequential()
model.add(LSTM(100, return_sequences=True, input_shape=(sequence_length, 6)))
model.add(Dropout(0.3))
model.add(LSTM(100, return_sequences=True))
model.add(Dropout(0.3))
model.add(LSTM(50))
model.add(Dropout(0.3))
model.add(Dense(1, activation='linear'))
optimizer = Adam(learning_rate=0.01)
model.compile(loss='mse', optimizer='adam')
model.summary()

# 早停
from tensorflow.keras.callbacks import EarlyStopping
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

print("\n开始训练模型...")
model.fit(X_train, y_train, batch_size=256, epochs=100,
          validation_split=0.05, callbacks=[early_stop], verbose=1)#alidation_split=0.05将训练集的5%划分为验证集用于监督过拟合。

# 评估与预测
predicted_norm = model.predict(X_test).flatten()
# 逆归一化（还原真实负荷值）
y_test_actual = scaler_load.inverse_transform(y_test.reshape(-1, 1)).flatten()
predicted_actual = scaler_load.inverse_transform(predicted_norm.reshape(-1, 1)).flatten()


# ==========  计算4个指标（MAE、R²、RMSE、MAPE） ==========
# 1. MAE（平均绝对误差）
mae = mean_absolute_error(y_test_actual, predicted_actual)

# 2. 决定系数R²
r2 = r2_score(y_test_actual, predicted_actual)

# 3. RMSE（均方根误差）
rmse = np.sqrt(mean_squared_error(y_test_actual, predicted_actual))

# 4. MAPE（平均绝对百分比误差，处理分母为0的情况）
y_test_safe = np.where(y_test_actual == 0, 1e-6, y_test_actual)  # 避免除以0
mape = mean_absolute_percentage_error(y_test_safe, predicted_actual) * 100


# ========== 输出4个指标结果 ==========
print(f'\n===== 测试集模型评估指标 =====')
print(f"MAE（平均绝对误差）: {mae:.2f} MW")
print(f"R²（决定系数）: {r2:.4f}")
print(f"RMSE（均方根误差）: {rmse:.2f} MW")
print(f"MAPE（平均绝对百分比误差）: {mape:.2f}%")


# 绘图（后1000个点）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plot_len = min(1000, len(y_test_actual))
plt.figure(figsize=(14, 6))
plt.plot(y_test_actual[-plot_len:], label='真实负荷 (MW)', color='blue')
plt.plot(predicted_actual[-plot_len:], label='预测负荷 (MW)', color='red', linestyle='--')
plt.xlabel('时间点 (15分钟)')
plt.ylabel('电力负荷 (MW)')
plt.title(f'LSTM多变量预测（后{plot_len}点）\nMAE={mae:.2f} MW, R²={r2:.4f}, RMSE={rmse:.2f} MW, MAPE={mape:.2f}%')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# 保存结果（包含4个指标）
result = np.column_stack((y_test_actual, predicted_actual))
np.savetxt('multi_variable_forecast_result.txt', result, fmt='%.2f', header='Actual_MW,Predicted_MW')
print("\n结果已保存！")