from __future__ import print_function
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow.keras.layers import Dense, Dropout, Layer, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping


# ===================== 1. 自定义BNN二值化层（适配TensorFlow图机制） =====================
class BinaryWeight(Layer):
    """权重二值化包装层：将底层层的权重二值化"""

    def __init__(self, layer, **kwargs):
        super(BinaryWeight, self).__init__(**kwargs)
        self.layer = layer  # 包装的底层层（如LSTM）

    def build(self, input_shape):
        # 确保底层层完成build
        if not self.layer.built:
            self.layer.build(input_shape)
        # 标记当前层已build
        self.built = True
        super(BinaryWeight, self).build(input_shape)

    @tf.custom_gradient
    def binary_ste(self, x):
        """STE二值化：前向sign(x)，反向恒等"""

        def grad(dy):
            return dy * tf.cast(tf.abs(x) <= 1, tf.float32)

        binarized = tf.sign(x)
        binarized = tf.where(tf.equal(binarized, 0), tf.ones_like(binarized), binarized)
        return binarized, grad

    def call(self, inputs, training=None):
        # 对底层层的权重进行二值化
        if hasattr(self.layer, 'kernel') and self.layer.kernel is not None:
            # 保存原始权重，二值化后替换（保留幅度均值）
            kernel = self.layer.kernel
            kernel_mean = tf.reduce_mean(tf.abs(kernel), axis=0, keepdims=True)
            binary_kernel = self.binary_ste(kernel) * kernel_mean
            # 训练时使用二值化权重，推理时也保持一致
            self.layer.kernel.assign(binary_kernel)

        if hasattr(self.layer, 'recurrent_kernel') and self.layer.recurrent_kernel is not None:
            recurrent_kernel = self.layer.recurrent_kernel
            rec_mean = tf.reduce_mean(tf.abs(recurrent_kernel), axis=0, keepdims=True)
            binary_rec_kernel = self.binary_ste(recurrent_kernel) * rec_mean
            self.layer.recurrent_kernel.assign(binary_rec_kernel)

        # 调用底层层的forward
        output = self.layer(inputs, training=training)
        return output

    def compute_output_shape(self, input_shape):
        return self.layer.compute_output_shape(input_shape)

    def get_config(self):
        """必须实现get_config以保证模型序列化"""
        config = super(BinaryWeight, self).get_config()
        config.update({'layer': self.layer})
        return config


# 快捷创建二值化LSTM的函数
def BinaryLSTM(units, return_sequences=False, **kwargs):
    """创建带二值化权重的LSTM层（兼容TensorFlow图机制）"""
    lstm = LSTM(units, return_sequences=return_sequences, **kwargs)
    return BinaryWeight(lstm)


# ===================== 2. 固定随机种子 =====================
np.random.seed(1234)
tf.random.set_seed(1234)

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
    weather_features = df_weather.iloc[1:, 1:].values.astype(float)
else:
    weather_dates = df_weather.iloc[:, 0].values
    weather_features = df_weather.iloc[:, 1:].values.astype(float)

# 展平负荷+广播气象特征（保证长度匹配）
load_series = load_values.flatten().reshape(-1, 1)
weather_broadcast = np.repeat(weather_features, 96, axis=0)[:len(load_series)]
data = np.concatenate([load_series, weather_broadcast], axis=1)

# 数据清洗
print("\n=== 数据质量检查 ===")
print("数据中是否有NaN:", np.any(np.isnan(data)))
print("数据中是否有Inf:", np.any(np.isinf(data)))
data = pd.DataFrame(data).ffill().bfill()  # 修复废弃语法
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
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

# ===================== 4. 搭建BNN-LSTM模型 =====================
model = Sequential()
# 第一层二值化LSTM（复用官方LSTM，仅权重二值化）
model.add(BinaryLSTM(100, return_sequences=True, input_shape=(sequence_length, X_train.shape[-1])))
model.add(Dropout(0.2))
# 第二层二值化LSTM
model.add(BinaryLSTM(100, return_sequences=True))
model.add(Dropout(0.2))
# 第三层二值化LSTM
model.add(BinaryLSTM(50, return_sequences=False))
model.add(Dropout(0.2))
# 输出层
model.add(Dense(1, activation='linear'))

# 编译模型
optimizer = Adam(learning_rate=0.01)
model.compile(loss='mse', optimizer=optimizer)

# 关键修复：手动触发模型build，解决summary报错
# 方法：用一个小批量的随机数据前向传播一次
dummy_input = tf.random.normal((1, sequence_length, X_train.shape[-1]))
_ = model(dummy_input)

# 现在可以正常打印模型结构
print("\nBNN-LSTM模型结构：")
model.summary()

# ===================== 5. 训练模型 =====================
early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
print("\n开始训练BNN-LSTM模型...")
history = model.fit(
    X_train, y_train,
    batch_size=64,
    epochs=100,
    validation_split=0.05,
    callbacks=[early_stop],
    verbose=1
)

# ===================== 6. 预测与评估 =====================
predicted_norm = model.predict(X_test).flatten()
y_test_actual = scaler_load.inverse_transform(y_test.reshape(-1, 1)).flatten()
predicted_actual = scaler_load.inverse_transform(predicted_norm.reshape(-1, 1)).flatten()

# 维度验证
print("\n=== 维度验证 ===")
print("y_test_actual shape:", y_test_actual.shape)
print("predicted_actual shape:", predicted_actual.shape)

# 计算评估指标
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