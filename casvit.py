import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np

# 定义胶囊网络层
class CapsuleLayer(layers.Layer):
    def __init__(self, num_capsule, dim_capsule, routings=3, **kwargs):
        super(CapsuleLayer, self).__init__(**kwargs)
        self.num_capsule = num_capsule
        self.dim_capsule = dim_capsule
        self.routings = routings

    def build(self, input_shape):
        self.kernel = self.add_weight(
            shape=(input_shape[-1], self.num_capsule * self.dim_capsule),
            initializer='glorot_uniform',
            name='kernel'
        )
        self.built = True

    def call(self, inputs):
        inputs_expand = tf.expand_dims(inputs, 1)
        inputs_tiled = tf.tile(inputs_expand, [1, self.num_capsule, 1, 1])
        inputs_hat = tf.linalg.matmul(inputs_tiled, self.kernel)

        b = tf.zeros(shape=[tf.shape(inputs)[0], self.num_capsule, inputs.shape[1]])

        for i in range(self.routings):
            c = tf.nn.softmax(b, axis=1)
            outputs = squash(tf.linalg.matmul(c, inputs_hat))
            if i < self.routings - 1:
                b += tf.linalg.matmul(outputs, inputs_hat, transpose_b=True)

        return outputs

# 对胶囊的输出进行缩放
def squash(vectors):
    vec_squared_norm = tf.reduce_sum(tf.square(vectors), axis=-1, keepdims=True)
    scalar_factor = vec_squared_norm / (1 + vec_squared_norm) / tf.sqrt(vec_squared_norm + 1e-9)
    return scalar_factor * vectors

# ViT层
class VisionTransformerLayer(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super(VisionTransformerLayer, self).__init__()
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = tf.keras.Sequential(
            [layers.Dense(ff_dim, activation='relu'), layers.Dense(embed_dim)]
        )
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)

    def call(self, inputs, training):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)


def build_model(input_shape, num_classes):
    inputs = layers.Input(shape=input_shape)

    # 卷积层 参数根据数据集进行调整-获得中文字符的特征图
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # 胶囊网络层-局部特征提取
    x = layers.Reshape((-1, 128))(x)
    capsule_output = CapsuleLayer(num_capsule=num_classes, dim_capsule=16, routings=3)(x)

    # 注意力机制层调整局部特征权重
    query = layers.Dense(128)(capsule_output)
    key = layers.Dense(128)(capsule_output)
    value = layers.Dense(128)(capsule_output)
    attention_output = layers.Attention()([query, key, value])

    # Vision Transformer层-提取全局特征
    vit_output = VisionTransformerLayer(embed_dim=128, num_heads=4, ff_dim=256)(attention_output)

    # 输出层
    outputs = layers.Dense(num_classes, activation='softmax')(vit_output)

    model = models.Model(inputs=inputs, outputs=outputs)
    return model


# Att-CapsViT模型
input_shape = (32, 32, 1)  #图片尺寸，根据opencv预处理阶段的输出进行调整
num_classes = 100000  # 数据集汉字总数
model = build_model(input_shape, num_classes)
model.summary()
